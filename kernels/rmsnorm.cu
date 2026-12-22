// RMSNorm whose result for a row does not depend on how many rows are in the launch.
//
// torch computes the variance as x.float().pow(2).mean(-1), and the reduction schedule it picks depends on the number of rows.
// A decoding round with H heads normalises H rows, the single-token round (H = 1) one row, so the same token could get a
// variance that differs in the last bit between head counts, and greedy decoding could diverge. Here every row is reduced by
// one thread block with a fixed thread count and a fixed reduction tree, so a row's output depends only on the row.
//
// The formula is the Hugging Face Qwen3 RMSNorm, operation for operation:
//     h   = x.to(float32)
//     var = h.pow(2).mean(-1, keepdim=True)
//     h   = h * rsqrt(var + eps)
//     out = weight * h.to(bfloat16)               (cast to bf16 before multiplying by the weight)
//
// Entry points:
//   rmsnorm(x [.., D], weight [D])                                   trunk, head 1, final norm, q/k norms
//   rmsnorm_shared_input(x [1, rows, D], weight [heads, D], out)     one input, one weight per draft head -> out [heads, rows, D]
//   rmsnorm_per_head(x [heads, rows, D], weight [heads, D])          draft heads, each with its own input and weight
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

constexpr int kThreads = 256;

__device__ __forceinline__ float to_float(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 to_bf16(float v) { return __float2bfloat16(v); }   // round to nearest even, as torch

// Sum of squares of one row: per-thread partial sums -> warp shuffle -> shared memory -> warp shuffle.
__device__ __forceinline__ float row_sum_of_squares(const __nv_bfloat16* __restrict__ row, int dim, float* shared) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += kThreads) { const float v = to_float(row[i]); sum += v * v; }
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float warp_sum = (threadIdx.x < (kThreads >> 5)) ? shared[threadIdx.x] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) warp_sum += __shfl_xor_sync(0xffffffff, warp_sum, offset);
        if (threadIdx.x == 0) shared[0] = warp_sum;
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ void write_normalized_row(const __nv_bfloat16* __restrict__ row, const __nv_bfloat16* __restrict__ weight,
                                                     float inv_rms, __nv_bfloat16* __restrict__ out, int dim) {
    for (int i = threadIdx.x; i < dim; i += kThreads) {
        const __nv_bfloat16 normalized = to_bf16(to_float(row[i]) * inv_rms);
        out[i] = to_bf16(to_float(weight[i]) * to_float(normalized));
    }
}

// grid: one block per row
__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                               float eps, __nv_bfloat16* __restrict__ out, int dim) {
    const long row = blockIdx.x;
    const __nv_bfloat16* x_row = x + row * (long)dim;
    __shared__ float shared[32];
    const float inv_rms = rsqrtf(row_sum_of_squares(x_row, dim, shared) / (float)dim + eps);
    write_normalized_row(x_row, weight, inv_rms, out + row * (long)dim, dim);
}

// grid (rows, heads): every head normalises the same input row with its own weight
__global__ void rmsnorm_shared_input_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                            float eps, __nv_bfloat16* __restrict__ out, int dim) {
    const int row = blockIdx.x, head = blockIdx.y;
    const __nv_bfloat16* x_row = x + (size_t)row * dim;
    __shared__ float shared[32];
    const float inv_rms = rsqrtf(row_sum_of_squares(x_row, dim, shared) / (float)dim + eps);
    write_normalized_row(x_row, weight + (size_t)head * dim, inv_rms, out + ((size_t)head * gridDim.x + row) * dim, dim);
}

// grid (rows, heads): row `row` of head `head`, with that head's weight
__global__ void rmsnorm_per_head_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                        float eps, __nv_bfloat16* __restrict__ out, int dim) {
    const int row = blockIdx.x, head = blockIdx.y;
    const size_t offset = ((size_t)head * gridDim.x + row) * dim;
    __shared__ float shared[32];
    const float inv_rms = rsqrtf(row_sum_of_squares(x + offset, dim, shared) / (float)dim + eps);
    write_normalized_row(x + offset, weight + (size_t)head * dim, inv_rms, out + offset, dim);
}

static void check_bf16(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous(), name, ": contiguous CUDA bf16 tensor expected");
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor weight, double eps) {
    check_bf16(x, "x"); check_bf16(weight, "weight");
    const int dim = x.size(-1);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == dim, "weight must be [D]");
    const long rows = x.numel() / dim;
    TORCH_CHECK(rows > 0 && rows <= 2147483647L, "row count out of range");
    auto out = torch::empty_like(x);
    rmsnorm_kernel<<<(int)rows, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)weight.data_ptr(), (float)eps, (__nv_bfloat16*)out.data_ptr(), dim);
    return out;
}

void rmsnorm_shared_input(torch::Tensor x, torch::Tensor weight, double eps, torch::Tensor out) {
    check_bf16(x, "x"); check_bf16(weight, "weight"); check_bf16(out, "out");
    TORCH_CHECK(x.dim() == 3 && x.size(0) == 1, "x must be [1, rows, D]");
    TORCH_CHECK(weight.dim() == 2, "weight must be [heads, D]");
    const int rows = x.size(1), dim = x.size(2), heads = weight.size(0);
    TORCH_CHECK(weight.size(1) == dim && out.dim() == 3 && out.size(0) == heads && out.size(1) == rows && out.size(2) == dim,
                "out must be [heads, rows, D]");
    rmsnorm_shared_input_kernel<<<dim3(rows, heads), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)weight.data_ptr(), (float)eps, (__nv_bfloat16*)out.data_ptr(), dim);
}

torch::Tensor rmsnorm_per_head(torch::Tensor x, torch::Tensor weight, double eps) {
    check_bf16(x, "x"); check_bf16(weight, "weight");
    TORCH_CHECK(x.dim() == 3, "x must be [heads, rows, D]");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == x.size(0) && weight.size(1) == x.size(2), "weight must be [heads, D]");
    auto out = torch::empty_like(x);
    rmsnorm_per_head_kernel<<<dim3(x.size(1), x.size(0)), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)weight.data_ptr(), (float)eps, (__nv_bfloat16*)out.data_ptr(),
        (int)x.size(2));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm", &rmsnorm);
    m.def("rmsnorm_shared_input", &rmsnorm_shared_input);
    m.def("rmsnorm_per_head", &rmsnorm_per_head);
}
