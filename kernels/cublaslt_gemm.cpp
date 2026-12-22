// bf16 GEMMs through cuBLASLt (fp32 accumulation, bf16 output), used for every projection and the LM head of a decoding round.
//
//   y[b][m][n] = sum_k x[b][m][k] * w[b][n][k]        x: [m, k] or [batch, m, k], w: [n, k] or [batch, n, k], row-major
//
// cuBLASLt is column-major: D (n x m) = W^T X with W stored [n, k] row-major (= k x n column-major, op T) and X [m, k] (op N).
// One plan per (m, n, k, batch, workspace) is created on first use: the first `num_candidates` heuristic algorithms are timed and
// the fastest is kept. The decoder uses num_candidates = 1, i.e. cuBLASLt's top heuristic, so the algorithm of every shape is
// fixed and does not depend on timing noise or on the order in which shapes are first used. plans() lists the chosen algorithms.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <algorithm>
#include <map>
#include <string>
#include <vector>

#define CHECK_CUBLASLT(expr) TORCH_CHECK((expr) == CUBLAS_STATUS_SUCCESS, "cublasLt: ", #expr)

static int g_num_candidates = 32, g_warmup = 3, g_repeats = 10;
static size_t g_workspace_bytes = 64ull << 20;
static void* g_workspace = nullptr;
static cublasLtHandle_t g_handle = nullptr;

struct Plan {
  cublasLtMatmulDesc_t desc;
  cublasLtMatrixLayout_t layout_w, layout_x, layout_y;
  cublasLtMatmulAlgo_t algo;
  int algo_id, tile, split_k, stages, swizzle, reduction, candidates, valid;
  size_t workspace_needed;
  float best_us;
};
static std::map<std::string, Plan> g_plans;

static void ensure_initialized() {
  if (!g_handle) CHECK_CUBLASLT(cublasLtCreate(&g_handle));
  if (!g_workspace) C10_CUDA_CHECK(cudaMalloc(&g_workspace, g_workspace_bytes));
}

void set_tuning(int num_candidates, int warmup, int repeats, long workspace_bytes) {
  g_num_candidates = num_candidates; g_warmup = warmup; g_repeats = repeats;
  if ((size_t)workspace_bytes != g_workspace_bytes) {
    if (g_workspace) cudaFree(g_workspace);
    g_workspace = nullptr; g_workspace_bytes = workspace_bytes;
  }
  g_plans.clear();
}

static Plan& get_plan(long m, long n, long k, long batch, const void* w, const void* x, void* y, cudaStream_t stream) {
  ensure_initialized();
  char key[256];
  snprintf(key, sizeof key, "k0_m%ld_n%ld_k%ld_b%ld_ws%zu", m, n, k, batch, g_workspace_bytes);
  auto found = g_plans.find(key);
  if (found != g_plans.end()) return found->second;

  Plan p{};
  const cublasOperation_t transpose = CUBLAS_OP_T, no_transpose = CUBLAS_OP_N;
  CHECK_CUBLASLT(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  CHECK_CUBLASLT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof transpose));
  CHECK_CUBLASLT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &no_transpose, sizeof no_transpose));
  CHECK_CUBLASLT(cublasLtMatrixLayoutCreate(&p.layout_w, CUDA_R_16BF, k, n, k));
  CHECK_CUBLASLT(cublasLtMatrixLayoutCreate(&p.layout_x, CUDA_R_16BF, k, m, k));
  CHECK_CUBLASLT(cublasLtMatrixLayoutCreate(&p.layout_y, CUDA_R_16BF, n, m, n));
  if (batch > 1) {
    int count = (int)batch;
    long long stride_w = n * k, stride_x = m * k, stride_y = n * m;
    for (auto* layout : {&p.layout_w, &p.layout_x, &p.layout_y})
      CHECK_CUBLASLT(cublasLtMatrixLayoutSetAttribute(*layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof count));
    CHECK_CUBLASLT(cublasLtMatrixLayoutSetAttribute(p.layout_w, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_w, sizeof stride_w));
    CHECK_CUBLASLT(cublasLtMatrixLayoutSetAttribute(p.layout_x, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_x, sizeof stride_x));
    CHECK_CUBLASLT(cublasLtMatrixLayoutSetAttribute(p.layout_y, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_y, sizeof stride_y));
  }

  cublasLtMatmulPreference_t preference;
  CHECK_CUBLASLT(cublasLtMatmulPreferenceCreate(&preference));
  CHECK_CUBLASLT(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_workspace_bytes,
                                                      sizeof g_workspace_bytes));
  std::vector<cublasLtMatmulHeuristicResult_t> heuristics(g_num_candidates);
  int returned = 0;
  cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(g_handle, p.desc, p.layout_w, p.layout_x, p.layout_y, p.layout_y, preference,
                                                         g_num_candidates, heuristics.data(), &returned);
  CHECK_CUBLASLT(cublasLtMatmulPreferenceDestroy(preference));
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS && returned > 0, "cublasLt heuristic found no algorithm for ", key);

  const float alpha = 1.f, beta = 0.f;
  cudaEvent_t start, stop;
  C10_CUDA_CHECK(cudaEventCreate(&start)); C10_CUDA_CHECK(cudaEventCreate(&stop));
  bool have_algo = false;
  p.candidates = returned; p.valid = 0;
  for (int i = 0; i < returned; ++i) {
    if (heuristics[i].state != CUBLAS_STATUS_SUCCESS) continue;
    auto run = [&] {
      return cublasLtMatmul(g_handle, p.desc, &alpha, w, p.layout_w, x, p.layout_x, &beta, y, p.layout_y, y, p.layout_y,
                            &heuristics[i].algo, g_workspace, g_workspace_bytes, stream);
    };
    bool ok = true;
    for (int r = 0; r < g_warmup && ok; ++r) ok = run() == CUBLAS_STATUS_SUCCESS;
    if (!ok) continue;
    std::vector<float> times_ms(g_repeats);
    for (int r = 0; r < g_repeats && ok; ++r) {
      C10_CUDA_CHECK(cudaEventRecord(start, stream));
      ok = run() == CUBLAS_STATUS_SUCCESS;
      C10_CUDA_CHECK(cudaEventRecord(stop, stream));
      C10_CUDA_CHECK(cudaEventSynchronize(stop));
      C10_CUDA_CHECK(cudaEventElapsedTime(&times_ms[r], start, stop));
    }
    if (!ok) continue;
    ++p.valid;
    std::sort(times_ms.begin(), times_ms.end());
    const float median_us = times_ms[g_repeats / 2] * 1e3f;
    if (!have_algo || median_us < p.best_us) {
      have_algo = true; p.best_us = median_us; p.algo = heuristics[i].algo; p.workspace_needed = heuristics[i].workspaceSize;
    }
  }
  C10_CUDA_CHECK(cudaEventDestroy(start)); C10_CUDA_CHECK(cudaEventDestroy(stop));
  TORCH_CHECK(have_algo, "cublasLt: no candidate algorithm ran for ", key);

  size_t size;
  cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_ID, &p.algo_id, sizeof(int), &size);
  cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &p.tile, sizeof(int), &size);
  cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &p.split_k, sizeof(int), &size);
  cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &p.stages, sizeof(int), &size);
  cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &p.swizzle, sizeof(int), &size);
  cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &p.reduction, sizeof(int), &size);
  return g_plans.emplace(key, p).first->second;
}

torch::Tensor matmul(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "contiguous operands expected");
  const bool batched = x.dim() == 3;
  const long batch = batched ? x.size(0) : 1, m = x.size(-2), n = w.size(-2), k = x.size(-1);
  auto y = torch::empty(batched ? std::vector<long>{batch, m, n} : std::vector<long>{m, n}, x.options().dtype(torch::kBFloat16));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  Plan& p = get_plan(m, n, k, batch, w.data_ptr(), x.data_ptr(), y.data_ptr(), stream);
  const float alpha = 1.f, beta = 0.f;
  CHECK_CUBLASLT(cublasLtMatmul(g_handle, p.desc, &alpha, w.data_ptr(), p.layout_w, x.data_ptr(), p.layout_x, &beta, y.data_ptr(),
                                p.layout_y, y.data_ptr(), p.layout_y, &p.algo, g_workspace, g_workspace_bytes, stream));
  return y;
}

std::vector<std::string> plans() {
  std::vector<std::string> out;
  for (auto& [key, p] : g_plans) {
    char line[512];
    snprintf(line, sizeof line, "%s,bf16,%d,%d,%d,%d,%d,%d,%zu,%.2f,%d,%d", key.c_str(), p.algo_id, p.tile, p.split_k, p.stages, p.swizzle,
             p.reduction, p.workspace_needed, p.best_us, p.candidates, p.valid);
    out.push_back(line);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_tuning", &set_tuning);
  m.def("matmul", &matmul);
  m.def("plans", &plans);
}
