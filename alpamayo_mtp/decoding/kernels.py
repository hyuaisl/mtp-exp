"""The two CUDA extensions of the decoder (kernels/), compiled on first use with torch.utils.cpp_extension."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import Tensor

KERNEL_DIR = Path(__file__).resolve().parents[2] / "kernels"


class CublasLtGemm:
    """bf16 GEMMs through cuBLASLt with one fixed algorithm per shape (kernels/cublaslt_gemm.cpp)."""

    _extension = None

    @classmethod
    def extension(cls):
        if cls._extension is None:
            from torch.utils.cpp_extension import load
            cls._extension = load(
                name="cublaslt_gemm",
                sources=[str(KERNEL_DIR / "cublaslt_gemm.cpp")],
                with_cuda=True,
                extra_cflags=["-O3"],
                extra_include_paths=["/usr/local/cuda/include"],
                extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt", "-lcublas", "-lcudart"],
            )
        return cls._extension

    @classmethod
    def use_top_heuristic(cls) -> None:
        """Use cuBLASLt's first heuristic algorithm for every shape (no timing, deterministic). Call before the first GEMM."""
        cls.extension().set_tuning(1, 1, 1, 64 << 20)

    @classmethod
    def matmul(cls, x: Tensor, weight: Tensor) -> Tensor:
        """x [m, k] or [batch, m, k] times weight [n, k] or [batch, n, k] transposed -> bf16 [..., m, n]."""
        return cls.extension().matmul(x.contiguous(), weight.contiguous())

    @classmethod
    def plans(cls) -> list[dict]:
        """The algorithm chosen for every GEMM shape so far."""
        columns = "key,mode,algo_id,tile_id,split_k,stages,swizzle,reduction,workspace_needed,best_us,candidates,valid".split(",")
        return [dict(zip(columns, line.split(","))) for line in cls.extension().plans()]


class InvariantRMSNorm:
    """RMSNorm whose result for a row does not depend on the number of rows in the launch (kernels/rmsnorm.cu)."""

    _extension = None

    @classmethod
    def extension(cls):
        if cls._extension is None:
            from torch.utils.cpp_extension import load
            major, minor = torch.cuda.get_device_capability()
            arch_list = os.environ.pop("TORCH_CUDA_ARCH_LIST", None)       # the -gencode flag below selects the architecture
            try:
                cls._extension = load(
                    name="invariant_rmsnorm",
                    sources=[str(KERNEL_DIR / "rmsnorm.cu")],
                    extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{major}{minor}a,code=sm_{major}{minor}a"],
                )
            finally:
                if arch_list is not None:
                    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
        return cls._extension

    @classmethod
    def apply(cls, norm: torch.nn.Module, x: Tensor) -> Tensor:
        """The Qwen3 RMSNorm module `norm` applied to bf16 x [..., D]."""
        assert x.is_cuda and x.dtype == torch.bfloat16 and norm.weight.dtype == torch.bfloat16
        return cls.extension().rmsnorm(x.contiguous(), norm.weight.contiguous(), float(norm.variance_epsilon))

    @classmethod
    def shared_input(cls, x: Tensor, weight: Tensor, eps: float, out: Tensor) -> None:
        """x [1, rows, D] normalised with every head's weight [heads, D], written into out [heads, rows, D]."""
        cls.extension().rmsnorm_shared_input(x.contiguous(), weight, eps, out)

    @classmethod
    def per_head(cls, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        """x [heads, rows, D], each head with its own weight [heads, D]."""
        return cls.extension().rmsnorm_per_head(x.contiguous(), weight, eps)
