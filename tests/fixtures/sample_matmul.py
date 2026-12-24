"""Example Triton matrix multiplication kernel for testing and benchmarking."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Tiled matrix multiplication: C[M, N] = A[M, K] @ B[K, N]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        a = tl.load(
            a_ptrs,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_remaining),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < k_remaining) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


def triton_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 32,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    """Launch ``matmul_kernel`` supporting arbitrary strides and tail masking."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul requires 2D tensors")
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError(f"Incompatible shapes: {tuple(a.shape)} @ {tuple(b.shape)}")
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    if m == 0 or n == 0 or k == 0:
        return c.zero_()

    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    matmul_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return c


def torch_matmul_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PyTorch reference implementation."""
    return torch.matmul(a, b)


def get_compile_spec() -> dict[str, Any]:
    """Structured compilation spec consumed by ``inspect_triton_ir``."""
    return {
        "signature": {
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "c_ptr": "*fp16",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "stride_am": "i32",
            "stride_ak": "i32",
            "stride_bk": "i32",
            "stride_bn": "i32",
            "stride_cm": "i32",
            "stride_cn": "i32",
        },
        "constexprs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32},
        "dtypes": {"a_ptr": "float16", "b_ptr": "float16", "c_ptr": "float16"},
        "shapes": {"a_ptr": [1024, 1024], "b_ptr": [1024, 1024], "c_ptr": [1024, 1024]},
        "strides": {"a_ptr": [1024, 1], "b_ptr": [1024, 1], "c_ptr": [1024, 1]},
        "num_warps": 4,
        "num_stages": 3,
    }


def make_matmul_launcher(shape: list[int] | None = None, dtype_name: str = "float16"):
    """Return a zero-arg CUDA launcher for benchmarking/profiling."""
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    sh = shape or [1024, 1024]
    m, n = sh[0], sh[1] if len(sh) > 1 else sh[0]
    k = sh[2] if len(sh) > 2 else m
    dtype = dtype_map[dtype_name]
    a = torch.randn((m, k), device="cuda", dtype=dtype)
    b = torch.randn((k, n), device="cuda", dtype=dtype)

    def _run() -> torch.Tensor:
        return triton_matmul(a, b)

    return _run
