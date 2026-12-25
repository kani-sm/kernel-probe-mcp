"""Example Triton vector addition kernel for testing and benchmarking."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Elementwise vector addition: out = x + y with boundary masking."""
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def triton_vector_add(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    block_size: int = 1024,
) -> torch.Tensor:
    """Launch ``vector_add_kernel`` on two contiguous CUDA tensors of matching shape."""
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("vector_add_kernel requires contiguous inputs")
    out = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return out
    grid = (triton.cdiv(n_elements, block_size),)
    vector_add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=block_size)
    return out


def torch_vector_add_ref(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """PyTorch reference implementation."""
    return x + y


def get_compile_spec() -> dict[str, Any]:
    """Structured compilation spec consumed by ``inspect_triton_ir``."""
    return {
        "signature": {
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "out_ptr": "*fp32",
            "n_elements": "i32",
        },
        "constexprs": {"BLOCK_SIZE": 1024},
        "dtypes": {"x_ptr": "float32", "y_ptr": "float32", "out_ptr": "float32"},
        "shapes": {"x_ptr": [1048576], "y_ptr": [1048576], "out_ptr": [1048576]},
        "strides": {"x_ptr": [1], "y_ptr": [1], "out_ptr": [1]},
        "num_warps": 4,
        "num_stages": 2,
    }


def make_launcher(shape: list[int] | None = None, dtype_name: str = "float32"):
    """Return a zero-arg CUDA launcher for ``profile_kernel`` / ``benchmark_kernel``."""
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    sh = shape or [1048576]
    dtype = dtype_map[dtype_name]
    x = torch.randn(sh, device="cuda", dtype=dtype)
    y = torch.randn(sh, device="cuda", dtype=dtype)

    def _run() -> torch.Tensor:
        return triton_vector_add(x, y)

    return _run


_DEFAULT_LAUNCHER = None


def launch_vec_add() -> torch.Tensor:
    """Zero-argument default launcher for profiling."""
    global _DEFAULT_LAUNCHER
    if _DEFAULT_LAUNCHER is None:
        _DEFAULT_LAUNCHER = make_launcher([1048576], "float32")
    return _DEFAULT_LAUNCHER()


def make_torch_launcher(shape=None, dtype_name="float32"):
    """PyTorch baseline with preallocated output."""
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    x = torch.randn(
        shape or [1048576],
        device="cuda",
        dtype=dtype_map[dtype_name],
    )
    y = torch.randn_like(x)
    out = torch.empty_like(x)

    def run():
        torch.add(x, y, out=out)
        return out

    return run


def make_triton_launcher(shape=None, dtype_name="float32"):
    """Triton candidate with preallocated output."""
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    x = torch.randn(
        shape or [1048576],
        device="cuda",
        dtype=dtype_map[dtype_name],
    )
    y = torch.randn_like(x)
    out = torch.empty_like(x)
    n_elements = x.numel()
    block_size = 1024

    def run():
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, block_size),)
            vector_add_kernel[grid](
                x,
                y,
                out,
                n_elements,
                BLOCK_SIZE=block_size,
            )
        return out

    return run