"""Numerical parity verification between Triton and PyTorch reference kernels.

Includes pure-NumPy error calculation helpers (fully unit-testable without a
GPU) plus an operation-specific test case generator covering small, prime,
non-power-of-two, odd, boundary, non-contiguous, transposed, zero-sized,
extreme-magnitude, and NaN/Inf inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import ServerConfig
from .diagnostics import ErrorCode, KernelProbeError
from .hardware import detect_gpu_info
from .models import ParityCaseResult, ParityRequest, ParityResponse
from .runner import run_worker_script
from .security import validate_kernel_path, validate_python_source


@dataclass(frozen=True)
class ParityTestCase:
    """Specification of a single parity test input case."""

    name: str
    shape: list[int]
    layout: str = "contiguous"
    value_mode: str = "normal"  # normal, tiny, huge, nan_inf, zeros


def infer_operation_type(triton_fn: str, reference_fn: str) -> str:
    """Infer kernel operation family from entry-point names."""
    combined = f"{triton_fn} {reference_fn}".lower()
    if any(k in combined for k in ("matmul", "gemm", "mm_", "_mm", "bmm", "dot")):
        return "matmul"
    if any(k in combined for k in ("softmax", "layernorm", "rmsnorm", "reduce", "sum", "mean")):
        return "reduction"
    if any(k in combined for k in ("add", "mul", "sub", "relu", "gelu", "silu", "vec", "elem", "copy")):
        return "vector"
    return "generic"


def generate_parity_cases(
    *,
    op_type: str,
    custom_shapes: list[list[int]] | None = None,
    test_edge_cases: bool = True,
) -> list[ParityTestCase]:
    """Generate operation-specific parity cases (normal + adversarial edge cases)."""
    cases: list[ParityTestCase] = []

    if custom_shapes:
        for i, shape in enumerate(custom_shapes):
            cases.append(ParityTestCase(name=f"custom_{i}", shape=list(shape)))
        if not test_edge_cases:
            return cases

    if op_type == "matmul":
        base_shapes = [[16, 16], [64, 64], [128, 128]]
        edge_shapes = [
            ("prime_dims", [17, 29], "contiguous", "normal"),
            ("non_pow2", [33, 65], "contiguous", "normal"),
            ("large_odd", [257, 193], "contiguous", "normal"),
            ("boundary_single", [1, 1], "contiguous", "normal"),
            ("transposed", [64, 48], "transposed", "normal"),
            ("non_contiguous", [64, 64], "strided_slice", "normal"),
            ("zero_size", [0, 32], "contiguous", "zeros"),
            ("tiny_values", [32, 32], "contiguous", "tiny"),
            ("large_values", [32, 32], "contiguous", "huge"),
            ("nan_inf", [16, 16], "contiguous", "nan_inf"),
        ]
    elif op_type == "reduction":
        base_shapes = [[128], [32, 256]]
        edge_shapes = [
            ("prime_dim", [127], "contiguous", "normal"),
            ("non_pow2_2d", [13, 193], "contiguous", "normal"),
            ("large_odd", [1025], "contiguous", "normal"),
            ("boundary_single", [1], "contiguous", "normal"),
            ("non_contiguous", [16, 64], "strided_slice", "normal"),
            ("transposed", [16, 32], "transposed", "normal"),
            ("zero_size", [0], "contiguous", "zeros"),
            ("tiny_values", [256], "contiguous", "tiny"),
            ("large_values", [256], "contiguous", "huge"),
            ("nan_inf", [64], "contiguous", "nan_inf"),
        ]
    else:
        # vector / generic elementwise
        base_shapes = [[16], [1024], [4096]]
        edge_shapes = [
            ("small_1", [1], "contiguous", "normal"),
            ("prime_dim", [1021], "contiguous", "normal"),
            ("non_pow2", [1535], "contiguous", "normal"),
            ("large_odd", [65537], "contiguous", "normal"),
            ("unaligned_offset", [1027], "unaligned_offset", "normal"),
            ("non_contiguous", [2048], "strided_slice", "normal"),
            ("transposed_2d", [32, 48], "transposed", "normal"),
            ("zero_size", [0], "contiguous", "zeros"),
            ("tiny_values", [512], "contiguous", "tiny"),
            ("large_values", [512], "contiguous", "huge"),
            ("nan_inf", [128], "contiguous", "nan_inf"),
        ]

    if not custom_shapes:
        for shape in base_shapes:
            cases.append(ParityTestCase(name=f"base_{'x'.join(map(str, shape))}", shape=shape))

    if test_edge_cases:
        for name, shape, layout, mode in edge_shapes:
            cases.append(ParityTestCase(name=name, shape=shape, layout=layout, value_mode=mode))

    return cases


def compute_numerical_metrics(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> dict[str, Any]:
    """Compute detailed numerical parity metrics between two NumPy arrays."""
    act = np.asarray(actual, dtype=np.float64)
    exp = np.asarray(expected, dtype=np.float64)

    if act.shape != exp.shape:
        return {
            "passed": False,
            "failure_category": "numerical_mismatch",
            "max_abs_err": None,
            "max_rel_err": None,
            "mean_abs_err": None,
            "mismatch_count": int(max(act.size, exp.size)),
            "total_elements": int(exp.size),
            "has_nan_or_inf": bool(np.any(~np.isfinite(act)) or np.any(~np.isfinite(exp))),
            "failing_index": None,
            "detail": f"Shape mismatch: actual {list(act.shape)} vs expected {list(exp.shape)}.",
        }

    if exp.size == 0:
        return {
            "passed": True,
            "failure_category": None,
            "max_abs_err": 0.0,
            "max_rel_err": 0.0,
            "mean_abs_err": 0.0,
            "mismatch_count": 0,
            "total_elements": 0,
            "has_nan_or_inf": False,
            "failing_index": None,
            "detail": None,
        }

    act_nan = np.isnan(act)
    exp_nan = np.isnan(exp)
    act_inf = np.isinf(act)
    exp_inf = np.isinf(exp)
    has_nan_or_inf = bool(np.any(act_nan | act_inf | exp_nan | exp_inf))

    # Match NaN-to-NaN and same-signed Inf-to-Inf when testing NaN/Inf propagation.
    nan_match = act_nan & exp_nan
    inf_match = act_inf & exp_inf & (act == exp)
    finite_mask = np.isfinite(act) & np.isfinite(exp)

    abs_err = np.zeros_like(exp, dtype=np.float64)
    rel_err = np.zeros_like(exp, dtype=np.float64)
    if np.any(finite_mask):
        abs_err[finite_mask] = np.abs(act[finite_mask] - exp[finite_mask])
        denom = np.maximum(np.abs(exp[finite_mask]), 1e-12)
        rel_err[finite_mask] = abs_err[finite_mask] / denom

    tol_ok = finite_mask & (abs_err <= (atol + rtol * np.abs(exp)))
    ok_mask = tol_ok | nan_match | inf_match
    fail_mask = ~ok_mask
    mismatch_count = int(np.sum(fail_mask))

    failing_index: list[int] | None = None
    if mismatch_count > 0:
        first_flat = int(np.argmax(fail_mask))
        failing_index = [int(i) for i in np.unravel_index(first_flat, exp.shape)]

    if np.any(finite_mask):
        max_abs = float(np.max(abs_err[finite_mask]))
        max_rel = float(np.max(rel_err[finite_mask]))
        mean_abs = float(np.mean(abs_err[finite_mask]))
    else:
        max_abs = 0.0 if mismatch_count == 0 else float("nan")
        max_rel = 0.0 if mismatch_count == 0 else float("nan")
        mean_abs = 0.0 if mismatch_count == 0 else float("nan")

    return {
        "passed": mismatch_count == 0,
        "failure_category": "numerical_mismatch" if mismatch_count > 0 else None,
        "max_abs_err": None if np.isnan(max_abs) else round(max_abs, 8),
        "max_rel_err": None if np.isnan(max_rel) else round(max_rel, 8),
        "mean_abs_err": None if np.isnan(mean_abs) else round(mean_abs, 8),
        "mismatch_count": mismatch_count,
        "total_elements": int(exp.size),
        "has_nan_or_inf": has_nan_or_inf,
        "failing_index": failing_index,
        "detail": None,
    }


_PARITY_WORKER_SCRIPT = r"""
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np

def load_module(path_str):
    spec = importlib.util.spec_from_file_location("_kp_parity_mod", path_str)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path_str}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_kp_parity_mod"] = module
    sys.path.insert(0, str(Path(path_str).parent))
    spec.loader.exec_module(module)
    return module

def make_tensor(torch, shape, dtype, layout, mode, device, gen):
    if 0 in shape:
        return torch.empty(shape, dtype=dtype, device=device)

    def base(sh):
        if mode == "zeros":
            return torch.zeros(sh, dtype=dtype, device=device)
        t = torch.randn(sh, dtype=torch.float32, device=device, generator=gen)
        if mode == "tiny":
            t = t * 1e-6
        elif mode == "huge":
            t = t * 1e3
        elif mode == "nan_inf":
            if t.numel() >= 3:
                flat = t.view(-1)
                flat[0] = float("nan")
                flat[1] = float("inf")
                flat[2] = float("-inf")
        return t.to(dtype)

    if layout == "transposed" and len(shape) == 2:
        t = base([shape[1], shape[0]]).t()
        return t
    if layout == "strided_slice":
        padded = [shape[0] * 2] + list(shape[1:])
        return base(padded)[::2]
    if layout == "unaligned_offset" and len(shape) == 1:
        padded = [shape[0] + 1]
        return base(padded)[1:]
    return base(shape)

def run_fn(fn, inputs, op_type):
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(params) == 1:
        return fn(inputs[0])
    return fn(*inputs[:len(params)])

def main():
    input_path, output_path = sys.argv[1], sys.argv[2]
    task = json.loads(Path(input_path).read_text(encoding="utf-8"))
    try:
        import torch
        from kernel_probe_mcp.parity import compute_numerical_metrics

        if not torch.cuda.is_available():
            Path(output_path).write_text(json.dumps({
                "status": "error",
                "error_code": "CUDA_UNAVAILABLE",
                "message": "CUDA GPU is unavailable for parity execution.",
            }), encoding="utf-8")
            return

        mod = load_module(task["kernel_path"])
        triton_fn = getattr(mod, task["triton_fn"])
        ref_fn = getattr(mod, task["reference_fn"])
        op_type = task["op_type"]
        rtol = float(task["rtol"])
        atol = float(task["atol"])
        seed = int(task["seed"])
        max_failures = int(task["max_failures"])

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }

        results = []
        passed = failed = skipped = 0
        truncated = False
        device = torch.device("cuda:0")

        for dtype_name in task["dtypes"]:
            dtype = dtype_map[dtype_name]
            for case in task["cases"]:
                if failed >= max_failures:
                    truncated = True
                    break
                shape = case["shape"]
                layout = case["layout"]
                mode = case["value_mode"]
                name = case["name"]

                gen = torch.Generator(device=device)
                gen.manual_seed(seed)

                if op_type == "matmul" and len(shape) == 2:
                    m, n = shape
                    k = max(1, min(64, n))
                    a = make_tensor(torch, [m, k], dtype, layout, mode, device, gen)
                    b = make_tensor(torch, [k, n], dtype, "contiguous", mode, device, gen)
                    inputs = [a, b]
                    stride = list(a.stride())
                else:
                    a = make_tensor(torch, shape, dtype, layout, mode, device, gen)
                    b = make_tensor(torch, shape, dtype, layout, mode, device, gen)
                    inputs = [a, b]
                    stride = list(a.stride())

                # Reference execution
                try:
                    expected = run_fn(ref_fn, inputs, op_type)
                    torch.cuda.synchronize()
                except Exception as exc:
                    results.append({
                        "case_name": name,
                        "shape": shape,
                        "dtype": dtype_name,
                        "stride": stride,
                        "layout": layout,
                        "status": "error",
                        "failure_category": "reference_failure",
                        "passed": False,
                        "detail": f"{type(exc).__name__}: {exc}",
                    })
                    failed += 1
                    continue

                # Candidate Triton execution
                try:
                    actual = run_fn(triton_fn, inputs, op_type)
                    torch.cuda.synchronize()
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    low = msg.lower()
                    if any(tok in low for tok in ("contiguous", "stride", "aligned", "zero", "empty", "unsupported")):
                        cat = "unsupported_input_layout"
                        skipped += 1
                        status = "skipped"
                    elif any(tok in low for tok in ("compil", "mlir", "ptx", "triton")):
                        cat = "compilation_failure"
                        failed += 1
                        status = "error"
                    else:
                        cat = "execution_failure"
                        failed += 1
                        status = "error"
                    results.append({
                        "case_name": name,
                        "shape": shape,
                        "dtype": dtype_name,
                        "stride": stride,
                        "layout": layout,
                        "status": status,
                        "failure_category": cat,
                        "passed": False,
                        "detail": msg[:400],
                    })
                    continue

                metrics = compute_numerical_metrics(
                    actual.detach().float().cpu().numpy(),
                    expected.detach().float().cpu().numpy(),
                    rtol=rtol,
                    atol=atol,
                )
                is_pass = bool(metrics["passed"])
                if is_pass:
                    passed += 1
                else:
                    failed += 1

                results.append({
                    "case_name": name,
                    "shape": shape,
                    "dtype": dtype_name,
                    "stride": stride,
                    "layout": layout,
                    "status": "pass" if is_pass else "fail",
                    **metrics,
                })

        Path(output_path).write_text(json.dumps({
            "status": "success",
            "overall_pass": failed == 0,
            "total_cases": len(results),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "truncated_failures": truncated,
            "operation_detected": op_type,
            "results": results,
        }), encoding="utf-8")
    except Exception as exc:
        Path(output_path).write_text(json.dumps({
            "status": "error",
            "error_code": "EXECUTION_FAILED",
            "message": f"{type(exc).__name__}: {exc}",
        }), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


def check_numerical_parity(
    request: ParityRequest,
    config: ServerConfig,
) -> ParityResponse:
    """Compare a Triton implementation against a PyTorch reference in a worker process."""
    kernel_path = validate_kernel_path(request.kernel_path, config)
    validate_python_source(
        kernel_path, expected_symbols=[request.triton_fn, request.reference_fn]
    )

    hw_info = detect_gpu_info(config, query_ncu_metrics=False)
    if not hw_info.cuda_available:
        return ParityResponse(
            status="error",
            overall_pass=False,
            seed=request.seed,
            rtol=request.rtol,
            atol=request.atol,
            error_code=ErrorCode.CUDA_UNAVAILABLE.value,
            message="CUDA GPU is not available; numerical parity execution requires a compatible GPU.",
            hint="Call get_gpu_info to verify CUDA, PyTorch, and Triton availability.",
        )

    op_type = infer_operation_type(request.triton_fn, request.reference_fn)
    cases = generate_parity_cases(
        op_type=op_type,
        custom_shapes=request.custom_shapes,
        test_edge_cases=request.test_edge_cases,
    )

    try:
        worker = run_worker_script(
            _PARITY_WORKER_SCRIPT,
            {
                "kernel_path": str(kernel_path),
                "triton_fn": request.triton_fn,
                "reference_fn": request.reference_fn,
                "dtypes": request.dtypes,
                "rtol": request.rtol,
                "atol": request.atol,
                "seed": request.seed,
                "max_failures": request.max_failures,
                "op_type": op_type,
                "cases": [
                    {
                        "name": c.name,
                        "shape": c.shape,
                        "layout": c.layout,
                        "value_mode": c.value_mode,
                    }
                    for c in cases
                ],
            },
            config=config,
            timeout_s=request.timeout_s,
            device_id=request.device_id,
            mount_paths=[kernel_path],
        )
    except KernelProbeError as exc:
        return ParityResponse(
            status="error",
            overall_pass=False,
            seed=request.seed,
            rtol=request.rtol,
            atol=request.atol,
            error_code=exc.code.value,
            message=exc.message,
            hint=exc.hint,
        )

    payload = worker.payload
    if not worker.ok:
        return ParityResponse(
            status="error",
            overall_pass=False,
            seed=request.seed,
            rtol=request.rtol,
            atol=request.atol,
            error_code=payload.get("error_code", ErrorCode.EXECUTION_FAILED.value),
            message=payload.get("message", "Parity check failed."),
        )

    return ParityResponse(
        status="success",
        overall_pass=bool(payload.get("overall_pass", False)),
        total_cases=int(payload.get("total_cases", 0)),
        passed=int(payload.get("passed", 0)),
        failed=int(payload.get("failed", 0)),
        skipped=int(payload.get("skipped", 0)),
        truncated_failures=bool(payload.get("truncated_failures", False)),
        operation_detected=str(payload.get("operation_detected", op_type)),
        seed=request.seed,
        rtol=request.rtol,
        atol=request.atol,
        results=[ParityCaseResult.model_validate(r) for r in payload.get("results", [])],
    )
