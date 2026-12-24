"""Unit tests for Pydantic v2 request/response models and error structures."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kernel_probe_mcp.diagnostics import (
    ErrorCode,
    KernelProbeError,
    classify_runtime_error,
    truncate_lines,
)
from kernel_probe_mcp.models import (
    BenchmarkRequest,
    CompareVersionsRequest,
    InspectIRRequest,
    ParityRequest,
    ProfileKernelRequest,
)


def test_inspect_ir_request_defaults_and_dedup() -> None:
    req = InspectIRRequest(
        kernel_path="a.py",
        kernel_name="vec_add",
        stages=["ttir", "ptx", "ttir"],
    )
    assert req.stages == ["ttir", "ptx"]
    assert req.max_lines_per_stage == 200
    assert req.diff_against_previous is True


def test_inspect_ir_request_rejects_extra_and_bad_identifier() -> None:
    with pytest.raises(ValidationError):
        InspectIRRequest(kernel_path="a.py", kernel_name="vec; rm -rf /")
    with pytest.raises(ValidationError):
        InspectIRRequest(kernel_path="a.py", kernel_name="ok", unknown_field=123)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        InspectIRRequest(kernel_path="a.py", kernel_name="ok", stages=["invalid_stage"])  # type: ignore[list-item]


def test_profile_kernel_request_validation() -> None:
    req = ProfileKernelRequest(
        kernel_path="a.py",
        kernel_name="matmul",
        launcher_fn="run",
        flops_per_call=1e9,
        bytes_per_call=1e7,
    )
    assert req.backend == "auto"
    with pytest.raises(ValidationError):
        ProfileKernelRequest(
            kernel_path="a.py",
            kernel_name="matmul",
            launcher_fn="run",
            flops_per_call=-1.0,
        )


def test_parity_request_custom_shapes_validation() -> None:
    req = ParityRequest(
        kernel_path="a.py",
        triton_fn="triton_add",
        reference_fn="ref_add",
        custom_shapes=[[0], [17, 29]],
    )
    assert req.custom_shapes == [[0], [17, 29]]
    with pytest.raises(ValidationError):
        ParityRequest(
            kernel_path="a.py",
            triton_fn="triton_add",
            reference_fn="ref_add",
            custom_shapes=[[-5, 10]],
        )
    with pytest.raises(ValidationError):
        ParityRequest(
            kernel_path="a.py",
            triton_fn="triton_add",
            reference_fn="ref_add",
            custom_shapes=[[]],
        )


def test_benchmark_and_compare_request_validation() -> None:
    b = BenchmarkRequest(kernel_path="a.py", baseline_fn="base", candidate_fn="cand")
    assert b.measure_iters == 50
    c = CompareVersionsRequest(kernel_name="matmul")
    assert c.latency_regression_threshold_pct == 5.0


def test_kernel_probe_error_and_classifier() -> None:
    err = KernelProbeError(ErrorCode.TIMEOUT, "timed out", hint="raise timeout")
    d = err.to_dict()
    assert d["status"] == "error"
    assert d["error_code"] == "TIMEOUT"
    assert d["hint"] == "raise timeout"

    code, hint = classify_runtime_error("==ERROR== ERR_NVGPUCTRPERM: Permission denied")
    assert code == ErrorCode.NCU_PERMISSION_DENIED
    assert hint is not None

    code_oom, _ = classify_runtime_error("torch.cuda.OutOfMemoryError: CUDA out of memory")
    assert code_oom == ErrorCode.GPU_OOM

    text, count, truncated = truncate_lines("\n".join(f"L{i}" for i in range(10)), 4)
    assert count == 10
    assert truncated is True
    assert len(text.splitlines()) == 4
