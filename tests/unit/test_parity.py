"""Unit tests for numerical parity calculations and edge-case generation."""

from __future__ import annotations

import numpy as np

from kernel_probe_mcp.parity import (
    compute_numerical_metrics,
    generate_parity_cases,
    infer_operation_type,
)


def test_infer_operation_type() -> None:
    assert infer_operation_type("triton_matmul", "torch_matmul_ref") == "matmul"
    assert infer_operation_type("triton_softmax", "ref") == "reduction"
    assert infer_operation_type("triton_vector_add", "ref") == "vector"
    assert infer_operation_type("custom_op", "ref_op") == "generic"


def test_generate_parity_cases_covers_edge_cases() -> None:
    cases = generate_parity_cases(op_type="matmul", test_edge_cases=True)
    names = {c.name for c in cases}
    assert "prime_dims" in names
    assert "non_pow2" in names
    assert "transposed" in names
    assert "non_contiguous" in names
    assert "zero_size" in names
    assert "tiny_values" in names
    assert "large_values" in names
    assert "nan_inf" in names

    custom_only = generate_parity_cases(
        op_type="vector", custom_shapes=[[128], [255]], test_edge_cases=False
    )
    assert len(custom_only) == 2
    assert custom_only[1].shape == [255]


def test_compute_numerical_metrics_pass_and_fail() -> None:
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[1.0, 2.0001], [3.0, 4.0]], dtype=np.float32)
    res_ok = compute_numerical_metrics(b, a, rtol=1e-3, atol=1e-3)
    assert res_ok["passed"] is True
    assert res_ok["mismatch_count"] == 0
    assert res_ok["failing_index"] is None

    c = np.array([[1.0, 2.0], [3.0, 9.0]], dtype=np.float32)
    res_fail = compute_numerical_metrics(c, a, rtol=1e-3, atol=1e-3)
    assert res_fail["passed"] is False
    assert res_fail["failure_category"] == "numerical_mismatch"
    assert res_fail["mismatch_count"] == 1
    assert res_fail["failing_index"] == [1, 1]
    assert res_fail["max_abs_err"] == 5.0


def test_compute_numerical_metrics_nan_inf_and_empty() -> None:
    nan_arr = np.array([np.nan, np.inf, -np.inf, 1.0], dtype=np.float32)
    res_match = compute_numerical_metrics(nan_arr, nan_arr)
    assert res_match["passed"] is True
    assert res_match["has_nan_or_inf"] is True

    bad_inf = np.array([np.nan, -np.inf, -np.inf, 1.0], dtype=np.float32)
    res_mismatch = compute_numerical_metrics(bad_inf, nan_arr)
    assert res_mismatch["passed"] is False
    assert res_mismatch["failing_index"] == [1]

    empty = np.empty((0, 16), dtype=np.float32)
    res_empty = compute_numerical_metrics(empty, empty)
    assert res_empty["passed"] is True
    assert res_empty["total_elements"] == 0

    res_shape = compute_numerical_metrics(np.zeros((2, 3)), np.zeros((3, 2)))
    assert res_shape["passed"] is False
    assert res_shape["failure_category"] == "numerical_mismatch"
