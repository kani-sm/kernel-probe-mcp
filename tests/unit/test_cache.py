"""Unit tests for compilation cache keys, TTL/invalidation, and SQLite benchmark history."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from kernel_probe_mcp.benchmark import compare_kernel_versions, compare_sample_distributions
from kernel_probe_mcp.cache import ProbeStore, build_compilation_cache_key
from kernel_probe_mcp.models import CompareVersionsRequest
from kernel_probe_mcp.profiler import compute_latency_stats


def test_compare_sample_distributions_rejects_invalid_confidence_level():
    baseline = compute_latency_stats([10.0] * 30)
    candidate = compute_latency_stats([9.0] * 30)

    with pytest.raises(ValueError, match="confidence_level"):
        compare_sample_distributions(
            baseline,
            candidate,
            baseline_samples=[10.0] * 30,
            candidate_samples=[9.0] * 30,
            confidence_level=1.0,
        )

def test_cache_key_sensitivity() -> None:
    base = dict(
        source_hash="abc",
        kernel_name="vec_add",
        signature={"x_ptr": "*fp32"},
        shapes={"x_ptr": [1024]},
        strides={"x_ptr": [1]},
        dtypes={"x_ptr": "float32"},
        constexprs={"BLOCK_SIZE": 256},
        num_warps=4,
        num_stages=2,
        gpu_architecture="sm_80",
        triton_version="3.1.0",
        cuda_version="12.4",
    )
    k0 = build_compilation_cache_key(**base)
    assert k0 == build_compilation_cache_key(**base)

    for field, alt in (
        ("source_hash", "def"),
        ("kernel_name", "vec_mul"),
        ("shapes", {"x_ptr": [2048]}),
        ("strides", {"x_ptr": [2]}),
        ("dtypes", {"x_ptr": "float16"}),
        ("constexprs", {"BLOCK_SIZE": 512}),
        ("num_warps", 8),
        ("num_stages", 3),
        ("gpu_architecture", "sm_90"),
        ("triton_version", "3.2.0"),
        ("cuda_version", "12.6"),
    ):
        modified = dict(base)
        modified[field] = alt
        assert build_compilation_cache_key(**modified) != k0, f"Key did not change for {field}"


def test_store_compilation_cache_ttl_and_invalidation(tmp_path: Path) -> None:
    store = ProbeStore(tmp_path / "test.db", max_cache_entries=2, cache_ttl_seconds=60)
    for idx in range(3):
        store.put_compilation(
            cache_key=f"k{idx}",
            kernel_name="vec_add",
            source_hash=f"h{idx}",
            metadata={"num_warps": 4},
            representations={"ptx": {"available": True, "content": f"ptx{idx}"}},
            structural_summary={},
        )
        time.sleep(0.01)

    # Max entries = 2 pruned k0
    assert store.get_compilation("k0") is None
    assert store.get_compilation("k2") is not None

    deleted = store.invalidate_compilation(kernel_name="vec_add")
    assert deleted == 2
    assert store.get_compilation("k2") is None


def test_benchmark_history_persistence_and_regression_detection(tmp_path: Path) -> None:
    db_file = tmp_path / "history.db"
    store1 = ProbeStore(db_file)
    base_id = store1.record_benchmark(
        kernel_name="matmul",
        kernel_path="sample_matmul.py",
        measurement_source="torch_cuda_events",
        entries=[],
        device={"name": "A100", "compute_capability": "8.0", "sm_count": 108, "total_memory_bytes": 80},
        metadata={"registers_per_thread": 64, "spill_stores": 0, "shared_memory_bytes": 16384, "num_warps": 4},
        parity={"overall_pass": True, "max_abs_err": 1e-4},
        median_latency_us=100.0,
    )
    # Reopen store to simulate server restart
    store2 = ProbeStore(db_file)
    cand_id = store2.record_benchmark(
        kernel_name="matmul",
        kernel_path="sample_matmul.py",
        measurement_source="torch_cuda_events",
        entries=[],
        device={"name": "A100", "compute_capability": "8.0", "sm_count": 108, "total_memory_bytes": 80},
        metadata={"registers_per_thread": 128, "spill_stores": 4, "shared_memory_bytes": 32768, "num_warps": 8},
        parity={"overall_pass": False, "max_abs_err": 5e-2},
        median_latency_us=125.0,
    )
    resp = compare_kernel_versions(
        CompareVersionsRequest(baseline_run_id=base_id, candidate_run_id=cand_id),
        store2,
    )
    assert resp.status == "success"
    assert resp.hardware_match is True
    assert resp.has_regressions is True
    reg_metrics = {r.metric for r in resp.regressions}
    assert {
        "median_latency_us",
        "registers_per_thread",
        "spill_stores",
        "shared_memory_bytes",
        "max_abs_err",
        "parity_overall_pass",
    }.issubset(reg_metrics)


def test_compare_sample_distributions_conservative() -> None:
    b = compute_latency_stats([10.0, 10.1, 9.9, 10.0])
    c = compute_latency_stats([8.0, 8.1, 7.9, 8.0])
    res_small = compare_sample_distributions(b, c, min_samples=10)
    assert res_small["statistically_meaningful"] is False
    assert res_small["assessment"] == "insufficient_samples"

    b_many = [10.0 + (i % 3) * 0.05 for i in range(30)]
    c_many = [7.5 + (i % 4) * 0.03 for i in range(30)]
    res_ok = compare_sample_distributions(
        compute_latency_stats(b_many),
        compute_latency_stats(c_many),
        baseline_samples=b_many,
        candidate_samples=c_many,
    )
    assert res_ok["statistically_meaningful"] is True
    assert res_ok["assessment"] == "improvement"
