"""Unit tests for Nsight Compute CSV parsing, latency stats, and roofline calculations."""

from __future__ import annotations

from pathlib import Path

from kernel_probe_mcp.profiler import (
    compute_bandwidth_and_roofline,
    compute_latency_stats,
    parse_ncu_csv,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_parse_ncu_csv_fixture() -> None:
    text = (FIXTURES / "sample_ncu.csv").read_text(encoding="utf-8")
    parsed = parse_ncu_csv(text, kernel_filter="matmul_kernel")

    metrics = parsed["metrics"]
    assert metrics["gpu__time_duration.sum"] == 42500.0
    assert parsed["duration_samples_us"] == [42.5]
    assert metrics["sm__warps_active.avg.pct_of_peak_sustained_active"] == 28.4
    assert metrics["dram__bytes.sum"] == 59200000.0
    assert metrics["l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"] == 1240.0
    assert metrics["launch__registers_per_thread"] == 144.0
    # n/a metrics are cleanly omitted rather than coerced to 0
    assert "lts__t_sector_hit_rate.pct" not in metrics
    assert parsed["launch_info"]["block_size"] == "(128, 1, 1)"


def test_parse_ncu_csv_empty_or_invalid() -> None:
    assert parse_ncu_csv("")["metrics"] == {}
    assert parse_ncu_csv("not a csv at all")["warnings"]


def test_compute_latency_stats_percentiles() -> None:
    samples = [float(i) for i in range(1, 61)]
    stats = compute_latency_stats(samples)
    assert stats.minimum == 1.0
    assert stats.maximum == 60.0
    assert stats.median == 30.5
    assert stats.samples == 60
    assert stats.p95 is not None
    assert stats.p99 is not None

    small = compute_latency_stats([10.0, 12.0])
    assert small.p95 is None
    assert small.p99 is None


def test_bandwidth_and_roofline_never_fabricate_without_inputs() -> None:
    lat = compute_latency_stats([20.0, 20.0, 20.0])
    bw, rf = compute_bandwidth_and_roofline(
        latency_us=lat,
        bytes_per_call=None,
        flops_per_call=None,
        theoretical_peak_gbps=2039.0,
        theoretical_peak_fp16_tflops=312.0,
    )
    assert bw.achieved_gbps is None
    assert bw.source == "unavailable"
    assert rf.arithmetic_intensity_flop_per_byte is None
    assert rf.bound_estimate == "insufficient_data"

    # Analytical estimate when caller provides bytes and flops
    bw2, rf2 = compute_bandwidth_and_roofline(
        latency_us=lat,
        bytes_per_call=20e6,  # 20 MB in 20 us = 1000 GB/s
        flops_per_call=2e9,   # AI = 100 FLOP/byte < ridge (153)
        theoretical_peak_gbps=2039.0,
        theoretical_peak_fp16_tflops=312.0,
    )
    assert bw2.source == "analytical_bytes_over_latency"
    assert bw2.achieved_gbps == 1000.0
    assert bw2.peak_percentage == round(1000.0 / 2039.0 * 100.0, 2)
    assert rf2.arithmetic_intensity_flop_per_byte == 100.0
    assert rf2.bound_estimate == "memory_bound"
    assert rf2.is_estimate is True
