"""Unit tests for evidence-based bottleneck classification and optimization hypotheses."""

from __future__ import annotations

from pathlib import Path

from kernel_probe_mcp.models import AnalyzePerformanceRequest
from kernel_probe_mcp.optimizer import analyze_kernel_performance, diagnose_bottlenecks
from kernel_probe_mcp.profiler import parse_ncu_csv

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_diagnose_bottlenecks_returns_insufficient_data_without_evidence() -> None:
    findings = diagnose_bottlenecks(measurement_source="torch_cuda_events")
    assert len(findings) == 1
    assert findings[0].category == "insufficient_data"
    assert findings[0].confidence == "insufficient_data"


def test_diagnose_bottlenecks_from_ncu_fixture() -> None:
    csv_text = (FIXTURES / "sample_ncu.csv").read_text(encoding="utf-8")
    parsed = parse_ncu_csv(csv_text)
    findings = diagnose_bottlenecks(
        hardware_metrics=parsed["metrics"],
        kernel_metadata={"spill_stores": 2, "registers_per_thread": 144},
        measurement_source="ncu",
    )
    cats = {f.category for f in findings}
    assert "register_spilling" in cats
    assert "register_pressure" in cats
    assert "low_occupancy" in cats
    assert "shared_memory_bank_conflicts" in cats
    assert "poor_memory_coalescing" in cats
    assert "memory_bandwidth_bound" in cats
    assert "compute_saturation" in cats


def test_analyze_kernel_performance_combines_profile_and_ir() -> None:
    req = AnalyzePerformanceRequest(
        profile_result={
            "measurement_source": "torch_cuda_events",
            "latency_us": {"median": 4.2},
            "hardware_metrics": {},
            "bandwidth": {"achieved_gbps": None},
            "roofline": {},
        },
        ir_result={
            "metadata": {"registers_per_thread": 160, "spill_stores": 0},
            "structural_summary": {
                "analysis_method": "heuristic_text_scan",
                "convert_layout_ops": 6,
            },
        },
    )
    resp = analyze_kernel_performance(req)
    assert resp.status == "success"
    cats = {f.category for f in resp.findings}
    assert "register_pressure" in cats
    assert "launch_overhead" in cats
    assert "excessive_layout_conversions" in cats
    assert "hypotheses" in resp.disclaimer.lower()
    assert resp.missing_evidence
