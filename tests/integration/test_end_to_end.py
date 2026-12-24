"""End-to-end offline engineering loop test (fixtures -> cache -> diff -> profile -> optimize -> regress)."""

from __future__ import annotations

from pathlib import Path

from kernel_probe_mcp.benchmark import compare_kernel_versions
from kernel_probe_mcp.cache import ProbeStore, build_compilation_cache_key
from kernel_probe_mcp.ir_inspector import build_structural_summary, compute_ir_diff
from kernel_probe_mcp.models import AnalyzePerformanceRequest, CompareVersionsRequest
from kernel_probe_mcp.optimizer import analyze_kernel_performance
from kernel_probe_mcp.profiler import (
    compute_bandwidth_and_roofline,
    compute_latency_stats,
    parse_ncu_csv,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_offline_end_to_end_feedback_loop(tmp_path: Path) -> None:
    db_path = tmp_path / "e2e.db"
    store = ProbeStore(db_path)

    ptx_v1 = (FIXTURES / "sample_ptx.txt").read_text(encoding="utf-8")
    ttgir_v1 = (FIXTURES / "sample_ttgir.txt").read_text(encoding="utf-8")
    ncu_csv = (FIXTURES / "sample_ncu.csv").read_text(encoding="utf-8")

    # 1. Cache compilation v1
    s1 = build_structural_summary({"ttgir": ttgir_v1, "ptx": ptx_v1})
    k1 = build_compilation_cache_key(
        source_hash="v1",
        kernel_name="matmul_kernel",
        constexprs={"BLOCK_M": 64, "BLOCK_N": 64},
        gpu_architecture="sm_80",
        triton_version="3.1.0",
        cuda_version="12.4",
    )
    meta_v1 = {"num_warps": 4, "registers_per_thread": 144, "spill_stores": 2, "shared_memory_bytes": 65536}
    store.put_compilation(
        cache_key=k1,
        kernel_name="matmul_kernel",
        source_hash="v1",
        metadata=meta_v1,
        representations={"ptx": {"available": True, "content": ptx_v1}, "ttgir": {"available": True, "content": ttgir_v1}},
        structural_summary=s1.model_dump(),
        gpu_architecture="sm_80",
    )

    # 2. Parse NCU fixture and diagnose bottlenecks
    parsed = parse_ncu_csv(ncu_csv, kernel_filter="matmul_kernel")
    lat = compute_latency_stats(parsed["duration_samples_us"])
    bw, rf = compute_bandwidth_and_roofline(
        latency_us=lat,
        bytes_per_call=None,
        flops_per_call=2.14e9,
        theoretical_peak_gbps=2039.0,
        theoretical_peak_fp16_tflops=312.0,
        ncu_dram_bytes=parsed["metrics"]["dram__bytes.sum"],
        ncu_dram_unit=parsed["units"].get("dram__bytes.sum"),
        ncu_dram_throughput_pct=parsed["metrics"].get("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
    )
    assert bw.source == "ncu_dram_counter"

    analysis = analyze_kernel_performance(
        AnalyzePerformanceRequest(
            profile_result={
                "measurement_source": "ncu",
                "latency_us": lat.model_dump(),
                "bandwidth": bw.model_dump(),
                "roofline": rf.model_dump(),
                "hardware_metrics": parsed["metrics"],
                "kernel_metadata": meta_v1,
            },
            ir_result={
                "metadata": meta_v1,
                "structural_summary": s1.model_dump(),
            },
        )
    )
    assert analysis.primary_bottleneck == "register_spilling"

    # 3. Record baseline run & improved candidate v2 after server restart
    run1 = store.record_benchmark(
        kernel_name="matmul_kernel",
        kernel_path="tests/fixtures/sample_matmul.py",
        label="v1-baseline",
        source_hash="v1",
        device={"name": "NVIDIA A100-SXM4-80GB", "compute_capability": "8.0", "sm_count": 108, "total_memory_bytes": 80},
        measurement_source="ncu",
        median_latency_us=lat.median,
        entries=[],
        metadata=meta_v1,
        parity={"overall_pass": True, "max_abs_err": 1e-3},
    )

    ptx_v2 = ptx_v1.replace("st.local.f32 [__local_depot0], %f7;\n    ld.local.f32 %f8, [__local_depot0];", "mov.f32 %f8, %f7;")
    s2 = build_structural_summary({"ttgir": ttgir_v1, "ptx": ptx_v2})
    meta_v2 = {"num_warps": 8, "registers_per_thread": 96, "spill_stores": 0, "shared_memory_bytes": 49152}
    prev = store.get_previous_compilation("matmul_kernel")
    assert prev is not None
    diff = compute_ir_diff(
        previous_entry=prev,
        current_metadata=meta_v2,
        current_representations={"ptx": ptx_v2},
        current_summary=s2,
    )
    assert diff.metadata_changes["registers_per_thread"]["delta"] == -48
    assert diff.instruction_count_deltas["local_memory_ops"] == -2

    reopened = ProbeStore(db_path)
    run2 = reopened.record_benchmark(
        kernel_name="matmul_kernel",
        kernel_path="tests/fixtures/sample_matmul.py",
        label="v2-tuned",
        source_hash="v2",
        device={"name": "NVIDIA A100-SXM4-80GB", "compute_capability": "8.0", "sm_count": 108, "total_memory_bytes": 80},
        measurement_source="ncu",
        median_latency_us=31.0,
        entries=[],
        metadata=meta_v2,
        parity={"overall_pass": True, "max_abs_err": 8e-4},
    )

    cmp_res = compare_kernel_versions(
        CompareVersionsRequest(baseline_run_id=run1, candidate_run_id=run2),
        reopened,
    )
    assert cmp_res.has_regressions is False
    imp_metrics = {i.metric for i in cmp_res.improvements}
    assert {"median_latency_us", "registers_per_thread", "spill_stores", "shared_memory_bytes"}.issubset(imp_metrics)
