"""Evidence-based GPU kernel bottleneck diagnosis and optimization hypotheses.

Every finding cites concrete measured metrics or compiled IR metadata. When
evidence is insufficient, the module explicitly returns ``insufficient_data``
rather than guessing. Recommendations are phrased as testable hypotheses with
expected trade-offs, never as guaranteed speedups.
"""

from __future__ import annotations

from typing import Any

from .models import (
    AnalyzePerformanceRequest,
    AnalyzePerformanceResponse,
    BottleneckFinding,
    ConfidenceLevel,
)


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def diagnose_bottlenecks(
    *,
    hardware_metrics: dict[str, Any] | None = None,
    kernel_metadata: dict[str, Any] | None = None,
    bandwidth: dict[str, Any] | None = None,
    roofline: dict[str, Any] | None = None,
    latency_us: dict[str, Any] | None = None,
    structural_summary: dict[str, Any] | None = None,
    measurement_source: str = "unavailable",
    kernel_characteristics: dict[str, Any] | None = None,
) -> list[BottleneckFinding]:
    """Identify evidence-backed bottlenecks from profiling and compiler data."""
    hw = hardware_metrics or {}
    meta = kernel_metadata or {}
    bw = bandwidth or {}
    rf = roofline or {}
    lat = latency_us or {}
    struct = structural_summary or {}
    chars = kernel_characteristics or {}

    findings: list[BottleneckFinding] = []
    has_ncu = measurement_source == "ncu" or bool(hw)

    # 1. Register spilling (strongest compiler/hardware signal)
    spill_stores = _safe_float(meta.get("spill_stores"))
    spill_loads = _safe_float(meta.get("spill_loads"))
    local_ld_bytes = _safe_float(hw.get("l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum"))
    local_st_bytes = _safe_float(hw.get("l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum"))
    if (
        (spill_stores is not None and spill_stores > 0)
        or (spill_loads is not None and spill_loads > 0)
        or (local_ld_bytes is not None and local_ld_bytes > 0)
        or (local_st_bytes is not None and local_st_bytes > 0)
    ):
        evidence: dict[str, Any] = {}
        if spill_stores is not None:
            evidence["spill_stores"] = int(spill_stores)
        if spill_loads is not None:
            evidence["spill_loads"] = int(spill_loads)
        if local_ld_bytes is not None:
            evidence["local_mem_load_bytes"] = local_ld_bytes
        if local_st_bytes is not None:
            evidence["local_mem_store_bytes"] = local_st_bytes
        findings.append(
            BottleneckFinding(
                category="register_spilling",
                severity="high",
                confidence="high" if (local_ld_bytes or local_st_bytes) else "medium",
                evidence=evidence,
                likely_cause="Per-thread live state exceeds hardware register file capacity, spilling to local memory.",
                recommended_experiments=[
                    "Reduce tile sizes (e.g., BLOCK_M/BLOCK_N/BLOCK_K) to shrink live accumulators.",
                    "Increase num_warps so each thread owns fewer elements.",
                    "Decrease num_stages if software pipelining is keeping too many buffers live.",
                ],
                expected_tradeoffs=[
                    "Smaller tiles can lower arithmetic intensity and increase global memory traffic.",
                    "More warps may increase shared memory or synchronization overhead.",
                ],
            )
        )

    # 2. Register pressure (even without confirmed spills)
    regs = _safe_float(hw.get("launch__registers_per_thread")) or _safe_float(
        meta.get("registers_per_thread")
    )
    if regs is not None and regs >= 128:
        findings.append(
            BottleneckFinding(
                category="register_pressure",
                severity="high" if regs >= 192 else "medium",
                confidence="high" if has_ncu else "medium",
                evidence={"registers_per_thread": int(regs)},
                likely_cause="High per-thread register allocation limits the number of resident warps per SM.",
                recommended_experiments=[
                    "Test smaller tile dimensions or split fused epilogues into smaller steps.",
                    "Inspect compiler-generated temporaries in TTGIR/PTX for redundant live ranges.",
                    "Sweep num_warps (e.g., 4 vs 8) and compare latency plus occupancy.",
                ],
                expected_tradeoffs=[
                    "Lowering register usage can increase occupancy, but excessive restriction may trigger spilling.",
                ],
            )
        )

    # 3. Low achieved occupancy (NCU hardware counter only)
    occ = _safe_float(hw.get("sm__warps_active.avg.pct_of_peak_sustained_active"))
    theo_occ = _safe_float(hw.get("sm__maximum_warps_per_active_cycle_pct"))
    if occ is not None and occ < 35.0:
        ev: dict[str, Any] = {"achieved_occupancy_pct": round(occ, 2)}
        if theo_occ is not None:
            ev["theoretical_occupancy_pct"] = round(theo_occ, 2)
        if regs is not None:
            ev["registers_per_thread"] = int(regs)
        smem = _safe_float(hw.get("launch__shared_mem_per_block_allocated")) or _safe_float(
            meta.get("shared_memory_bytes")
        )
        if smem is not None:
            ev["shared_memory_bytes"] = int(smem)
        findings.append(
            BottleneckFinding(
                category="low_occupancy",
                severity="medium" if occ >= 15.0 else "high",
                confidence="high",
                evidence=ev,
                likely_cause=(
                    "Few active warps per SM are available to hide memory/instruction latency; "
                    "commonly caused by high register usage, large shared memory per block, or small grid size."
                ),
                recommended_experiments=[
                    "Reduce shared memory footprint (lower num_stages or tile size).",
                    "Lower registers per thread via tile/warp tuning.",
                    "Verify grid size is at least 2-4x the GPU SM count for latency hiding.",
                ],
                expected_tradeoffs=[
                    "Compute-bound tensor-core GEMMs can perform well at low occupancy if ILP and pipelining saturate execution units.",
                ],
            )
        )

    # 4. Shared memory bank conflicts (NCU counter)
    bank_conflicts = _safe_float(hw.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"))
    if bank_conflicts is not None and bank_conflicts > 0:
        findings.append(
            BottleneckFinding(
                category="shared_memory_bank_conflicts",
                severity="medium" if bank_conflicts < 10000 else "high",
                confidence="high",
                evidence={"shared_bank_conflicts": int(bank_conflicts)},
                likely_cause="Multiple threads in a warp access distinct addresses mapping to the same shared memory bank.",
                recommended_experiments=[
                    "Pad shared-memory tile inner dimension or examine swizzled layouts in TTGIR.",
                    "Inspect ttg.convert_layout operations in TTGIR for avoidable shared-memory round-trips.",
                ],
                expected_tradeoffs=[
                    "Padding increases shared memory consumption per block and may reduce occupancy.",
                ],
            )
        )

    # 5. Poor global memory coalescing (NCU sector efficiency)
    ld_eff = _safe_float(hw.get("smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct"))
    st_eff = _safe_float(hw.get("smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct"))
    if (ld_eff is not None and ld_eff < 65.0) or (st_eff is not None and st_eff < 65.0):
        ev = {}
        if ld_eff is not None:
            ev["global_load_efficiency_pct"] = round(ld_eff, 2)
        if st_eff is not None:
            ev["global_store_efficiency_pct"] = round(st_eff, 2)
        findings.append(
            BottleneckFinding(
                category="poor_memory_coalescing",
                severity="high",
                confidence="high",
                evidence=ev,
                likely_cause="Strided or unaligned thread-to-memory accesses fetch wasted bytes per cache sector.",
                recommended_experiments=[
                    "Align innermost tensor dimensions to 128-bit (16-byte) boundaries.",
                    "Reorder loop/thread mappings so adjacent lanes access contiguous addresses.",
                    "Use vectorized loads/stores (e.g., power-of-two contiguous BLOCK_SIZE).",
                ],
                expected_tradeoffs=[
                    "Changing layout may introduce a layout conversion or require contiguous preprocessing.",
                ],
            )
        )

    # 6. Memory bandwidth limitation
    dram_pct = _safe_float(hw.get("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed")) or _safe_float(
        hw.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")
    )
    peak_pct = _safe_float(bw.get("peak_percentage"))
    bound_est = rf.get("bound_estimate")
    if (dram_pct is not None and dram_pct >= 60.0) or (
        peak_pct is not None and peak_pct >= 60.0
    ):
        source_conf: ConfidenceLevel = "high" if dram_pct is not None else "medium"
        ev = {}
        if dram_pct is not None:
            ev["ncu_dram_throughput_pct"] = round(dram_pct, 2)
        if peak_pct is not None:
            ev["analytical_bw_peak_pct"] = round(peak_pct, 2)
        if bw.get("achieved_gbps") is not None:
            ev["achieved_gbps"] = bw["achieved_gbps"]
        findings.append(
            BottleneckFinding(
                category="memory_bandwidth_bound",
                severity="high",
                confidence=source_conf,
                evidence=ev,
                likely_cause="Kernel is approaching peak DRAM bandwidth; execution time is dominated by memory traffic.",
                recommended_experiments=[
                    "Fuse adjacent elementwise/normalization ops to avoid intermediate global memory round-trips.",
                    "Increase data reuse via shared-memory tiling (for reductions/matmuls).",
                    "Evaluate lower-precision dtypes (fp16/bf16) where numerically acceptable.",
                ],
                expected_tradeoffs=[
                    "Kernel fusion increases register pressure and compilation complexity.",
                    "Lower precision can affect numerical accuracy; re-run check_numerical_parity.",
                ],
            )
        )

    # 7. Compute saturation / Tensor Core utilization
    sm_pct = _safe_float(hw.get("sm__throughput.avg.pct_of_peak_sustained_elapsed"))
    tc_pct = _safe_float(hw.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"))
    if (sm_pct is not None and sm_pct >= 70.0) or (bound_est == "compute_bound"):
        ev = {}
        if sm_pct is not None:
            ev["sm_throughput_pct"] = round(sm_pct, 2)
        if tc_pct is not None:
            ev["tensor_pipe_active_pct"] = round(tc_pct, 2)
        if rf.get("arithmetic_intensity_flop_per_byte") is not None:
            ev["arithmetic_intensity_flop_per_byte"] = rf["arithmetic_intensity_flop_per_byte"]
        findings.append(
            BottleneckFinding(
                category="compute_saturation",
                severity="medium",
                confidence="high" if sm_pct is not None else "low",
                evidence=ev,
                likely_cause="SM execution pipelines are heavily utilized relative to memory bandwidth.",
                recommended_experiments=[
                    "Verify tl.dot/Tensor Core instructions are emitted in PTX/TTGIR (mma.sync / wgmma).",
                    "Increase tile size (BLOCK_M/N/K) to raise arithmetic intensity if register budget allows.",
                    "Test software pipelining depth (num_stages) to hide instruction latency.",
                ],
                expected_tradeoffs=[
                    "Larger tiles consume more registers and shared memory, potentially reducing wave occupancy.",
                ],
            )
        )

    # 8. Kernel launch overhead (very short latency + low throughput)
    med_us = _safe_float(lat.get("median"))
    if med_us is not None and med_us < 10.0 and (dram_pct is None or dram_pct < 30.0):
        findings.append(
            BottleneckFinding(
                category="launch_overhead",
                severity="medium",
                confidence="low" if not has_ncu else "medium",
                evidence={"median_latency_us": round(med_us, 3)},
                likely_cause="Sub-10 µs GPU duration is comparable to CUDA kernel launch / Python dispatch overhead.",
                recommended_experiments=[
                    "Fuse small consecutive kernels into a single Triton launch.",
                    "Consider CUDA Graphs for repeated static-shape invocations.",
                    "Verify larger input shapes to separate launch latency from kernel body cost.",
                ],
                expected_tradeoffs=[
                    "CUDA Graphs require fixed tensor shapes and static buffer addresses.",
                ],
            )
        )

    # 9. IR-level layout conversion overhead (heuristic)
    convert_ops = _safe_float(struct.get("convert_layout_ops"))
    if convert_ops is not None and convert_ops >= 4:
        findings.append(
            BottleneckFinding(
                category="excessive_layout_conversions",
                severity="low",
                confidence="low",
                evidence={
                    "ttgir_convert_layout_ops": int(convert_ops),
                    "analysis_method": struct.get("analysis_method", "heuristic_text_scan"),
                },
                likely_cause="Multiple ttg.convert_layout operations in TTGIR often compile to shared-memory shuffles and barriers.",
                recommended_experiments=[
                    "Inspect TTGIR around convert_layout sites for mismatched operand/result layouts.",
                    "Check if num_warps or broadcasting patterns trigger unnecessary layout changes.",
                ],
                expected_tradeoffs=[
                    "Some layout conversions are strictly required for Tensor Core MMA operands.",
                ],
            )
        )

    # 10. Excessive sync ops hint (heuristic, only when paired with low occupancy or op type)
    sync_ops = _safe_float(struct.get("sync_ops"))
    if sync_ops is not None and sync_ops >= 6 and chars.get("op_type") == "elementwise":
        findings.append(
            BottleneckFinding(
                category="excessive_synchronization",
                severity="low",
                confidence="low",
                evidence={"sync_ops": int(sync_ops), "op_type": "elementwise"},
                likely_cause="Unexpectedly high synchronization count for an elementwise kernel.",
                recommended_experiments=[
                    "Inspect PTX/TTGIR for barrier instructions introduced by reductions or layout conversions.",
                ],
                expected_tradeoffs=["Removing barriers is safe only when cross-thread dependencies are absent."],
            )
        )

    # Never pretend to have a diagnosis when there is no evidence!
    if not findings:
        findings.append(
            BottleneckFinding(
                category="insufficient_data",
                severity="info",
                confidence="insufficient_data",
                evidence={
                    "measurement_source": measurement_source,
                    "has_hardware_counters": has_ncu,
                    "has_ir_metadata": bool(meta),
                    "has_bandwidth": bw.get("achieved_gbps") is not None,
                },
                likely_cause="Available profiling and compiler metrics do not provide sufficient evidence to classify a specific bottleneck.",
                recommended_experiments=[
                    "Run profile_kernel with backend='ncu' for hardware counters (occupancy, DRAM throughput, coalescing, bank conflicts).",
                    "Provide analytical bytes_per_call and flops_per_call for roofline estimation.",
                    "Pass inspect_triton_ir output to include register/shared-memory/spill metadata.",
                ],
                expected_tradeoffs=[],
            )
        )

    return findings


def analyze_kernel_performance(
    request: AnalyzePerformanceRequest,
) -> AnalyzePerformanceResponse:
    """Synthesize profiling results, IR metadata, and kernel traits into hypotheses."""
    prof = request.profile_result
    ir = request.ir_result or {}

    hw_metrics = prof.get("hardware_metrics") or {}
    meta = dict(prof.get("kernel_metadata") or {})
    if ir.get("metadata"):
        for k, v in ir["metadata"].items():
            meta.setdefault(k, v)

    struct = ir.get("structural_summary") or {}
    bw = prof.get("bandwidth") or {}
    rf = prof.get("roofline") or {}
    lat = prof.get("latency_us") or {}
    source = str(prof.get("measurement_source", "unavailable"))

    findings = diagnose_bottlenecks(
        hardware_metrics=hw_metrics,
        kernel_metadata=meta,
        bandwidth=bw,
        roofline=rf,
        latency_us=lat,
        structural_summary=struct,
        measurement_source=source,
        kernel_characteristics=request.kernel_characteristics,
    )

    evidence_sources: list[str] = []
    if source and source != "unavailable":
        evidence_sources.append(f"profiling:{source}")
    if hw_metrics:
        evidence_sources.append("ncu_hardware_counters")
    if meta:
        evidence_sources.append("compiler_metadata")
    if struct:
        evidence_sources.append("ir_structural_summary_heuristic")

    missing: list[str] = []
    if not hw_metrics:
        missing.append("ncu_hardware_counters (occupancy, DRAM%, coalescing, bank conflicts)")
    if not bw.get("achieved_gbps"):
        missing.append("achieved_bandwidth (requires NCU DRAM counter or bytes_per_call)")
    if not rf.get("arithmetic_intensity_flop_per_byte"):
        missing.append("roofline_metrics (requires flops_per_call and bytes_per_call)")
    if not ir:
        missing.append("ir_inspection_result (TTIR/TTGIR/PTX metadata)")

    primary = findings[0]
    severity_rank = {"high": 0, "medium": 1, "low": 2, "info": 3}
    conf_rank = {"high": 0, "medium": 1, "low": 2, "insufficient_data": 3}
    ranked = sorted(
        findings,
        key=lambda f: (severity_rank.get(f.severity, 3), conf_rank.get(f.confidence, 3)),
    )
    primary = ranked[0]

    return AnalyzePerformanceResponse(
        status="success",
        primary_bottleneck=primary.category,
        confidence=primary.confidence,
        findings=ranked,
        evidence_sources=evidence_sources,
        missing_evidence=missing,
    )
