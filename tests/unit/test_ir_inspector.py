"""Unit tests for IR structural analysis, PTX metadata extraction, and IR diffing."""

from __future__ import annotations

from pathlib import Path

from kernel_probe_mcp.ir_inspector import (
    analyze_ir_stage,
    build_structural_summary,
    compute_ir_diff,
    parse_ptx_metadata,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_analyze_ptx_fixture() -> None:
    ptx = (FIXTURES / "sample_ptx.txt").read_text(encoding="utf-8")
    counts = analyze_ir_stage("ptx", ptx)
    assert counts["global_memory_ops"] >= 2  # ld.global + st.global
    assert counts["shared_memory_ops"] >= 2  # cp.async + ld.shared
    assert counts["local_memory_ops"] >= 2  # st.local + ld.local
    assert counts["tensor_core_ops"] == 1  # mma.sync
    assert counts["fma_ops"] == 2
    assert counts["reduction_ops"] >= 1  # shfl.sync
    assert counts["sync_ops"] >= 2  # cp.async.wait_group + bar.sync
    assert counts["branch_ops"] == 1

    meta = parse_ptx_metadata(ptx)
    assert meta["ptx_shared_decl_elements"] == 4096
    assert meta["ptx_local_decl_elements"] == 128
    assert meta["ptx_virtual_reg_decls"] == 6 + 32 + 16 + 16


def test_analyze_ttgir_fixture() -> None:
    ttgir = (FIXTURES / "sample_ttgir.txt").read_text(encoding="utf-8")
    counts = analyze_ir_stage("ttgir", ttgir)
    assert counts["tensor_core_ops"] == 1  # tt.dot
    assert counts["reduction_ops"] == 1  # tt.reduce
    assert counts["convert_layout_ops"] == 5
    assert counts["shared_memory_ops"] >= 3
    assert counts["sync_ops"] >= 2  # ttg.async_wait + gpu.barrier
    assert counts["control_flow_blocks"] >= 1


def test_structural_summary_avoids_double_counting_and_labels_heuristic() -> None:
    ptx = (FIXTURES / "sample_ptx.txt").read_text(encoding="utf-8")
    ttgir = (FIXTURES / "sample_ttgir.txt").read_text(encoding="utf-8")
    summary = build_structural_summary({"ttgir": ttgir, "ptx": ptx})

    assert summary.analysis_method == "heuristic_text_scan"
    assert summary.stages_analyzed == ["ttgir", "ptx"]
    # Primary counts come from PTX (not ttgir + ptx summed)
    assert summary.tensor_core_ops == 1
    # convert_layout_ops still surfaced from TTGIR
    assert summary.convert_layout_ops == 5
    assert any("heuristic" in n.lower() for n in summary.notes)


def test_compute_ir_diff_metadata_counts_and_truncation() -> None:
    ptx_v1 = (FIXTURES / "sample_ptx.txt").read_text(encoding="utf-8")
    ptx_v2 = ptx_v1 + "\n    fma.rn.f32 %f9, %f1, %f2, %f3;\n"

    summary_v1 = build_structural_summary({"ptx": ptx_v1})
    summary_v2 = build_structural_summary({"ptx": ptx_v2})

    previous_entry = {
        "cache_key": "prev-key-123",
        "source_hash": "hash-v1",
        "metadata": {
            "num_warps": 4,
            "registers_per_thread": 96,
            "spill_stores": 0,
            "shared_memory_bytes": 16384,
        },
        "representations": {"ptx": {"available": True, "content": ptx_v1}},
        "structural_summary": summary_v1.model_dump(),
    }
    current_meta = {
        "num_warps": 8,
        "registers_per_thread": 128,
        "spill_stores": 4,
        "shared_memory_bytes": 32768,
    }
    diff = compute_ir_diff(
        previous_entry=previous_entry,
        current_metadata=current_meta,
        current_representations={"ptx": ptx_v2},
        current_summary=summary_v2,
        max_diff_lines=5,
    )
    assert diff.previous_cache_key == "prev-key-123"
    assert diff.metadata_changes["registers_per_thread"]["delta"] == 32
    assert diff.metadata_changes["spill_stores"]["delta"] == 4
    assert diff.instruction_count_deltas["fma_ops"] == 1
    assert "ptx" in diff.unified_diffs
    assert "ptx" in diff.truncated_stages
