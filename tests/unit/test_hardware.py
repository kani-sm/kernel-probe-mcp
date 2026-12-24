"""Unit tests for hardware fingerprinting, theoretical spec lookups, and offline mode."""

from __future__ import annotations

from unittest.mock import patch

from kernel_probe_mcp.hardware import (
    detect_gpu_info,
    discover_supported_ncu_metrics,
    lookup_theoretical_specs,
)


def test_lookup_theoretical_specs_known_and_unknown() -> None:
    arch, specs, precs = lookup_theoretical_specs("NVIDIA A100-SXM4-80GB", (8, 0))
    assert arch == "Ampere"
    assert specs is not None
    assert specs.is_theoretical is True
    assert specs.memory_bandwidth_gbps == 2039.0
    assert "bf16_tensor" in precs

    arch_h, specs_h, precs_h = lookup_theoretical_specs("NVIDIA H100 SXM5 80GB", (9, 0))
    assert arch_h == "Hopper"
    assert specs_h is not None
    assert specs_h.memory_bandwidth_gbps == 3352.0
    assert "fp8_tensor" in precs_h

    arch_u, specs_u, _ = lookup_theoretical_specs("Mystery GPU", (9, 9))
    assert arch_u == "sm_99"
    assert specs_u is None


def test_discover_supported_ncu_metrics_mocked() -> None:
    fake_base_output = """
Metric Name
-----------
dram__bytes
sm__warps_active
some__unrelated_metric
"""
    fake_suffix_output = """
dram__bytes.sum
sm__warps_active.avg.pct_of_peak_sustained_active
"""
    with patch("kernel_probe_mcp.hardware._run_short_cmd") as mock_cmd:
        mock_cmd.side_effect = [
            (0, fake_base_output, ""),
            (0, fake_suffix_output, ""),
        ]
        found = discover_supported_ncu_metrics("/usr/bin/ncu")
    assert "dram__bytes.sum" in found
    assert "sm__warps_active.avg.pct_of_peak_sustained_active" in found
    assert "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum" not in found


def test_detect_gpu_info_without_cuda() -> None:
    with (
        patch("kernel_probe_mcp.hardware._probe_torch_cuda", return_value=(False, None, [])),
        patch("kernel_probe_mcp.hardware.discover_toolchain") as mock_tools,
    ):
        mock_tools.return_value.ncu_path = None
        mock_tools.return_value.ncu_version = None
        mock_tools.return_value.nvidia_smi_path = None
        mock_tools.return_value.cuobjdump_path = None
        mock_tools.return_value.nvdisasm_path = None
        mock_tools.return_value.nvcc_path = None
        info = detect_gpu_info()

    assert info.status == "success"
    assert info.cuda_available is False
    assert info.backend_family == "none"
    assert info.ncu_available is False
