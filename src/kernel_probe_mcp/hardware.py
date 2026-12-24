"""GPU hardware fingerprinting, theoretical datasheet specs, and tool discovery.

Theoretical peak specifications are sourced from public NVIDIA GPU datasheets
and are explicitly tagged ``is_theoretical=True`` so they are never confused
with measured hardware performance.

The data structures intentionally carry ``vendor`` and ``backend_family`` fields
so future AMD ROCm (CDNA/RDNA) and alternative compiler backends can plug in
without redesigning the schema.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from .config import ServerConfig
from .diagnostics import get_logger
from .models import GPUDeviceInfo, GPUInfoResponse, TheoreticalSpecs

logger = get_logger("hardware")

# Public NVIDIA datasheet theoretical peak specs (dense, non-sparsity).
# Matched by normalized GPU model substring (most specific first).
# Values: (arch, bandwidth_gbps, fp32_tflops, fp16_tensor_tflops, bf16_tensor_tflops, tf32_tensor_tflops, fp8_tensor_tflops)
_NVIDIA_DATASHEET_SPECS: tuple[tuple[str, tuple[str, float, float, float | None, float | None, float | None, float | None]], ...] = (
    ("h200 sxm", ("Hopper", 4800.0, 67.0, 989.0, 989.0, 495.0, 1979.0)),
    ("h100 sxm", ("Hopper", 3352.0, 67.0, 989.0, 989.0, 495.0, 1979.0)),
    ("h100 pcie", ("Hopper", 2000.0, 51.0, 756.0, 756.0, 378.0, 1513.0)),
    ("h100", ("Hopper", 3352.0, 67.0, 989.0, 989.0, 495.0, 1979.0)),
    ("a100-sxm4-80gb", ("Ampere", 2039.0, 19.5, 312.0, 312.0, 156.0, None)),
    ("a100-pcie-80gb", ("Ampere", 1935.0, 19.5, 312.0, 312.0, 156.0, None)),
    ("a100-sxm4-40gb", ("Ampere", 1555.0, 19.5, 312.0, 312.0, 156.0, None)),
    ("a100-pcie-40gb", ("Ampere", 1555.0, 19.5, 312.0, 312.0, 156.0, None)),
    ("a100", ("Ampere", 1555.0, 19.5, 312.0, 312.0, 156.0, None)),
    ("l40s", ("Ada Lovelace", 864.0, 91.6, 362.05, 362.05, 183.0, 733.0)),
    ("l40", ("Ada Lovelace", 864.0, 90.5, 181.0, 181.0, 90.5, 362.0)),
    ("l4", ("Ada Lovelace", 300.0, 30.3, 121.0, 121.0, 60.0, 242.0)),
    ("a10g", ("Ampere", 600.0, 31.2, 125.0, 125.0, 62.5, None)),
    ("a10", ("Ampere", 600.0, 31.2, 125.0, 125.0, 62.5, None)),
    ("rtx 4090", ("Ada Lovelace", 1008.0, 82.6, 165.2, 165.2, 82.6, 330.3)),
    ("rtx 4080", ("Ada Lovelace", 716.8, 48.7, 97.5, 97.5, 48.7, 195.0)),
    ("rtx 3090", ("Ampere", 936.2, 35.6, 71.0, 71.0, 35.6, None)),
    ("rtx 3080", ("Ampere", 760.0, 29.8, 59.5, 59.5, 29.8, None)),
    ("v100-sxm2", ("Volta", 900.0, 15.7, 125.0, None, None, None)),
    ("v100", ("Volta", 900.0, 14.0, 112.0, None, None, None)),
    ("t4", ("Turing", 320.0, 8.1, 65.0, None, None, None)),
    ("b200", ("Blackwell", 8000.0, 80.0, 2250.0, 2250.0, 1125.0, 4500.0)),
    ("rtx 5090", ("Blackwell", 1792.0, 104.8, 209.5, 209.5, 104.8, 419.0)),
)

# Compute capability -> (architecture family, precision capabilities)
_CC_ARCHITECTURES: dict[tuple[int, int], tuple[str, list[str]]] = {
    (7, 0): ("Volta", ["fp32", "fp16", "fp16_tensor"]),
    (7, 5): ("Turing", ["fp32", "fp16", "fp16_tensor", "int8_tensor"]),
    (8, 0): ("Ampere", ["fp64_tensor", "fp32", "tf32_tensor", "fp16", "fp16_tensor", "bf16", "bf16_tensor", "int8_tensor"]),
    (8, 6): ("Ampere", ["fp32", "tf32_tensor", "fp16", "fp16_tensor", "bf16", "bf16_tensor", "int8_tensor"]),
    (8, 9): ("Ada Lovelace", ["fp32", "tf32_tensor", "fp16", "fp16_tensor", "bf16", "bf16_tensor", "fp8_tensor", "int8_tensor"]),
    (9, 0): ("Hopper", ["fp64_tensor", "fp32", "tf32_tensor", "fp16", "fp16_tensor", "bf16", "bf16_tensor", "fp8_tensor", "int8_tensor"]),
    (10, 0): ("Blackwell", ["fp64_tensor", "fp32", "tf32_tensor", "fp16", "fp16_tensor", "bf16", "bf16_tensor", "fp8_tensor", "fp4_tensor", "int8_tensor"]),
    (12, 0): ("Blackwell", ["fp32", "tf32_tensor", "fp16", "fp16_tensor", "bf16", "bf16_tensor", "fp8_tensor", "fp4_tensor", "int8_tensor"]),
}

# Candidate Nsight Compute metrics used for dynamic discovery checks.
CANDIDATE_NCU_METRICS: tuple[str, ...] = (
    "gpu__time_duration.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__maximum_warps_per_active_cycle_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_allocated",
    "launch__shared_mem_per_block_dynamic",
    "launch__shared_mem_per_block_static",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
)


@dataclass(frozen=True)
class ToolDiscovery:
    """Discovered external GPU toolchain binaries."""

    ncu_path: str | None
    ncu_version: str | None
    nvidia_smi_path: str | None
    cuobjdump_path: str | None
    nvdisasm_path: str | None
    nvcc_path: str | None


def lookup_theoretical_specs(gpu_name: str, cc: tuple[int, int] | None = None) -> tuple[str | None, TheoreticalSpecs | None, list[str]]:
    """Lookup documented NVIDIA datasheet specs by GPU model name and compute capability."""
    lower = gpu_name.lower()
    arch: str | None = None
    precisions: list[str] = ["fp32"]

    if cc is not None and cc in _CC_ARCHITECTURES:
        arch, precisions = _CC_ARCHITECTURES[cc]
        precisions = list(precisions)
    elif cc is not None:
        arch = f"sm_{cc[0]}{cc[1]}"
        precisions = ["fp32", "fp16"]

    for pattern, (spec_arch, bw, fp32, fp16, bf16, tf32, fp8) in _NVIDIA_DATASHEET_SPECS:
        if pattern in lower:
            specs = TheoreticalSpecs(
                source=f"documented_nvidia_datasheet_table ({pattern})",
                memory_bandwidth_gbps=bw,
                peak_fp32_tflops=fp32,
                peak_fp16_tensor_tflops=fp16,
                peak_bf16_tensor_tflops=bf16,
                peak_tf32_tensor_tflops=tf32,
                peak_fp8_tensor_tflops=fp8,
                is_theoretical=True,
            )
            return spec_arch or arch, specs, precisions

    return arch, None, precisions


def _run_short_cmd(args: list[str], timeout_s: float = 5.0) -> tuple[int, str, str]:
    """Run a discovery CLI without shell execution."""
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env={"PATH": os.environ.get("PATH", ""), "LANG": "C"},
        )
        return completed.returncode, completed.stdout.strip(), completed.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", str(exc)


def find_ncu_binary(config: ServerConfig | None = None) -> str | None:
    """Locate NVIDIA Nsight Compute CLI binary."""
    if config and config.ncu_path and os.path.isfile(config.ncu_path) and os.access(config.ncu_path, os.X_OK):
        return config.ncu_path
    found = shutil.which("ncu")
    if found:
        return found
    # Common CUDA toolkit locations
    for candidate in ("/usr/local/cuda/bin/ncu", "/opt/nvidia/nsight-compute/ncu"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def discover_toolchain(config: ServerConfig | None = None) -> ToolDiscovery:
    """Discover installed NVIDIA profiling and binary inspection tools."""
    ncu_path = find_ncu_binary(config)
    ncu_version: str | None = None
    if ncu_path:
        rc, out, _ = _run_short_cmd([ncu_path, "--version"], timeout_s=5.0)
        if rc == 0 and out:
            match = re.search(r"Version\s+([0-9][0-9A-Za-z.\-]+)", out)
            ncu_version = match.group(1) if match else out.splitlines()[-1][:80]

    return ToolDiscovery(
        ncu_path=ncu_path,
        ncu_version=ncu_version,
        nvidia_smi_path=shutil.which("nvidia-smi"),
        cuobjdump_path=shutil.which("cuobjdump"),
        nvdisasm_path=shutil.which("nvdisasm"),
        nvcc_path=shutil.which("nvcc"),
    )


def discover_supported_ncu_metrics(
    ncu_path: str,
    *,
    chip: str | None = None,
    candidates: tuple[str, ...] = CANDIDATE_NCU_METRICS,
    timeout_s: float = 10.0,
) -> list[str]:
    """Query ``ncu`` dynamically to find which candidate metrics are supported.

    Falls back to base-name matching if ``--query-metrics-mode suffix`` is
    unavailable on older Nsight Compute versions.
    """
    base_names = sorted({m.split(".", 1)[0] for m in candidates})
    cmd = [ncu_path, "--query-metrics"]
    if chip:
        cmd.extend(["--chip", chip])

    rc, stdout, stderr = _run_short_cmd(cmd, timeout_s=timeout_s)
    if rc != 0 or not stdout:
        logger.debug("ncu --query-metrics failed (rc=%s): %s", rc, stderr[:300])
        return []

    available_bases: set[str] = set()
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("=") or stripped.startswith("-"):
            continue
        token = stripped.split()[0]
        if "__" in token:
            available_bases.add(token.split(".", 1)[0])

    supported_bases = [b for b in base_names if b in available_bases]
    if not supported_bases:
        return []

    # Try suffix verification when supported (NCU 2022.2+)
    suffix_cmd = [
        ncu_path,
        "--query-metrics-mode",
        "suffix",
        "--metrics",
        ",".join(supported_bases),
    ]
    if chip:
        suffix_cmd.extend(["--chip", chip])

    rc_suf, out_suf, _ = _run_short_cmd(suffix_cmd, timeout_s=timeout_s)
    if rc_suf == 0 and out_suf:
        # Match full candidate names whose suffix tokens appear in output
        matched: list[str] = []
        for metric in candidates:
            base = metric.split(".", 1)[0]
            if base not in available_bases:
                continue
            if metric in out_suf or (
                "." in metric and metric.split(".", 1)[1] in out_suf
            ):
                matched.append(metric)
        if matched:
            return matched

    # Fallback: return candidates whose base metric name was confirmed present
    return [m for m in candidates if m.split(".", 1)[0] in available_bases]


def _get_package_version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


def _probe_nvidia_smi(nvidia_smi_path: str) -> tuple[str | None, list[GPUDeviceInfo]]:
    """Fallback GPU detection via ``nvidia-smi`` when PyTorch CUDA is absent."""
    rc, out, _ = _run_short_cmd(
        [
            nvidia_smi_path,
            "--query-gpu=index,name,uuid,compute_cap,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout_s=5.0,
    )
    if rc != 0 or not out:
        return None, []

    driver_version: str | None = None
    devices: list[GPUDeviceInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            uuid = parts[2] or None
            cc_str = parts[3] or None
            mem_mb = int(float(parts[4])) if parts[4] else 0
            driver_version = parts[5] or driver_version
        except ValueError:
            continue

        cc_tuple: tuple[int, int] | None = None
        if cc_str and "." in cc_str:
            major_s, minor_s = cc_str.split(".", 1)
            if major_s.isdigit() and minor_s.isdigit():
                cc_tuple = (int(major_s), int(minor_s))

        arch, specs, precisions = lookup_theoretical_specs(name, cc_tuple)
        devices.append(
            GPUDeviceInfo(
                device_id=idx,
                vendor="nvidia",
                name=name,
                uuid=uuid,
                architecture=arch,
                compute_capability=cc_str,
                sm_count=None,
                total_memory_bytes=mem_mb * 1024 * 1024 if mem_mb else None,
                precision_capabilities=precisions,
                theoretical_specs=specs,
            )
        )
    return driver_version, devices


def _probe_torch_cuda() -> tuple[bool, str | None, list[GPUDeviceInfo]]:
    """Detect GPUs via PyTorch CUDA runtime."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return False, None, []

    cuda_runtime = getattr(getattr(torch, "version", None), "cuda", None)
    if not torch.cuda.is_available():
        return False, str(cuda_runtime) if cuda_runtime else None, []

    devices: list[GPUDeviceInfo] = []
    count = torch.cuda.device_count()
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        major = int(getattr(props, "major", 0))
        minor = int(getattr(props, "minor", 0))
        name = str(getattr(props, "name", f"CUDA Device {idx}"))
        uuid_obj = getattr(props, "uuid", None)
        uuid = str(uuid_obj) if uuid_obj is not None else None
        sm_count = getattr(props, "multi_processor_count", None)
        total_mem = getattr(props, "total_memory", None)
        arch, specs, precisions = lookup_theoretical_specs(name, (major, minor))
        devices.append(
            GPUDeviceInfo(
                device_id=idx,
                vendor="nvidia",
                name=name,
                uuid=uuid,
                architecture=arch,
                compute_capability=f"{major}.{minor}",
                sm_count=int(sm_count) if sm_count is not None else None,
                total_memory_bytes=int(total_mem) if total_mem is not None else None,
                precision_capabilities=precisions,
                theoretical_specs=specs,
            )
        )
    return True, str(cuda_runtime) if cuda_runtime else None, devices


def detect_gpu_info(
    config: ServerConfig | None = None,
    *,
    query_ncu_metrics: bool = True,
) -> GPUInfoResponse:
    """Build a complete hardware & toolchain fingerprint.

    Works gracefully when CUDA, PyTorch, Triton, or Nsight Compute are absent.
    """
    notes: list[str] = []
    pytorch_version = _get_package_version("torch")
    triton_version = _get_package_version("triton")
    tools = discover_toolchain(config)

    cuda_available, cuda_runtime_version, devices = _probe_torch_cuda()
    driver_version: str | None = None

    if tools.nvidia_smi_path:
        smi_driver, smi_devices = _probe_nvidia_smi(tools.nvidia_smi_path)
        driver_version = smi_driver
        if not devices and smi_devices:
            devices = smi_devices
            notes.append(
                "Detected NVIDIA GPU(s) via nvidia-smi, but PyTorch CUDA runtime is unavailable."
            )

    if not cuda_available and not devices:
        notes.append(
            "No CUDA GPU detected. Metadata, offline IR analysis, and unit tests remain available."
        )
    if pytorch_version is None:
        notes.append("PyTorch is not installed; install with `pip install kernel-probe-mcp[gpu]`.")
    if triton_version is None:
        notes.append("Triton is not installed; install with `pip install kernel-probe-mcp[gpu]`.")

    available_profilers: list[str] = []
    supported_metrics: list[str] = []
    if tools.ncu_path:
        available_profilers.append("ncu")
        if query_ncu_metrics:
            supported_metrics = discover_supported_ncu_metrics(tools.ncu_path)
    if cuda_available:
        available_profilers.append("torch_cuda_events")
        if triton_version is not None:
            available_profilers.append("triton_do_bench")

    backend_family = "nvidia_cuda" if (cuda_available or devices) else "none"
    if devices:
        notes.append(
            "Theoretical bandwidth/TFLOPS values come from documented datasheet tables (is_theoretical=true) and are not measured performance."
        )

    return GPUInfoResponse(
        status="success",
        cuda_available=cuda_available,
        backend_family=backend_family,
        devices=devices,
        cuda_driver_version=driver_version,
        cuda_runtime_version=cuda_runtime_version,
        pytorch_version=pytorch_version,
        triton_version=triton_version,
        ncu_available=tools.ncu_path is not None,
        ncu_version=tools.ncu_version,
        cuobjdump_available=tools.cuobjdump_path is not None,
        nvdisasm_available=tools.nvdisasm_path is not None,
        available_profilers=available_profilers,
        supported_ncu_metrics=supported_metrics,
        notes=notes,
    )


def device_summary_dict(info: GPUInfoResponse, device_id: int = 0) -> dict[str, Any]:
    """Extract a compact device dictionary for embedding in tool responses."""
    for dev in info.devices:
        if dev.device_id == device_id:
            return {
                "device_id": dev.device_id,
                "name": dev.name,
                "architecture": dev.architecture,
                "compute_capability": dev.compute_capability,
                "sm_count": dev.sm_count,
                "total_memory_bytes": dev.total_memory_bytes,
                "theoretical_bandwidth_gbps": (
                    dev.theoretical_specs.memory_bandwidth_gbps if dev.theoretical_specs else None
                ),
            }
    return {"device_id": device_id, "name": "unavailable", "compute_capability": None}
