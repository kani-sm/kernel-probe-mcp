"""GPU kernel profiling backends: Nsight Compute (ncu) and PyTorch CUDA events.

Core principle: never confuse measured hardware counters with analytical
estimates or CUDA-event timing fallback. Every response explicitly declares
``measurement_source``, ``available_metrics``, ``unavailable_metrics``, and
``fallback_reason`` when Nsight Compute cannot run.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any

import numpy as np

from .config import ServerConfig
from .diagnostics import ErrorCode, KernelProbeError, classify_runtime_error, get_logger
from .hardware import (
    CANDIDATE_NCU_METRICS,
    detect_gpu_info,
    device_summary_dict,
    discover_supported_ncu_metrics,
    discover_toolchain,
)
from .models import (
    BandwidthStats,
    ConfidenceLevel,
    LatencyStats,
    ProfileKernelRequest,
    ProfileKernelResponse,
    RooflineStats,
)
from .optimizer import diagnose_bottlenecks
from .runner import run_worker_script
from .security import validate_kernel_path, validate_python_source

logger = get_logger("profiler")

# Metrics that require hardware counters (never claimed by torch fallback).
_HARDWARE_ONLY_METRICS: tuple[str, ...] = (
    "hardware_occupancy",
    "dram_throughput_pct",
    "shared_memory_bank_conflicts",
    "global_memory_transaction_efficiency",
    "local_memory_traffic",
    "tensor_core_utilization",
    "l1_l2_cache_hit_rates",
)

_UNIT_TO_US: dict[str, float] = {
    "ns": 1e-3,
    "nsecond": 1e-3,
    "us": 1.0,
    "usecond": 1.0,
    "ms": 1e3,
    "msecond": 1e3,
    "s": 1e6,
    "second": 1e6,
}

_UNIT_TO_BYTES: dict[str, float] = {
    "byte": 1.0,
    "bytes": 1.0,
    "b": 1.0,
    "kbyte": 1e3,
    "kb": 1e3,
    "mbyte": 1e6,
    "mb": 1e6,
    "gbyte": 1e9,
    "gb": 1e9,
}


def compute_latency_stats(samples_us: list[float]) -> LatencyStats:
    """Compute reproducible latency summary statistics from microsecond samples."""
    if not samples_us:
        raise ValueError("Cannot compute latency stats from an empty sample list.")
    arr = np.asarray(samples_us, dtype=np.float64)
    return LatencyStats(
        median=round(float(np.median(arr)), 4),
        minimum=round(float(np.min(arr)), 4),
        maximum=round(float(np.max(arr)), 4),
        mean=round(float(np.mean(arr)), 4),
        std=round(float(np.std(arr, ddof=1 if len(arr) > 1 else 0)), 4),
        p25=round(float(np.percentile(arr, 25)), 4) if len(arr) >= 4 else None,
        p75=round(float(np.percentile(arr, 75)), 4) if len(arr) >= 4 else None,
        p95=round(float(np.percentile(arr, 95)), 4) if len(arr) >= 20 else None,
        p99=round(float(np.percentile(arr, 99)), 4) if len(arr) >= 50 else None,
        samples=int(len(arr)),
        unit="us",
    )


def _parse_numeric(raw: str) -> float | None:
    cleaned = raw.strip().replace(",", "")
    if not cleaned or cleaned.lower() in {"n/a", "nan", "none", "-"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_ncu_csv(csv_text: str, *, kernel_filter: str | None = None) -> dict[str, Any]:
    """Parse ``ncu --csv`` output into structured kernel hardware metrics.

    Supports both standard long-format CSV (``Metric Name``, ``Metric Unit``,
    ``Metric Value``) and strips leading ``==PROF==`` / ``==WARNING==`` lines.
    """
    lines = [
        line
        for line in csv_text.splitlines()
        if line.strip() and not line.lstrip().startswith("==PROF==") and not line.lstrip().startswith("==WARNING==") and not line.lstrip().startswith("==ERROR==")
    ]
    if not lines:
        return {"metrics": {}, "units": {}, "kernels": [], "duration_samples_us": [], "warnings": []}

    # Find CSV header row
    header_idx = None
    for idx, line in enumerate(lines):
        if "Metric Name" in line and "Metric Value" in line:
            header_idx = idx
            break
    if header_idx is None:
        return {"metrics": {}, "units": {}, "kernels": [], "duration_samples_us": [], "warnings": ["No NCU CSV header found."]}

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    metric_values: dict[str, list[float]] = {}
    metric_units: dict[str, str] = {}
    kernels_seen: list[str] = []
    duration_samples_us: list[float] = []
    launch_info: dict[str, Any] = {}

    for row in reader:
        kname = (row.get("Kernel Name") or "").strip()
        if kernel_filter and kname and kernel_filter not in kname:
            continue
        if kname and kname not in kernels_seen:
            kernels_seen.append(kname)

        if row.get("Block Size") and "block_size" not in launch_info:
            launch_info["block_size"] = row["Block Size"].strip()
        if row.get("Grid Size") and "grid_size" not in launch_info:
            launch_info["grid_size"] = row["Grid Size"].strip()

        m_name = (row.get("Metric Name") or "").strip()
        m_unit = (row.get("Metric Unit") or "").strip()
        m_val_raw = (row.get("Metric Value") or "").strip()
        if not m_name:
            continue
        # Skip repeated unit-sub-header rows emitted by `ncu --page raw`
        if m_val_raw.lower() in {"(unit)", "unit"}:
            continue
        val = _parse_numeric(m_val_raw)
        if val is None:
            continue

        metric_values.setdefault(m_name, []).append(val)
        if m_unit:
            metric_units[m_name] = m_unit

        if m_name == "gpu__time_duration.sum":
            scale = _UNIT_TO_US.get(m_unit.lower(), 1e-3)  # NCU default is ns
            duration_samples_us.append(val * scale)

    aggregated: dict[str, float] = {}
    for name, vals in metric_values.items():
        if name == "dram__bytes.sum" or name.endswith(".sum"):
            # Use median across invocations for stability
            aggregated[name] = round(float(np.median(vals)), 4)
        else:
            aggregated[name] = round(float(np.median(vals)), 4)

    return {
        "metrics": aggregated,
        "units": metric_units,
        "kernels": kernels_seen,
        "duration_samples_us": duration_samples_us,
        "launch_info": launch_info,
        "warnings": [],
    }


def compute_bandwidth_and_roofline(
    *,
    latency_us: LatencyStats | None,
    bytes_per_call: float | None,
    flops_per_call: float | None,
    theoretical_peak_gbps: float | None,
    theoretical_peak_fp16_tflops: float | None,
    ncu_dram_bytes: float | None = None,
    ncu_dram_unit: str | None = None,
    ncu_dram_throughput_pct: float | None = None,
) -> tuple[BandwidthStats, RooflineStats]:
    """Compute achieved bandwidth and roofline comparison strictly from supplied/measured inputs."""
    bw = BandwidthStats(theoretical_peak_gbps=theoretical_peak_gbps)
    rf = RooflineStats(theoretical_peak_tflops_fp16=theoretical_peak_fp16_tflops)

    if latency_us and latency_us.median > 0:
        lat_s = latency_us.median * 1e-6

        if ncu_dram_bytes is not None and ncu_dram_bytes > 0:
            scale = _UNIT_TO_BYTES.get((ncu_dram_unit or "byte").lower(), 1.0)
            total_bytes = ncu_dram_bytes * scale
            achieved = (total_bytes / lat_s) / 1e9
            bw.achieved_gbps = round(achieved, 2)
            bw.source = "ncu_dram_counter"
            bw.note = "Derived from measured NCU dram__bytes.sum divided by kernel duration."
        elif bytes_per_call is not None and bytes_per_call > 0:
            achieved = (bytes_per_call / lat_s) / 1e9
            bw.achieved_gbps = round(achieved, 2)
            bw.source = "analytical_bytes_over_latency"
            bw.note = "Analytical estimate using caller-supplied bytes_per_call / median latency."
        else:
            bw.note = "Unavailable: supply bytes_per_call or run with backend='ncu' for DRAM counters."

        if ncu_dram_throughput_pct is not None:
            bw.peak_percentage = round(ncu_dram_throughput_pct, 2)
        elif bw.achieved_gbps is not None and theoretical_peak_gbps and theoretical_peak_gbps > 0:
            bw.peak_percentage = round((bw.achieved_gbps / theoretical_peak_gbps) * 100.0, 2)

        if flops_per_call is not None and flops_per_call > 0:
            rf.achieved_tflops = round((flops_per_call / lat_s) / 1e12, 4)

    effective_bytes = bytes_per_call
    if effective_bytes is None and ncu_dram_bytes is not None and ncu_dram_bytes > 0:
        scale = _UNIT_TO_BYTES.get((ncu_dram_unit or "byte").lower(), 1.0)
        effective_bytes = ncu_dram_bytes * scale

    if (
        flops_per_call is not None
        and flops_per_call > 0
        and effective_bytes is not None
        and effective_bytes > 0
    ):
        ai = flops_per_call / effective_bytes
        rf.arithmetic_intensity_flop_per_byte = round(ai, 4)
        if theoretical_peak_gbps and theoretical_peak_fp16_tflops and theoretical_peak_gbps > 0:
            # TFLOPS * 1000 / GB/s = FLOP/byte ridge point
            ridge = (theoretical_peak_fp16_tflops * 1000.0) / theoretical_peak_gbps
            rf.ridge_point_flop_per_byte = round(ridge, 2)
            rf.bound_estimate = "memory_bound" if ai < ridge else "compute_bound"

    return bw, rf


_TORCH_PROFILE_WORKER_SCRIPT = r"""
import importlib.util
import json
import sys
from pathlib import Path

def load_module(path_str):
    spec = importlib.util.spec_from_file_location("_kp_profile_mod", path_str)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path_str}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_kp_profile_mod"] = module
    sys.path.insert(0, str(Path(path_str).parent))
    spec.loader.exec_module(module)
    return module

def main():
    input_path, output_path = sys.argv[1], sys.argv[2]
    task = json.loads(Path(input_path).read_text(encoding="utf-8"))
    try:
        import torch
        if not torch.cuda.is_available():
            Path(output_path).write_text(json.dumps({
                "status": "error",
                "error_code": "CUDA_UNAVAILABLE",
                "message": "CUDA is not available in worker process.",
            }), encoding="utf-8")
            return

        mod = load_module(task["kernel_path"])
        launcher_name = task["launcher_fn"]
        if not hasattr(mod, launcher_name):
            Path(output_path).write_text(json.dumps({
                "status": "error",
                "error_code": "ENTRY_POINT_NOT_FOUND",
                "message": f"Launcher '{launcher_name}' not found.",
            }), encoding="utf-8")
            return
        launcher = getattr(mod, launcher_name)
        warmup = int(task["warmup_iters"])
        iters = int(task["profile_iters"])

        # Warmup
        for _ in range(max(1, warmup)):
            launcher()
        torch.cuda.synchronize()

        samples_us = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            launcher()
            end.record()
            torch.cuda.synchronize()
            samples_us.append(float(start.elapsed_time(end) * 1000.0))

        # Best-effort Triton metadata if kernel object exposes cache/metadata
        kernel_meta = {}
        k_obj = getattr(mod, task["kernel_name"], None)
        cache = getattr(k_obj, "cache", None)
        if isinstance(cache, dict) and cache:
            try:
                first_device_cache = next(iter(cache.values()))
                if isinstance(first_device_cache, dict) and first_device_cache:
                    compiled = next(iter(first_device_cache.values()))
                    meta = getattr(compiled, "metadata", None)
                    if meta is not None:
                        kernel_meta = {
                            "num_warps": getattr(meta, "num_warps", None),
                            "num_stages": getattr(meta, "num_stages", None),
                            "registers_per_thread": getattr(meta, "n_regs", None),
                            "spill_stores": getattr(meta, "n_spills", None),
                            "shared_memory_bytes": getattr(meta, "shared", None),
                        }
            except Exception:
                pass

        Path(output_path).write_text(json.dumps({
            "status": "success",
            "measurement_source": "torch_cuda_events",
            "samples_us": samples_us,
            "kernel_metadata": {k: v for k, v in kernel_meta.items() if v is not None},
        }), encoding="utf-8")
    except Exception as exc:
        Path(output_path).write_text(json.dumps({
            "status": "error",
            "error_code": "EXECUTION_FAILED",
            "message": f"{type(exc).__name__}: {exc}",
        }), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


_NCU_TARGET_WORKER_SCRIPT = r"""
import importlib.util
import json
import sys
from pathlib import Path

def main():
    input_path, output_path = sys.argv[1], sys.argv[2]
    task = json.loads(Path(input_path).read_text(encoding="utf-8"))
    try:
        import torch
        spec = importlib.util.spec_from_file_location("_kp_ncu_mod", task["kernel_path"])
        module = importlib.util.module_from_spec(spec)
        sys.modules["_kp_ncu_mod"] = module
        sys.path.insert(0, str(Path(task["kernel_path"]).parent))
        spec.loader.exec_module(module)
        launcher = getattr(module, task["launcher_fn"])
        for _ in range(max(1, int(task.get("warmup_iters", 2)))):
            launcher()
        torch.cuda.synchronize()
        # Single clean launch target for NCU (or small repeat)
        for _ in range(max(1, int(task.get("ncu_launches", 1)))):
            launcher()
        torch.cuda.synchronize()
        Path(output_path).write_text(json.dumps({"status": "success"}), encoding="utf-8")
    except Exception as exc:
        Path(output_path).write_text(json.dumps({
            "status": "error",
            "error_code": "EXECUTION_FAILED",
            "message": f"{type(exc).__name__}: {exc}",
        }), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


def _run_ncu_backend(
    request: ProfileKernelRequest,
    kernel_path: Any,
    config: ServerConfig,
    ncu_path: str,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Attempt Nsight Compute profiling.

    Returns ``(parsed_ncu_dict, error_code, error_message)``.
    """
    metrics = discover_supported_ncu_metrics(ncu_path, candidates=CANDIDATE_NCU_METRICS)
    if not metrics:
        # Fall back to minimal launch/SOL query if metric discovery returned empty
        return None, ErrorCode.NCU_UNSUPPORTED_METRIC.value, "No supported Nsight Compute metrics were discovered for this GPU."

    # Keep launch count small because ncu replays kernels per metric group
    ncu_launches = min(max(1, request.profile_iters), 3)
    skip_launches = max(1, request.warmup_iters)
    prefix = [
        ncu_path,
        "--csv",
        "--target-processes",
        "all",
        "--kernel-name-base",
        "demangled",
        "--kernel-name",
        f"regex:{re.escape(request.kernel_name)}",
        "--launch-skip",
        str(skip_launches),
        "--launch-count",
        str(ncu_launches),
        "--metrics",
        ",".join(metrics),
    ]

    try:
        worker = run_worker_script(
            _NCU_TARGET_WORKER_SCRIPT,
            {
                "kernel_path": str(kernel_path),
                "kernel_name": request.kernel_name,
                "launcher_fn": request.launcher_fn,
                "warmup_iters": request.warmup_iters,
                "ncu_launches": ncu_launches,
            },
            config=config,
            timeout_s=request.timeout_s,
            device_id=request.device_id,
            mount_paths=[kernel_path],
            command_prefix=prefix,
        )
    except KernelProbeError as exc:
        return None, exc.code.value, exc.message

    combined = f"{worker.stdout}\n{worker.stderr}"
    if "ERR_NVGPUCTRPERM" in combined:
        code, hint = classify_runtime_error(combined)
        return None, code.value, hint or "ERR_NVGPUCTRPERM: insufficient GPU counter permissions."

    parsed = parse_ncu_csv(worker.stdout, kernel_filter=request.kernel_name)
    if not parsed["metrics"]:
        err_msg = worker.stderr.strip()[:500] or "NCU completed without matching kernel metrics."
        code, _ = classify_runtime_error(combined)
        return None, (
            code.value if code != ErrorCode.EXECUTION_FAILED else ErrorCode.NCU_FAILED.value
        ), err_msg

    parsed["requested_metrics"] = metrics
    return parsed, None, None


def profile_kernel(
    request: ProfileKernelRequest,
    config: ServerConfig,
) -> ProfileKernelResponse:
    """Profile a GPU kernel using Nsight Compute or PyTorch CUDA events fallback."""
    kernel_path = validate_kernel_path(request.kernel_path, config)
    validate_python_source(kernel_path, expected_symbols=[request.launcher_fn])

    hw_info = detect_gpu_info(config, query_ncu_metrics=False)
    dev_dict = device_summary_dict(hw_info, request.device_id)

    if not hw_info.cuda_available:
        return ProfileKernelResponse(
            status="error",
            kernel=request.kernel_name,
            measurement_source="unavailable",
            unavailable_metrics=list(_HARDWARE_ONLY_METRICS) + ["latency"],
            device=dev_dict,
            error_code=ErrorCode.CUDA_UNAVAILABLE.value,
            message="CUDA GPU is not available; kernel profiling requires a compatible GPU.",
            hint="Call get_gpu_info to inspect hardware and installed tooling.",
        )

    theoretical_bw: float | None = None
    theoretical_fp16: float | None = None
    for dev in hw_info.devices:
        if dev.device_id == request.device_id and dev.theoretical_specs:
            theoretical_bw = dev.theoretical_specs.memory_bandwidth_gbps
            theoretical_fp16 = dev.theoretical_specs.peak_fp16_tensor_tflops
            break

    tools = discover_toolchain(config)
    fallback_reason: str | None = None

    # Backend A: Nsight Compute
    if request.backend in {"auto", "ncu"}:
        if tools.ncu_path is None:
            fallback_reason = "Nsight Compute (ncu) is not installed or not on PATH."
            if request.backend == "ncu":
                return ProfileKernelResponse(
                    status="error",
                    kernel=request.kernel_name,
                    measurement_source="unavailable",
                    unavailable_metrics=list(_HARDWARE_ONLY_METRICS) + ["latency"],
                    device=dev_dict,
                    error_code=ErrorCode.NCU_UNAVAILABLE.value,
                    message=fallback_reason,
                    hint="Install NVIDIA Nsight Compute or call profile_kernel with backend='torch' or backend='auto'.",
                )
        else:
            parsed, err_code, err_msg = _run_ncu_backend(
                request, kernel_path, config, tools.ncu_path
            )
            if parsed is not None:
                metrics: dict[str, Any] = parsed["metrics"]
                units: dict[str, str] = parsed["units"]
                lat_stats = (
                    compute_latency_stats(parsed["duration_samples_us"])
                    if parsed["duration_samples_us"]
                    else None
                )
                dram_pct = metrics.get("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed")
                if dram_pct is None:
                    dram_pct = metrics.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")
                bw, rf = compute_bandwidth_and_roofline(
                    latency_us=lat_stats,
                    bytes_per_call=request.bytes_per_call,
                    flops_per_call=request.flops_per_call,
                    theoretical_peak_gbps=theoretical_bw,
                    theoretical_peak_fp16_tflops=theoretical_fp16,
                    ncu_dram_bytes=metrics.get("dram__bytes.sum"),
                    ncu_dram_unit=units.get("dram__bytes.sum"),
                    ncu_dram_throughput_pct=dram_pct,
                )
                requested = set(parsed.get("requested_metrics", CANDIDATE_NCU_METRICS))
                avail = sorted(metrics.keys())
                unavail = sorted(requested - set(metrics.keys()))
                k_meta = {
                    "registers_per_thread": metrics.get("launch__registers_per_thread"),
                    "shared_memory_bytes": metrics.get("launch__shared_mem_per_block_allocated"),
                }
                bottlenecks = diagnose_bottlenecks(
                    hardware_metrics=metrics,
                    kernel_metadata=k_meta,
                    bandwidth=bw.model_dump(),
                    roofline=rf.model_dump(),
                    latency_us=lat_stats.model_dump() if lat_stats else None,
                    measurement_source="ncu",
                )
                return ProfileKernelResponse(
                    status="success",
                    kernel=request.kernel_name,
                    measurement_source="ncu",
                    available_metrics=avail,
                    unavailable_metrics=unavail,
                    latency_us=lat_stats,
                    bandwidth=bw,
                    roofline=rf,
                    hardware_metrics=metrics,
                    kernel_metadata=k_meta,
                    actionable_bottlenecks=bottlenecks,
                    measurement_confidence="high",
                    device=dev_dict,
                )

            fallback_reason = f"ncu failed ({err_code}): {err_msg}"
            if request.backend == "ncu":
                return ProfileKernelResponse(
                    status="error",
                    kernel=request.kernel_name,
                    measurement_source="unavailable",
                    unavailable_metrics=list(_HARDWARE_ONLY_METRICS) + ["latency"],
                    device=dev_dict,
                    error_code=err_code or ErrorCode.NCU_FAILED.value,
                    message=err_msg or "Nsight Compute profiling failed.",
                    fallback_reason=fallback_reason,
                )

    # Backend B: PyTorch CUDA event timing fallback (NEVER claims hardware counters!)
    try:
        worker = run_worker_script(
            _TORCH_PROFILE_WORKER_SCRIPT,
            {
                "kernel_path": str(kernel_path),
                "kernel_name": request.kernel_name,
                "launcher_fn": request.launcher_fn,
                "warmup_iters": request.warmup_iters,
                "profile_iters": request.profile_iters,
            },
            config=config,
            timeout_s=request.timeout_s,
            device_id=request.device_id,
            mount_paths=[kernel_path],
        )
    except KernelProbeError as exc:
        return ProfileKernelResponse(
            status="error",
            kernel=request.kernel_name,
            measurement_source="unavailable",
            device=dev_dict,
            error_code=exc.code.value,
            message=exc.message,
            hint=exc.hint,
            fallback_reason=fallback_reason,
        )

    payload = worker.payload
    if not worker.ok:
        return ProfileKernelResponse(
            status="error",
            kernel=request.kernel_name,
            measurement_source="unavailable",
            device=dev_dict,
            error_code=payload.get("error_code", ErrorCode.EXECUTION_FAILED.value),
            message=payload.get("message", "PyTorch profiling failed."),
            fallback_reason=fallback_reason,
        )

    samples = [float(x) for x in payload.get("samples_us", [])]
    lat_stats = compute_latency_stats(samples)
    bw, rf = compute_bandwidth_and_roofline(
        latency_us=lat_stats,
        bytes_per_call=request.bytes_per_call,
        flops_per_call=request.flops_per_call,
        theoretical_peak_gbps=theoretical_bw,
        theoretical_peak_fp16_tflops=theoretical_fp16,
    )

    avail = ["latency"]
    unavail = list(_HARDWARE_ONLY_METRICS)
    if bw.achieved_gbps is not None:
        avail.append("estimated_bandwidth")
    else:
        unavail.append("estimated_bandwidth")
    if rf.arithmetic_intensity_flop_per_byte is not None:
        avail.append("estimated_roofline")
    else:
        unavail.append("estimated_roofline")

    k_meta = payload.get("kernel_metadata") or {}
    conf: ConfidenceLevel = "medium" if len(samples) >= 20 else "low"
    bottlenecks = diagnose_bottlenecks(
        hardware_metrics={},
        kernel_metadata=k_meta,
        bandwidth=bw.model_dump(),
        roofline=rf.model_dump(),
        latency_us=lat_stats.model_dump(),
        measurement_source="torch_cuda_events",
    )

    return ProfileKernelResponse(
        status="success",
        kernel=request.kernel_name,
        measurement_source="torch_cuda_events",
        available_metrics=avail,
        unavailable_metrics=unavail,
        latency_us=lat_stats,
        bandwidth=bw,
        roofline=rf,
        hardware_metrics={},
        kernel_metadata=k_meta,
        actionable_bottlenecks=bottlenecks,
        measurement_confidence=conf,
        fallback_reason=fallback_reason,
        device=dev_dict,
    )
