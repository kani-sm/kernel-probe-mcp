"""Reproducible kernel benchmarking and version regression comparison.

Never reuses cached benchmark measurements as if they were fresh runs.
Statistical significance checks avoid overclaiming improvements when sample
size is too small or measurement variance (CV) exceeds the observed delta.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .cache import ProbeStore
from .config import ServerConfig
from .diagnostics import ErrorCode, KernelProbeError
from .hardware import detect_gpu_info, device_summary_dict
from .models import (
    BenchmarkEntry,
    BenchmarkRequest,
    BenchmarkResponse,
    CompareVersionsRequest,
    CompareVersionsResponse,
    LatencyStats,
    RegressionItem,
)
from .profiler import compute_latency_stats
from .runner import run_worker_script
from .security import compute_file_sha256, validate_kernel_path, validate_python_source


def compare_sample_distributions(
    baseline: LatencyStats,
    candidate: LatencyStats,
    *,
    baseline_samples: list[float] | None = None,
    candidate_samples: list[float] | None = None,
    min_samples: int = 30,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compare paired latency samples using a paired t-test and t-based CI."""
    from scipy import stats

    if not 0.0 < confidence_level < 1.0:
      raise ValueError("confidence_level must be between 0 and 1")

    cv_base = (
        round(baseline.std / baseline.mean, 4)
        if baseline.std is not None
        and baseline.mean
        and baseline.mean > 0
        else None
    )

    cv_cand = (
        round(candidate.std / candidate.mean, 4)
        if candidate.std is not None
        and candidate.mean
        and candidate.mean > 0
        else None
    )

    result = {
        "delta_us": round(candidate.median - baseline.median, 4),
        "percent_change": (
            round(
                (candidate.median - baseline.median)
                / baseline.median * 100.0,
                2,
            )
            if baseline.median > 0
            else None
        ),
        "mean_delta_us": None,
        "speedup": (
            round(baseline.median / candidate.median, 4)
            if candidate.median > 0
            else None
        ),
        "statistically_meaningful": False,
        "assessment": "insufficient_samples",
        "variability_cv_baseline": cv_base,
        "variability_cv_candidate": cv_cand,
        "p_value": None,
        "confidence_interval_low_us": None,
        "confidence_interval_high_us": None,
    }

    if baseline_samples is None or candidate_samples is None:
        return result

    a = np.asarray(baseline_samples, dtype=np.float64)
    b = np.asarray(candidate_samples, dtype=np.float64)

    if len(a) != len(b):
        return result

    # Remove invalid observations without breaking sample pairing.
    valid = np.isfinite(a) & np.isfinite(b)
    differences = b[valid] - a[valid]

    if len(differences) < min_samples:
        return result

    mean_delta = float(np.mean(differences))
    result["mean_delta_us"] = round(mean_delta, 4)

    # A paired t-test cannot reliably estimate uncertainty
    # when all paired differences are identical.
    difference_std = float(np.std(differences, ddof=1))

    variance_tolerance = 1e-12 * max(1.0, abs(mean_delta))

    if (
        not np.isfinite(difference_std)
        or difference_std <= variance_tolerance
    ):
        result["assessment"] = "insufficient_variability"
        return result

    # Paired t-test: tests whether the mean paired difference is zero.
    test = stats.ttest_1samp(differences, popmean=0.0)

    if not np.isfinite(test.pvalue):
        return result

    alpha = 1.0 - confidence_level

    # Confidence interval from the same paired t-test.
    ci = test.confidence_interval(
        confidence_level=confidence_level
    )

    ci_low = float(ci.low)
    ci_high = float(ci.high)

    # Require statistical evidence and a practically relevant change.
    practical_threshold_us = baseline.median * 0.02

    ci_excludes_zero = ci_low > 0 or ci_high < 0

    meaningful = (
        test.pvalue < alpha
        and ci_excludes_zero
        and abs(mean_delta) >= practical_threshold_us
    )

    if not meaningful:
        assessment = "within_noise"
    elif mean_delta < 0:
        assessment = "improvement"
    else:
        assessment = "regression"

    result.update({
        "statistically_meaningful": bool(meaningful),
        "assessment": assessment,
        "p_value": float(test.pvalue),
        "confidence_interval_low_us": round(float(ci_low), 4),
        "confidence_interval_high_us": round(float(ci_high), 4),
    })

    return result


_BENCHMARK_WORKER_SCRIPT = r"""
import importlib.util
import inspect
import json
import sys
from pathlib import Path

def load_module(path_str):
    spec = importlib.util.spec_from_file_location("_kp_bench_mod", path_str)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path_str}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_kp_bench_mod"] = module
    sys.path.insert(0, str(Path(path_str).parent))
    spec.loader.exec_module(module)
    return module

def resolve_launcher(fn, shape, dtype_name):
    sig = inspect.signature(fn)
    params = [
        p for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) == 0:
        return fn
    if len(params) == 1:
        return fn(shape)
    return fn(shape, dtype_name)


def warmup_launcher(torch, launcher, warmup):
    for _ in range(max(1, warmup)):
        launcher()
    torch.cuda.synchronize()


def measure_batch(torch, launcher, batch_size=20):
    # Measure multiple launches and return average latency per launch.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(batch_size):
        launcher()
    end.record()
    torch.cuda.synchronize()

    elapsed_us = start.elapsed_time(end) * 1000.0
    return elapsed_us / batch_size



def capture_cuda_graph_batch(torch, launcher, batch_size=20):
    # Capture the launcher once; reuse the graph for subsequent measurements.
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        for _ in range(batch_size):
            launcher()

    torch.cuda.synchronize()

    # Warm up graph replay before collecting measurements.
    for _ in range(5):
        graph.replay()

    torch.cuda.synchronize()
    return graph


def measure_cuda_graph(torch, graph, batch_size=20):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    graph.replay()
    end.record()

    torch.cuda.synchronize()

    elapsed_us = start.elapsed_time(end) * 1000.0
    return elapsed_us / batch_size


def main():
    input_path, output_path = sys.argv[1], sys.argv[2]
    task = json.loads(Path(input_path).read_text(encoding="utf-8"))
    try:
        import torch
        if not torch.cuda.is_available():
            Path(output_path).write_text(json.dumps({
                "status": "error",
                "error_code": "CUDA_UNAVAILABLE",
                "message": "CUDA GPU is unavailable for benchmarking.",
            }), encoding="utf-8")
            return

        mod = load_module(task["kernel_path"])
        base_fn = getattr(mod, task["baseline_fn"])
        cand_fn = getattr(mod, task["candidate_fn"]) if task.get("candidate_fn") else None

        warmup = int(task["warmup_iters"])
        iters = int(task["measure_iters"])
        rows = []
        for dtype_name in task["dtypes"]:
            for shape in task["shapes"]:

                b_launch = resolve_launcher(base_fn, shape, dtype_name)

                c_launch = (
                    resolve_launcher(cand_fn, shape, dtype_name)
                    if cand_fn is not None else None
                )

                warmup_launcher(torch, b_launch, warmup)

                if c_launch is not None:
                    warmup_launcher(torch, c_launch, warmup)

                b_samples = []
                c_samples = []
                b_graph_samples = []
                c_graph_samples = []

                # Capture each launcher's graph once.
                b_graph = capture_cuda_graph_batch(torch, b_launch)

                c_graph = (
                    capture_cuda_graph_batch(torch, c_launch)
                    if c_launch is not None else None
                )

                for i in range(iters):
                    if i % 2 == 0:
                        b_samples.append(measure_batch(torch, b_launch))
                        b_graph_samples.append(
                            measure_cuda_graph(torch, b_graph)
                        )

                        if c_launch is not None:
                            c_samples.append(measure_batch(torch, c_launch))
                            c_graph_samples.append(
                                measure_cuda_graph(torch, c_graph)
                            )
                    else:
                        if c_launch is not None:
                            c_samples.append(measure_batch(torch, c_launch))
                            c_graph_samples.append(
                                measure_cuda_graph(torch, c_graph)
                            )

                        b_samples.append(measure_batch(torch, b_launch))
                        b_graph_samples.append(
                            measure_cuda_graph(torch, b_graph)
                        )

                row = {
                    "shape": shape,
                    "dtype": dtype_name,
                    "baseline_samples_us": b_samples,
                    "baseline_cuda_graph_samples_us": b_graph_samples,
                }

                if c_launch is not None:
                    row["candidate_samples_us"] = c_samples
                    row["candidate_cuda_graph_samples_us"] = c_graph_samples

                rows.append(row)


        Path(output_path).write_text(json.dumps({
            "status": "success",
            "measurement_source": "torch_cuda_events_batched_interleaved+cuda_graph_replay",
            "rows": rows,
        }), encoding="utf-8")
    except Exception as exc:
        Path(output_path).write_text(json.dumps({
            "status": "error",
            "error_code": "EXECUTION_FAILED",
            "message": traceback.format_exc(),
        }), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


def benchmark_kernel(
    request: BenchmarkRequest,
    config: ServerConfig,
    store: ProbeStore,
) -> BenchmarkResponse:
    """Run fresh, reproducible benchmarks and optionally persist to SQLite history."""
    kernel_path = validate_kernel_path(request.kernel_path, config)
    expected = [request.baseline_fn]
    if request.candidate_fn:
        expected.append(request.candidate_fn)
    validate_python_source(kernel_path, expected_symbols=expected)
    source_hash = compute_file_sha256(kernel_path)

    hw_info = detect_gpu_info(config, query_ncu_metrics=False)
    dev_dict = device_summary_dict(hw_info, request.device_id)

    if not hw_info.cuda_available:
        return BenchmarkResponse(
            status="error",
            kernel_path=str(kernel_path),
            baseline_fn=request.baseline_fn,
            candidate_fn=request.candidate_fn,
            device=dev_dict,
            source_hash=source_hash,
            error_code=ErrorCode.CUDA_UNAVAILABLE.value,
            message="CUDA GPU is not available; kernel benchmarking requires a compatible GPU.",
            hint="Call get_gpu_info to verify CUDA, PyTorch, and Triton availability.",
        )

    try:
        worker = run_worker_script(
            _BENCHMARK_WORKER_SCRIPT,
            {
                "kernel_path": str(kernel_path),
                "baseline_fn": request.baseline_fn,
                "candidate_fn": request.candidate_fn,
                "shapes": request.shapes,
                "dtypes": request.dtypes,
                "warmup_iters": request.warmup_iters,
                "measure_iters": request.measure_iters,
            },
            config=config,
            timeout_s=request.timeout_s,
            device_id=request.device_id,
            mount_paths=[kernel_path],
        )
    except KernelProbeError as exc:
        return BenchmarkResponse(
            status="error",
            kernel_path=str(kernel_path),
            baseline_fn=request.baseline_fn,
            candidate_fn=request.candidate_fn,
            device=dev_dict,
            source_hash=source_hash,
            error_code=exc.code.value,
            message=exc.message,
            hint=exc.hint,
        )

    payload = worker.payload
    if not worker.ok:
        return BenchmarkResponse(
            status="error",
            kernel_path=str(kernel_path),
            baseline_fn=request.baseline_fn,
            candidate_fn=request.candidate_fn,
            device=dev_dict,
            source_hash=source_hash,
            error_code=payload.get("error_code", ErrorCode.EXECUTION_FAILED.value),
            message=payload.get("message", "Benchmark execution failed."),
        )

    entries: list[BenchmarkEntry] = []
    for row in payload.get("rows", []):
        b_samples = [float(x) for x in row["baseline_samples_us"]]
        b_stats = compute_latency_stats(b_samples)
        b_graph_samples = [
          float(x)
          for x in row.get("baseline_cuda_graph_samples_us", [])
        ]
        b_graph_stats = (
        compute_latency_stats(b_graph_samples)
        if b_graph_samples else None
      )

        c_samples = row.get("candidate_samples_us")
        if c_samples is not None:
            c_float = [float(x) for x in c_samples]
            c_stats = compute_latency_stats(c_float)
            c_graph_samples = [
                float(x)
                for x in row.get("candidate_cuda_graph_samples_us", [])
            ]
            c_graph_stats = (
                compute_latency_stats(c_graph_samples)
                if c_graph_samples else None
            )
            comp = compare_sample_distributions(
                b_stats,
                c_stats,
                baseline_samples=b_samples,
                candidate_samples=c_float,
            )
            graph_comp = (
                compare_sample_distributions(
                    b_graph_stats,
                    c_graph_stats,
                    baseline_samples=b_graph_samples,
                    candidate_samples=c_graph_samples,
                )
                if b_graph_stats and c_graph_stats
                else {}
            )
            entries.append(
                BenchmarkEntry(
                    shape=row["shape"],
                    dtype=row["dtype"],
                    baseline=b_stats,
                    candidate=c_stats,
                    baseline_cuda_graph=b_graph_stats,
                    candidate_cuda_graph=c_graph_stats,
                    cuda_graph_delta_us=(
                        round(c_graph_stats.median - b_graph_stats.median, 4)
                        if b_graph_stats and c_graph_stats else None
                    ),
                    cuda_graph_percent_change=(
                        round(
                            (c_graph_stats.median / b_graph_stats.median - 1) * 100,
                            2,
                        )
                        if b_graph_stats and c_graph_stats and b_graph_stats.median > 0
                        else None
                    ),
                    cuda_graph_statistically_meaningful=graph_comp.get(
                        "statistically_meaningful", False
                    ),
                    cuda_graph_assessment=graph_comp.get(
                        "assessment", "insufficient_samples"
                    ),
                    cuda_graph_p_value=graph_comp.get("p_value"),
                    cuda_graph_confidence_interval_low_us=graph_comp.get(
                        "confidence_interval_low_us"
                    ),
                    cuda_graph_confidence_interval_high_us=graph_comp.get(
                        "confidence_interval_high_us"
                    ),
                    **comp,
                )
            )
        else:
            entries.append(
                BenchmarkEntry(
                    shape=row["shape"],
                    dtype=row["dtype"],
                    baseline=b_stats,
                    baseline_cuda_graph=b_graph_stats,
                    variability_cv_baseline=(
                        round(b_stats.std / b_stats.mean, 4)
                        if b_stats.std is not None and b_stats.mean and b_stats.mean > 0
                        else None
                    ),
                )
            )

    cfg_dict = {
        "shapes": request.shapes,
        "dtypes": request.dtypes,
        "warmup_iters": request.warmup_iters,
        "measure_iters": request.measure_iters,
        "device_id": request.device_id,
    }

    run_id: int | None = None
    notes = ["Fresh measurements executed (cached benchmark timings are never reused)."]
    if request.record_history and entries:
        overall_median = float(
            np.median(
                [
                    (e.candidate.median if e.candidate else e.baseline.median)
                    for e in entries
                ]
            )
        )
        run_id = store.record_benchmark(
            kernel_name=request.candidate_fn or request.baseline_fn,
            kernel_path=str(kernel_path),
            label=request.label,
            source_hash=source_hash,
            device=dev_dict,
            compiler={
                "triton_version": hw_info.triton_version,
                "cuda_version": hw_info.cuda_runtime_version,
                "pytorch_version": hw_info.pytorch_version,
            },
            config=cfg_dict,
            measurement_source=str(payload.get("measurement_source", "torch_cuda_events")),
            median_latency_us=round(overall_median, 4),
            entries=[e.model_dump() for e in entries],
        )
        notes.append(f"Recorded benchmark run_id={run_id} in SQLite history.")

    return BenchmarkResponse(
        status="success",
        kernel_path=str(kernel_path),
        baseline_fn=request.baseline_fn,
        candidate_fn=request.candidate_fn,
        measurement_source=str(payload.get("measurement_source", "torch_cuda_events")),
        device=dev_dict,
        source_hash=source_hash,
        config=cfg_dict,
        entries=entries,
        run_id=run_id,
        notes=notes,
    )


def compare_kernel_versions(
    request: CompareVersionsRequest,
    store: ProbeStore,
) -> CompareVersionsResponse:
    """Compare two recorded benchmark history runs for latency, compiler, and parity regressions."""
    baseline: dict[str, Any] | None = None
    candidate: dict[str, Any] | None = None

    if request.baseline_run_id is not None and request.candidate_run_id is not None:
        baseline = store.get_benchmark(request.baseline_run_id)
        candidate = store.get_benchmark(request.candidate_run_id)
    else:
        recent = store.list_benchmarks(kernel_name=request.kernel_name, limit=2)
        if len(recent) >= 2:
            candidate, baseline = recent[0], recent[1]
        elif len(recent) == 1:
            return CompareVersionsResponse(
                status="error",
                error_code=ErrorCode.INVALID_INPUT.value,
                message="Only one benchmark run found; at least two runs are required for comparison.",
            )

    if baseline is None or candidate is None:
        return CompareVersionsResponse(
            status="error",
            error_code=ErrorCode.INVALID_INPUT.value,
            message="Requested benchmark run(s) were not found in SQLite history.",
        )

    warnings: list[str] = []
    hw_match = baseline.get("hardware_fingerprint") == candidate.get("hardware_fingerprint")
    if not hw_match:
        warnings.append(
            "Hardware fingerprints differ between baseline and candidate runs; latency comparisons may not be apples-to-apples."
        )
    if baseline.get("measurement_source") != candidate.get("measurement_source"):
        warnings.append(
            f"Measurement sources differ ({baseline.get('measurement_source')} vs {candidate.get('measurement_source')})."
        )

    regressions: list[RegressionItem] = []
    improvements: list[RegressionItem] = []

    # 1. Overall median latency comparison
    b_lat = baseline.get("median_latency_us")
    c_lat = candidate.get("median_latency_us")
    if isinstance(b_lat, (int, float)) and isinstance(c_lat, (int, float)) and b_lat > 0:
        pct = round(((c_lat - b_lat) / b_lat) * 100.0, 2)
        delta = round(c_lat - b_lat, 4)
        if pct > request.latency_regression_threshold_pct:
            regressions.append(
                RegressionItem(
                    metric="median_latency_us",
                    baseline_value=b_lat,
                    candidate_value=c_lat,
                    delta=delta,
                    percent_change=pct,
                    classification="regression",
                    detail=f"Slowdown of {pct}% exceeds threshold ({request.latency_regression_threshold_pct}%).",
                )
            )
        elif pct < -request.latency_regression_threshold_pct:
            improvements.append(
                RegressionItem(
                    metric="median_latency_us",
                    baseline_value=b_lat,
                    candidate_value=c_lat,
                    delta=delta,
                    percent_change=pct,
                    classification="improvement",
                    detail=f"Speedup: latency reduced by {abs(pct)}%.",
                )
            )

    # 2. Compiler metadata comparisons (registers, spills, shared memory)
    b_meta = baseline.get("metadata") or {}
    c_meta = candidate.get("metadata") or {}
    for field, label in (
        ("registers_per_thread", "Registers per thread"),
        ("spill_stores", "Register spill stores"),
        ("spill_loads", "Register spill loads"),
        ("shared_memory_bytes", "Shared memory bytes"),
    ):
        bv = b_meta.get(field)
        cv = c_meta.get(field)
        if isinstance(bv, (int, float)) and isinstance(cv, (int, float)) and bv != cv:
            delta = cv - bv
            pct = round((delta / bv) * 100.0, 2) if bv > 0 else None
            item = RegressionItem(
                metric=field,
                baseline_value=bv,
                candidate_value=cv,
                delta=delta,
                percent_change=pct,
                classification="regression" if delta > 0 else "improvement",
                detail=f"{label} changed from {bv} to {cv}.",
            )
            if delta > 0:
                regressions.append(item)
            else:
                improvements.append(item)

    # 3. Compilation config changes
    for cfg_key in ("num_warps", "num_stages"):
        if b_meta.get(cfg_key) != c_meta.get(cfg_key) and (
            b_meta.get(cfg_key) is not None or c_meta.get(cfg_key) is not None
        ):
            warnings.append(
                f"Compilation setting '{cfg_key}' changed: {b_meta.get(cfg_key)} -> {c_meta.get(cfg_key)}."
            )

    # 4. Numerical accuracy regressions
    b_parity = baseline.get("parity") or {}
    c_parity = candidate.get("parity") or {}
    b_err = b_parity.get("max_abs_err")
    c_err = c_parity.get("max_abs_err")
    if isinstance(b_err, (int, float)) and isinstance(c_err, (int, float)):
        delta = c_err - b_err
        if delta > request.parity_regression_tolerance:
            regressions.append(
                RegressionItem(
                    metric="max_abs_err",
                    baseline_value=b_err,
                    candidate_value=c_err,
                    delta=round(delta, 8),
                    classification="regression",
                    detail="Numerical max_abs_err increased beyond tolerance.",
                )
            )
        elif delta < -request.parity_regression_tolerance:
            improvements.append(
                RegressionItem(
                    metric="max_abs_err",
                    baseline_value=b_err,
                    candidate_value=c_err,
                    delta=round(delta, 8),
                    classification="improvement",
                    detail="Numerical max_abs_err decreased.",
                )
            )
    if b_parity.get("overall_pass") is True and c_parity.get("overall_pass") is False:
        regressions.append(
            RegressionItem(
                metric="parity_overall_pass",
                baseline_value=True,
                candidate_value=False,
                classification="regression",
                detail="Candidate failed numerical parity whereas baseline passed.",
            )
        )

    def _brief(run: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": run.get("id"),
            "kernel_name": run.get("kernel_name"),
            "label": run.get("label"),
            "source_hash": run.get("source_hash"),
            "hardware_fingerprint": run.get("hardware_fingerprint"),
            "measurement_source": run.get("measurement_source"),
            "median_latency_us": run.get("median_latency_us"),
            "compiler": run.get("compiler"),
            "created_at": run.get("created_at"),
        }

    return CompareVersionsResponse(
        status="success",
        baseline_run=_brief(baseline),
        candidate_run=_brief(candidate),
        hardware_match=hw_match,
        has_regressions=bool(regressions),
        regressions=regressions,
        improvements=improvements,
        warnings=warnings,
    )
