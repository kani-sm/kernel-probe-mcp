"""FastMCP server exposing all 7 kernel-probe-mcp tools over stdio.

Transport notes:
- Uses official MCP Python SDK v1.x (``mcp.server.fastmcp.FastMCP``).
- Diagnostic logs are sent strictly to stderr; stdout is reserved exclusively
  for MCP protocol frames.
- Starts cleanly even when CUDA, PyTorch, Triton, or Nsight Compute are absent.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field, ValidationError

from . import benchmark as benchmark_mod
from . import hardware as hardware_mod
from . import ir_inspector as ir_mod
from . import optimizer as optimizer_mod
from . import parity as parity_mod
from . import profiler as profiler_mod
from .cache import HardwareCache, ProbeStore
from .config import ServerConfig
from .diagnostics import ErrorCode, KernelProbeError, configure_logging, get_logger
from .models import (
    AnalyzePerformanceRequest,
    AnalyzePerformanceResponse,
    BenchmarkRequest,
    BenchmarkResponse,
    CompareVersionsRequest,
    CompareVersionsResponse,
    DTypeName,
    GPUInfoResponse,
    InspectIRRequest,
    InspectIRResponse,
    IRStage,
    ParityRequest,
    ParityResponse,
    ProfileKernelRequest,
    ProfileKernelResponse,
    ProfilingBackend,
)

# Enforce stderr-only logging before creating the FastMCP server.
_config = ServerConfig.from_env()
configure_logging(_config.log_level)
logger = get_logger("server")


class ServerState:
    """Mutable runtime container holding config, SQLite store, and hardware cache."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.store = ProbeStore.from_config(config)
        self.hardware_cache = HardwareCache(ttl_seconds=30.0)


def create_server(config: ServerConfig | None = None) -> FastMCP:
    """Construct and register all 7 MCP tools on a FastMCP instance."""
    cfg = config or ServerConfig.from_env()
    configure_logging(cfg.log_level)
    state = ServerState(cfg)

    mcp = FastMCP(
        name="kernel-probe-mcp",
        instructions=(
            "GPU kernel engineering MCP server for Triton/CUDA kernels. "
            "Follow the evidence-based loop: get_gpu_info -> inspect_triton_ir -> "
            "check_numerical_parity -> profile_kernel -> analyze_kernel_performance -> "
            "benchmark_kernel -> compare_kernel_versions. Never fabricate hardware metrics."
        ),
    )

    def _bound_response(model_dump: dict[str, Any]) -> dict[str, Any]:
        """Guard against unexpectedly large JSON payloads."""
        raw = json.dumps(model_dump, default=str)
        if len(raw.encode("utf-8")) <= state.config.max_output_bytes:
            return model_dump
        logger.warning(
            "Tool response exceeded max_output_bytes (%d > %d); compacting.",
            len(raw.encode("utf-8")),
            state.config.max_output_bytes,
        )
        compacted = dict(model_dump)
        compacted["truncated_output"] = True
        return compacted

    @mcp.tool()
    async def inspect_triton_ir(
        kernel_path: Annotated[
            str, Field(description="Path to a .py file inside an allowed workspace.")
        ],
        kernel_name: Annotated[
            str, Field(description="Name of the @triton.jit kernel function.")
        ],
        wrapper_name: Annotated[
            str | None,
            Field(description="Optional helper returning a compilation spec dict."),
        ] = None,
        sample_args: Annotated[
            dict[str, Any] | None,
            Field(
                description=(
                    "Structured compilation spec: {'signature': {...}, 'constexprs': {...}, "
                    "'shapes': {...}, 'strides': {...}, 'dtypes': {...}, 'num_warps': 4, 'num_stages': 2}."
                )
            ),
        ] = None,
        stages: Annotated[
            list[IRStage],
            Field(description="IR/assembly stages to extract: ttir, ttgir, llir, ptx, sass."),
        ] = ["ttir", "ttgir", "ptx"],  # noqa: B006
        diff_against_previous: Annotated[
            bool, Field(description="Diff against the most recent cached compilation.")
        ] = True,
        max_lines_per_stage: Annotated[
            int, Field(ge=1, le=5000, description="Max IR lines returned per stage.")
        ] = 200,
        device_id: Annotated[int, Field(ge=0, description="Target CUDA device index.")] = 0,
        timeout_s: Annotated[
            int, Field(ge=1, le=300, description="Compilation timeout in seconds.")
        ] = 30,
    ) -> dict[str, Any]:
        """Compile a Triton kernel and extract compiler IR (TTIR/TTGIR/LLIR/PTX/SASS), metadata, heuristic structural analysis, and diffs against previous cached compilations."""
        try:
            req = InspectIRRequest(
                kernel_path=kernel_path,
                kernel_name=kernel_name,
                wrapper_name=wrapper_name,
                sample_args=sample_args,
                stages=stages,
                diff_against_previous=diff_against_previous,
                max_lines_per_stage=max_lines_per_stage,
                device_id=device_id,
                timeout_s=timeout_s,
            )
            res = await asyncio.to_thread(
                ir_mod.inspect_triton_ir, req, state.config, state.store
            )
            return _bound_response(res.model_dump(mode="json"))
        except ValidationError as exc:
            return InspectIRResponse(
                status="error",
                kernel=kernel_name,
                error_code=ErrorCode.INVALID_INPUT.value,
                message=str(exc),
            ).model_dump(mode="json")
        except KernelProbeError as exc:
            return InspectIRResponse(
                status="error",
                kernel=kernel_name,
                error_code=exc.code.value,
                message=exc.message,
                hint=exc.hint,
            ).model_dump(mode="json")
        except Exception as exc:
            logger.exception("Unexpected error in inspect_triton_ir")
            return InspectIRResponse(
                status="error",
                kernel=kernel_name,
                error_code=ErrorCode.INTERNAL_ERROR.value,
                message=str(exc),
            ).model_dump(mode="json")

    @mcp.tool()
    async def profile_kernel(
        kernel_path: Annotated[
            str, Field(description="Path to a .py file inside an allowed workspace.")
        ],
        kernel_name: Annotated[str, Field(description="Name of the GPU kernel.")],
        launcher_fn: Annotated[
            str, Field(description="Zero-arg callable in kernel_path launching the kernel once.")
        ],
        backend: Annotated[
            ProfilingBackend,
            Field(description="Profiling backend: 'auto' (ncu with torch fallback), 'ncu', or 'torch'."),
        ] = "auto",
        warmup_iters: Annotated[int, Field(ge=0, le=500)] = 10,
        profile_iters: Annotated[int, Field(ge=1, le=5000)] = 50,
        device_id: Annotated[int, Field(ge=0)] = 0,
        flops_per_call: Annotated[float | None, Field(gt=0)] = None,
        bytes_per_call: Annotated[float | None, Field(gt=0)] = None,
        timeout_s: Annotated[int, Field(ge=1, le=600)] = 60,
    ) -> dict[str, Any]:
        """Profile a GPU kernel using Nsight Compute (dynamic hardware counters) or PyTorch CUDA-event fallback timing. Clearly distinguishes measured hardware counters from estimates."""
        try:
            req = ProfileKernelRequest(
                kernel_path=kernel_path,
                kernel_name=kernel_name,
                launcher_fn=launcher_fn,
                backend=backend,
                warmup_iters=warmup_iters,
                profile_iters=profile_iters,
                device_id=device_id,
                flops_per_call=flops_per_call,
                bytes_per_call=bytes_per_call,
                timeout_s=timeout_s,
            )
            res = await asyncio.to_thread(profiler_mod.profile_kernel, req, state.config)
            return _bound_response(res.model_dump(mode="json"))
        except ValidationError as exc:
            return ProfileKernelResponse(
                status="error",
                kernel=kernel_name,
                error_code=ErrorCode.INVALID_INPUT.value,
                message=str(exc),
            ).model_dump(mode="json")
        except KernelProbeError as exc:
            return ProfileKernelResponse(
                status="error",
                kernel=kernel_name,
                error_code=exc.code.value,
                message=exc.message,
                hint=exc.hint,
            ).model_dump(mode="json")
        except Exception as exc:
            logger.exception("Unexpected error in profile_kernel")
            return ProfileKernelResponse(
                status="error",
                kernel=kernel_name,
                error_code=ErrorCode.INTERNAL_ERROR.value,
                message=str(exc),
            ).model_dump(mode="json")

    @mcp.tool()
    async def check_numerical_parity(
        kernel_path: Annotated[
            str, Field(description="Path to a .py file inside an allowed workspace.")
        ],
        triton_fn: Annotated[str, Field(description="Candidate Triton function name.")],
        reference_fn: Annotated[str, Field(description="PyTorch reference function name.")],
        dtypes: Annotated[list[DTypeName], Field(description="Dtypes to verify.")] = [  # noqa: B006
            "float16",
            "float32",
        ],
        rtol: Annotated[float, Field(ge=0.0, le=1.0)] = 1e-3,
        atol: Annotated[float, Field(ge=0.0, le=1.0)] = 1e-3,
        custom_shapes: Annotated[
            list[list[int]] | None, Field(description="Optional explicit shapes to test.")
        ] = None,
        test_edge_cases: Annotated[
            bool, Field(description="Include prime, odd, non-contiguous, zero-size, extreme, and NaN/Inf cases.")
        ] = True,
        seed: Annotated[int, Field(ge=0)] = 0,
        max_failures: Annotated[int, Field(ge=1, le=100)] = 10,
        device_id: Annotated[int, Field(ge=0)] = 0,
        timeout_s: Annotated[int, Field(ge=1, le=600)] = 60,
    ) -> dict[str, Any]:
        """Verify numerical parity of a Triton kernel against a PyTorch reference across normal and adversarial edge cases using deterministic seeds."""
        try:
            req = ParityRequest(
                kernel_path=kernel_path,
                triton_fn=triton_fn,
                reference_fn=reference_fn,
                dtypes=dtypes,
                rtol=rtol,
                atol=atol,
                custom_shapes=custom_shapes,
                test_edge_cases=test_edge_cases,
                seed=seed,
                max_failures=max_failures,
                device_id=device_id,
                timeout_s=timeout_s,
            )
            res = await asyncio.to_thread(
                parity_mod.check_numerical_parity, req, state.config
            )
            return _bound_response(res.model_dump(mode="json"))
        except ValidationError as exc:
            return ParityResponse(
                status="error",
                error_code=ErrorCode.INVALID_INPUT.value,
                message=str(exc),
            ).model_dump(mode="json")
        except KernelProbeError as exc:
            return ParityResponse(
                status="error",
                error_code=exc.code.value,
                message=exc.message,
                hint=exc.hint,
            ).model_dump(mode="json")
        except Exception as exc:
            logger.exception("Unexpected error in check_numerical_parity")
            return ParityResponse(
                status="error",
                error_code=ErrorCode.INTERNAL_ERROR.value,
                message=str(exc),
            ).model_dump(mode="json")

    @mcp.tool()
    async def get_gpu_info(
        refresh: Annotated[
            bool, Field(description="Bypass short-TTL hardware fingerprint cache.")
        ] = False,
    ) -> dict[str, Any]:
        """Return a structured hardware and toolchain fingerprint (GPU model, CC, SMs, memory, datasheet theoretical specs, CUDA/PyTorch/Triton versions, Nsight Compute availability and supported metrics)."""
        try:
            if not refresh:
                cached = state.hardware_cache.get()
                if cached is not None:
                    return cached
            info = await asyncio.to_thread(hardware_mod.detect_gpu_info, state.config)
            dumped = info.model_dump(mode="json")
            state.hardware_cache.set(dumped)
            return dumped
        except Exception as exc:
            logger.exception("Unexpected error in get_gpu_info")
            return GPUInfoResponse(
                status="error",
                error_code=ErrorCode.INTERNAL_ERROR.value,
                message=str(exc),
            ).model_dump(mode="json")

    @mcp.tool()
    async def analyze_kernel_performance(
        profile_result: Annotated[
            dict[str, Any], Field(description="Structured output from profile_kernel.")
        ],
        ir_result: Annotated[
            dict[str, Any] | None,
            Field(description="Optional structured output from inspect_triton_ir."),
        ] = None,
        kernel_characteristics: Annotated[
            dict[str, Any] | None,
            Field(description="Optional hints such as {'op_type': 'matmul'}."),
        ] = None,
    ) -> dict[str, Any]:
        """Analyze profiling measurements and optional IR metadata to produce evidence-based bottleneck diagnoses and testable optimization hypotheses."""
        try:
            req = AnalyzePerformanceRequest(
                profile_result=profile_result,
                ir_result=ir_result,
                kernel_characteristics=kernel_characteristics,
            )
            res = optimizer_mod.analyze_kernel_performance(req)
            return _bound_response(res.model_dump(mode="json"))
        except ValidationError as exc:
            return AnalyzePerformanceResponse(
                status="error",
                primary_bottleneck="insufficient_data",
                confidence="insufficient_data",
                missing_evidence=[str(exc)],
            ).model_dump(mode="json")

    @mcp.tool()
    async def benchmark_kernel(
        kernel_path: Annotated[
            str, Field(description="Path to a .py file inside an allowed workspace.")
        ],
        baseline_fn: Annotated[str, Field(description="Baseline launcher function name.")],
        candidate_fn: Annotated[
            str | None, Field(description="Optional candidate launcher function name.")
        ] = None,
        shapes: Annotated[
            list[list[int]], Field(description="Shapes to benchmark.")
        ] = [[1024], [1048576]],  # noqa: B006
        dtypes: Annotated[
            list[DTypeName], Field(description="Dtypes to benchmark.")
        ] = ["float16", "float32"],  # noqa: B006
        warmup_iters: Annotated[int, Field(ge=0, le=500)] = 10,
        measure_iters: Annotated[int, Field(ge=5, le=5000)] = 50,
        device_id: Annotated[int, Field(ge=0)] = 0,
        record_history: Annotated[bool, Field(description="Persist run in SQLite history.")] = True,
        label: Annotated[str | None, Field(description="Optional version/experiment label.")] = None,
        timeout_s: Annotated[int, Field(ge=1, le=600)] = 120,
    ) -> dict[str, Any]:
        """Run fresh, reproducible benchmarks comparing baseline and optional candidate kernels across shapes and dtypes, with conservative statistical significance checks and optional SQLite history persistence."""
        try:
            req = BenchmarkRequest(
                kernel_path=kernel_path,
                baseline_fn=baseline_fn,
                candidate_fn=candidate_fn,
                shapes=shapes,
                dtypes=dtypes,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                device_id=device_id,
                record_history=record_history,
                label=label,
                timeout_s=timeout_s,
            )
            res = await asyncio.to_thread(
                benchmark_mod.benchmark_kernel, req, state.config, state.store
            )
            return _bound_response(res.model_dump(mode="json"))
        except ValidationError as exc:
            return BenchmarkResponse(
                status="error",
                kernel_path=kernel_path,
                baseline_fn=baseline_fn,
                candidate_fn=candidate_fn,
                error_code=ErrorCode.INVALID_INPUT.value,
                message=str(exc),
            ).model_dump(mode="json")
        except KernelProbeError as exc:
            return BenchmarkResponse(
                status="error",
                kernel_path=kernel_path,
                baseline_fn=baseline_fn,
                candidate_fn=candidate_fn,
                error_code=exc.code.value,
                message=exc.message,
                hint=exc.hint,
            ).model_dump(mode="json")
        except Exception as exc:
            logger.exception("Unexpected error in benchmark_kernel")
            return BenchmarkResponse(
                status="error",
                kernel_path=kernel_path,
                baseline_fn=baseline_fn,
                candidate_fn=candidate_fn,
                error_code=ErrorCode.INTERNAL_ERROR.value,
                message=str(exc),
            ).model_dump(mode="json")

    @mcp.tool()
    async def compare_kernel_versions(
        baseline_run_id: Annotated[
            int | None, Field(ge=1, description="Explicit baseline run ID from SQLite history.")
        ] = None,
        candidate_run_id: Annotated[
            int | None, Field(ge=1, description="Explicit candidate run ID from SQLite history.")
        ] = None,
        kernel_name: Annotated[
            str | None,
            Field(description="If run IDs are omitted, compare the two latest runs matching this kernel name."),
        ] = None,
        latency_regression_threshold_pct: Annotated[
            float, Field(ge=0.0, le=100.0, description="Slowdown percentage flagged as a regression.")
        ] = 5.0,
        parity_regression_tolerance: Annotated[
            float, Field(ge=0.0, description="Absolute error increase flagged as an accuracy regression.")
        ] = 1e-6,
    ) -> dict[str, Any]:
        """Compare two recorded benchmark history runs to detect latency regressions, register/spill/shared-memory increases, compiler config changes, and numerical accuracy regressions."""
        try:
            req = CompareVersionsRequest(
                baseline_run_id=baseline_run_id,
                candidate_run_id=candidate_run_id,
                kernel_name=kernel_name,
                latency_regression_threshold_pct=latency_regression_threshold_pct,
                parity_regression_tolerance=parity_regression_tolerance,
            )
            res = benchmark_mod.compare_kernel_versions(req, state.store)
            return _bound_response(res.model_dump(mode="json"))
        except ValidationError as exc:
            return CompareVersionsResponse(
                status="error",
                error_code=ErrorCode.INVALID_INPUT.value,
                message=str(exc),
            ).model_dump(mode="json")

    return mcp


def main() -> None:
    """Entry point for ``kernel-probe-mcp`` console script (stdio transport)."""
    mcp = create_server()
    logger.info("Starting kernel-probe-mcp over stdio transport")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
