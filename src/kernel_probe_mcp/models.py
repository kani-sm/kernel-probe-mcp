"""Pydantic v2 input/output schemas for all kernel-probe-mcp tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

IRStage = Literal["ttir", "ttgir", "llir", "ptx", "sass"]
ProfilingBackend = Literal["auto", "ncu", "torch"]
DTypeName = Literal["float16", "bfloat16", "float32"]
ConfidenceLevel = Literal["high", "medium", "low", "insufficient_data"]
StatusLiteral = Literal["success", "partial", "error"]


# ---------------------------------------------------------------------------
# Tool 1: inspect_triton_ir
# ---------------------------------------------------------------------------


class InspectIRRequest(BaseModel):
    """Input schema for ``inspect_triton_ir``."""

    model_config = ConfigDict(extra="forbid")
    kernel_path: str = Field(
        ...,
        min_length=1,
        description="Path to a Python file inside an allowed workspace containing the Triton kernel.",
    )
    kernel_name: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Name of the @triton.jit kernel function to compile and inspect.",
    )
    wrapper_name: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Optional helper function returning a compilation spec dict (signature, constexprs, etc.).",
    )
    sample_args: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Structured compilation specification, e.g. "
            "{'signature': {'x_ptr': '*fp32', 'n_elements': 'i32'}, "
            "'constexprs': {'BLOCK_SIZE': 1024}, 'shapes': {'x_ptr': [1024]}, "
            "'strides': {'x_ptr': [1]}, 'num_warps': 4, 'num_stages': 2}."
        ),
    )
    stages: list[IRStage] = Field(
        default_factory=lambda: ["ttir", "ttgir", "ptx"],
        min_length=1,
        description="IR/assembly stages to extract.",
    )
    diff_against_previous: bool = Field(
        default=True,
        description="Compare against the most recent cached compilation of the same kernel name.",
    )
    max_lines_per_stage: int = Field(
        default=200,
        ge=1,
        le=5000,
        description="Maximum number of lines returned per IR stage.",
    )
    device_id: int = Field(default=0, ge=0, description="Target CUDA device index.")
    timeout_s: int = Field(default=30, ge=1, le=300, description="Compilation timeout in seconds.")

    @field_validator("stages")
    @classmethod
    def deduplicate_stages(cls, value: list[IRStage]) -> list[IRStage]:
        return list(dict.fromkeys(value))


class IRRepresentation(BaseModel):
    """Single extracted compiler intermediate representation."""

    available: bool
    line_count: int = 0
    truncated: bool = False
    content: str | None = None
    unavailable_reason: str | None = None


class StructuralSummary(BaseModel):
    """Heuristic structural analysis of available IR/assembly stages."""

    analysis_method: Literal["heuristic_text_scan"] = "heuristic_text_scan"
    stages_analyzed: list[str] = Field(default_factory=list)
    loads: int = 0
    stores: int = 0
    global_memory_ops: int = 0
    shared_memory_ops: int = 0
    tensor_core_ops: int = 0
    fma_ops: int = 0
    reduction_ops: int = 0
    sync_ops: int = 0
    branch_ops: int = 0
    control_flow_blocks: int = 0
    convert_layout_ops: int = 0
    local_memory_ops: int = 0
    per_stage: dict[str, dict[str, int]] = Field(default_factory=dict)
    notes: list[str] = Field(
        default_factory=lambda: [
            "Counts are produced by regex/heuristic text scanning and do not represent full semantic CFG/DFG analysis."
        ]
    )


class CompilationMetadata(BaseModel):
    """Metadata emitted by Triton compilation."""

    kernel_name: str
    gpu_architecture: str | None = None
    signature: dict[str, str] = Field(default_factory=dict)
    dtypes: dict[str, str] = Field(default_factory=dict)
    shapes: dict[str, list[int]] = Field(default_factory=dict)
    strides: dict[str, list[int]] = Field(default_factory=dict)
    constexprs: dict[str, Any] = Field(default_factory=dict)
    num_warps: int | None = None
    num_stages: int | None = None
    num_ctas: int | None = None
    registers_per_thread: int | None = None
    spill_stores: int | None = None
    spill_loads: int | None = None
    shared_memory_bytes: int | None = None
    compiler_version: str | None = None
    cuda_version: str | None = None
    compilation_duration_s: float | None = None
    source_hash: str | None = None
    cache_key: str | None = None
    cache_hit: bool = False


class IRDiffSummary(BaseModel):
    """Diff comparing current compilation against a previous cached compilation."""

    previous_cache_key: str
    previous_source_hash: str | None = None
    metadata_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    instruction_count_deltas: dict[str, int] = Field(default_factory=dict)
    unified_diffs: dict[str, str] = Field(default_factory=dict)
    truncated_stages: list[str] = Field(default_factory=list)


class InspectIRResponse(BaseModel):
    """Output schema for ``inspect_triton_ir``."""

    status: StatusLiteral = "success"
    kernel: str
    device: dict[str, Any] = Field(default_factory=dict)
    compiler: dict[str, Any] = Field(default_factory=dict)
    representations: dict[str, IRRepresentation] = Field(default_factory=dict)
    metadata: CompilationMetadata | None = None
    structural_summary: StructuralSummary | None = None
    diff: IRDiffSummary | None = None
    error_code: str | None = None
    message: str | None = None
    hint: str | None = None


# ---------------------------------------------------------------------------
# Tool 2: profile_kernel
# ---------------------------------------------------------------------------


class ProfileKernelRequest(BaseModel):
    """Input schema for ``profile_kernel``."""

    model_config = ConfigDict(extra="forbid")

    kernel_path: str = Field(..., min_length=1, description="Path to the kernel module.")
    kernel_name: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Name of the GPU kernel.",
    )
    launcher_fn: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Zero-argument callable in kernel_path that executes one kernel launch.",
    )
    backend: ProfilingBackend = Field(
        default="auto",
        description="Profiling backend: 'auto' tries Nsight Compute first, then falls back to PyTorch CUDA events.",
    )
    warmup_iters: int = Field(default=10, ge=0, le=500, description="Warmup iterations before timing.")
    profile_iters: int = Field(default=50, ge=1, le=5000, description="Timed measurement iterations.")
    device_id: int = Field(default=0, ge=0, description="Target CUDA device index.")
    flops_per_call: float | None = Field(
        default=None, gt=0, description="Optional analytical FLOPs per kernel launch."
    )
    bytes_per_call: float | None = Field(
        default=None, gt=0, description="Optional analytical global memory bytes moved per launch."
    )
    timeout_s: int = Field(default=60, ge=1, le=600, description="Profiling timeout in seconds.")


class LatencyStats(BaseModel):
    """Latency summary statistics in microseconds."""

    median: float
    minimum: float
    maximum: float
    mean: float | None = None
    std: float | None = None
    p25: float | None = None
    p75: float | None = None
    p95: float | None = None
    p99: float | None = None
    samples: int = 0
    unit: Literal["us"] = "us"


class BandwidthStats(BaseModel):
    """Achieved and theoretical-comparison bandwidth stats (never fabricated)."""

    achieved_gbps: float | None = None
    theoretical_peak_gbps: float | None = None
    peak_percentage: float | None = None
    source: Literal["ncu_dram_counter", "analytical_bytes_over_latency", "unavailable"] = (
        "unavailable"
    )
    note: str | None = None


class RooflineStats(BaseModel):
    """Analytical roofline comparison (computed only when FLOPs and bytes are supplied)."""

    arithmetic_intensity_flop_per_byte: float | None = None
    achieved_tflops: float | None = None
    theoretical_peak_tflops_fp16: float | None = None
    ridge_point_flop_per_byte: float | None = None
    bound_estimate: Literal["memory_bound", "compute_bound", "insufficient_data"] = (
        "insufficient_data"
    )
    is_estimate: bool = True


class BottleneckFinding(BaseModel):
    """Single evidence-backed bottleneck diagnosis."""

    category: str
    severity: Literal["high", "medium", "low", "info"] = "medium"
    confidence: ConfidenceLevel = "insufficient_data"
    evidence: dict[str, Any] = Field(default_factory=dict)
    likely_cause: str = ""
    recommended_experiments: list[str] = Field(default_factory=list)
    expected_tradeoffs: list[str] = Field(default_factory=list)


class ProfileKernelResponse(BaseModel):
    """Output schema for ``profile_kernel``."""

    status: StatusLiteral = "success"
    kernel: str
    measurement_source: Literal["ncu", "torch_cuda_events", "triton_do_bench", "unavailable"] = (
        "unavailable"
    )
    available_metrics: list[str] = Field(default_factory=list)
    unavailable_metrics: list[str] = Field(default_factory=list)
    latency_us: LatencyStats | None = None
    bandwidth: BandwidthStats | None = None
    roofline: RooflineStats | None = None
    hardware_metrics: dict[str, Any] = Field(default_factory=dict)
    kernel_metadata: dict[str, Any] = Field(default_factory=dict)
    actionable_bottlenecks: list[BottleneckFinding] = Field(default_factory=list)
    measurement_confidence: ConfidenceLevel = "insufficient_data"
    fallback_reason: str | None = None
    device: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    message: str | None = None
    hint: str | None = None


# ---------------------------------------------------------------------------
# Tool 3: check_numerical_parity
# ---------------------------------------------------------------------------


class ParityRequest(BaseModel):
    """Input schema for ``check_numerical_parity``."""

    model_config = ConfigDict(extra="forbid")

    kernel_path: str = Field(..., min_length=1, description="Path to the kernel module.")
    triton_fn: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Name of the candidate Triton function.",
    )
    reference_fn: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Name of the PyTorch reference function.",
    )
    dtypes: list[DTypeName] = Field(
        default_factory=lambda: ["float16", "float32"],
        min_length=1,
        description="Floating-point dtypes to test.",
    )
    rtol: float = Field(default=1e-3, ge=0.0, le=1.0, description="Relative tolerance.")
    atol: float = Field(default=1e-3, ge=0.0, le=1.0, description="Absolute tolerance.")
    custom_shapes: list[list[int]] | None = Field(
        default=None,
        description="Optional explicit tensor shapes to test.",
    )
    test_edge_cases: bool = Field(
        default=True,
        description="Include prime, odd, boundary, non-contiguous, zero-size, extreme, and NaN/Inf cases.",
    )
    seed: int = Field(default=0, ge=0, description="Deterministic RNG seed.")
    max_failures: int = Field(
        default=10, ge=1, le=100, description="Stop recording detailed failures after this count."
    )
    device_id: int = Field(default=0, ge=0, description="Target CUDA device index.")
    timeout_s: int = Field(default=60, ge=1, le=600, description="Execution timeout in seconds.")

    @field_validator("custom_shapes")
    @classmethod
    def validate_shapes(cls, value: list[list[int]] | None) -> list[list[int]] | None:
        if value is None:
            return None
        for shape in value:
            if not shape:
                raise ValueError("Each custom shape must have at least one dimension.")
            if any(dim < 0 for dim in shape):
                raise ValueError("Shape dimensions must be non-negative.")
        return value


class ParityCaseResult(BaseModel):
    """Per-case numerical parity result."""

    case_name: str
    shape: list[int]
    dtype: str
    stride: list[int] = Field(default_factory=list)
    layout: str = "contiguous"
    status: Literal["pass", "fail", "skipped", "error"] = "pass"
    failure_category: (
        Literal[
            "numerical_mismatch",
            "unsupported_input_layout",
            "compilation_failure",
            "execution_failure",
            "reference_failure",
        ]
        | None
    ) = None
    passed: bool
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    mean_abs_err: float | None = None
    mismatch_count: int = 0
    total_elements: int = 0
    has_nan_or_inf: bool = False
    failing_index: list[int] | None = None
    detail: str | None = None


class ParityResponse(BaseModel):
    """Output schema for ``check_numerical_parity``."""

    status: StatusLiteral = "success"
    overall_pass: bool = False
    total_cases: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    truncated_failures: bool = False
    operation_detected: str = "unknown"
    seed: int = 0
    rtol: float = 1e-3
    atol: float = 1e-3
    results: list[ParityCaseResult] = Field(default_factory=list)
    error_code: str | None = None
    message: str | None = None
    hint: str | None = None


# ---------------------------------------------------------------------------
# Tool 4: get_gpu_info
# ---------------------------------------------------------------------------


class TheoreticalSpecs(BaseModel):
    """Documented datasheet specifications (clearly distinguished from measured values)."""

    source: str = "documented_architecture_table"
    memory_bandwidth_gbps: float | None = None
    peak_fp32_tflops: float | None = None
    peak_fp16_tensor_tflops: float | None = None
    peak_bf16_tensor_tflops: float | None = None
    peak_tf32_tensor_tflops: float | None = None
    peak_fp8_tensor_tflops: float | None = None
    is_theoretical: bool = True


class GPUDeviceInfo(BaseModel):
    """Hardware fingerprint for a single GPU device."""

    device_id: int
    vendor: Literal["nvidia", "amd", "unknown"] = "nvidia"
    name: str
    uuid: str | None = None
    architecture: str | None = None
    compute_capability: str | None = None
    sm_count: int | None = None
    total_memory_bytes: int | None = None
    precision_capabilities: list[str] = Field(default_factory=list)
    theoretical_specs: TheoreticalSpecs | None = None


class GPUInfoResponse(BaseModel):
    """Output schema for ``get_gpu_info``."""

    status: StatusLiteral = "success"
    cuda_available: bool = False
    backend_family: Literal["nvidia_cuda", "amd_rocm", "none"] = "none"
    devices: list[GPUDeviceInfo] = Field(default_factory=list)
    cuda_driver_version: str | None = None
    cuda_runtime_version: str | None = None
    pytorch_version: str | None = None
    triton_version: str | None = None
    ncu_available: bool = False
    ncu_version: str | None = None
    cuobjdump_available: bool = False
    nvdisasm_available: bool = False
    available_profilers: list[str] = Field(default_factory=list)
    supported_ncu_metrics: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    error_code: str | None = None
    message: str | None = None


# ---------------------------------------------------------------------------
# Tool 5: analyze_kernel_performance
# ---------------------------------------------------------------------------


class AnalyzePerformanceRequest(BaseModel):
    """Input schema for ``analyze_kernel_performance``."""

    model_config = ConfigDict(extra="forbid")

    profile_result: dict[str, Any] = Field(
        ..., description="Structured output from profile_kernel."
    )
    ir_result: dict[str, Any] | None = Field(
        default=None, description="Optional structured output from inspect_triton_ir."
    )
    kernel_characteristics: dict[str, Any] | None = Field(
        default=None,
        description="Optional metadata such as {'op_type': 'matmul', 'memory_bound_expected': False}.",
    )


class AnalyzePerformanceResponse(BaseModel):
    """Output schema for ``analyze_kernel_performance``."""

    status: StatusLiteral = "success"
    primary_bottleneck: str = "insufficient_data"
    confidence: ConfidenceLevel = "insufficient_data"
    findings: list[BottleneckFinding] = Field(default_factory=list)
    evidence_sources: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "All recommendations are evidence-backed hypotheses to test, not guaranteed speedups."
    )


# ---------------------------------------------------------------------------
# Tool 6: benchmark_kernel
# ---------------------------------------------------------------------------


class BenchmarkRequest(BaseModel):
    """Input schema for ``benchmark_kernel``."""

    model_config = ConfigDict(extra="forbid")

    kernel_path: str = Field(..., min_length=1, description="Path to the module containing baseline and candidate launchers.")
    baseline_fn: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Baseline launcher function name.",
    )
    candidate_fn: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Optional candidate launcher function name to compare against baseline.",
    )
    shapes: list[list[int]] = Field(
        default_factory=lambda: [[1024], [1048576]],
        min_length=1,
        description="Input shapes passed to the launcher factory if it accepts (shape, dtype).",
    )
    dtypes: list[DTypeName] = Field(
        default_factory=lambda: ["float16", "float32"],
        min_length=1,
        description="Input dtypes to benchmark.",
    )
    warmup_iters: int = Field(default=10, ge=0, le=500)
    measure_iters: int = Field(default=50, ge=5, le=5000)
    device_id: int = Field(default=0, ge=0)
    record_history: bool = Field(
        default=True,
        description="Persist benchmark results in the SQLite history database.",
    )
    label: str | None = Field(default=None, max_length=128, description="Optional version/experiment label.")
    timeout_s: int = Field(default=120, ge=1, le=600)


class BenchmarkEntry(BaseModel):
    """Single shape/dtype benchmark comparison entry."""

    shape: list[int]
    dtype: str
    baseline: LatencyStats
    candidate: LatencyStats | None = None
    baseline_cuda_graph: LatencyStats | None = None
    candidate_cuda_graph: LatencyStats | None = None
    cuda_graph_delta_us: float | None = None
    cuda_graph_percent_change: float | None = None
    delta_us: float | None = None
    percent_change: float | None = None
    speedup: float | None = None
    statistically_meaningful: bool = False
    assessment: str = "baseline_only"
    variability_cv_baseline: float | None = None
    variability_cv_candidate: float | None = None
    cuda_graph_statistically_meaningful: bool = False
    cuda_graph_assessment: str = "insufficient_samples"
    cuda_graph_p_value: float | None = None
    cuda_graph_confidence_interval_low_us: float | None = None
    cuda_graph_confidence_interval_high_us: float | None = None
    mean_delta_us: float | None = None
    p_value: float | None = None
    confidence_interval_low_us: float | None = None
    confidence_interval_high_us: float | None = None


class BenchmarkResponse(BaseModel):
    """Output schema for ``benchmark_kernel``."""

    status: StatusLiteral = "success"
    kernel_path: str
    baseline_fn: str
    candidate_fn: str | None = None
    measurement_source: str = "unavailable"
    device: dict[str, Any] = Field(default_factory=dict)
    source_hash: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    entries: list[BenchmarkEntry] = Field(default_factory=list)
    run_id: int | None = None
    notes: list[str] = Field(default_factory=list)
    error_code: str | None = None
    message: str | None = None
    hint: str | None = None


# ---------------------------------------------------------------------------
# Tool 7: compare_kernel_versions
# ---------------------------------------------------------------------------


class CompareVersionsRequest(BaseModel):
    """Input schema for ``compare_kernel_versions``."""

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: int | None = Field(
        default=None, ge=1, description="Explicit baseline run ID from SQLite history."
    )
    candidate_run_id: int | None = Field(
        default=None, ge=1, description="Explicit candidate run ID from SQLite history."
    )
    kernel_name: str | None = Field(
        default=None,
        description="When run IDs are omitted, compare the two most recent runs matching this kernel name.",
    )
    latency_regression_threshold_pct: float = Field(
        default=5.0, ge=0.0, le=100.0, description="Percentage slowdown flagged as a regression."
    )
    parity_regression_tolerance: float = Field(
        default=1e-6, ge=0.0, description="Absolute error increase flagged as an accuracy regression."
    )


class RegressionItem(BaseModel):
    """Single detected regression or improvement between two recorded versions."""

    metric: str
    baseline_value: Any
    candidate_value: Any
    delta: Any = None
    percent_change: float | None = None
    classification: Literal["regression", "improvement", "unchanged", "incompatible"] = "unchanged"
    detail: str = ""


class CompareVersionsResponse(BaseModel):
    """Output schema for ``compare_kernel_versions``."""

    status: StatusLiteral = "success"
    baseline_run: dict[str, Any] = Field(default_factory=dict)
    candidate_run: dict[str, Any] = Field(default_factory=dict)
    hardware_match: bool = False
    has_regressions: bool = False
    regressions: list[RegressionItem] = Field(default_factory=list)
    improvements: list[RegressionItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    message: str | None = None
