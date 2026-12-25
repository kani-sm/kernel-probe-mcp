"""Triton compiler IR extraction, heuristic structural analysis, and IR diffing.

Supports TTIR, TTGIR, LLIR, PTX, and SASS (when ``cuobjdump`` or ``nvdisasm``
is available alongside compiled cubin bytes). Any unavailable representation is
explicitly flagged with ``available=False`` and a reason.

Structural counts are explicitly labeled as heuristic regex/text scans rather
than complete semantic CFG/DFG analysis.
"""

from __future__ import annotations

import difflib
import re
import time
from typing import Any

from .cache import ProbeStore, build_compilation_cache_key
from .config import ServerConfig
from .diagnostics import ErrorCode, KernelProbeError, get_logger, truncate_lines
from .hardware import detect_gpu_info, device_summary_dict
from .models import (
    CompilationMetadata,
    InspectIRRequest,
    InspectIRResponse,
    IRDiffSummary,
    IRRepresentation,
    StructuralSummary,
)
from .runner import run_worker_script
from .security import compute_file_sha256, validate_kernel_path, validate_python_source

logger = get_logger("ir_inspector")

# Regex patterns per IR stage (heuristic text analysis only).
_PTX_PATTERNS: dict[str, re.Pattern[str]] = {
    "loads": re.compile(r"\bld(?:\.[a-z0-9_]+)+\b"),
    "stores": re.compile(r"\bst(?:\.[a-z0-9_]+)+\b"),
    "global_memory_ops": re.compile(r"\b(?:ld|st|atom|red)\.global(?:\.[a-z0-9_]+)*\b"),
    "shared_memory_ops": re.compile(
        r"\b(?:ld|st|cp\.async|ldmatrix)\.shared(?:\.[a-z0-9_]+)*\b|\bcp\.async\b"
    ),
    "local_memory_ops": re.compile(r"\b(?:ld|st)\.local(?:\.[a-z0-9_]+)*\b"),
    "tensor_core_ops": re.compile(r"\b(?:mma\.sync|wgmma\.mma_async|wmma\.mma)\b"),
    "fma_ops": re.compile(r"\b(?:fma|mad)(?:\.[a-z0-9_]+)+\b"),
    "reduction_ops": re.compile(r"\b(?:red|shfl\.sync)(?:\.[a-z0-9_]+)*\b"),
    "sync_ops": re.compile(r"\b(?:bar\.sync|membar|fence|cp\.async\.wait_group|wgmma\.wait_group)\b"),
    "branch_ops": re.compile(r"(?m)^\s*(?:@!?%\w+\s+)?bra(?:\.uni)?\b"),
    "control_flow_blocks": re.compile(r"(?m)^\s*\$?L__[A-Za-z0-9_]+:"),
}

_TTGIR_PATTERNS: dict[str, re.Pattern[str]] = {
    "loads": re.compile(r"\b(?:tt\.load|ttg\.local_load|ttg\.async_copy_global_to_local)\b"),
    "stores": re.compile(r"\b(?:tt\.store|ttg\.local_store)\b"),
    "global_memory_ops": re.compile(r"\b(?:tt\.load|tt\.store|tt\.atomic_\w+|ttg\.async_copy_global_to_local)\b"),
    "shared_memory_ops": re.compile(r"\b(?:ttg\.local_alloc|ttg\.local_load|ttg\.local_store|ttg\.async_copy_global_to_local)\b"),
    "tensor_core_ops": re.compile(r"\b(?:tt\.dot|ttng\.warp_group_dot)\b"),
    "fma_ops": re.compile(r"\b(?:math\.fma|llvm\.intr\.fma)\b"),
    "reduction_ops": re.compile(r"\btt\.reduce(?!\.return)\b"),
    "sync_ops": re.compile(r"\b(?:ttg\.async_wait|gpu\.barrier|nvgpu\.bar)\b"),
    "branch_ops": re.compile(r"\b(?:scf\.if|scf\.for|scf\.while|cf\.cond_br|cf\.br)\b"),
    "control_flow_blocks": re.compile(r"\b(?:scf\.for|scf\.while|scf\.if)\b"),
    "convert_layout_ops": re.compile(r"\bttg\.convert_layout\b"),
}

_TTIR_PATTERNS: dict[str, re.Pattern[str]] = {
    "loads": re.compile(r"\btt\.load\b"),
    "stores": re.compile(r"\btt\.store\b"),
    "global_memory_ops": re.compile(r"\b(?:tt\.load|tt\.store|tt\.atomic_\w+)\b"),
    "shared_memory_ops": re.compile(r"\btt\.local_alloc\b"),
    "tensor_core_ops": re.compile(r"\btt\.dot\b"),
    "fma_ops": re.compile(r"\bmath\.fma\b"),
    "reduction_ops": re.compile(r"\btt\.reduce(?!\.return)\b"),
    "sync_ops": re.compile(r"\btt\.barrier\b"),
    "branch_ops": re.compile(r"\b(?:scf\.if|scf\.for|scf\.while)\b"),
    "control_flow_blocks": re.compile(r"\b(?:scf\.for|scf\.while|scf\.if)\b"),
}

_LLIR_PATTERNS: dict[str, re.Pattern[str]] = {
    "loads": re.compile(r"\bload\b"),
    "stores": re.compile(r"\bstore\b"),
    "global_memory_ops": re.compile(r"addrspace\(1\)"),
    "shared_memory_ops": re.compile(r"addrspace\(3\)"),
    "local_memory_ops": re.compile(r"addrspace\(5\)|\balloca\b"),
    "tensor_core_ops": re.compile(r"\b(?:mma\.sync|wgmma\.mma_async|nvvm\.mma)\b"),
    "fma_ops": re.compile(r"\b(?:llvm\.fma|llvm\.fmuladd)\b"),
    "reduction_ops": re.compile(r"\b(?:shfl\.sync|atomicrmw)\b"),
    "sync_ops": re.compile(r"\b(?:barrier|bar\.sync|fence)\b"),
    "branch_ops": re.compile(r"\bbr\s+(?:i1|label)\b"),
    "control_flow_blocks": re.compile(r"(?m)^[A-Za-z0-9_.]+:\s*(?:;.*)?$"),
}

_SASS_PATTERNS: dict[str, re.Pattern[str]] = {
    "loads": re.compile(r"\b(?:LDG|LDS|LDL|LD)(?:\.[A-Z0-9_]+)*\b"),
    "stores": re.compile(r"\b(?:STG|STS|STL|ST)(?:\.[A-Z0-9_]+)*\b"),
    "global_memory_ops": re.compile(r"\b(?:LDG|STG|ATOMG|REDG)(?:\.[A-Z0-9_]+)*\b"),
    "shared_memory_ops": re.compile(r"\b(?:LDS|STS|LDSM|LDGSTS)(?:\.[A-Z0-9_]+)*\b"),
    "local_memory_ops": re.compile(r"\b(?:LDL|STL)(?:\.[A-Z0-9_]+)*\b"),
    "tensor_core_ops": re.compile(r"\b(?:HMMA|MMA|WGMMA|DMMA|IMMA|QMMA)(?:\.[A-Z0-9_]+)*\b"),
    "fma_ops": re.compile(r"\b(?:FFMA|HFMA2|DFMA|FMAD)(?:\.[A-Z0-9_]+)*\b"),
    "reduction_ops": re.compile(r"\b(?:RED|REDG|SHFL)(?:\.[A-Z0-9_]+)*\b"),
    "sync_ops": re.compile(r"\b(?:BAR|DEPBAR|MEMBAR|ERRBAR|LDGDEPBAR)(?:\.[A-Z0-9_]+)*\b"),
    "branch_ops": re.compile(r"\b(?:BRA|BSSY|BSYNC|BRX)\b"),
    "control_flow_blocks": re.compile(r"(?m)^\s*/\*[0-9a-f]+\*/\s+BRA\b"),
}

_STAGE_PATTERNS: dict[str, dict[str, re.Pattern[str]]] = {
    "ttir": _TTIR_PATTERNS,
    "ttgir": _TTGIR_PATTERNS,
    "llir": _LLIR_PATTERNS,
    "ptx": _PTX_PATTERNS,
    "sass": _SASS_PATTERNS,
}

# Prefer lowest-level IR for overall summary counts to avoid double counting.
_SUMMARY_PREFERENCE: tuple[str, ...] = ("sass", "ptx", "ttgir", "llir", "ttir")

_COUNT_FIELDS: tuple[str, ...] = (
    "loads",
    "stores",
    "global_memory_ops",
    "shared_memory_ops",
    "local_memory_ops",
    "tensor_core_ops",
    "fma_ops",
    "reduction_ops",
    "sync_ops",
    "branch_ops",
    "control_flow_blocks",
    "convert_layout_ops",
)


def _strip_comments(text: str, stage: str) -> str:
    """Remove simple line comments to reduce false-positive heuristic matches."""
    cleaned: list[str] = []
    for line in text.splitlines():
        if stage in {"ttir", "ttgir", "ptx", "sass"}:
            # Avoid stripping URLs or SASS /*addr*/ prefixes; remove // comments
            if "//" in line:
                line = line.split("//", 1)[0]
        elif stage == "llir" and ";" in line:
            line = line.split(";", 1)[0]
        cleaned.append(line)
    return "\n".join(cleaned)


def parse_ptx_metadata(ptx_text: str) -> dict[str, int]:
    """Extract register/spill/shared hints from PTX header/body text when present."""
    info: dict[str, int] = {}
    smem_matches = re.findall(r"\.shared\s+\.align\s+\d+\s+\.b\d+\s+\w+\[(\d+)\]", ptx_text)
    if smem_matches:
        info["ptx_shared_decl_elements"] = sum(int(x) for x in smem_matches)
    local_matches = re.findall(r"\.local\s+\.align\s+\d+\s+\.b\d+\s+\w+\[(\d+)\]", ptx_text)
    if local_matches:
        info["ptx_local_decl_elements"] = sum(int(x) for x in local_matches)
    # Count declared virtual registers (not physical regs per thread!)
    reg_decls = re.findall(r"\.reg\s+\.[a-z0-9]+\s+%\w+<(\d+)>", ptx_text)
    if reg_decls:
        info["ptx_virtual_reg_decls"] = sum(int(x) for x in reg_decls)
    return info


def analyze_ir_stage(stage: str, content: str) -> dict[str, int]:
    """Run heuristic regex counts on a single IR stage."""
    patterns = _STAGE_PATTERNS.get(stage)
    if not patterns or not content:
        return {}
    cleaned = _strip_comments(content, stage)
    counts: dict[str, int] = {}
    for metric, pat in patterns.items():
        counts[metric] = len(pat.findall(cleaned))
    if stage == "ptx":
        counts.update(parse_ptx_metadata(cleaned))
    return counts


def build_structural_summary(representations: dict[str, str]) -> StructuralSummary:
    """Build an overall StructuralSummary across extracted IR stages."""
    per_stage: dict[str, dict[str, int]] = {}
    for stage, content in representations.items():
        if content:
            per_stage[stage] = analyze_ir_stage(stage, content)

    if not per_stage:
        return StructuralSummary(stages_analyzed=[])

    # Choose the lowest-level available stage for primary op counts to avoid double counting.
    primary_stage = next((s for s in _SUMMARY_PREFERENCE if s in per_stage), next(iter(per_stage)))
    primary = per_stage[primary_stage]

    # TTGIR-specific convert_layout count is always helpful even when PTX is primary.
    convert_layout_ops = per_stage.get("ttgir", {}).get("convert_layout_ops", 0)
    notes = [
        "Counts are produced by heuristic regex/text scanning, not semantic CFG/DFG analysis.",
        f"Primary op counts taken from '{primary_stage}' stage to avoid double-counting across lowering levels.",
    ]
    if "ttgir" in per_stage and primary_stage != "ttgir":
        notes.append("convert_layout_ops taken from 'ttgir' stage.")

    return StructuralSummary(
        analysis_method="heuristic_text_scan",
        stages_analyzed=list(per_stage.keys()),
        loads=primary.get("loads", 0),
        stores=primary.get("stores", 0),
        global_memory_ops=primary.get("global_memory_ops", 0),
        shared_memory_ops=primary.get("shared_memory_ops", 0),
        local_memory_ops=primary.get("local_memory_ops", 0),
        tensor_core_ops=primary.get("tensor_core_ops", 0),
        fma_ops=primary.get("fma_ops", 0),
        reduction_ops=primary.get("reduction_ops", 0),
        sync_ops=primary.get("sync_ops", 0),
        branch_ops=primary.get("branch_ops", 0),
        control_flow_blocks=primary.get("control_flow_blocks", 0),
        convert_layout_ops=convert_layout_ops,
        per_stage=per_stage,
        notes=notes,
    )


def compute_ir_diff(
    *,
    previous_entry: dict[str, Any],
    current_metadata: dict[str, Any],
    current_representations: dict[str, str],
    current_summary: StructuralSummary,
    max_diff_lines: int = 200,
) -> IRDiffSummary:
    """Compare current compilation IR and metadata against a previous cache entry."""
    prev_meta: dict[str, Any] = previous_entry.get("metadata", {})
    prev_reps: dict[str, Any] = previous_entry.get("representations", {})
    prev_sum: dict[str, Any] = previous_entry.get("structural_summary", {})

    metadata_changes: dict[str, dict[str, Any]] = {}
    tracked_fields = (
        "num_warps",
        "num_stages",
        "num_ctas",
        "registers_per_thread",
        "spill_stores",
        "spill_loads",
        "shared_memory_bytes",
        "gpu_architecture",
        "compiler_version",
        "cuda_version",
        "constexprs",
    )
    for field in tracked_fields:
        old_val = prev_meta.get(field)
        new_val = current_metadata.get(field)
        if old_val != new_val:
            entry: dict[str, Any] = {"previous": old_val, "current": new_val}
            if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
                entry["delta"] = new_val - old_val
            metadata_changes[field] = entry

    cur_sum_dict = current_summary.model_dump()
    instruction_count_deltas: dict[str, int] = {}
    for field in _COUNT_FIELDS:
        old_c = int(prev_sum.get(field, 0) or 0)
        new_c = int(cur_sum_dict.get(field, 0) or 0)
        if old_c != new_c:
            instruction_count_deltas[field] = new_c - old_c

    unified_diffs: dict[str, str] = {}
    truncated_stages: list[str] = []
    for stage, cur_text in current_representations.items():
        prev_stage_obj = prev_reps.get(stage)
        prev_text = ""
        if isinstance(prev_stage_obj, dict):
            prev_text = prev_stage_obj.get("content") or ""
        elif isinstance(prev_stage_obj, str):
            prev_text = prev_stage_obj

        if not prev_text or prev_text == cur_text:
            continue

        diff_lines = list(
            difflib.unified_diff(
                prev_text.splitlines(),
                cur_text.splitlines(),
                fromfile=f"{stage} (previous)",
                tofile=f"{stage} (current)",
                lineterm="",
                n=2,
            )
        )
        if not diff_lines:
            continue
        if len(diff_lines) > max_diff_lines:
            truncated_stages.append(stage)
            diff_text = "\n".join(diff_lines[:max_diff_lines]) + f"\n... [truncated {len(diff_lines) - max_diff_lines} diff lines]"
        else:
            diff_text = "\n".join(diff_lines)
        unified_diffs[stage] = diff_text

    return IRDiffSummary(
        previous_cache_key=str(previous_entry.get("cache_key", "")),
        previous_source_hash=previous_entry.get("source_hash"),
        metadata_changes=metadata_changes,
        instruction_count_deltas=instruction_count_deltas,
        unified_diffs=unified_diffs,
        truncated_stages=truncated_stages,
    )


# Isolated worker script for compiling a Triton kernel and dumping IR.
_IR_COMPILE_WORKER_SCRIPT = r"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

def load_module(path_str):
    spec = importlib.util.spec_from_file_location("_kp_user_kernel", path_str)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path_str}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_kp_user_kernel"] = module
    sys.path.insert(0, str(Path(path_str).parent))
    spec.loader.exec_module(module)
    return module

def dump_sass_from_cubin(cubin_bytes):
    tool = shutil.which("cuobjdump") or shutil.which("nvdisasm")
    if not tool:
        return None, "Neither cuobjdump nor nvdisasm is available on PATH."
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
        tf.write(cubin_bytes)
        cubin_path = tf.name
    try:
        cmd = [tool, "--dump-sass", cubin_path] if os.path.basename(tool) == "cuobjdump" else [tool, cubin_path]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout, None
        return None, (proc.stderr or proc.stdout or f"{os.path.basename(tool)} failed with code {proc.returncode}").strip()[:500]
    except Exception as exc:
        return None, str(exc)
    finally:
        try:
            os.unlink(cubin_path)
        except OSError:
            pass

def main():
    input_path, output_path = sys.argv[1], sys.argv[2]
    task = json.loads(Path(input_path).read_text(encoding="utf-8"))
    result = {"status": "error"}
    try:
        import triton
        import triton.compiler as tc

        torch_ver = None
        cuda_ver = None
        gpu_name = "unavailable"
        cc_str = None
        try:
            import torch
            torch_ver = getattr(torch, "__version__", None)
            cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
            if torch.cuda.is_available():
                dev_idx = 0  # CUDA_VISIBLE_DEVICES remaps requested device to 0
                props = torch.cuda.get_device_properties(dev_idx)
                gpu_name = str(props.name)
                cc_str = f"{props.major}.{props.minor}"
        except Exception as exc:
            result = {
                "status": "error",
                "error_code": "CUDA_UNAVAILABLE",
                "message": f"CUDA initialization failed: {exc}",
            }
            Path(output_path).write_text(json.dumps(result), encoding="utf-8")
            return

        mod = load_module(task["kernel_path"])
        kernel_name = task["kernel_name"]
        if not hasattr(mod, kernel_name):
            result = {
                "status": "error",
                "error_code": "ENTRY_POINT_NOT_FOUND",
                "message": f"Kernel '{kernel_name}' not found in {task['kernel_path']}.",
            }
            Path(output_path).write_text(json.dumps(result), encoding="utf-8")
            return

        jit_fn = getattr(mod, kernel_name)
        spec_args = dict(task.get("sample_args") or {})
        wrapper_name = task.get("wrapper_name")
        if wrapper_name and hasattr(mod, wrapper_name):
            wrapper_out = getattr(mod, wrapper_name)()
            if isinstance(wrapper_out, dict):
                merged = dict(wrapper_out)
                merged.update(spec_args)
                spec_args = merged

        signature = dict(spec_args.get("signature") or {})
        constexprs = dict(spec_args.get("constexprs") or {})
        shapes = dict(spec_args.get("shapes") or {})
        strides = dict(spec_args.get("strides") or {})
        dtypes = dict(spec_args.get("dtypes") or {})
        num_warps = spec_args.get("num_warps", 4)
        num_stages = spec_args.get("num_stages", 2)

        if not signature:
            result = {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "No compilation signature provided. Supply sample_args.signature or wrapper_name returning a spec dict.",
            }
            Path(output_path).write_text(json.dumps(result), encoding="utf-8")
            return

        # Version-aware Triton compilation (ASTSource for Triton 2.2+/3.x)
        t0 = time.monotonic()
        if hasattr(tc, "ASTSource"):
            src = tc.ASTSource(
                fn=jit_fn,
                signature=signature,
                constexprs=constexprs,
            )
            compiled = triton.compile(src, options={"num_warps": num_warps, "num_stages": num_stages})
        else:
            compiled = triton.compile(
                jit_fn,
                signature=signature,
                constants=constexprs,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        duration_s = round(time.monotonic() - t0, 4)

        asm = getattr(compiled, "asm", {}) or {}
        meta = getattr(compiled, "metadata", None)

        requested_stages = task.get("stages", ["ttir", "ttgir", "ptx"])
        reps = {}
        unavailable = {}
        for stage in requested_stages:
            if stage == "sass":
                cubin = asm.get("cubin")
                if cubin:
                    sass_text, reason = dump_sass_from_cubin(cubin)
                    if sass_text:
                        reps["sass"] = sass_text
                    else:
                        unavailable["sass"] = reason or "SASS extraction failed."
                else:
                    unavailable["sass"] = "No cubin binary emitted by compiler backend."
            else:
                val = asm.get(stage)
                if isinstance(val, str) and val:
                    reps[stage] = val
                else:
                    unavailable[stage] = f"Stage '{stage}' not emitted by Triton {triton.__version__}."

        def get_meta(attr, default=None):
            if meta is None:
                return default
            if isinstance(meta, dict):
                return meta.get(attr, default)
            return getattr(meta, attr, default)

        # Extract spill info defensively across Triton versions
        n_spills = get_meta("n_spills")
        spill_stores = n_spills if isinstance(n_spills, int) else None
        spill_loads = get_meta("n_spill_loads")
        if spill_loads is None and isinstance(n_spills, int):
            spill_loads = None

        result = {
            "status": "success",
            "device": {"name": gpu_name, "compute_capability": cc_str},
            "compiler": {
                "triton_version": str(getattr(triton, "__version__", "unknown")),
                "cuda_version": str(cuda_ver) if cuda_ver else None,
                "torch_version": str(torch_ver) if torch_ver else None,
            },
            "representations": reps,
            "unavailable": unavailable,
            "metadata": {
                "kernel_name": kernel_name,
                "gpu_architecture": f"sm_{cc_str.replace('.', '')}" if cc_str else None,
                "signature": signature,
                "dtypes": dtypes,
                "shapes": shapes,
                "strides": strides,
                "constexprs": constexprs,
                "num_warps": get_meta("num_warps", num_warps),
                "num_stages": get_meta("num_stages", num_stages),
                "num_ctas": get_meta("num_ctas"),
                "registers_per_thread": get_meta("n_regs"),
                "spill_stores": spill_stores,
                "spill_loads": spill_loads,
                "shared_memory_bytes": get_meta("shared"),
                "compiler_version": str(getattr(triton, "__version__", "unknown")),
                "cuda_version": str(cuda_ver) if cuda_ver else None,
                "compilation_duration_s": duration_s,
            },
        }
    except Exception as exc:
        result = {
            "status": "error",
            "error_code": "COMPILATION_FAILED",
            "message": f"{type(exc).__name__}: {exc}",
        }
    Path(output_path).write_text(json.dumps(result), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


def inspect_triton_ir(
    request: InspectIRRequest,
    config: ServerConfig,
    store: ProbeStore,
) -> InspectIRResponse:
    """Compile a Triton kernel (or serve a valid cache hit) and return IR, metadata, and diff."""
    kernel_path = validate_kernel_path(request.kernel_path, config)
    expected = [request.kernel_name]
    if request.wrapper_name:
        expected.append(request.wrapper_name)
    _, static_warnings = validate_python_source(kernel_path, expected_symbols=expected)
    if static_warnings:
        logger.warning("Static warnings for %s: %s", kernel_path.name, "; ".join(static_warnings))

    source_hash = compute_file_sha256(kernel_path)
    hw_info = detect_gpu_info(config, query_ncu_metrics=False)

    if not hw_info.cuda_available:
        return InspectIRResponse(
            status="error",
            kernel=request.kernel_name,
            device=device_summary_dict(hw_info, request.device_id),
            compiler={
                "triton_version": hw_info.triton_version,
                "cuda_version": hw_info.cuda_runtime_version,
            },
            error_code=ErrorCode.CUDA_UNAVAILABLE.value,
            message="CUDA GPU is not available in this environment; live Triton compilation requires a compatible GPU.",
            hint="Call get_gpu_info to verify CUDA, PyTorch, and Triton availability.",
        )

    if hw_info.triton_version is None:
        return InspectIRResponse(
            status="error",
            kernel=request.kernel_name,
            device=device_summary_dict(hw_info, request.device_id),
            compiler={"triton_version": None, "cuda_version": hw_info.cuda_runtime_version},
            error_code=ErrorCode.TRITON_UNAVAILABLE.value,
            message="Triton is not installed in this Python environment.",
            hint="Install Triton (`pip install kernel-probe-mcp[gpu]`).",
        )

    dev_dict = device_summary_dict(hw_info, request.device_id)
    cc_str = dev_dict.get("compute_capability")
    gpu_arch = f"sm_{cc_str.replace('.', '')}" if isinstance(cc_str, str) else None

    spec = request.sample_args or {}
    cache_key = build_compilation_cache_key(
        source_hash=source_hash,
        kernel_name=request.kernel_name,
        signature=spec.get("signature"),
        shapes=spec.get("shapes"),
        strides=spec.get("strides"),
        dtypes=spec.get("dtypes"),
        constexprs=spec.get("constexprs"),
        num_warps=spec.get("num_warps"),
        num_stages=spec.get("num_stages"),
        gpu_architecture=gpu_arch,
        triton_version=hw_info.triton_version,
        cuda_version=hw_info.cuda_runtime_version,
    )

    max_lines = min(request.max_lines_per_stage, config.max_ir_lines_per_stage)
    cached = store.get_compilation(cache_key)

    if cached is not None and all(
        s in cached.get("representations", {}) for s in request.stages
    ):
        raw_reps: dict[str, str] = {}
        unavailable: dict[str, str] = {}
        for stage in request.stages:
            entry = cached["representations"].get(stage, {})
            if entry.get("available") and entry.get("content"):
                raw_reps[stage] = entry["content"]
            else:
                unavailable[stage] = entry.get("unavailable_reason") or "Not cached/available."

        meta_dict = dict(cached.get("metadata", {}))
        meta_dict["cache_hit"] = True
        meta_dict["cache_key"] = cache_key
        meta_dict["source_hash"] = source_hash
        metadata = CompilationMetadata.model_validate(meta_dict)
        summary = StructuralSummary.model_validate(cached.get("structural_summary", {}))

        diff_obj: IRDiffSummary | None = None
        if request.diff_against_previous:
            prev = store.get_previous_compilation(
                request.kernel_name, exclude_cache_key=cache_key
            )
            if prev is not None:
                diff_obj = compute_ir_diff(
                    previous_entry=prev,
                    current_metadata=meta_dict,
                    current_representations=raw_reps,
                    current_summary=summary,
                    max_diff_lines=config.max_diff_lines,
                )

        reps_out = _format_representations(request.stages, raw_reps, unavailable, max_lines)
        return InspectIRResponse(
            status="success",
            kernel=request.kernel_name,
            device=dev_dict,
            compiler={
                "triton_version": metadata.compiler_version,
                "cuda_version": metadata.cuda_version,
            },
            representations=reps_out,
            metadata=metadata,
            structural_summary=summary,
            diff=diff_obj,
        )

    # Compile in isolated worker process
    t_start = time.monotonic()
    try:
        worker = run_worker_script(
            _IR_COMPILE_WORKER_SCRIPT,
            {
                "kernel_path": str(kernel_path),
                "kernel_name": request.kernel_name,
                "wrapper_name": request.wrapper_name,
                "sample_args": spec,
                "stages": request.stages,
            },
            config=config,
            timeout_s=request.timeout_s,
            device_id=request.device_id,
            mount_paths=[kernel_path],
        )
    except KernelProbeError as exc:
        return InspectIRResponse(
            status="error",
            kernel=request.kernel_name,
            device=dev_dict,
            error_code=exc.code.value,
            message=exc.message,
            hint=exc.hint,
        )

    payload = worker.payload
    if not worker.ok:
        return InspectIRResponse(
            status="error",
            kernel=request.kernel_name,
            device=dev_dict,
            error_code=payload.get("error_code", ErrorCode.COMPILATION_FAILED.value),
            message=payload.get("message", "Triton compilation failed."),
        )

    raw_reps = payload.get("representations", {})
    unavailable = payload.get("unavailable", {})
    meta_dict = dict(payload.get("metadata", {}))
    meta_dict.setdefault("compilation_duration_s", round(time.monotonic() - t_start, 4))
    meta_dict["source_hash"] = source_hash
    meta_dict["cache_key"] = cache_key
    meta_dict["cache_hit"] = False

    metadata = CompilationMetadata.model_validate(meta_dict)
    summary = build_structural_summary(raw_reps)

    diff_obj = None
    if request.diff_against_previous:
        prev = store.get_previous_compilation(request.kernel_name, exclude_cache_key=cache_key)
        if prev is not None:
            diff_obj = compute_ir_diff(
                previous_entry=prev,
                current_metadata=meta_dict,
                current_representations=raw_reps,
                current_summary=summary,
                max_diff_lines=config.max_diff_lines,
            )

    # Store full (untruncated) IR representations in cache so diffs remain accurate
    cache_reps: dict[str, Any] = {}
    for stage in request.stages:
        if stage in raw_reps:
            cache_reps[stage] = {"available": True, "content": raw_reps[stage]}
        else:
            cache_reps[stage] = {
                "available": False,
                "unavailable_reason": unavailable.get(stage, "Stage unavailable."),
            }

    store.put_compilation(
        cache_key=cache_key,
        kernel_name=request.kernel_name,
        source_hash=source_hash,
        metadata=meta_dict,
        representations=cache_reps,
        structural_summary=summary.model_dump(),
        gpu_architecture=metadata.gpu_architecture,
        triton_version=metadata.compiler_version,
        cuda_version=metadata.cuda_version,
    )

    reps_out = _format_representations(request.stages, raw_reps, unavailable, max_lines)
    return InspectIRResponse(
        status="success" if raw_reps else "partial",
        kernel=request.kernel_name,
        device=payload.get("device", dev_dict),
        compiler=payload.get("compiler", {}),
        representations=reps_out,
        metadata=metadata,
        structural_summary=summary,
        diff=diff_obj,
    )


def _format_representations(
    requested_stages: list[str],
    raw_reps: dict[str, str],
    unavailable: dict[str, str],
    max_lines: int,
) -> dict[str, IRRepresentation]:
    out: dict[str, IRRepresentation] = {}
    for stage in requested_stages:
        if stage in raw_reps and raw_reps[stage]:
            text, total_lines, truncated = truncate_lines(raw_reps[stage], max_lines)
            out[stage] = IRRepresentation(
                available=True,
                line_count=total_lines,
                truncated=truncated,
                content=text,
            )
        else:
            out[stage] = IRRepresentation(
                available=False,
                line_count=0,
                truncated=False,
                content=None,
                unavailable_reason=unavailable.get(stage, f"Stage '{stage}' was not available."),
            )
    return out
