"""Execution security controls: workspace validation, source checks, env allowlist.

IMPORTANT: A subprocess alone is NOT a strong security boundary against malicious
Python code. It provides crash/timeout isolation and basic environment hygiene.
For untrusted third-party kernel code, configure ``KERNEL_PROBE_ISOLATION_MODE=container``
with a locked-down container image (no network, read-only rootfs, non-root user,
explicit memory/PID limits, GPU device passthrough only).
"""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path

from .config import ServerConfig
from .diagnostics import ErrorCode, KernelProbeError

# Static risk patterns reported as warnings (not claimed to be a sandbox!)
_SUSPICIOUS_CALLS: tuple[str, ...] = (
    "os.system",
    "os.popen",
    "subprocess.Popen",
    "subprocess.run",
    "subprocess.call",
    "shutil.rmtree",
    "socket.socket",
    "urllib.request.urlopen",
)


def validate_kernel_path(raw_path: str, config: ServerConfig) -> Path:
    """Resolve and validate ``raw_path`` against configured allowed workspaces."""
    if not raw_path or "\x00" in raw_path:
        raise KernelProbeError(
            ErrorCode.INVALID_INPUT,
            "Invalid kernel path.",
            hint="Provide a valid path to a .py file inside an allowed workspace.",
        )

    candidate = Path(raw_path).expanduser().resolve()
    if not candidate.exists():
        raise KernelProbeError(
            ErrorCode.KERNEL_FILE_NOT_FOUND,
            f"Kernel file does not exist: {raw_path}",
            details={"path": raw_path},
        )
    if not candidate.is_file():
        raise KernelProbeError(
            ErrorCode.INVALID_INPUT,
            f"Kernel path is not a regular file: {raw_path}",
            details={"path": str(candidate)},
        )
    if candidate.suffix != ".py":
        raise KernelProbeError(
            ErrorCode.INVALID_INPUT,
            f"Kernel file must be a Python (.py) file, got: {candidate.suffix or '<none>'}",
            details={"path": str(candidate)},
        )

    if not config.allow_arbitrary_paths:
        allowed = False
        for workspace in config.allowed_workspaces:
            ws = workspace.resolve()
            try:
                candidate.relative_to(ws)
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            raise KernelProbeError(
                ErrorCode.PATH_ACCESS_DENIED,
                f"Kernel path is outside allowed workspaces: {candidate}",
                details={
                    "allowed_workspaces": [str(w) for w in config.allowed_workspaces],
                    "requested_path": str(candidate),
                },
                hint=(
                    "Move the kernel inside an allowed workspace or set "
                    "KERNEL_PROBE_ALLOWED_WORKSPACES."
                ),
            )
    return candidate


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_python_source(path: Path, expected_symbols: list[str] | None = None) -> tuple[ast.Module, list[str]]:
    """Parse Python source with AST and verify expected top-level symbols exist.

    Returns ``(ast_tree, static_warnings)``.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise KernelProbeError(
            ErrorCode.KERNEL_FILE_NOT_FOUND,
            f"Failed to read kernel source: {exc}",
        ) from exc

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise KernelProbeError(
            ErrorCode.INVALID_KERNEL_SOURCE,
            f"Syntax error in kernel source at line {exc.lineno}: {exc.msg}",
            details={"line": exc.lineno, "offset": exc.offset},
        ) from exc

    top_level_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_level_names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    top_level_names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_level_names.add(node.target.id)

    if expected_symbols:
        missing = [sym for sym in expected_symbols if sym and sym not in top_level_names]
        if missing:
            raise KernelProbeError(
                ErrorCode.ENTRY_POINT_NOT_FOUND,
                f"Missing required symbol(s) in {path.name}: {', '.join(missing)}",
                details={
                    "missing": missing,
                    "available_top_level": sorted(top_level_names)[:50],
                },
            )

    warnings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dotted = _dotted_name(node.func)
            if dotted in _SUSPICIOUS_CALLS:
                warnings.append(
                    f"Kernel module contains potentially unsafe call '{dotted}' at line {node.lineno}."
                )
    return tree, warnings


def _dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def build_sanitized_env(
    config: ServerConfig,
    *,
    device_id: int | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal allowlisted environment dict for worker subprocesses."""
    env: dict[str, str] = {}
    for key in config.env_allowlist:
        if key in os.environ:
            env[key] = os.environ[key]

    # Ensure Python stdout/stderr don't buffer and don't leak unexpected encodings
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    # Point Triton/cache into configured cache_dir when not explicitly overridden
    if "TRITON_CACHE_DIR" not in env:
        env["TRITON_CACHE_DIR"] = str(config.cache_dir / "triton")

    if device_id is not None:
        existing_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if existing_visible:
            # Map requested index onto existing visible list if possible
            items = [x.strip() for x in existing_visible.split(",") if x.strip()]
            if 0 <= device_id < len(items):
                env["CUDA_VISIBLE_DEVICES"] = items[device_id]
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(device_id)
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(device_id)

    if extra:
        env.update(extra)
    return env


def clamp_timeout(requested: int | None, config: ServerConfig) -> int:
    """Clamp user-supplied timeout to ``[1, config.max_timeout_s]``."""
    value = config.default_timeout_s if requested is None else requested
    return max(1, min(int(value), config.max_timeout_s))


def get_security_model_summary(config: ServerConfig) -> dict[str, object]:
    """Return a concise description of active isolation guarantees and limitations."""
    return {
        "isolation_mode": config.isolation_mode,
        "allowed_workspaces": [str(p) for p in config.allowed_workspaces],
        "allow_arbitrary_paths": config.allow_arbitrary_paths,
        "env_allowlist_size": len(config.env_allowlist),
        "worker_memory_limit_mb": config.worker_memory_limit_mb,
        "worker_cpu_limit_s": config.worker_cpu_limit_s,
        "limitations": (
            "Subprocess mode provides timeout, crash, and environment hygiene isolation, "
            "NOT a hard OS security boundary against hostile Python code. Use container mode "
            "for untrusted workloads."
            if config.isolation_mode == "subprocess"
            else "Container mode delegates isolation to the configured container runtime."
        ),
    }
