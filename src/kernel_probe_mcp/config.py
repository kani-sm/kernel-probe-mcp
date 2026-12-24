"""Configuration management for kernel-probe-mcp.

All settings can be configured via environment variables prefixed with
``KERNEL_PROBE_`` so MCP clients (Claude Desktop, Cursor, OpenHands) can
configure workspaces, timeouts, cache locations, and execution isolation
without modifying server code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

IsolationMode = Literal["subprocess", "container"]

DEFAULT_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_HOME",
    "CUDA_PATH",
    "LD_LIBRARY_PATH",
    "TRITON_CACHE_DIR",
    "TRITON_PRINT_AUTOTUNING",
    "TORCH_EXTENSIONS_DIR",
    "XDG_CACHE_HOME",
    "PYTHONPATH",
)


def _parse_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_paths(name: str, default: tuple[Path, ...]) -> tuple[Path, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    parts = [p.strip() for p in raw.split(os.pathsep) if p.strip()]
    if not parts:
        return default
    return tuple(Path(p).expanduser().resolve() for p in parts)


@dataclass(frozen=True)
class ServerConfig:
    """Immutable runtime configuration for the MCP server."""

    allowed_workspaces: tuple[Path, ...] = field(
        default_factory=lambda: (Path.cwd().resolve(),)
    )
    cache_dir: Path = field(
        default_factory=lambda: Path.home() / ".cache" / "kernel-probe-mcp"
    )
    db_path: Path | None = None
    default_timeout_s: int = 60
    max_timeout_s: int = 300
    max_ir_lines_per_stage: int = 2000
    max_diff_lines: int = 300
    max_output_bytes: int = 256 * 1024
    cache_max_entries: int = 512
    cache_ttl_seconds: int = 7 * 24 * 3600
    worker_memory_limit_mb: int | None = None
    worker_cpu_limit_s: int | None = None
    isolation_mode: IsolationMode = "subprocess"
    container_runtime: str = "docker"
    container_image: str | None = None
    env_allowlist: tuple[str, ...] = DEFAULT_ENV_ALLOWLIST
    allow_arbitrary_paths: bool = False
    ncu_path: str | None = None
    log_level: str = "INFO"

    def resolved_db_path(self) -> Path:
        """Return the SQLite database path for benchmark history and metadata."""
        if self.db_path is not None:
            return self.db_path
        return self.cache_dir / "history.db"

    @classmethod
    def from_env(cls) -> ServerConfig:
        """Build a ServerConfig from ``KERNEL_PROBE_*`` environment variables."""
        default_ws = (Path.cwd().resolve(),)
        allowed_workspaces = _parse_paths("KERNEL_PROBE_ALLOWED_WORKSPACES", default_ws)

        cache_raw = os.environ.get("KERNEL_PROBE_CACHE_DIR")
        cache_dir = (
            Path(cache_raw).expanduser().resolve()
            if cache_raw
            else (Path.home() / ".cache" / "kernel-probe-mcp").resolve()
        )

        db_raw = os.environ.get("KERNEL_PROBE_DB_PATH")
        db_path = Path(db_raw).expanduser().resolve() if db_raw else None

        mem_raw = os.environ.get("KERNEL_PROBE_WORKER_MEMORY_MB")
        mem_limit: int | None = None
        if mem_raw and mem_raw.strip():
            try:
                parsed = int(mem_raw)
                if parsed > 0:
                    mem_limit = parsed
            except ValueError:
                mem_limit = None

        cpu_raw = os.environ.get("KERNEL_PROBE_WORKER_CPU_S")
        cpu_limit: int | None = None
        if cpu_raw and cpu_raw.strip():
            try:
                parsed = int(cpu_raw)
                if parsed > 0:
                    cpu_limit = parsed
            except ValueError:
                cpu_limit = None

        iso_raw = os.environ.get("KERNEL_PROBE_ISOLATION_MODE", "subprocess").strip().lower()
        isolation_mode: IsolationMode = "container" if iso_raw == "container" else "subprocess"

        env_extra = os.environ.get("KERNEL_PROBE_ENV_ALLOWLIST", "").strip()
        if env_extra:
            extras = tuple(k.strip() for k in env_extra.split(",") if k.strip())
            env_allowlist = tuple(dict.fromkeys(DEFAULT_ENV_ALLOWLIST + extras))
        else:
            env_allowlist = DEFAULT_ENV_ALLOWLIST

        return cls(
            allowed_workspaces=allowed_workspaces,
            cache_dir=cache_dir,
            db_path=db_path,
            default_timeout_s=_parse_int("KERNEL_PROBE_DEFAULT_TIMEOUT_S", 60, 1, 600),
            max_timeout_s=_parse_int("KERNEL_PROBE_MAX_TIMEOUT_S", 300, 10, 3600),
            max_ir_lines_per_stage=_parse_int("KERNEL_PROBE_MAX_IR_LINES", 2000, 20, 20000),
            max_diff_lines=_parse_int("KERNEL_PROBE_MAX_DIFF_LINES", 300, 20, 5000),
            max_output_bytes=_parse_int(
                "KERNEL_PROBE_MAX_OUTPUT_BYTES", 256 * 1024, 4096, 4 * 1024 * 1024
            ),
            cache_max_entries=_parse_int("KERNEL_PROBE_CACHE_MAX_ENTRIES", 512, 16, 10000),
            cache_ttl_seconds=_parse_int("KERNEL_PROBE_CACHE_TTL_S", 7 * 24 * 3600, 60, 365 * 24 * 3600),
            worker_memory_limit_mb=mem_limit,
            worker_cpu_limit_s=cpu_limit,
            isolation_mode=isolation_mode,
            container_runtime=os.environ.get("KERNEL_PROBE_CONTAINER_RUNTIME", "docker").strip() or "docker",
            container_image=os.environ.get("KERNEL_PROBE_CONTAINER_IMAGE") or None,
            env_allowlist=env_allowlist,
            allow_arbitrary_paths=_parse_bool("KERNEL_PROBE_ALLOW_ARBITRARY_PATHS", False),
            ncu_path=os.environ.get("KERNEL_PROBE_NCU_PATH") or None,
            log_level=os.environ.get("KERNEL_PROBE_LOG_LEVEL", "INFO").upper(),
        )
