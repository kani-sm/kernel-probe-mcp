"""Thread-safe caching and persistent SQLite benchmark history store.

Guarantees:
- Compilation cache keys include every relevant input (source hash, kernel name,
  signature, tensor shapes & strides, dtypes, constexprs, GPU architecture,
  Triton version, CUDA version).
- Cached benchmark measurements are NEVER replayed as fresh measurements.
- SQLite runs in WAL mode with an RLock for safe concurrent MCP requests.
- Configurable TTL and max-entry retention policies keep disk usage bounded.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .config import ServerConfig
from .diagnostics import ErrorCode, KernelProbeError, get_logger

logger = get_logger("cache")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS compilation_cache (
    cache_key TEXT PRIMARY KEY,
    kernel_name TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    gpu_architecture TEXT,
    triton_version TEXT,
    cuda_version TEXT,
    metadata_json TEXT NOT NULL,
    representations_json TEXT NOT NULL,
    structural_summary_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_comp_kernel_time
    ON compilation_cache (kernel_name, created_at DESC);

CREATE TABLE IF NOT EXISTS benchmark_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kernel_name TEXT NOT NULL,
    kernel_path TEXT NOT NULL,
    label TEXT,
    source_hash TEXT,
    hardware_fingerprint TEXT,
    device_json TEXT NOT NULL,
    compiler_json TEXT NOT NULL,
    config_json TEXT NOT NULL,
    measurement_source TEXT NOT NULL,
    median_latency_us REAL,
    entries_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    parity_json TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bench_kernel_time
    ON benchmark_history (kernel_name, created_at DESC);
"""


def build_compilation_cache_key(
    *,
    source_hash: str,
    kernel_name: str,
    signature: dict[str, str] | None = None,
    shapes: dict[str, list[int]] | None = None,
    strides: dict[str, list[int]] | None = None,
    dtypes: dict[str, str] | None = None,
    constexprs: dict[str, Any] | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    gpu_architecture: str | None = None,
    triton_version: str | None = None,
    cuda_version: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 compilation cache key."""
    material = {
        "source_hash": source_hash,
        "kernel_name": kernel_name,
        "signature": signature or {},
        "shapes": shapes or {},
        "strides": strides or {},
        "dtypes": dtypes or {},
        "constexprs": constexprs or {},
        "num_warps": num_warps,
        "num_stages": num_stages,
        "gpu_architecture": gpu_architecture or "unknown",
        "triton_version": triton_version or "unknown",
        "cuda_version": cuda_version or "unknown",
    }
    canonical = json.dumps(material, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_hardware_fingerprint(device: dict[str, Any]) -> str:
    """Build a short deterministic fingerprint for hardware comparability."""
    parts = {
        "name": device.get("name"),
        "compute_capability": device.get("compute_capability"),
        "sm_count": device.get("sm_count"),
        "total_memory_bytes": device.get("total_memory_bytes"),
    }
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class ProbeStore:
    """Thread-safe SQLite store for compilation IR cache and benchmark history."""

    def __init__(
        self,
        db_path: Path,
        *,
        max_cache_entries: int = 512,
        cache_ttl_seconds: int = 7 * 24 * 3600,
    ) -> None:
        self.db_path = db_path
        self.max_cache_entries = max_cache_entries
        self.cache_ttl_seconds = cache_ttl_seconds
        self._lock = threading.RLock()
        self._init_db()

    @classmethod
    def from_config(cls, config: ServerConfig) -> ProbeStore:
        return cls(
            config.resolved_db_path(),
            max_cache_entries=config.cache_max_entries,
            cache_ttl_seconds=config.cache_ttl_seconds,
        )

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.executescript(_SCHEMA_SQL)
            except sqlite3.Error as exc:
                raise KernelProbeError(
                    ErrorCode.DB_ERROR,
                    f"Failed to initialize SQLite database at {self.db_path}: {exc}",
                ) from exc

    # ------------------------------------------------------------------
    # Compilation cache
    # ------------------------------------------------------------------

    def get_compilation(self, cache_key: str) -> dict[str, Any] | None:
        """Retrieve a valid (non-expired) cached compilation entry."""
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM compilation_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is None:
                return None
            if (now - float(row["created_at"])) > self.cache_ttl_seconds:
                conn.execute("DELETE FROM compilation_cache WHERE cache_key = ?", (cache_key,))
                return None
            conn.execute(
                "UPDATE compilation_cache SET last_accessed_at = ? WHERE cache_key = ?",
                (now, cache_key),
            )
            return self._row_to_compilation(row)

    def get_previous_compilation(
        self, kernel_name: str, *, exclude_cache_key: str | None = None
    ) -> dict[str, Any] | None:
        """Return the most recent cached compilation for ``kernel_name``."""
        with self._lock, self._connect() as conn:
            if exclude_cache_key:
                row = conn.execute(
                    """
                    SELECT * FROM compilation_cache
                    WHERE kernel_name = ? AND cache_key != ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (kernel_name, exclude_cache_key),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM compilation_cache
                    WHERE kernel_name = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (kernel_name,),
                ).fetchone()
            return self._row_to_compilation(row) if row is not None else None

    def put_compilation(
        self,
        *,
        cache_key: str,
        kernel_name: str,
        source_hash: str,
        metadata: dict[str, Any],
        representations: dict[str, Any],
        structural_summary: dict[str, Any],
        gpu_architecture: str | None = None,
        triton_version: str | None = None,
        cuda_version: str | None = None,
    ) -> None:
        """Insert or update a compilation cache entry and enforce retention limits."""
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO compilation_cache (
                    cache_key, kernel_name, source_hash, gpu_architecture,
                    triton_version, cuda_version, metadata_json,
                    representations_json, structural_summary_json,
                    created_at, last_accessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    metadata_json = excluded.metadata_json,
                    representations_json = excluded.representations_json,
                    structural_summary_json = excluded.structural_summary_json,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (
                    cache_key,
                    kernel_name,
                    source_hash,
                    gpu_architecture,
                    triton_version,
                    cuda_version,
                    json.dumps(metadata),
                    json.dumps(representations),
                    json.dumps(structural_summary),
                    now,
                    now,
                ),
            )
            self._prune_compilation_cache(conn, now)

    def _prune_compilation_cache(self, conn: sqlite3.Connection, now: float) -> None:
        cutoff = now - self.cache_ttl_seconds
        conn.execute("DELETE FROM compilation_cache WHERE created_at < ?", (cutoff,))
        count = int(conn.execute("SELECT COUNT(*) FROM compilation_cache").fetchone()[0])
        if count > self.max_cache_entries:
            excess = count - self.max_cache_entries
            conn.execute(
                """
                DELETE FROM compilation_cache WHERE cache_key IN (
                    SELECT cache_key FROM compilation_cache
                    ORDER BY last_accessed_at ASC LIMIT ?
                )
                """,
                (excess,),
            )

    def invalidate_compilation(
        self, *, kernel_name: str | None = None, cache_key: str | None = None
    ) -> int:
        """Invalidate compilation cache entries by key, kernel name, or all."""
        with self._lock, self._connect() as conn:
            if cache_key is not None:
                cur = conn.execute(
                    "DELETE FROM compilation_cache WHERE cache_key = ?", (cache_key,)
                )
            elif kernel_name is not None:
                cur = conn.execute(
                    "DELETE FROM compilation_cache WHERE kernel_name = ?", (kernel_name,)
                )
            else:
                cur = conn.execute("DELETE FROM compilation_cache")
            return cur.rowcount

    @staticmethod
    def _row_to_compilation(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "cache_key": row["cache_key"],
            "kernel_name": row["kernel_name"],
            "source_hash": row["source_hash"],
            "gpu_architecture": row["gpu_architecture"],
            "triton_version": row["triton_version"],
            "cuda_version": row["cuda_version"],
            "metadata": json.loads(row["metadata_json"]),
            "representations": json.loads(row["representations_json"]),
            "structural_summary": json.loads(row["structural_summary_json"]),
            "created_at": row["created_at"],
            "last_accessed_at": row["last_accessed_at"],
        }

    # ------------------------------------------------------------------
    # Benchmark history
    # ------------------------------------------------------------------

    def record_benchmark(
        self,
        *,
        kernel_name: str,
        kernel_path: str,
        measurement_source: str,
        entries: list[dict[str, Any]],
        device: dict[str, Any] | None = None,
        compiler: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        parity: dict[str, Any] | None = None,
        source_hash: str | None = None,
        label: str | None = None,
        median_latency_us: float | None = None,
    ) -> int:
        """Persist a benchmark run and return its autoincrement row ID."""
        dev = device or {}
        hw_fp = build_hardware_fingerprint(dev)
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO benchmark_history (
                    kernel_name, kernel_path, label, source_hash,
                    hardware_fingerprint, device_json, compiler_json,
                    config_json, measurement_source, median_latency_us,
                    entries_json, metadata_json, parity_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kernel_name,
                    kernel_path,
                    label,
                    source_hash,
                    hw_fp,
                    json.dumps(dev),
                    json.dumps(compiler or {}),
                    json.dumps(config or {}),
                    measurement_source,
                    median_latency_us,
                    json.dumps(entries),
                    json.dumps(metadata or {}),
                    json.dumps(parity) if parity is not None else None,
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_benchmark(self, run_id: int) -> dict[str, Any] | None:
        """Fetch a single benchmark history record by ID."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM benchmark_history WHERE id = ?", (run_id,)
            ).fetchone()
            return self._row_to_benchmark(row) if row is not None else None

    def list_benchmarks(
        self, *, kernel_name: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """List recent benchmark runs ordered newest-first."""
        with self._lock, self._connect() as conn:
            if kernel_name:
                rows = conn.execute(
                    """
                    SELECT * FROM benchmark_history
                    WHERE kernel_name = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (kernel_name, max(1, limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM benchmark_history ORDER BY id DESC LIMIT ?",
                    (max(1, limit),),
                ).fetchall()
            return [self._row_to_benchmark(r) for r in rows]

    @staticmethod
    def _row_to_benchmark(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "kernel_name": row["kernel_name"],
            "kernel_path": row["kernel_path"],
            "label": row["label"],
            "source_hash": row["source_hash"],
            "hardware_fingerprint": row["hardware_fingerprint"],
            "device": json.loads(row["device_json"]),
            "compiler": json.loads(row["compiler_json"]),
            "config": json.loads(row["config_json"]),
            "measurement_source": row["measurement_source"],
            "median_latency_us": row["median_latency_us"],
            "entries": json.loads(row["entries_json"]),
            "metadata": json.loads(row["metadata_json"]),
            "parity": json.loads(row["parity_json"]) if row["parity_json"] else None,
            "created_at": row["created_at"],
        }


# Lightweight in-memory TTL cache for hardware info queries
class HardwareCache:
    """Thread-safe short-TTL cache for hardware fingerprints."""

    def __init__(self, ttl_seconds: float = 30.0) -> None:
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._value: Any = None
        self._timestamp: float = 0.0

    def get(self) -> Any:
        with self._lock:
            if self._value is not None and (time.monotonic() - self._timestamp) < self.ttl_seconds:
                return self._value
            return None

    def set(self, value: Any) -> None:
        with self._lock:
            self._value = value
            self._timestamp = time.monotonic()

    def clear(self) -> None:
        with self._lock:
            self._value = None
            self._timestamp = 0.0
