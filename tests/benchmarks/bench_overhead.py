"""Offline microbenchmark for kernel-probe-mcp parsing, analysis, and cache overhead."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from kernel_probe_mcp.cache import ProbeStore, build_compilation_cache_key
from kernel_probe_mcp.ir_inspector import build_structural_summary
from kernel_probe_mcp.profiler import parse_ncu_csv

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def main() -> None:
    ptx = (FIXTURES / "sample_ptx.txt").read_text(encoding="utf-8")
    ttgir = (FIXTURES / "sample_ttgir.txt").read_text(encoding="utf-8")
    ncu_csv = (FIXTURES / "sample_ncu.csv").read_text(encoding="utf-8")

    t0 = time.perf_counter()
    for _ in range(200):
        build_structural_summary({"ttgir": ttgir, "ptx": ptx})
    print(f"build_structural_summary (200x): {(time.perf_counter() - t0)*1000:.2f} ms")

    t0 = time.perf_counter()
    for _ in range(200):
        parse_ncu_csv(ncu_csv)
    print(f"parse_ncu_csv (200x): {(time.perf_counter() - t0)*1000:.2f} ms")

    with tempfile.TemporaryDirectory() as tmp:
        store = ProbeStore(Path(tmp) / "bench.db")
        t0 = time.perf_counter()
        for i in range(100):
            key = build_compilation_cache_key(source_hash=f"h{i}", kernel_name="vec")
            store.put_compilation(
                cache_key=key,
                kernel_name="vec",
                source_hash=f"h{i}",
                metadata={"num_warps": 4},
                representations={"ptx": {"available": True, "content": ptx}},
                structural_summary={},
            )
            store.get_compilation(key)
        print(f"SQLite cache write+read (100x): {(time.perf_counter() - t0)*1000:.2f} ms")


if __name__ == "__main__":
    main()
