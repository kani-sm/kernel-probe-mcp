# kernel-probe-mcp

Production-grade Python **Model Context Protocol (MCP)** server giving AI coding agents (Claude Code, Claude Desktop, Cursor, OpenHands, etc.) structured, evidence-based feedback when compiling, inspecting, verifying, profiling, and optimizing Triton and CUDA GPU kernels.

> **Core Principle:** Never confuse measured hardware counters with analytical estimates or fallback timings. Every diagnosis cites supporting evidence and returns `insufficient_data` when evidence is lacking.

---

## 1. Architecture

```text
MCP Client (stdio JSON-RPC)
    │  stdout: protocol frames only
    │  stderr: structured diagnostic logs
    ▼
FastMCP Server (server.py)  ── official MCP Python SDK v1.x (mcp>=1.28,<2)
    ├── hardware.py        GPU fingerprinting, datasheet specs, dynamic ncu discovery
    ├── security.py        Workspace allowlist, AST validation, env allowlist
    ├── runner.py          Isolated worker subprocesses / optional container runtime
    ├── cache.py           Thread-safe SQLite (WAL) IR cache & benchmark history DB
    ├── ir_inspector.py    TTIR/TTGIR/LLIR/PTX/SASS extraction, heuristic scan & diffs
    ├── profiler.py        Nsight Compute (ncu) backend + PyTorch CUDA-event fallback
    ├── parity.py          Operation-specific edge-case generator & numerical comparison
    ├── optimizer.py       Evidence-backed bottleneck diagnosis & hypotheses
    ├── benchmark.py       Fresh reproducible comparisons & version regression detection
    ├── models.py          Pydantic v2 request/response schemas
    ├── config.py          KERNEL_PROBE_* environment configuration
    └── diagnostics.py     Stable ErrorCode enum & stderr-only logging
```

Designed with `vendor` / `backend_family` abstractions so future AMD ROCm (`amdgcn` / `hsaco`) backends can be added without redesigning schemas or server transport.

---

## 2. Requirements & Installation

- **Python:** 3.11+
- **Core dependencies:** `mcp>=1.28.0,<2.0.0` (pinned to official SDK v1.x for `mcp.server.fastmcp.FastMCP`; SDK v2.x renamed `FastMCP` to `MCPServer`), `pydantic>=2.7,<3`, `numpy>=1.26,<3`.
- **Optional GPU dependencies:** PyTorch with CUDA support, Triton (`>=2.2.0`).
- **Optional profiling/binary tools:** NVIDIA Nsight Compute (`ncu`), `cuobjdump`, `nvdisasm`, `nvidia-smi`.

The server **starts cleanly without CUDA, PyTorch, Triton, or `ncu`**.

```bash
# Core install with reproducible lockfile (uv)
cd kernel-probe-mcp
uv sync --extra dev

# GPU host (install PyTorch CUDA wheel matching your driver, then extras)
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[gpu,dev]"
```

### Nsight Compute Installation

Install via the CUDA Toolkit or NVIDIA Nsight Compute standalone package and ensure `ncu` is on `PATH` (or set `KERNEL_PROBE_NCU_PATH=/path/to/ncu`).

---

## 3. Execution Security Model

All user-provided kernel modules are treated as untrusted:

- **Workspace confinement:** `kernel_path` must resolve inside `KERNEL_PROBE_ALLOWED_WORKSPACES` (default: current working directory) and end in `.py`.
- **No arbitrary inline snippets:** Tools accept validated file paths and structured symbol names / JSON specs only.
- **Process isolation:** Compilations, profiling runs, and parity checks execute in separate worker processes (`start_new_session=True`, no `shell=True`) with JSON-file IPC so kernel `print()` output never corrupts MCP stdio frames.
- **Timeouts & cleanup:** Exceeding `timeout_s` kills the entire process group (`SIGTERM`, then `SIGKILL`).
- **Environment allowlist:** Workers receive only allowlisted variables (`PATH`, `CUDA_VISIBLE_DEVICES`, `TRITON_CACHE_DIR`, etc.).
- **Optional resource limits:** Set `KERNEL_PROBE_WORKER_MEMORY_MB` and `KERNEL_PROBE_WORKER_CPU_S`.
- **Optional container mode:** Set `KERNEL_PROBE_ISOLATION_MODE=container` and `KERNEL_PROBE_CONTAINER_IMAGE=<image>` to wrap workers in `--network=none --read-only --pids-limit=256 --security-opt=no-new-privileges`.

> **Security Limitation:** A plain Linux subprocess provides crash/timeout isolation and environment hygiene — it is **not** a hard OS security boundary against malicious Python code. Use `KERNEL_PROBE_ISOLATION_MODE=container` (or a hardened VM) for untrusted third-party kernels.

---

## 4. Available MCP Tools

| Tool | Purpose |
| --- | --- |
| `get_gpu_info` | Hardware fingerprint, datasheet theoretical specs (`is_theoretical=true`), CUDA/PyTorch/Triton versions, `ncu` availability & supported metrics. |
| `inspect_triton_ir` | Compile a Triton kernel in a worker, extract TTIR/TTGIR/LLIR/PTX/SASS, metadata, heuristic structural summary, and unified diff vs previous cached compile. |
| `profile_kernel` | Measure kernel via dynamic `ncu` counters or PyTorch CUDA-event fallback; clearly labels `available_metrics` vs `unavailable_metrics` and `fallback_reason`. |
| `check_numerical_parity` | Compare Triton vs PyTorch reference across normal + adversarial cases (prime, non-pow2, odd, unaligned, non-contiguous, transposed, zero-size, extreme, NaN/Inf). |
| `analyze_kernel_performance` | Synthesize profiling + IR metadata into ranked bottleneck findings and testable optimization hypotheses. |
| `benchmark_kernel` | Run fresh reproducible baseline vs candidate benchmarks with conservative statistical checks and optional SQLite history persistence. |
| `compare_kernel_versions` | Compare two recorded SQLite runs to detect latency, register, spill, shared memory, and parity regressions. |

### Example Tool Calls

```json
// inspect_triton_ir
{
  "kernel_path": "/path/to/kernel-probe-mcp/tests/fixtures/sample_vec_add.py",
  "kernel_name": "vector_add_kernel",
  "wrapper_name": "get_compile_spec",
  "stages": ["ttir", "ttgir", "ptx", "sass"],
  "max_lines_per_stage": 200
}

// profile_kernel
{
  "kernel_path": "/path/to/kernel-probe-mcp/tests/fixtures/sample_vec_add.py",
  "kernel_name": "vector_add_kernel",
  "launcher_fn": "launch_vec_add",
  "backend": "auto",
  "warmup_iters": 10,
  "profile_iters": 50,
  "bytes_per_call": 12582912
}

// check_numerical_parity
{
  "kernel_path": "/path/to/kernel-probe-mcp/tests/fixtures/sample_vec_add.py",
  "triton_fn": "triton_vector_add",
  "reference_fn": "torch_vector_add_ref",
  "dtypes": ["float16", "float32"],
  "rtol": 1e-3,
  "atol": 1e-3,
  "test_edge_cases": true
}
```

---

## 5. MCP Client Configuration

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "kernel-probe": {
      "command": "/path/to/kernel-probe-mcp/.venv/bin/kernel-probe-mcp",
      "env": {
        "KERNEL_PROBE_ALLOWED_WORKSPACES": "/path/to/your/kernels",
        "KERNEL_PROBE_CACHE_DIR": "/path/to/.cache/kernel-probe-mcp",
        "KERNEL_PROBE_LOG_LEVEL": "INFO"
      }
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "kernel-probe": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/kernel-probe-mcp", "kernel-probe-mcp"],
      "env": {
        "KERNEL_PROBE_ALLOWED_WORKSPACES": "/path/to/your/kernels"
      }
    }
  }
}
```

### Claude Code

```bash
claude mcp add kernel-probe --env KERNEL_PROBE_ALLOWED_WORKSPACES=/path/to/your/kernels -- /path/to/kernel-probe-mcp/.venv/bin/kernel-probe-mcp
```

---

## 6. Profiling Permissions (`ERR_NVGPUCTRPERM`)

By default on Linux, NVIDIA restricts hardware performance counters to admin users. If `ncu` fails with `ERR_NVGPUCTRPERM`:

1. **Recommended (driver parameter):**
   Add `options nvidia NVreg_RestrictProfilingToAdminUsers=0` to `/etc/modprobe.d/nvidia-profiler.conf`, rebuild initramfs if needed, and reboot (or reload the `nvidia` module).
2. **Docker / Kubernetes:** Pass `--cap-add=CAP_SYS_ADMIN` (understand the privilege implications before using on shared hosts).
3. **Fallback:** Call `profile_kernel` with `backend="auto"` or `backend="torch"` to collect CUDA-event latency timing without hardware counters.

---

## 7. Running Tests

```bash
# Offline unit + MCP protocol + worker isolation tests (no GPU required)
uv run pytest -m "not gpu and not ncu"

# Optional live GPU integration tests (requires CUDA + PyTorch + Triton)
uv run pytest -m gpu

# Lint check
uv run ruff check src tests

# Offline overhead microbenchmark
uv run python tests/benchmarks/bench_overhead.py
```

---

## 8. Troubleshooting

- **`PATH_ACCESS_DENIED`:** Add the kernel's directory to `KERNEL_PROBE_ALLOWED_WORKSPACES` (colon-separated on Linux).
- **`CUDA_UNAVAILABLE`:** Check `get_gpu_info` output, `nvidia-smi`, `CUDA_VISIBLE_DEVICES`, and PyTorch CUDA wheel installation.
- **`NCU_PERMISSION_DENIED`:** See Section 6 (`ERR_NVGPUCTRPERM`).
- **SASS unavailable:** Ensure `cuobjdump` or `nvdisasm` from the CUDA Toolkit is installed and on `PATH`.
- **Stdout corruption:** Never use `print()` inside server extensions; all internal logging uses `kernel_probe_mcp.diagnostics.get_logger`, which writes strictly to `stderr`.

---

## 9. Known Limitations & Deferred Features

- **Heuristic IR analysis:** Structural instruction counts use regex scanning (labeled `analysis_method: "heuristic_text_scan"`), not full MLIR/PTX semantic CFG/DFG parsing.
- **Subprocess isolation:** Not a sandbox against hostile code; use container mode for untrusted workloads.
- **AMD ROCm & CUDA C++ source compilation:** Architecture supports future extension (`vendor`, `backend_family`), but live compilation/profiling currently targets NVIDIA Triton kernels only.
- **Statistical testing:** Uses a conservative sample-size + Welch-like spread check without SciPy.
- **GPU verification:** In environments without NVIDIA hardware, live GPU/Triton/`ncu` integration tests are skipped and explicitly reported as unverified.

## License

MIT — see [LICENSE](LICENSE).
