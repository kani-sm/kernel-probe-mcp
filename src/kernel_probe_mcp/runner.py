"""Isolated worker process execution for kernel compilation, profiling, and parity.

Workers communicate strictly via a JSON result file so arbitrary stdout/stderr
noise from user kernels, Triton autotuning, or CUDA drivers never corrupts
either IPC or the MCP server's stdio protocol stream.

Every worker runs:
- Without ``shell=True``
- In a dedicated process session (``start_new_session=True``) so timeouts kill
  the full descendant process tree (including ``ncu`` / ``ptxas`` children)
- With an allowlisted environment from ``security.build_sanitized_env``
- With optional Linux ``rlimit`` CPU and address-space limits
- Optionally wrapped inside a configured container runtime when
  ``KERNEL_PROBE_ISOLATION_MODE=container``.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ServerConfig
from .diagnostics import (
    ErrorCode,
    KernelProbeError,
    classify_runtime_error,
    get_logger,
    truncate_text,
)
from .security import build_sanitized_env, clamp_timeout

logger = get_logger("runner")


@dataclass(frozen=True)
class WorkerResult:
    """Outcome returned by an isolated worker execution."""

    ok: bool
    payload: dict[str, Any]
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float


def _make_preexec_limits(memory_limit_mb: int | None, cpu_limit_s: int | None) -> Any:
    """Return a preexec_fn applying POSIX resource limits when configured."""
    if os.name != "posix" or (memory_limit_mb is None and cpu_limit_s is None):
        return None

    def _apply_limits() -> None:
        import resource

        if cpu_limit_s is not None and cpu_limit_s > 0:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s + 5))
        if memory_limit_mb is not None and memory_limit_mb > 0:
            limit_bytes = memory_limit_mb * 1024 * 1024
            # Some CUDA runtimes reserve large virtual address ranges.
            with contextlib.suppress(OSError, ValueError):
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    return _apply_limits


def _kill_process_group(proc: subprocess.Popen[str], grace_s: float = 1.5) -> None:
    """Terminate a worker process and all of its descendants cleanly."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, OSError):
        return

    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)

    try:
        if os.name == "posix":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, OSError):
        pass
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=2.0)


def build_container_command(
    config: ServerConfig,
    *,
    inner_cmd: list[str],
    mount_paths: list[Path],
    env: dict[str, str],
) -> list[str]:
    """Construct a hardened container CLI command when isolation_mode='container'."""
    if not config.container_image:
        raise KernelProbeError(
            ErrorCode.INVALID_INPUT,
            "KERNEL_PROBE_ISOLATION_MODE=container requires KERNEL_PROBE_CONTAINER_IMAGE.",
        )

    cmd = [
        config.container_runtime,
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=512m",
        "--pids-limit=256",
        "--security-opt=no-new-privileges",
    ]
    if config.worker_memory_limit_mb:
        cmd.extend(["--memory", f"{config.worker_memory_limit_mb}m"])
    if env.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        cmd.extend(["--gpus", f"device={env['CUDA_VISIBLE_DEVICES']}"])

    seen_dirs: set[str] = set()
    for p in mount_paths:
        directory = str(p.resolve().parent if p.is_file() else p.resolve())
        if directory not in seen_dirs:
            seen_dirs.add(directory)
            cmd.extend(["-v", f"{directory}:{directory}:rw"])

    for key in ("CUDA_VISIBLE_DEVICES", "TRITON_CACHE_DIR", "PYTHONUNBUFFERED"):
        if key in env:
            cmd.extend(["-e", f"{key}={env[key]}"])

    cmd.append(config.container_image)
    cmd.extend(inner_cmd)
    return cmd


def run_worker_script(
    script_code: str,
    task_payload: dict[str, Any],
    *,
    config: ServerConfig,
    timeout_s: int | None = None,
    device_id: int | None = None,
    cancel_event: threading.Event | None = None,
    extra_env: dict[str, str] | None = None,
    mount_paths: list[Path] | None = None,
    command_prefix: list[str] | None = None,
) -> WorkerResult:
    """Execute ``script_code`` in an isolated subprocess with structured JSON IPC.

    The worker receives two CLI arguments:
    - ``sys.argv[1]``: path to input JSON payload file
    - ``sys.argv[2]``: path to output JSON result file
    """
    effective_timeout = clamp_timeout(timeout_s, config)
    env = build_sanitized_env(config, device_id=device_id, extra=extra_env)

    # Ensure package src directory is importable inside the worker if editable/local.
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{existing_py}" if existing_py else pkg_parent

    with tempfile.TemporaryDirectory(prefix="kernel_probe_worker_") as tmpdir:
        tmp = Path(tmpdir)
        script_path = tmp / "worker.py"
        input_path = tmp / "input.json"
        output_path = tmp / "output.json"

        script_path.write_text(script_code, encoding="utf-8")
        input_path.write_text(json.dumps(task_payload), encoding="utf-8")

        base_cmd = [sys.executable, str(script_path), str(input_path), str(output_path)]
        inner_cmd = list(command_prefix) + base_cmd if command_prefix else base_cmd

        if config.isolation_mode == "container":
            all_mounts = [tmp, *(mount_paths or [])]
            cmd = build_container_command(
                config, inner_cmd=inner_cmd, mount_paths=all_mounts, env=env
            )
            preexec_fn = None
        else:
            cmd = inner_cmd
            preexec_fn = _make_preexec_limits(
                config.worker_memory_limit_mb, config.worker_cpu_limit_s
            )

        start = time.monotonic()
        logger.debug("Launching worker (timeout=%ss): %s", effective_timeout, cmd[:4])

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                start_new_session=(os.name == "posix"),
                preexec_fn=preexec_fn,
                shell=False,
            )
        except OSError as exc:
            raise KernelProbeError(
                ErrorCode.WORKER_CRASHED,
                f"Failed to start worker process: {exc}",
            ) from exc

        stdout = ""
        stderr = ""
        stdout_buf: list[str] = []
        stderr_buf: list[str] = []

        def _drain(stream: Any, target: list[str]) -> None:
            try:
                if stream is not None:
                    target.append(stream.read())
            except Exception:
                pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_buf), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_buf), daemon=True)
        t_out.start()
        t_err.start()

        deadline = start + effective_timeout
        timed_out = False
        cancelled = False

        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _kill_process_group(proc)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_process_group(proc)
                break
            time.sleep(0.05)

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        elapsed_s = round(time.monotonic() - start, 4)
        stdout = "".join(stdout_buf)
        stderr = "".join(stderr_buf)

        if cancelled:
            raise KernelProbeError(
                ErrorCode.CANCELLED,
                "Worker execution was cancelled.",
                details={"elapsed_s": elapsed_s},
            )

        if timed_out:
            raise KernelProbeError(
                ErrorCode.TIMEOUT,
                f"Worker execution exceeded timeout of {effective_timeout}s and was terminated.",
                details={
                    "timeout_s": effective_timeout,
                    "elapsed_s": elapsed_s,
                    "stderr_tail": truncate_text(stderr[-1500:], 1500),
                },
                hint="Increase timeout_s, reduce input shapes/iterations, or check for GPU hangs.",
            )

        returncode = proc.returncode if proc.returncode is not None else -1

        if output_path.exists():
            try:
                payload = json.loads(output_path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    payload = {"status": "error", "message": "Invalid worker payload type."}
            except (OSError, json.JSONDecodeError) as exc:
                raise KernelProbeError(
                    ErrorCode.WORKER_CRASHED,
                    f"Worker wrote unreadable JSON output: {exc}",
                    details={"returncode": returncode, "stderr_tail": truncate_text(stderr[-1500:], 1500)},
                ) from exc
            return WorkerResult(
                ok=(returncode == 0 and payload.get("status") != "error"),
                payload=payload,
                returncode=returncode,
                stdout=truncate_text(stdout, 8000),
                stderr=truncate_text(stderr, 8000),
                elapsed_s=elapsed_s,
            )

        # No output JSON produced -> crash or external tool failure
        combined = (stderr or stdout or "").strip()
        code, hint = classify_runtime_error(combined)
        if code == ErrorCode.EXECUTION_FAILED and returncode != 0:
            code = ErrorCode.WORKER_CRASHED
        raise KernelProbeError(
            code,
            truncate_text(combined or f"Worker exited with status {returncode} without output.", 2000),
            details={"returncode": returncode, "elapsed_s": elapsed_s},
            hint=hint,
        )
