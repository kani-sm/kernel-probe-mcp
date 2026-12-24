"""Integration tests for isolated worker execution, timeouts, security, and optional live GPU."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from kernel_probe_mcp.config import ServerConfig
from kernel_probe_mcp.diagnostics import ErrorCode, KernelProbeError
from kernel_probe_mcp.runner import run_worker_script
from kernel_probe_mcp.security import (
    build_sanitized_env,
    validate_kernel_path,
    validate_python_source,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_worker_json_ipc_survives_stdout_noise(tmp_path: Path) -> None:
    cfg = ServerConfig(allowed_workspaces=(tmp_path,), cache_dir=tmp_path / "cache")
    script = """
import json, sys
from pathlib import Path
print("NOISY USER KERNEL LOG TO STDOUT")
print("NOISY STDERR", file=sys.stderr)
task = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps({"status": "success", "echo": task["val"] * 2}))
"""
    res = run_worker_script(script, {"val": 21}, config=cfg, timeout_s=10)
    assert res.ok is True
    assert res.payload == {"status": "success", "echo": 42}
    assert "NOISY USER KERNEL LOG" in res.stdout


def test_worker_timeout_kills_process_tree(tmp_path: Path) -> None:
    cfg = ServerConfig(allowed_workspaces=(tmp_path,), cache_dir=tmp_path / "cache")
    pid_file = tmp_path / "child.pid"
    script = f"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open({str(pid_file)!r}, "w").write(str(child.pid))
time.sleep(60)
"""
    with pytest.raises(KernelProbeError) as exc_info:
        run_worker_script(script, {}, config=cfg, timeout_s=1)
    assert exc_info.value.code == ErrorCode.TIMEOUT

    # Verify child spawned by worker was also terminated with process group kill
    if pid_file.exists():
        child_pid = int(pid_file.read_text().strip())
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)


def test_worker_cancellation(tmp_path: Path) -> None:
    cfg = ServerConfig(allowed_workspaces=(tmp_path,), cache_dir=tmp_path / "cache")
    cancel = threading.Event()
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    try:
        with pytest.raises(KernelProbeError) as exc_info:
            run_worker_script(
                "import time; time.sleep(30)",
                {},
                config=cfg,
                timeout_s=15,
                cancel_event=cancel,
            )
        assert exc_info.value.code == ErrorCode.CANCELLED
    finally:
        timer.cancel()


def test_worker_crash_returns_structured_error(tmp_path: Path) -> None:
    cfg = ServerConfig(allowed_workspaces=(tmp_path,), cache_dir=tmp_path / "cache")
    with pytest.raises(KernelProbeError) as exc_info:
        run_worker_script("import sys; sys.stderr.write('boom'); sys.exit(3)", {}, config=cfg)
    assert exc_info.value.code == ErrorCode.WORKER_CRASHED
    assert "boom" in exc_info.value.message


def test_security_workspace_validation_and_env_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "allowed"
    ws.mkdir()
    good = ws / "kernel.py"
    good.write_text("import os\ndef run():\n    os.system('echo hi')\n", encoding="utf-8")

    cfg = ServerConfig(allowed_workspaces=(ws,), cache_dir=tmp_path / "cache")
    assert validate_kernel_path(str(good), cfg) == good.resolve()

    _, warnings = validate_python_source(good, expected_symbols=["run"])
    assert any("os.system" in w for w in warnings)

    with pytest.raises(KernelProbeError) as exc_miss:
        validate_python_source(good, expected_symbols=["nonexistent"])
    assert exc_miss.value.code == ErrorCode.ENTRY_POINT_NOT_FOUND

    outside = tmp_path / "outside.py"
    outside.write_text("def run(): pass\n", encoding="utf-8")
    with pytest.raises(KernelProbeError) as exc_denied:
        validate_kernel_path(str(outside), cfg)
    assert exc_denied.value.code == ErrorCode.PATH_ACCESS_DENIED

    monkeypatch.setenv("SUPER_SECRET_TOKEN", "do-not-leak")
    env = build_sanitized_env(cfg, device_id=0)
    assert "SUPER_SECRET_TOKEN" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.gpu
def test_live_gpu_vec_add_smoke(tmp_path: Path) -> None:
    """Optional GPU integration test (run with `pytest -m gpu`)."""
    from kernel_probe_mcp.cache import ProbeStore
    from kernel_probe_mcp.ir_inspector import inspect_triton_ir
    from kernel_probe_mcp.models import InspectIRRequest, ParityRequest, ProfileKernelRequest
    from kernel_probe_mcp.parity import check_numerical_parity
    from kernel_probe_mcp.profiler import profile_kernel

    cfg = ServerConfig(allowed_workspaces=(FIXTURES,), cache_dir=tmp_path / "cache")
    store = ProbeStore.from_config(cfg)
    vec_path = str(FIXTURES / "sample_vec_add.py")

    ir = inspect_triton_ir(
        InspectIRRequest(
            kernel_path=vec_path,
            kernel_name="vector_add_kernel",
            wrapper_name="get_compile_spec",
            stages=["ttir", "ttgir", "ptx"],
        ),
        cfg,
        store,
    )
    assert ir.status == "success"
    assert ir.representations["ptx"].available is True

    prof = profile_kernel(
        ProfileKernelRequest(
            kernel_path=vec_path,
            kernel_name="vector_add_kernel",
            launcher_fn="launch_vec_add",
            backend="auto",
            bytes_per_call=3 * 1048576 * 4,
        ),
        cfg,
    )
    assert prof.status == "success"
    assert prof.latency_us is not None

    par = check_numerical_parity(
        ParityRequest(
            kernel_path=vec_path,
            triton_fn="triton_vector_add",
            reference_fn="torch_vector_add_ref",
            dtypes=["float16", "float32"],
            custom_shapes=[[1024], [1021]],
            test_edge_cases=False,
        ),
        cfg,
    )
    assert par.status == "success"
    assert par.overall_pass is True
