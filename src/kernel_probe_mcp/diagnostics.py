"""Structured error codes, exceptions, and stderr-only logging helpers.

MCP stdio transport requires stdout to contain exclusively protocol frames.
All diagnostic logs emitted by kernel-probe-mcp are routed strictly to stderr.
"""

from __future__ import annotations

import logging
import sys
from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Stable, machine-readable error codes returned by MCP tools."""

    INVALID_INPUT = "INVALID_INPUT"
    PATH_ACCESS_DENIED = "PATH_ACCESS_DENIED"
    KERNEL_FILE_NOT_FOUND = "KERNEL_FILE_NOT_FOUND"
    INVALID_KERNEL_SOURCE = "INVALID_KERNEL_SOURCE"
    ENTRY_POINT_NOT_FOUND = "ENTRY_POINT_NOT_FOUND"
    CUDA_UNAVAILABLE = "CUDA_UNAVAILABLE"
    CUDA_INIT_ERROR = "CUDA_INIT_ERROR"
    DEVICE_NOT_FOUND = "DEVICE_NOT_FOUND"
    TRITON_UNAVAILABLE = "TRITON_UNAVAILABLE"
    TORCH_UNAVAILABLE = "TORCH_UNAVAILABLE"
    COMPILATION_FAILED = "COMPILATION_FAILED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    REFERENCE_FAILED = "REFERENCE_FAILED"
    GPU_OOM = "GPU_OOM"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    WORKER_CRASHED = "WORKER_CRASHED"
    NCU_UNAVAILABLE = "NCU_UNAVAILABLE"
    NCU_PERMISSION_DENIED = "NCU_PERMISSION_DENIED"
    NCU_UNSUPPORTED_METRIC = "NCU_UNSUPPORTED_METRIC"
    NCU_FAILED = "NCU_FAILED"
    UNSUPPORTED_LAYOUT = "UNSUPPORTED_LAYOUT"
    UNSUPPORTED_HARDWARE = "UNSUPPORTED_HARDWARE"
    NUMERICAL_MISMATCH = "NUMERICAL_MISMATCH"
    CACHE_ERROR = "CACHE_ERROR"
    DB_ERROR = "DB_ERROR"
    DEPENDENCY_MISSING = "DEPENDENCY_MISSING"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class KernelProbeError(Exception):
    """Base exception carrying a stable error code and bounded detail payload."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        recoverable: bool = True,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.recoverable = recoverable
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a compact, JSON-compatible error structure."""
        payload: dict[str, Any] = {
            "status": "error",
            "error_code": self.code.value,
            "message": truncate_text(self.message, max_chars=2000),
            "recoverable": self.recoverable,
        }
        if self.hint:
            payload["hint"] = self.hint
        if self.details:
            payload["details"] = self.details
        return payload


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure stderr-only logging so stdout stays clean for MCP stdio."""
    logger = logging.getLogger("kernel_probe_mcp")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
                handler.setStream(sys.stderr)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under ``kernel_probe_mcp``."""
    configure_logging()
    return logging.getLogger(f"kernel_probe_mcp.{name}")


def truncate_text(text: str, max_chars: int = 8000) -> str:
    """Truncate text cleanly with a marker showing how many characters were omitted."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [truncated {omitted} chars]"


def truncate_lines(text: str, max_lines: int) -> tuple[str, int, bool]:
    """Return ``(possibly_truncated_text, total_line_count, was_truncated)``."""
    if not text:
        return "", 0, False
    lines = text.splitlines()
    total = len(lines)
    if max_lines <= 0 or total <= max_lines:
        return text, total, False
    return "\n".join(lines[:max_lines]), total, True


def classify_runtime_error(message: str) -> tuple[ErrorCode, str | None]:
    """Map raw CUDA/Triton/ncu error strings to structured ErrorCode + hint."""
    lower = message.lower()
    if "err_nvgpuctrperm" in lower or (
        "permission" in lower and ("counter" in lower or "profiler" in lower or "ncu" in lower)
    ):
        return (
            ErrorCode.NCU_PERMISSION_DENIED,
            "Grant NVIDIA GPU performance counter access (e.g., modprobe nvidia "
            "NVreg_RestrictProfilingToAdminUsers=0 or run with CAP_SYS_ADMIN). "
            "Alternatively, pass backend='torch' to use CUDA-event timing.",
        )
    if "out of memory" in lower or "cuda error: out of memory" in lower:
        return (
            ErrorCode.GPU_OOM,
            "Reduce tensor shapes, batch size, or tile size, or free unused GPU memory.",
        )
    if "no cuda-capable device" in lower or "cuda driver version is insufficient" in lower:
        return (
            ErrorCode.CUDA_INIT_ERROR,
            "Verify NVIDIA driver installation, CUDA_VISIBLE_DEVICES, and container GPU passthrough.",
        )
    if "invalid device ordinal" in lower:
        return (
            ErrorCode.DEVICE_NOT_FOUND,
            "Call get_gpu_info to inspect available device indices.",
        )
    if "no module named 'triton'" in lower:
        return (
            ErrorCode.TRITON_UNAVAILABLE,
            "Install Triton (`pip install kernel-probe-mcp[gpu]`).",
        )
    if "no module named 'torch'" in lower:
        return (
            ErrorCode.TORCH_UNAVAILABLE,
            "Install PyTorch with CUDA support (`pip install kernel-probe-mcp[gpu]`).",
        )
    return (ErrorCode.EXECUTION_FAILED, None)
