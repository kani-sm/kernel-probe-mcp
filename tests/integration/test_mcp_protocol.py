"""Integration tests verifying the real MCP server over stdio transport."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED_TOOLS = {
    "inspect_triton_ir",
    "profile_kernel",
    "check_numerical_parity",
    "get_gpu_info",
    "analyze_kernel_performance",
    "benchmark_kernel",
    "compare_kernel_versions",
}


def _parse_tool_result(result) -> dict:
    """Extract JSON dict from MCP CallToolResult."""
    if getattr(result, "structuredContent", None):
        sc = result.structuredContent
        if isinstance(sc, dict) and "result" in sc and isinstance(sc["result"], dict):
            return sc["result"]
        if isinstance(sc, dict):
            return sc
    assert result.content, "Expected non-empty content block"
    return json.loads(result.content[0].text)


def _server_params(tmp_path: Path, allowed_ws: Path) -> StdioServerParameters:
    env = dict(os.environ)
    env["KERNEL_PROBE_ALLOWED_WORKSPACES"] = str(allowed_ws)
    env["KERNEL_PROBE_CACHE_DIR"] = str(tmp_path / "cache")
    env["KERNEL_PROBE_LOG_LEVEL"] = "INFO"
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env.get('PYTHONPATH', '')}"
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "kernel_probe_mcp.server"],
        env=env,
    )


async def test_mcp_stdio_discovery_and_invocations(tmp_path: Path) -> None:
    fixtures_dir = Path(__file__).resolve().parent.parent / "fixtures"
    params = _server_params(tmp_path, fixtures_dir)

    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        # 1. Discover all 7 tools with accurate schemas
        listed = await session.list_tools()
        names = {t.name for t in listed.tools}
        assert EXPECTED_TOOLS.issubset(names), f"Missing tools: {EXPECTED_TOOLS - names}"
        for tool in listed.tools:
            assert tool.description
            assert tool.inputSchema.get("type") == "object"

        # 2. Call get_gpu_info (must succeed even without CUDA)
        gpu_res = _parse_tool_result(await session.call_tool("get_gpu_info", {"refresh": True}))
        assert gpu_res["status"] == "success"
        assert "cuda_available" in gpu_res
        assert "available_profilers" in gpu_res

        # 3. Call analyze_kernel_performance
        analysis = _parse_tool_result(
            await session.call_tool(
                "analyze_kernel_performance",
                {
                    "profile_result": {
                        "measurement_source": "torch_cuda_events",
                        "latency_us": {"median": 5.0},
                        "hardware_metrics": {},
                    },
                    "ir_result": {"metadata": {"registers_per_thread": 160}},
                },
            )
        )
        assert analysis["status"] == "success"
        assert analysis["primary_bottleneck"] != "insufficient_data"

        # 4. Path security rejection outside allowed workspace
        denied = _parse_tool_result(
            await session.call_tool(
                "inspect_triton_ir",
                {
                    "kernel_path": "/etc/passwd",
                    "kernel_name": "vector_add_kernel",
                },
            )
        )
        assert denied["status"] == "error"
        assert denied["error_code"] in {"INVALID_INPUT", "PATH_ACCESS_DENIED"}

        # 5. compare_kernel_versions with no history returns structured error
        cmp_err = _parse_tool_result(
            await session.call_tool("compare_kernel_versions", {"kernel_name": "missing"})
        )
        assert cmp_err["status"] == "error"
        assert cmp_err["error_code"] == "INVALID_INPUT"

        # 6. Concurrent tool invocations do not corrupt state or stdio framing
        results = await asyncio.gather(
            session.call_tool("get_gpu_info", {}),
            session.call_tool("get_gpu_info", {"refresh": True}),
            session.call_tool(
                "analyze_kernel_performance",
                {"profile_result": {"measurement_source": "unavailable"}},
            ),
        )
        parsed = [_parse_tool_result(r) for r in results]
        assert all(p["status"] == "success" for p in parsed)
        assert parsed[2]["primary_bottleneck"] == "insufficient_data"
