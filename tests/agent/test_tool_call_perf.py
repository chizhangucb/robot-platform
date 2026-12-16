"""C06 perf gate: the tool call overhead (an MCP round trip for a call that does no work, key check and both log
records included) stays under 20 ms. A timing test: CI runs it alone."""
from __future__ import annotations

import time

import anyio
import pytest

pytestmark = pytest.mark.timing

LIMIT_MS = 20.0


def test_tool_call_overhead_is_under_20_ms(server, issue):
    from mcp import Client

    from rplat.agent.server import mcp_server

    k = issue("R0")
    took: list[float] = []

    async def go():
        async with Client(mcp_server(server, default_key=k)) as c:
            for i in range(120):
                t = time.perf_counter()
                r = await c.call_tool("cell_status_v1", {})
                if i >= 20:  # after warm-up
                    took.append((time.perf_counter() - t) * 1000)
                assert not r.is_error

    anyio.run(go)
    took.sort()
    p95 = took[int(len(took) * 0.95)]
    assert p95 < LIMIT_MS, f"tool call p95 {p95:.2f} ms over {LIMIT_MS} ms (p50 {took[len(took) // 2]:.2f} ms)"
