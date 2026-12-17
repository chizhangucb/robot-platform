"""The C06 tool call overhead gate (CHI-1177): an MCP round trip for a call that does no work stays under 20 ms.

One round is 100 timed calls after warm-up; its p95 is the round's number. A shared runner's scheduler only ever adds
time to a call, so the best (lowest) round p95 bounds the real cost from above and a noisy tail in one round cannot
fail the gate. A real slowdown of the tool path is in every round, so it still does. The limit never moves.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import anyio

LIMIT_MS = 20.0
CALLS = 100
WARMUP = 20
ROUNDS = 5


def p95(xs: list[float]) -> float:
    assert xs and not any(x != x for x in xs), "call timings must be numbers"  # fail closed
    s = sorted(xs)
    return s[int(len(s) * 0.95)]


def round_p95s(server, key: str, *, rounds: int = ROUNDS, calls: int = CALLS, warmup: int = WARMUP,
               limit_ms: float = LIMIT_MS, tool: str = "cell_status_v1",
               between: Callable[[], None] | None = None) -> list[float]:
    """The p95 (ms) of each round of ``calls`` round trips, stopping at the first round under ``limit_ms``."""
    from mcp import Client

    from rplat.agent.server import mcp_server

    out: list[float] = []

    async def go():
        async with Client(mcp_server(server, default_key=key)) as c:
            for _ in range(warmup):
                assert not (await c.call_tool(tool, {})).is_error
            for _ in range(rounds):
                took = []
                for _ in range(calls):
                    t = time.perf_counter()
                    r = await c.call_tool(tool, {})
                    took.append((time.perf_counter() - t) * 1000)
                    assert not r.is_error
                out.append(p95(took))
                if out[-1] < limit_ms:
                    return
                if between:
                    between()

    anyio.run(go)
    return out


def check(rounds_ms: list[float], limit_ms: float = LIMIT_MS) -> None:
    """Fail unless the best round p95 is under the limit; the message lists every round."""
    assert rounds_ms, "no round was measured, so the gate has nothing to pass"
    assert not any(x != x for x in rounds_ms), f"a round p95 is NaN, so the measurement is not trusted: {rounds_ms}"
    best = min(rounds_ms)
    assert best < limit_ms, (f"tool call p95 over {limit_ms} ms in every one of {len(rounds_ms)} rounds of "
                             f"{CALLS} calls: best {best:.2f} ms, rounds {[round(x, 2) for x in rounds_ms]}")
