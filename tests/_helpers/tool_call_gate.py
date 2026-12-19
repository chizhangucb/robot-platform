"""The C06 tool call overhead gate (CHI-1177, CHI-1182): an MCP round trip for a call that does no work stays under
20 ms on the reference runner, and under 20 ms scaled by how slow the runner is on a slower one.

One round is 100 timed calls after warm-up; its p95 is the round's number. The verdict is the median of 5 rounds: one
noisy round (a shared runner's scheduler only ever adds time) cannot fail it, and a steady slow tail cannot pass on one
lucky round the way best-of-5 let it (CHI-1179). A real slowdown of the tool path is in every round, so it fails.

The limit scales with the runner: ``LIMIT_MS * max(1, py_ms / PY_REF_MS)``, where ``py_ms`` is the pure Python speed
from ``tests/timing_calibration.py`` (the one calibration the loop lateness gates report against). On a runner at or
faster than the reference the limit stays 20 ms.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable

import anyio

LIMIT_MS = 20.0
#: py_ms of the runners this gate was tuned on (Intel Xeon, about 7.5 ms). A faster runner is not given a tighter limit.
PY_REF_MS = 7.5
CALLS = 100
WARMUP = 20
ROUNDS = 5


def p95(xs: list[float]) -> float:
    assert xs and not any(x != x for x in xs), "call timings must be numbers"  # fail closed
    s = sorted(xs)
    return s[int(len(s) * 0.95)]


def scaled_limit(cal: dict) -> float:
    """20 ms scaled by the runner's pure Python speed; a calibration with no usable ``py_ms`` is refused."""
    try:
        py = float(cal["py_ms"])
    except (KeyError, TypeError, ValueError):
        py = float("nan")
    assert math.isfinite(py) and py > 0, f"the runner calibration has no usable py_ms, so the limit is unknown: {cal!r}"
    return LIMIT_MS * max(1.0, py / PY_REF_MS)


def round_p95s(
    server,
    key: str,
    *,
    rounds: int = ROUNDS,
    calls: int = CALLS,
    warmup: int = WARMUP,
    tool: str = "cell_status_v1",
    between: Callable[[], None] | None = None,
) -> list[float]:
    """The p95 (ms) of each of ``rounds`` rounds of ``calls`` round trips."""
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
                if between:
                    between()

    anyio.run(go)
    return out


def check(rounds_ms: list[float], limit_ms: float = LIMIT_MS) -> None:
    """Fail unless the median round p95 is under the limit; the message lists every round."""
    assert rounds_ms, "no round was measured, so the gate has nothing to pass"
    assert not any(x != x for x in rounds_ms), f"a round p95 is NaN, so the measurement is not trusted: {rounds_ms}"
    assert math.isfinite(limit_ms) and limit_ms > 0, f"the limit must be a positive number: {limit_ms}"
    med = statistics.median(rounds_ms)
    assert med < limit_ms, (
        f"tool call p95 over {limit_ms:.1f} ms in the median of {len(rounds_ms)} rounds of "
        f"{CALLS} calls: median {med:.2f} ms, rounds {[round(x, 2) for x in rounds_ms]}"
    )
