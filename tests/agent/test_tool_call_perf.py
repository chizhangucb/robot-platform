"""C06 perf gate: the tool call overhead (an MCP round trip for a call that does no work, key check and both log
records included) stays under 20 ms. A timing test: CI runs it alone. The p95 is the best of up to 5 rounds of 100
calls (CHI-1177: a noisy tail on a shared runner failed single-round runs about 1 in 3, p95 38 to 43 ms with p50
5.5 ms); test_tool_call_gate.py shows a slowed tool path still fails it."""
from __future__ import annotations

import pytest
from _helpers import tool_call_gate as gate

pytestmark = pytest.mark.timing


def test_tool_call_overhead_is_under_20_ms(server, issue):
    gate.check(gate.round_p95s(server, issue("R0")))
