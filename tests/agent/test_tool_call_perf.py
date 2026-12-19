"""C06 perf gate: the tool call overhead (an MCP round trip for a call that does no work, key check and both log
records included) stays under 20 ms on the reference runner. A timing test: CI runs it alone.

The p95 of 100 calls is taken per round and the median of 5 rounds is judged (CHI-1182: best-of-5 let a steady slow
tail pass, CHI-1179; a fixed 20 ms failed a slower AMD EPYC runner whose py_ms is 10.56 against about 7.5 on the Xeon
the limit was tuned on). The limit scales with the runner's calibration from tests/timing_calibration.py (the one the
loop lateness gates report against): 20 ms * max(1, py_ms / 7.5). A runner at or faster than the reference keeps
20 ms. test_tool_call_gate.py shows a slowed tool path still fails it at any calibration."""

from __future__ import annotations

import pytest
from _helpers import tool_call_gate as gate
from timing_calibration import calibration  # tests/ is on sys.path

pytestmark = pytest.mark.timing


def test_tool_call_overhead_is_under_20_ms_scaled_by_the_runner(server, issue):
    limit = gate.scaled_limit(calibration())
    gate.check(gate.round_p95s(server, issue("R0")), limit)
