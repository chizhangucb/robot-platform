"""The tool call perf gate still catches a real regression (CHI-1177): the best-of-rounds p95 is not a way to pass.
A sleep is added to the tool's handler, so it only ever adds time and the verdict does not depend on runner speed."""
from __future__ import annotations

import time

import pytest
from _helpers import tool_call_gate as gate


def test_a_25_ms_slowdown_in_the_tool_path_fails_the_gate_in_every_round(server, issue, monkeypatch):
    real = type(server)._do_cell_status_v1

    def slow(self, grant):
        time.sleep(0.025)
        return real(self, grant)

    monkeypatch.setattr(type(server), "_do_cell_status_v1", slow)
    rounds = gate.round_p95s(server, issue("R0"), rounds=3, calls=20, warmup=2)
    assert len(rounds) == 3 and min(rounds) >= 25.0  # every round saw it: no round is "clean"
    with pytest.raises(AssertionError, match="over 20.0 ms in every one of 3 rounds"):
        gate.check(rounds)


def test_one_noisy_round_does_not_fail_the_gate_but_a_slow_best_round_does():
    gate.check([43.0, 9.0, 31.0])
    with pytest.raises(AssertionError):
        gate.check([43.0, 25.0, 31.0])

@pytest.mark.parametrize("rounds", [[], [float("nan")], [43.0, float("nan"), 9.0], [float("nan"), 9.0]])
def test_the_gate_fails_closed_on_nothing_or_nan(rounds):
    with pytest.raises(AssertionError, match="no round|NaN"):
        gate.check(rounds)


def test_a_nan_timing_is_refused_not_ranked():
    with pytest.raises(AssertionError, match="numbers"):
        gate.p95([float("nan")] * 95 + [5.0] * 5)


def test_the_gate_stops_at_the_first_clean_round(server, issue):
    assert len(gate.round_p95s(server, issue("R0"), rounds=5, calls=10, warmup=2, limit_ms=1e6)) == 1
