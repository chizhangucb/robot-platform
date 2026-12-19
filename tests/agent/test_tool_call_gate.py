"""The tool call perf gate still catches a real regression (CHI-1177, CHI-1182): the median of rounds and the
calibration scaling are not ways to pass. A sleep is added to the tool's handler, so it only ever adds time and the
verdict does not depend on runner speed."""

from __future__ import annotations

import time

import pytest
from _helpers import tool_call_gate as gate

#: the slowest runner calibration seen on CI (AMD EPYC 7763, py_ms 13.8 in tests/rules/test_fresh_retry.py)
SLOWEST = gate.scaled_limit({"py_ms": 13.8})


@pytest.mark.parametrize("py_ms", [1.0, 7.5, 10.56, 13.8])
def test_a_slowdown_in_the_tool_path_fails_the_gate_at_any_calibration(server, issue, monkeypatch, py_ms):
    limit = gate.scaled_limit({"py_ms": py_ms})
    real = type(server)._do_cell_status_v1
    delay = max(0.025, 1.25 * limit / 1000)  # 25 ms on a reference runner, over the limit on a slower one too

    def slow(self, grant):
        time.sleep(delay)
        return real(self, grant)

    monkeypatch.setattr(type(server), "_do_cell_status_v1", slow)
    rounds = gate.round_p95s(server, issue("R0"), rounds=3, calls=20, warmup=2)
    assert len(rounds) == 3 and min(rounds) >= delay * 1000  # every round saw it: no round is "clean"
    with pytest.raises(AssertionError, match="in the median of 3 rounds"):
        gate.check(rounds, limit)


def test_the_slowest_calibration_seen_still_gets_a_limit_a_real_regression_beats():
    assert SLOWEST == pytest.approx(20.0 * 13.8 / 7.5)
    with pytest.raises(AssertionError, match="in the median"):
        gate.check([SLOWEST + 5.0] * 5, SLOWEST)


@pytest.mark.parametrize("py_ms,limit", [(1.0, 20.0), (7.5, 20.0), (6.9, 20.0), (10.56, 20.0 * 10.56 / 7.5)])
def test_the_limit_scales_up_with_a_slow_runner_and_never_below_20_ms(py_ms, limit):
    assert gate.scaled_limit({"py_ms": py_ms}) == pytest.approx(limit)


@pytest.mark.parametrize(
    "cal",
    [
        {},
        {"py_ms": None},
        {"py_ms": "x"},
        {"py_ms": float("nan")},
        {"py_ms": 0},
        {"py_ms": -3.0},
        {"py_ms": float("inf")},
        None,
    ],
)
def test_a_calibration_without_a_usable_py_ms_is_refused(cal):
    with pytest.raises(AssertionError, match="py_ms"):
        gate.scaled_limit(cal)


def test_a_steady_slow_tail_fails_even_with_one_lucky_round():
    with pytest.raises(AssertionError, match="median"):  # the CHI-1179 repro: best-of-5 passed this
        gate.check([30.7, 35.0, 32.0, 35.0, 3.55])


def test_one_noisy_round_among_fast_ones_passes():
    gate.check([9.0, 9.5, 85.3, 9.2, 9.1])
    gate.check([43.0, 9.0, 31.0, 8.0, 9.0])


def test_the_slow_amd_runner_that_turned_main_red_passes_at_its_scaled_limit_and_not_at_20_ms():
    rounds = [24.36, 24.8, 85.3, 25.88, 26.44]  # CHI-1182, run 50142728169, py_ms 10.56
    gate.check(rounds, gate.scaled_limit({"py_ms": 10.56}))
    with pytest.raises(AssertionError):
        gate.check(rounds)


def test_a_slow_median_fails_at_the_scaled_limit_too():
    with pytest.raises(AssertionError, match="median"):
        gate.check([30.7, 35.0, 32.0, 35.0, 3.55], gate.scaled_limit({"py_ms": 10.56}))


@pytest.mark.parametrize("rounds", [[], [float("nan")], [43.0, float("nan"), 9.0], [float("nan"), 9.0]])
def test_the_gate_fails_closed_on_nothing_or_nan(rounds):
    with pytest.raises(AssertionError, match="no round|NaN"):
        gate.check(rounds)


@pytest.mark.parametrize("limit", [float("nan"), 0.0, -1.0, float("inf")])
def test_the_gate_refuses_a_limit_that_is_not_a_positive_number(limit):
    with pytest.raises(AssertionError, match="positive number"):
        gate.check([1.0], limit)


def test_a_nan_timing_is_refused_not_ranked():
    with pytest.raises(AssertionError, match="numbers"):
        gate.p95([float("nan")] * 95 + [5.0] * 5)


def test_every_round_is_measured_so_the_median_has_all_of_them(server, issue):
    assert len(gate.round_p95s(server, issue("R0"), rounds=5, calls=10, warmup=2)) == 5
