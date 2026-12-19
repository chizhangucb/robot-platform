"""The runner calibration every timing job prints and every loop lateness test reports against (CHI-1021): it names
the runner, a slow runner is called slow, the limit never moves with it, and a bad calibration is never "normal"."""

import json
import math

import pytest
import timing_calibration as tc  # tests/ is on sys.path: tests/conftest.py imports from there

NORMAL = {
    "cpu_model": "Test CPU",
    "cpus": 2,
    "py_ms": 30.0,
    "tick_ms": {"p50": 6.0, "p90": 7.0, "max": 9.0},
    "wake_ms": {"p50": 0.05, "p99": 0.2, "max": 0.4},
}
SLOW = {**NORMAL, "cpu_model": "Slow CPU", "tick_ms": {"p50": 19.0, "p90": 22.0, "max": 30.0}}


@pytest.fixture
def runner(monkeypatch, tmp_path):
    """Point the calibration at a file, as CI does; nothing is measured unless a test asks for it."""
    monkeypatch.setattr(tc, "_cached", None)
    monkeypatch.delenv(tc.PERF_LOG_ENV, raising=False)
    monkeypatch.delenv("CI", raising=False)

    def measured():
        raise AssertionError("measured although a calibration file was given")

    monkeypatch.setattr(tc, "measure", measured)

    def use(cal):
        p = tmp_path / "calibration.json"
        p.write_text(cal if isinstance(cal, str) else json.dumps(cal))
        monkeypatch.setenv(tc.ENV, str(p))
        monkeypatch.setattr(tc, "_cached", None)
        return p

    return use


@pytest.mark.parametrize(
    "cal,want",
    [
        (NORMAL, "normal"),
        (SLOW, "slow"),
        ({**NORMAL, "tick_ms": {"p50": tc.SLOW_TICK_MS}}, "slow"),
        ({"cpu_model": "AMD EPYC 9V45 96-Core Processor", "tick_ms": {"p50": 9.984}}, "normal"),  # CI run 49812676199
        ({"cpu_model": "AMD EPYC 7763 64-Core Processor", "tick_ms": {"p50": 19.504}}, "slow"),  # the same run
        ({}, "unknown"),
        ({"tick_ms": None}, "unknown"),
        ({"tick_ms": {"p50": "fast"}}, "unknown"),
        ({"tick_ms": {"p50": math.nan}}, "unknown"),
        ({"tick_ms": {"p50": 0}}, "unknown"),
        ({"tick_ms": {"p50": -3}}, "unknown"),
    ],
)
def test_runner_class(cal, want):
    assert tc.runner_class(cal) == want


def test_a_pass_stays_quiet_and_measures_nothing_off_ci(monkeypatch):
    monkeypatch.setattr(tc, "_cached", None)
    monkeypatch.delenv(tc.PERF_LOG_ENV, raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(tc, "measure", lambda: pytest.fail("measured for a pass"))
    tc.check_lateness("loop", 4.9, 5.0)


def test_over_the_limit_on_a_normal_runner_blames_the_loop(runner):
    runner(NORMAL)
    with pytest.raises(AssertionError) as e:
        tc.check_lateness("loop, sim6 50 Hz", 5.0, 5.0, {"p99": 5.0})
    msg = str(e.value)
    assert "perf loop, sim6 50 Hz: lateness p99 5.000 ms, limit 5 ms; runner normal: Test CPU, 2 cpus" in msg
    assert "tick p50 6.0 p90 7.0 ms of a 20 ms period" in msg and "(job start)" in msg
    assert "the lateness is the loop's, not the runner's" in msg and "{'p99': 5.0}" in msg


def test_over_the_limit_on_a_slow_runner_fails_loudly_and_names_the_floor(runner):
    runner(SLOW)
    with pytest.raises(AssertionError) as e:
        tc.check_lateness("loop", 19.5, 5.0)
    msg = str(e.value)
    assert "runner slow: Slow CPU" in msg and "below the calibrated floor" in msg
    assert "takes 19.0 ms of the 20 ms period" in msg and "fresh-runner retry" in msg


def test_a_slow_runner_never_moves_the_limit(runner, monkeypatch):
    runner(SLOW)
    monkeypatch.setenv("CI", "true")
    tc.check_lateness("loop", 9.9, 5.0)  # the CI slack, the same as on a normal runner
    with pytest.raises(AssertionError, match="limit 10 ms"):
        tc.check_lateness("loop", 10.0, 5.0)


@pytest.mark.parametrize("p99", [math.nan, math.inf])
def test_a_p99_that_is_not_a_number_fails(runner, p99):
    runner(NORMAL)
    with pytest.raises(AssertionError):
        tc.check_lateness("loop", p99, 5.0)


def test_the_ci_slack_is_two_and_only_on_ci(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    assert tc.slack() == 1.0
    monkeypatch.setenv("CI", "true")
    assert tc.slack() == tc.CI_SLACK == 2.0


def test_every_check_is_logged_with_its_test_on_ci(runner, monkeypatch, tmp_path):
    runner(NORMAL)
    log = tmp_path / "perf.log"
    monkeypatch.setenv(tc.PERF_LOG_ENV, str(log))
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/station/test_x.py::test_y (call)")
    tc.check_lateness("loop", 1.25, 5.0)
    with pytest.raises(AssertionError):
        tc.check_lateness("loop", 7.5, 5.0)
    lines = log.read_text().splitlines()
    assert len(lines) == 2 and all(ln.startswith("tests/station/test_x.py::test_y perf loop") for ln in lines)
    assert "p99 1.250 ms" in lines[0] and "p99 7.500 ms" in lines[1] and "runner normal: Test CPU" in lines[1]


def test_an_unreadable_calibration_file_is_measured_again_and_says_so(runner, monkeypatch):
    p = runner("{not json")
    monkeypatch.setattr(tc, "measure", lambda: dict(NORMAL))
    cal = tc.calibration()
    assert cal["class"] == "normal" and f"{p} unreadable" in cal["source"]


def test_the_class_comes_from_the_numbers_not_the_file(runner):
    runner({**SLOW, "class": "normal"})
    assert tc.calibration()["class"] == "slow"


def test_the_script_writes_what_it_prints(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tc, "measure", lambda: {**SLOW, "load_1m": 1.5})
    out = tmp_path / "c.json"
    assert tc.main(["--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("timing calibration: runner slow: Slow CPU, 2 cpus") and "load 1.5" in printed
    assert json.loads(out.read_text())["class"] == "slow"


def test_a_real_measurement_has_every_number(monkeypatch):
    """The real thing, short: sim6's three cameras, the interpreter, and a 50 Hz wake."""
    monkeypatch.setattr(tc, "_wake_ms", lambda seconds=3.0: [0.01, 0.02, 0.5])
    cal = tc.measure()
    assert cal["cpu_model"] and cal["cpus"] >= 1 and cal["py_ms"] > 0
    assert 0 < cal["tick_ms"]["p50"] <= cal["tick_ms"]["p90"] <= cal["tick_ms"]["max"]
    assert cal["wake_ms"] == {"p50": 0.02, "p99": 0.5, "max": 0.5}
    assert tc.runner_class(cal) in ("normal", "slow")
