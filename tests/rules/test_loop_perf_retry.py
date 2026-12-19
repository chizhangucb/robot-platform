"""The CI retry for timing tests that guard the loop or stop budget (``tests/perf_retry.py``, CHI-1093): which tests
may retry, that nothing else reruns tests, and that the retry is once, on CI only, in a fresh process, with both
attempts logged."""

import ast
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import ci_shards  # tests/ is on sys.path: tests/conftest.py imports it from there
import perf_retry
import pytest

TESTS = Path(__file__).resolve().parents[1]
ROOT = TESTS.parent
MODULES = sorted(TESTS.rglob("test_*.py"))
MARK_LINE = re.compile(r"^pytestmark = pytest\.mark\.loop_perf\b", re.M)


def is_loop_lateness_module(path: Path) -> bool:
    """A module that asserts control loop tick lateness against a module-level limit (the A06 pattern)."""
    src = path.read_text(encoding="utf-8")
    return bool(re.search(r"^LIMIT_MS = ", src, re.M)) and "lateness" in src


LOOP = [m for m in MODULES if is_loop_lateness_module(m)]


def test_the_known_loop_perf_modules_are_found():
    names = {m.relative_to(TESTS).as_posix() for m in LOOP}
    assert {
        "station/test_station_jitter_perf.py",
        "rescue/test_takeover_perf.py",
        "station/test_collect_perf.py",
        "station/test_agent_perf.py",
    } <= names


@pytest.mark.parametrize("path", LOOP, ids=lambda p: p.relative_to(TESTS).as_posix())
def test_every_loop_lateness_module_is_marked_and_runs_serially(path):
    assert MARK_LINE.search(path.read_text(encoding="utf-8")), f"{path}: add pytestmark = pytest.mark.loop_perf"
    assert ci_shards.is_timing_module(path)


def test_only_loop_lateness_modules_may_retry():
    marked = [m for m in MODULES if "mark.loop_perf" in m.read_text(encoding="utf-8") and m != Path(__file__).resolve()]
    assert marked and set(marked) <= set(LOOP), sorted(set(marked) - set(LOOP))


#: every test that may carry ``stop_budget_perf``, and the budget its limit protects. Adding one is a reviewed edit
#: here: the mark is only for a latency limit tied to a control tick or to the 10 ms a stop may wait.
STOP_BUDGET = {
    (
        "conformance/policy/test_remote_policy_review_round1.py",
        "test_the_largest_reply_a_client_accepts_parses_well_inside_a_stop",
    ): "a reply parse holds the GIL a stop waits on",
    (
        "rescue/test_monitor_perf.py",
        "test_monitor_cost_per_tick_is_under_a_millisecond",
    ): "monitor cost per control tick",
    (
        "safety/test_hold_stop_latency_perf.py",
        "test_a_stop_latches_within_its_budget_while_commands_come_back_to_back",
    ): "a hold latches within the 10 ms",
    (
        "safety/test_hold_stop_latency_perf.py",
        "test_a_caller_that_keeps_commanding_after_the_stop_gets_nothing_to_the_arm",
    ): "a hold latches within the 10 ms",
}


def _stop_marked(path: Path) -> tuple[set[tuple[str, str]], int]:
    """Tests decorated with the stop mark, and how many times the mark's name appears in the module at all."""
    src = path.read_text(encoding="utf-8")
    found = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                if isinstance(d, ast.Attribute) and d.attr == perf_retry.STOP_MARK:
                    found.add((path.relative_to(TESTS).as_posix(), node.name))
    return found, src.count(perf_retry.STOP_MARK)


def test_the_stop_mark_is_on_exactly_the_listed_tests_and_only_as_a_decorator():
    marked = set()
    for m in MODULES:
        if m == Path(__file__).resolve():
            continue
        found, mentions = _stop_marked(m)
        assert mentions == len(found), f"{m}: {perf_retry.STOP_MARK} used other than as a test's decorator"
        marked |= found
    assert marked == set(STOP_BUDGET), {
        "unlisted": sorted(marked - set(STOP_BUDGET)),
        "unmarked": sorted(set(STOP_BUDGET) - marked),
    }


@pytest.mark.parametrize("rel,name", sorted(STOP_BUDGET))
def test_every_stop_budget_test_runs_serially_and_says_what_it_protects(rel, name):
    path = TESTS / rel
    assert ci_shards.is_timing_module(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    said = f"{ast.get_docstring(tree) or ''} {ast.get_docstring(fn) or ''}".lower()
    assert "stop" in said or "control tick" in said, f"{rel}::{name}: docstring must name the stop or control tick"


def test_the_mark_names_are_the_ones_the_retry_reads():
    assert perf_retry.MARKS == ("loop_perf", "stop_budget_perf")


def test_no_blanket_rerun_plugin_or_flag():
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    for pkg in ("pytest-rerunfailures", "flaky", "pytest-retry", "pytest-flakefinder"):
        assert f'name = "{pkg}"' not in lock, pkg
    for f in [ROOT / "pyproject.toml", *(ROOT / ".github" / "workflows").glob("*.yml")]:
        text = f.read_text(encoding="utf-8")
        for flag in ("--reruns", "--lf", "--last-failed", "--sw", "--stepwise"):
            assert flag not in text, (f, flag)


# ---- behaviour, in a scratch project that loads the same hooks ----

CONFTEST = """
import perf_retry
from perf_retry import (pytest_addoption, pytest_collection_finish, pytest_configure,  # noqa: F401
                        pytest_runtest_makereport, pytest_terminal_summary)
"""
#: what a runner's calibration says: a normal runner, and one whose sim6 tick work leaves the loop no room
NORMAL = '{"cpu_model": "Test CPU", "cpus": 2, "py_ms": 30.0, "tick_ms": {"p50": 6.0, "p90": 7.0, "max": 9.0}}'
SLOW = '{"cpu_model": "Slow CPU", "cpus": 2, "py_ms": 60.0, "tick_ms": {"p50": 19.0, "p90": 22.0, "max": 30.0}}'

BODY = """
import os
from pathlib import Path

import pytest

RUNS = Path(__file__).with_name("runs.txt")


@pytest.fixture
def broken():
    raise RuntimeError("setup broke")


def _count():
    with RUNS.open("a") as f:
        f.write(f"{os.getpid()}\\n")
    return len(RUNS.read_text().split())


MARK
def test_it(ARGS):
    n = _count()
    if SKIP_ON_RETRY and n > 1:
        pytest.skip("skipped on the retry")
    print(f"perf attempt {n}: p99 {19.1 if FAIL_ON >= n else 0.1} ms")
    assert FAIL_ON < n, "p99 over the limit"
"""


def _run(
    tmp_path, *, mark="loop_perf", fail_on=1, ci=True, setup_error=False, skip_on_retry=False, runner=NORMAL, args=()
):
    (tmp_path / "conftest.py").write_text(CONFTEST)
    body = (
        BODY.replace("MARK", f"@pytest.mark.{mark}" if mark else "")
        .replace("FAIL_ON", str(fail_on))
        .replace("ARGS", "broken" if setup_error else "")
        .replace("SKIP_ON_RETRY", str(skip_on_retry))
    )
    (tmp_path / "test_x.py").write_text(textwrap.dedent(body))
    (tmp_path / "calibration.json").write_text(runner)
    drop = ("CI", perf_retry.CHILD_ENV, "PYTEST_ADDOPTS", "RPLAT_PERF_LOG")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env["PYTHONPATH"] = os.pathsep.join([str(TESTS), env.get("PYTHONPATH", "")])
    env["RPLAT_TIMING_CALIBRATION"] = str(tmp_path / "calibration.json")  # this runner, whatever really runs it
    if ci:
        env["CI"] = "true"
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *args, "test_x.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    runs = (tmp_path / "runs.txt").read_text().split() if (tmp_path / "runs.txt").exists() else []
    return r, runs


def test_a_marked_test_that_fails_once_on_ci_passes_on_a_fresh_process_retry_and_logs_both(tmp_path):
    r, runs = _run(tmp_path, fail_on=1)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert len(runs) == 2 and runs[0] != runs[1], runs  # two attempts, two processes
    assert "timing perf retries" in out and "test_x.py::test_it: passed on the retry" in out
    assert "perf attempt 1: p99 19.1 ms" in out and "p99 over the limit" in out  # attempt 1's numbers and failure
    assert "perf attempt 2: p99 0.1 ms" in out  # attempt 2's numbers
    assert "1 passed" in out


def test_a_stop_budget_test_gets_the_same_one_retry(tmp_path):
    r, runs = _run(tmp_path, mark="stop_budget_perf", fail_on=1)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and len(runs) == 2 and runs[0] != runs[1], out
    assert "test_x.py::test_it: passed on the retry" in out
    (tmp_path / "twice").mkdir()
    r, runs = _run(tmp_path / "twice", mark="stop_budget_perf", fail_on=2)
    assert r.returncode == 1 and len(runs) == 2 and "failed again" in r.stdout, r.stdout


def test_a_marked_test_that_fails_twice_fails(tmp_path):
    r, runs = _run(tmp_path, fail_on=2)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert len(runs) == 2 and runs[0] != runs[1], runs
    assert "test_x.py::test_it: failed again" in out and "1 failed" in out


def test_the_retry_is_never_retried(tmp_path):
    r, runs = _run(tmp_path, fail_on=99)
    assert r.returncode == 1 and len(runs) == 2, (runs, r.stdout)


def test_an_unmarked_test_is_not_retried(tmp_path):
    r, runs = _run(tmp_path, mark=None, fail_on=1)
    assert r.returncode == 1 and len(runs) == 1, r.stdout
    assert "timing perf retries" not in r.stdout


def test_no_retry_off_ci(tmp_path):
    r, runs = _run(tmp_path, ci=False, fail_on=1)
    assert r.returncode == 1 and len(runs) == 1, r.stdout
    assert "timing perf retries" not in r.stdout


def test_a_setup_error_is_not_retried(tmp_path):
    r, runs = _run(tmp_path, setup_error=True)
    assert r.returncode == 1 and runs == [] and "setup broke" in r.stdout, r.stdout
    assert "timing perf retries" not in r.stdout


def test_a_retry_that_skips_does_not_pass_a_failed_test(tmp_path):
    r, runs = _run(tmp_path, fail_on=1, skip_on_retry=True)
    out = r.stdout + r.stderr
    assert r.returncode == 1 and len(runs) == 2, out
    assert "failed again" in out and "1 failed" in out


def test_a_retry_that_times_out_fails_and_keeps_both_streams(monkeypatch, tmp_path):
    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(
            cmd, perf_retry.RETRY_TIMEOUT_S, output=b"partial-out \xff", stderr=b"partial-err"
        )

    monkeypatch.setattr(perf_retry.subprocess, "run", slow)
    passed, out = perf_retry.run_again("tests/x.py::test_it", tmp_path)
    assert passed is False
    assert "partial-out" in out and "partial-err" in out and "timed out" in out


# ---- a slow runner, and the fresh-runner retry (CHI-1021) ----


def test_a_runner_that_calibrated_slow_skips_the_same_runner_retry_and_says_so(tmp_path):
    r, runs = _run(tmp_path, fail_on=1, runner=SLOW)
    out = r.stdout + r.stderr
    assert r.returncode == 1 and len(runs) == 1, out  # failed, loudly, and not run again on this runner
    assert "not retried on this runner, it calibrated slow (runner slow: Slow CPU" in out
    assert "tick p50 19.0" in out and "the fresh-runner retry job runs it once more" in out
    assert "perf attempt 1: p99 19.1 ms" in out and "1 failed" in out


def test_a_calibration_that_cannot_run_keeps_the_same_runner_retry(monkeypatch):
    import timing_calibration as tc

    def broken():
        raise RuntimeError("no sim here")

    monkeypatch.setattr(tc, "calibration", broken)
    assert perf_retry.slow_runner() is None
    monkeypatch.setattr(tc, "calibration", lambda: {"class": "unknown"})
    assert perf_retry.slow_runner() is None
    monkeypatch.setattr(tc, "calibration", lambda: {"class": "slow", "cpu_model": "Slow CPU"})
    assert "runner slow: Slow CPU" in perf_retry.slow_runner()


def test_the_fresh_runner_option_runs_marked_tests_only(tmp_path):
    r, runs = _run(tmp_path, fail_on=0, args=[perf_retry.FRESH_OPTION])
    assert r.returncode == 0 and len(runs) == 1 and "1 passed" in r.stdout, r.stdout
    (tmp_path / "plain").mkdir()
    r, runs = _run(tmp_path / "plain", mark=None, fail_on=0, args=[perf_retry.FRESH_OPTION])
    out = r.stdout + r.stderr
    assert r.returncode == 4 and runs == [], out
    assert "only loop_perf or stop_budget_perf tests may be retried, not: test_x.py::test_it" in out
    (tmp_path / "none").mkdir()
    r, runs = _run(tmp_path / "none", fail_on=0, args=[perf_retry.FRESH_OPTION, "-k", "nothing_matches"])
    assert r.returncode == 4 and runs == [] and "no test selected" in r.stdout + r.stderr, r.stdout
