"""CI's fresh-runner retry (``tests/fresh_retry.py``, CHI-1021): what it may rescue, what it refuses, and that it
runs each failed test exactly once more with nothing else retried."""

import json
import subprocess
from pathlib import Path

import fresh_retry as fr  # tests/ is on sys.path: tests/conftest.py imports from there
import perf_retry
import pytest

ROOT = Path(__file__).resolve().parents[2]
SHARDS = ["timing-1", "timing-2", "timing-3", "rest-1", "rest-2"]
AGENT = "tests/station/test_agent_perf.py::test_the_sync_worker_adds_no_loop_lateness"
JITTER = "tests/station/test_station_jitter_perf.py::test_loop_jitter_at_50_hz_on_sim6"


@pytest.fixture(autouse=True)
def _no_ci_run_attempt(monkeypatch):
    """These tests run on CI too, where GITHUB_RUN_ATTEMPT is set: each test sets its own, or none."""
    monkeypatch.delenv("GITHUB_RUN_ATTEMPT", raising=False)


def case(nid, outcome="passed"):
    mod, name = nid.split("::", 1)
    body = {
        "passed": "",
        "failed": '<failure message="p99 over"/>',
        "error": '<error message="setup broke"/>',
        "both": '<failure message="x"/><error message="teardown broke"/>',
    }[outcome]
    return (
        f'<testcase classname="{mod.removesuffix(".py").replace("/", ".")}" name="{name}" time="1.0">{body}</testcase>'
    )


def shard(root, name, code, cases=()):
    d = root / f"junit-{name}"
    d.mkdir(parents=True)
    n, f = len(cases), sum(1 for c in cases if "<failure" in c)
    (d / f"junit-{name}.xml").write_text(
        f'<?xml version="1.0"?><testsuites><testsuite tests="{n}" failures="{f}">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )
    (d / f"exit-{name}.txt").write_text(f"{code} 1\n")  # CI writes the run attempt beside the code


def results(tmp_path, **override):
    """Five shards, all green unless overridden: name -> (exit code, [cases])."""
    want = {s: (0, [case(f"tests/store/test_quota.py::test_{s.replace('-', '_')}")]) for s in SHARDS}
    want.update(override)
    for name, (code, cases) in want.items():
        shard(tmp_path, name, code, cases)
    return tmp_path


def test_a_timing_shard_that_failed_only_loop_tests_is_retried(tmp_path):
    r = results(tmp_path, **{"timing-2": (1, [case(AGENT, "failed"), case(JITTER, "failed"), case(JITTER + "x")])})
    assert fr.plan(r, SHARDS) == {"timing-2": [AGENT, JITTER]}


def test_failures_in_two_timing_shards_are_all_retried(tmp_path):
    r = results(tmp_path, **{"timing-1": (1, [case(JITTER, "failed")]), "timing-3": (1, [case(AGENT, "failed")])})
    assert fr.plan(r, SHARDS) == {"timing-1": [JITTER], "timing-3": [AGENT]}


@pytest.mark.parametrize(
    "override,match",
    [
        ({}, "no shard failed a test"),
        ({"rest-1": (1, [case(AGENT, "failed")])}, "only timing shards are retried"),
        ({"timing-1": (1, [case(AGENT, "error")])}, "had errors"),
        ({"timing-1": (1, [case(AGENT, "both")])}, "had errors"),
        ({"timing-1": (1, [case(AGENT, "failed"), case(JITTER, "error")])}, "had errors"),
        ({"timing-1": (1, [case(AGENT)])}, "names no failed test"),
        ({"timing-1": (0, [case(AGENT, "failed")])}, "exit 0 but its junit has 1 failures"),
        ({"timing-1": (2, [case(AGENT, "failed")])}, "pytest exit 2"),
        ({"timing-1": (3, [])}, "pytest exit 3"),
        ({"timing-1": (4, [])}, "pytest exit 4"),
        ({"timing-1": (5, [])}, "pytest exit 5"),
        (
            {"timing-1": (1, ['<testcase classname="tests.station.nope" name="test_x"><failure/></testcase>'])},
            "names no test module",
        ),
        ({"timing-1": (1, ['<testcase classname="" name="test_x"><failure/></testcase>'])}, "without a classname"),
    ],
)
def test_what_a_rerun_cannot_fix_is_refused(tmp_path, override, match):
    r = results(tmp_path, **override)
    with pytest.raises(fr.RetryRefused, match=match):
        fr.plan(r, SHARDS)


@pytest.mark.parametrize("missing,match", [("junit", "junit missing"), ("exit", "exit code missing")])
def test_a_shard_that_left_no_results_is_refused(tmp_path, missing, match):
    r = results(tmp_path, **{"timing-2": (1, [case(AGENT, "failed")])})
    (r / "junit-timing-2" / ("junit-timing-2.xml" if missing == "junit" else "exit-timing-2.txt")).unlink()
    with pytest.raises(fr.RetryRefused, match=match):
        fr.plan(r, SHARDS)


@pytest.mark.parametrize("text", ["", "one", "-1", "1 2 3", "1 x"])
def test_an_unreadable_exit_code_is_refused(tmp_path, text):
    r = results(tmp_path, **{"timing-1": (1, [case(AGENT, "failed")])})
    (r / "junit-timing-1" / "exit-timing-1.txt").write_text(text)
    with pytest.raises(fr.RetryRefused, match="exit code unreadable"):
        fr.plan(r, SHARDS)


@pytest.mark.parametrize("xml,match", [("not xml", "unreadable"), ("<testsuites/>", "no testsuite")])
def test_an_unreadable_junit_is_refused(tmp_path, xml, match):
    r = results(tmp_path, **{"timing-1": (1, [case(AGENT, "failed")])})
    (r / "junit-timing-1" / "junit-timing-1.xml").write_text(xml)
    with pytest.raises(fr.RetryRefused, match=match):
        fr.plan(r, SHARDS)


@pytest.mark.parametrize("shards", [[], ["timing-1", "timing-1"]])
def test_shards_are_named_once_each(tmp_path, shards):
    with pytest.raises(fr.RetryRefused, match="named once each"):
        fr.plan(tmp_path, shards)


def test_node_ids_from_junit():
    assert (
        fr.nodeid("tests.station.test_agent_perf", "test_x[a.b/c]") == "tests/station/test_agent_perf.py::test_x[a.b/c]"
    )
    assert fr.nodeid("tests.rules.test_ci_shards.TestX", "test_y") == "tests/rules/test_ci_shards.py::TestX::test_y"


@pytest.mark.parametrize(
    "counts,want",
    [
        ('tests="2" failures="0" errors="0" skipped="0"', None),
        ('tests="1" failures="0" errors="0" skipped="0"', "expected 2"),  # one deselected or not found
        ('tests="2" failures="1" errors="0" skipped="0"', "expected 2"),
        ('tests="2" failures="0" errors="0" skipped="1"', "expected 2"),
        ('tests="2" failures="0" errors="1" skipped="0"', "expected 2"),
    ],
)
def test_the_retry_passes_only_when_each_test_passed_once(tmp_path, counts, want):
    j = tmp_path / "r.xml"
    j.write_text(f"<testsuites><testsuite {counts}/></testsuites>")
    got = fr.one_pass_each(j, 2)
    assert got is None if want is None else want in got


NORMAL_CAL = {"cpu_model": "AMD EPYC 9V45 96-Core Processor", "cpus": 2, "py_ms": 6.9, "tick_ms": {"p50": 10.0}}
SLOW_CAL = {"cpu_model": "AMD EPYC 7763 64-Core Processor", "cpus": 2, "py_ms": 13.8, "tick_ms": {"p50": 19.5}}


def _pytest_reports(failures):
    def fake_run(cmd, cwd, env):
        junit = Path(next(a for a in cmd if a.startswith("--junitxml=")).split("=", 1)[1])
        n = len([a for a in cmd if "::" in a])
        junit.write_text(
            f'<testsuites><testsuite tests="{n}" failures="{failures}" errors="0" skipped="0"/></testsuites>'
        )
        fake_run.seen = dict(cmd=cmd, cwd=cwd, env=env)
        return subprocess.CompletedProcess(cmd, 1 if failures else 0)

    return fake_run


def _here(tmp_path, monkeypatch, cal):
    if cal is None:
        monkeypatch.delenv("RPLAT_TIMING_CALIBRATION", raising=False)
        return
    c = tmp_path / "calibration-here.json"
    c.write_text(json.dumps(cal))
    monkeypatch.setenv("RPLAT_TIMING_CALIBRATION", str(c))


def test_the_rerun_is_once_marked_only_and_never_retried_again(tmp_path, monkeypatch, capsys):
    r = results(tmp_path / "r", **{"timing-2": (1, [case(AGENT, "failed")])})
    (r / "junit-timing-2" / "calibration-timing-2.json").write_text(json.dumps(SLOW_CAL))
    fake = _pytest_reports(0)
    monkeypatch.setattr(fr.subprocess, "run", fake)
    _here(tmp_path, monkeypatch, NORMAL_CAL)
    verdict = tmp_path / "verdict.json"
    assert fr.run(r, SHARDS, verdict) == 0
    cmd = fake.seen["cmd"]
    assert cmd[1:3] == ["-m", "pytest"] and cmd[-1] == AGENT and cmd.count(AGENT) == 1
    assert perf_retry.FRESH_OPTION in cmd and fr.FRESH_OPTION == perf_retry.FRESH_OPTION
    assert cmd[cmd.index("-m", 3) + 1] == "timing"
    assert fake.seen["env"][perf_retry.CHILD_ENV] == "1" and fr.CHILD_ENV == perf_retry.CHILD_ENV  # no in-process retry
    assert fake.seen["cwd"] == str(ROOT)
    out = capsys.readouterr().out
    assert (
        "timing-2 failed 1 on runner slow: AMD EPYC 7763" in out and "this runner: runner normal: AMD EPYC 9V45" in out
    )
    v = json.loads(verdict.read_text())
    assert v["outcome"] == "passed" and v["runner_class"] == "normal" and v["tests"] == [AGENT]


@pytest.mark.parametrize(
    "cal,cls", [(SLOW_CAL, "slow"), (NORMAL_CAL, "normal"), (None, "unknown"), ({"tick_ms": {"p50": "x"}}, "unknown")]
)
def test_a_rerun_that_fails_again_fails_and_names_its_runner(tmp_path, monkeypatch, capsys, cal, cls):
    r = results(tmp_path / "r", **{"timing-2": (1, [case(AGENT, "failed")])})
    monkeypatch.setattr(fr.subprocess, "run", _pytest_reports(1))
    _here(tmp_path, monkeypatch, cal)
    verdict = tmp_path / "verdict.json"
    assert fr.run(r, SHARDS, verdict) == 1
    assert f"fresh-runner retry failed on a {cls} runner: pytest exit 1" in capsys.readouterr().err
    v = json.loads(verdict.read_text())
    assert v["outcome"] == "failed" and v["runner_class"] == cls


def test_a_refusal_runs_nothing_and_says_so(tmp_path, monkeypatch, capsys):
    r = results(tmp_path / "r", **{"rest-2": (1, [case(AGENT, "failed")])})
    monkeypatch.setattr(fr.subprocess, "run", lambda *a, **k: pytest.fail("ran pytest after a refusal"))
    verdict = tmp_path / "verdict.json"
    assert fr.run(r, SHARDS, verdict) == 1
    assert "fresh-runner retry refused: rest-2: only timing shards are retried" in capsys.readouterr().err
    assert json.loads(verdict.read_text())["outcome"] == "refused"


# ---- judging the attempts together (the ci job) ----


def attempts(root, *verdicts):
    """Shard results where timing-2 failed AGENT, plus the attempts' verdicts."""
    results(root, **{"timing-2": (1, [case(AGENT, "failed")])})
    for i, v in enumerate(verdicts, 1):
        d = root / f"timing-retry-{i}"
        d.mkdir(parents=True)
        if v is not None:
            (d / "verdict.json").write_text(v if isinstance(v, str) else json.dumps(v))
    return root


def V(outcome, cls, why="p99 over", tests=(AGENT,), run_attempt="1"):
    return {
        "outcome": outcome,
        "runner_class": cls,
        "runner": f"runner {cls}: CPU",
        "tests": list(tests),
        "run_attempt": run_attempt,
        "why": why,
    }


def judge(root, n):
    return fr.judge(root, n, SHARDS, "1")


@pytest.mark.parametrize(
    "verdicts,want",
    [
        ((V("passed", "normal"), V("passed", "normal")), "ok: passed attempt 1 on runner normal: CPU; attempt 2"),
        ((V("passed", "normal"), V("failed", "slow")), "failed on a slow runner, not counted: attempt 2"),
        ((V("failed", "slow"), V("passed", "normal")), "ok: passed attempt 2"),
        ((V("passed", "slow"), V("failed", "slow")), "ok: passed attempt 1 on runner slow"),
    ],
)
def test_rescued_when_one_attempt_passed_and_none_failed_on_a_runner_that_can_hold_the_budget(tmp_path, verdicts, want):
    assert want in judge(attempts(tmp_path, *verdicts), len(verdicts))


@pytest.mark.parametrize(
    "verdicts,n,match",
    [
        ((V("passed", "normal"), V("failed", "normal")), 2, "attempt 2 failed on a normal runner"),
        ((V("failed", "unknown"), V("passed", "normal")), 2, "attempt 1 failed on a unknown runner"),
        ((V("failed", "slow"), V("failed", "slow")), 2, "every attempt landed on a slow runner"),
        ((V("refused", "normal", "rest-1: only timing shards"), V("passed", "normal")), 2, "attempt 1 refused: rest-1"),
        ((V("passed", "normal"), None), 2, "attempt 2 left no verdict"),
        ((V("passed", "normal"),), 2, "attempt 2 left no verdict"),
        ((V("passed", "normal"), "not json"), 2, "attempt 2 left no verdict"),
        ((V("passed", "normal"), {"outcome": "passed"}), 2, "attempt 2 left no verdict"),
        ((V("passed", "normal"), V("maybe", "normal")), 2, "unknown outcome 'maybe'"),
        ((), 0, "at least one attempt"),
        # an error (setup, collection, skip, short report) is never excused, not even on a slow runner
        ((V("passed", "normal"), V("error", "slow", "pytest exit 1; errors")), 2, "attempt 2 erred on a slow runner"),
        # a verdict left over from an earlier run attempt (a rerun of failed jobs whose retry never uploaded)
        ((V("passed", "normal"), V("passed", "normal", run_attempt="0")), 2, "attempt 2: verdict is from run attempt"),
        ((V("passed", "normal"), {**V("passed", "normal"), "run_attempt": None}), 2, "stale"),
        # a verdict for other tests than the ones the shard results call for now
        ((V("passed", "normal", tests=(JITTER,)), V("passed", "normal")), 2, "attempt 1 ran"),
        ((V("passed", "normal", tests=(AGENT, JITTER)), V("passed", "normal")), 2, "attempt 1 ran"),
    ],
)
def test_not_rescued_otherwise(tmp_path, verdicts, n, match):
    with pytest.raises(fr.RetryRefused, match=match):
        judge(attempts(tmp_path, *verdicts), n)


def test_a_failed_shard_must_have_reported_in_this_run_attempt(tmp_path):
    """A rerun shard that died before writing results leaves attempt 1's files: they rescue nothing in attempt 2."""
    r = attempts(tmp_path, V("passed", "normal", run_attempt="2"), V("passed", "normal", run_attempt="2"))
    with pytest.raises(fr.RetryRefused, match="timing-2: its results are from run attempt 1, this is 2"):
        fr.judge(r, 2, SHARDS, "2")
    with pytest.raises(fr.RetryRefused, match="from run attempt unknown"):
        (r / "junit-timing-2" / "exit-timing-2.txt").write_text("1\n")
        fr.plan(r, SHARDS, run_attempt="2")
    # a shard that passed in attempt 1 and was not rerun keeps its old stamp, and that is fine
    (r / "junit-timing-2" / "exit-timing-2.txt").write_text("1 2\n")
    assert fr.plan(r, SHARDS, run_attempt="2") == {"timing-2": [AGENT]}


def test_the_retry_refuses_results_from_an_earlier_attempt(tmp_path, monkeypatch, capsys):
    r = results(tmp_path / "r", **{"timing-2": (1, [case(AGENT, "failed")])})
    monkeypatch.setattr(fr.subprocess, "run", lambda *a, **k: pytest.fail("ran pytest on stale results"))
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    verdict = tmp_path / "verdict.json"
    assert fr.run(r, SHARDS, verdict) == 1
    assert json.loads(verdict.read_text())["outcome"] == "refused"
    assert "did not report in this attempt" in capsys.readouterr().err


def test_judge_replans_and_needs_the_run_attempt(tmp_path):
    r = attempts(tmp_path, V("passed", "normal"), V("passed", "normal"))
    with pytest.raises(fr.RetryRefused, match="no workflow run attempt"):
        fr.judge(r, 2, SHARDS, "")
    (r / "junit-rest-1" / "exit-rest-1.txt").write_text("1 1\n")  # the shard results now show a non-timing failure
    with pytest.raises(fr.RetryRefused):
        judge(r, 2)


@pytest.mark.parametrize(
    "report,code,outcome",
    [
        ('tests="1" failures="1" errors="0" skipped="0"', 1, "failed"),
        ('tests="1" failures="0" errors="1" skipped="0"', 1, "error"),
        ('tests="1" failures="0" errors="0" skipped="1"', 1, "error"),
        ('tests="0" failures="0" errors="0" skipped="0"', 5, "error"),
        ('tests="1" failures="1" errors="0" skipped="0"', 2, "error"),
        (None, 1, "error"),
    ],
)
def test_only_a_clean_report_of_test_failures_counts_as_failed(tmp_path, monkeypatch, report, code, outcome):
    r = results(tmp_path / "r", **{"timing-2": (1, [case(AGENT, "failed")])})

    def fake_run(cmd, cwd, env):
        junit = Path(next(a for a in cmd if a.startswith("--junitxml=")).split("=", 1)[1])
        if report is not None:
            junit.write_text(f"<testsuites><testsuite {report}/></testsuites>")
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(fr.subprocess, "run", fake_run)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    _here(tmp_path, monkeypatch, SLOW_CAL)
    verdict = tmp_path / "verdict.json"
    assert fr.run(r, SHARDS, verdict) == 1
    v = json.loads(verdict.read_text())
    assert v["outcome"] == outcome and v["run_attempt"] == "1" and v["tests"] == [AGENT]


def test_the_command_line(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    r = attempts(tmp_path, V("passed", "normal"), V("failed", "slow"))
    assert fr.main(["fresh_retry.py", "judge", str(r), "2", *SHARDS]) == 0
    assert capsys.readouterr().out.startswith("ok: passed attempt 1")
    assert fr.main(["fresh_retry.py", "judge", str(r), "3", *SHARDS]) == 1
    assert "not rescued: attempt 3 left no verdict" in capsys.readouterr().err
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert fr.main(["fresh_retry.py", "judge", str(r), "2", *SHARDS]) == 1
    assert "not rescued: timing-2: its results are from run attempt 1, this is 2" in capsys.readouterr().err
    for bad in (
        ["fresh_retry.py"],
        ["fresh_retry.py", "judge", str(r)],
        ["fresh_retry.py", "judge", str(r), "2"],
        ["fresh_retry.py", "judge", str(r), "two", *SHARDS],
        ["fresh_retry.py", "run", str(r)],
        ["fresh_retry.py", str(r), "timing-1"],
    ):
        assert fr.main(bad) == 2
    # judge runs on the ci job's bare python3: the standard library only
    src = (ROOT / "tests" / "fresh_retry.py").read_text()
    assert "import pytest" not in src and "import numpy" not in src
