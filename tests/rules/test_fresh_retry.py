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


def case(nid, outcome="passed"):
    mod, name = nid.split("::", 1)
    body = {"passed": "", "failed": '<failure message="p99 over"/>', "error": '<error message="setup broke"/>',
            "both": '<failure message="x"/><error message="teardown broke"/>'}[outcome]
    return f'<testcase classname="{mod.removesuffix(".py").replace("/", ".")}" name="{name}" time="1.0">{body}</testcase>'


def shard(root, name, code, cases=()):
    d = root / f"junit-{name}"
    d.mkdir(parents=True)
    n, f = len(cases), sum(1 for c in cases if "<failure" in c)
    (d / f"junit-{name}.xml").write_text(f'<?xml version="1.0"?><testsuites><testsuite tests="{n}" failures="{f}">'
                                         + "".join(cases) + "</testsuite></testsuites>")
    (d / f"exit-{name}.txt").write_text(f"{code}\n")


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


@pytest.mark.parametrize("override,match", [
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
    ({"timing-1": (1, ['<testcase classname="tests.station.nope" name="test_x"><failure/></testcase>'])},
     "names no test module"),
    ({"timing-1": (1, ['<testcase classname="" name="test_x"><failure/></testcase>'])}, "without a classname"),
])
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


@pytest.mark.parametrize("text", ["", "one", "-1", "1 2"])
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
    assert fr.nodeid("tests.station.test_agent_perf", "test_x[a.b/c]") == "tests/station/test_agent_perf.py::test_x[a.b/c]"
    assert fr.nodeid("tests.rules.test_ci_shards.TestX", "test_y") == "tests/rules/test_ci_shards.py::TestX::test_y"


@pytest.mark.parametrize("counts,want", [
    ('tests="2" failures="0" errors="0" skipped="0"', None),
    ('tests="1" failures="0" errors="0" skipped="0"', "expected 2"),  # one deselected or not found
    ('tests="2" failures="1" errors="0" skipped="0"', "expected 2"),
    ('tests="2" failures="0" errors="0" skipped="1"', "expected 2"),
    ('tests="2" failures="0" errors="1" skipped="0"', "expected 2"),
])
def test_the_retry_passes_only_when_each_test_passed_once(tmp_path, counts, want):
    j = tmp_path / "r.xml"
    j.write_text(f"<testsuites><testsuite {counts}/></testsuites>")
    got = fr.one_pass_each(j, 2)
    assert got is None if want is None else want in got


def test_the_rerun_is_once_marked_only_and_never_retried_again(tmp_path, monkeypatch, capsys):
    r = results(tmp_path, **{"timing-2": (1, [case(AGENT, "failed")])})
    (r / "junit-timing-2" / "calibration-timing-2.json").write_text(json.dumps(
        {"cpu_model": "Slow CPU", "cpus": 2, "py_ms": 60.0, "tick_ms": {"p50": 19.0, "p90": 22.0}}))
    seen = {}

    def fake_run(cmd, cwd, env):
        seen.update(cmd=cmd, cwd=cwd, env=env)
        junit = Path(next(a for a in cmd if a.startswith("--junitxml=")).split("=", 1)[1])
        junit.write_text('<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0"/></testsuites>')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(fr.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RPLAT_TIMING_CALIBRATION", raising=False)
    assert fr.main(["fresh_retry.py", str(r), *SHARDS]) == 0
    cmd = seen["cmd"]
    assert cmd[1:3] == ["-m", "pytest"] and cmd[-1] == AGENT and cmd.count(AGENT) == 1
    assert perf_retry.FRESH_OPTION in cmd and fr.FRESH_OPTION == perf_retry.FRESH_OPTION
    assert cmd[cmd.index("-m", 3) + 1] == "timing"
    assert seen["env"][perf_retry.CHILD_ENV] == "1" and fr.CHILD_ENV == perf_retry.CHILD_ENV  # no in-process retry
    assert seen["cwd"] == str(ROOT)
    out = capsys.readouterr().out
    assert "timing-2 failed 1 on runner slow: Slow CPU" in out and "this runner: no calibration" in out
    assert "fresh-runner retry passed" in out


def test_a_rerun_that_fails_again_fails(tmp_path, monkeypatch, capsys):
    r = results(tmp_path, **{"timing-2": (1, [case(AGENT, "failed")])})

    def fake_run(cmd, cwd, env):
        junit = Path(next(a for a in cmd if a.startswith("--junitxml=")).split("=", 1)[1])
        junit.write_text('<testsuites><testsuite tests="1" failures="1" errors="0" skipped="0"/></testsuites>')
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(fr.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    assert fr.main(["fresh_retry.py", str(r), *SHARDS]) == 1
    assert "fresh-runner retry failed: pytest exit 1" in capsys.readouterr().err


def test_a_refusal_runs_nothing(tmp_path, monkeypatch, capsys):
    r = results(tmp_path, **{"rest-2": (1, [case(AGENT, "failed")])})
    monkeypatch.setattr(fr.subprocess, "run", lambda *a, **k: pytest.fail("ran pytest after a refusal"))
    assert fr.main(["fresh_retry.py", str(r), *SHARDS]) == 1
    assert "fresh-runner retry refused: rest-2: only timing shards are retried" in capsys.readouterr().err


def test_usage(capsys):
    assert fr.main(["fresh_retry.py"]) == 2
