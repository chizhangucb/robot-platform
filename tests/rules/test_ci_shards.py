"""The CI split: timing modules are found, shards partition the suite, and the count check refuses gaps."""

import subprocess
import sys
from pathlib import Path

import ci_shards  # tests/ is on sys.path: tests/conftest.py imports it from there
import pytest
import shard_count as sc

TESTS = Path(__file__).resolve().parents[1]

NOOP = "(contains(fromJSON('[\"labeled\",\"unlabeled\"]'), github.event.action) && github.event.label.name != 'timing')"

MODULES = sorted(p for p in TESTS.rglob("test_*.py"))


# ---- --shard K/N ----


@pytest.mark.parametrize("value,want", [("1/1", (1, 1)), ("1/2", (1, 2)), ("2/2", (2, 2)), ("3/4", (3, 4))])
def test_shard_parses(value, want):
    assert ci_shards.parse_shard(value) == want


@pytest.mark.parametrize("value", ["", None, "0/2", "3/2", "1/0", "0/0", "-1/2", "a/b", "1/2/3", "1", " 1/2", "1/2 "])
def test_bad_shard_is_refused_with_a_reason(value):
    with pytest.raises(pytest.UsageError, match="--shard"):
        ci_shards.parse_shard(value)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_every_module_lands_in_exactly_one_shard(n):
    for m in MODULES:
        k = ci_shards.shard_of(m, n)
        assert 1 <= k <= n
        assert [j for j in range(1, n + 1) if ci_shards.shard_of(m, n) == j] == [k]


def test_shard_does_not_depend_on_the_checkout_path():
    """Same module, same shard on a laptop and on the runner: the hash takes the path inside tests/ only."""
    m = TESTS / "store" / "test_quota.py"
    import zlib
    assert ci_shards.shard_of(m, 2) == zlib.crc32(b"store/test_quota.py") % 2 + 1


def test_module_outside_tests_is_refused(tmp_path):
    p = tmp_path / "test_x.py"
    p.write_text("def test_x(): pass\n")
    with pytest.raises(pytest.UsageError, match="outside"):
        ci_shards.shard_of(p, 2)
    with pytest.raises(pytest.UsageError, match="outside"):
        ci_shards.is_timing_module(p)


# ---- which modules run alone ----


@pytest.mark.parametrize("rel", [
    "station/test_station_jitter_perf.py",  # timing directory and name
    "station/test_station_snapshot.py",  # whole timing directory
    "store/test_quota.py",  # p95 on perf_counter, failed on main run 49367357361
    "store/test_scope_lineage.py",  # perf_counter budget
    "api/test_access_review_r3.py",  # perf_counter budget
    "schema/test_schema_hardening.py",  # perf_counter budget
    "safety/test_review_edges.py",  # monotonic deadline loop
    "data/test_raw_perf.py",
    "data/test_retention_fence.py",  # orders two threads with a real sleep
    "lessons/motion_safety/test_abnormal_exit_holds_with_torque_on_and_sends_nothing.py",  # real sleeps
])
def test_timing_modules_are_marked(rel):
    assert ci_shards.is_timing_module(TESTS / rel)


@pytest.mark.parametrize("rel", ["rules/test_rules.py", "conformance/test_blob.py", "api/test_access_interleavings.py"])
def test_plain_modules_are_not_marked(rel):
    assert not ci_shards.is_timing_module(TESTS / rel)


def test_every_module_asserting_on_the_clock_is_marked():
    """Any module that reads a wall clock for a figure, or sleeps to order threads, runs alone. New perf tests
    get this for free."""
    clocky = [m for m in MODULES
              if any(w in m.read_text(encoding="utf-8") for w in ("perf_counter", "monotonic", "sleep("))]
    assert clocky
    assert [m for m in clocky if not ci_shards.is_timing_module(m)] == []


# ---- the aggregate count check ----


def write_results(root, collected="3294 tests collected in 16.53s", shards=None):
    if collected is not None:
        (root / "collected").mkdir(parents=True)
        (root / "collected" / "collected.txt").write_text(collected + "\n")
    for name, n in (shards or {}).items():
        d = root / f"junit-{name}"
        d.mkdir()
        (d / f"junit-{name}.xml").write_text(
            f'<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="{n}" skipped="1"/></testsuites>')


def test_count_ok(tmp_path):
    write_results(tmp_path, shards={"timing-1": 703, "timing-2": 394, "rest-1": 1252, "rest-2": 945})
    assert sc.check(tmp_path, 4).startswith("ok: shards ran 3294 tests")


def test_count_accepts_collect_line_with_warnings(tmp_path):
    write_results(tmp_path, collected="3 tests collected, 1 warning in 2.00s", shards={"a": 1, "b": 2})
    assert sc.check(tmp_path).startswith("ok")


@pytest.mark.parametrize("shards,match", [
    ({"timing-1": 703, "timing-2": 394, "rest-1": 1252, "rest-2": 944}, "ran 3293 tests"),  # one lost
    ({"timing-1": 703, "timing-2": 394, "rest-1": 1252, "rest-2": 946}, "ran 3295 tests"),  # one twice
    ({"timing-1": 703, "timing-2": 394, "rest-1": 2197}, "expected 4 shard results, found 3"),  # a shard missing
    ({}, "no shard results"),
])
def test_count_mismatch_is_refused(tmp_path, shards, match):
    write_results(tmp_path, shards=shards)
    with pytest.raises(sc.CountRefused, match=match):
        sc.check(tmp_path, 4)


@pytest.mark.parametrize("collected,match", [
    (None, "missing"),
    ("", "ambiguous"),
    ("no tests ran in 0.01s", "unreadable"),
    ("ERROR collecting tests/x.py", "unreadable"),
    ("3294 tests collected in 1s\n3294 tests collected in 1s", "ambiguous"),
    ("1 test collected, 1 error in 0.04s", "collection errors"),  # an unimportable module is not counted
    ("3294 tests collected, 2 errors in 1s", "collection errors"),
])
def test_bad_collected_count_is_refused(tmp_path, collected, match):
    write_results(tmp_path, collected=collected, shards={"a": 3294})
    with pytest.raises(sc.CountRefused, match=match):
        sc.check(tmp_path)


@pytest.mark.parametrize("xml,match", [
    ("not xml", "unreadable"),
    ("<testsuites/>", "no testsuite"),
    ('<testsuites><testsuite name="pytest"/></testsuites>', "no test count"),
    ('<testsuites><testsuite name="pytest" tests="NaN"/></testsuites>', "no test count"),
])
def test_bad_junit_is_refused(tmp_path, xml, match):
    write_results(tmp_path, shards={"a": 1})
    (tmp_path / "junit-a" / "junit-a.xml").write_text(xml)
    with pytest.raises(sc.CountRefused, match=match):
        sc.check(tmp_path)


def test_cli_exit_codes(tmp_path):
    write_results(tmp_path, shards={"a": 3294})
    script = str(TESTS / "rules" / "shard_count.py")
    ok = subprocess.run([sys.executable, script, str(tmp_path), "1"], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    bad = subprocess.run([sys.executable, script, str(tmp_path), "2"], capture_output=True, text=True)
    assert bad.returncode == 1 and "refused" in bad.stderr
    usage = subprocess.run([sys.executable, script], capture_output=True, text=True)
    assert usage.returncode == 2


# ---- the workflow matches the split ----


def test_workflow_matrix_covers_every_shard_once():
    import re

    import yaml
    wf = yaml.safe_load((TESTS.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = wf["jobs"]
    # the timing shards are their own job (CHI-1148), so `changes` can skip them; the rest shards always run
    assert jobs["test"]["if"] == f"${{{{ !{NOOP} }}}}"  # only the other-label event skips the rest shards
    assert jobs["test-timing"]["if"] == f"${{{{ !{NOOP} && needs.changes.outputs.timing == 'true' }}}}"
    seen = []
    for name, want_timing in (("test", False), ("test-timing", True)):
        for entry in jobs[name]["strategy"]["matrix"]["include"]:
            m = re.fullmatch(r'-m (timing|"not timing") --shard ([0-9]+)/([0-9]+)( -n auto)?', entry["args"])
            assert m, entry
            timing = m.group(1) == "timing"
            assert timing == want_timing, f"{name} runs only {'timing' if want_timing else 'rest'} shards: {entry}"
            assert timing == (m.group(4) is None), f"timing shards run serially, the rest with xdist: {entry}"
            seen.append((timing, int(m.group(2)), int(m.group(3))))
    for timing in (True, False):
        ns = {n for t, _, n in seen if t == timing}
        assert len(ns) == 1, f"one shard count per group, got {ns}"
        n = ns.pop()
        assert sorted(k for t, k, _ in seen if t == timing) == list(range(1, n + 1))
    # the count check expects 4 shards with timing and 2 without, matching the matrices
    steps = jobs["gate"]["steps"]
    count_step = steps[-1]["run"]
    n_rest = len(jobs["test"]["strategy"]["matrix"]["include"])
    n_timing = len(jobs["test-timing"]["strategy"]["matrix"]["include"])
    assert f"python3 tests/rules/shard_count.py results {n_rest + n_timing} timing" in count_step
    assert f"python3 tests/rules/shard_count.py results {n_rest} no-timing" in count_step
    assert set(jobs["gate"]["needs"]) == set(jobs) - {"gate"}
    assert all(j["timeout-minutes"] == 25 for name, j in jobs.items() if name not in ("test", "test-timing"))
    # each shard's cap comes from its matrix entry: 25 min, except timing-1 at 35 (it runs 16 to 22 min alone, CHI-1093)
    assert jobs["test"]["timeout-minutes"] == jobs["test-timing"]["timeout-minutes"] == "${{ matrix.timeout }}"
    entries = jobs["test"]["strategy"]["matrix"]["include"] + jobs["test-timing"]["strategy"]["matrix"]["include"]
    assert {e["shard"]: e["timeout"] for e in entries} == {"timing-1": 35, "timing-2": 25, "rest-1": 25, "rest-2": 25}


def test_ci_is_never_skippable_and_gates_on_the_script():
    """`ci` is the required check: GitHub counts a skipped required check as passing, so it runs always, and the one
    step that judges the other jobs is the tested script, fed every result through env."""
    import yaml
    jobs = yaml.safe_load((TESTS.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    ci = jobs["gate"]
    assert ci["if"] == f"${{{{ always() && !{NOOP} }}}}"  # runs always, except on the other-label event (see below)
    gate = next(s for s in ci["steps"] if "ci_gate.py" in s.get("run", ""))
    assert gate["run"] == 'python3 tests/rules/ci_gate.py "$CHANGES" "$TIMING" "$LINT" "$TEST" "$TIMING_TEST" "$POSTGRES"'
    assert gate["env"] == {
        "CHANGES": "${{ needs.changes.result }}",
        "TIMING": "${{ needs.changes.outputs.timing }}",
        "LINT": "${{ needs.lint.result }}",
        "TEST": "${{ needs.test.result }}",
        "TIMING_TEST": "${{ needs.test-timing.result }}",
        "POSTGRES": "${{ needs.postgres.result }}",
    }
    assert "continue-on-error" not in str(ci)
    # the gate runs before the count check, so a failed job stops it first
    runs = [s.get("run", "") for s in ci["steps"]]
    assert next(i for i, r in enumerate(runs) if "ci_gate.py" in r) < next(i for i, r in enumerate(runs) if "shard_count.py" in r)


def test_collect_step_counts_both_with_and_without_timing():
    import yaml
    jobs = yaml.safe_load((TESTS.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(s for s in jobs["lint"]["steps"] if s.get("name") == "Count every collected test")
    assert 'pytest --collect-only -q -m "not timing"' in step["run"]


def noop(action, label):
    """Python twin of NOOP: the event is a label change for a label other than `timing`."""
    return action in ("labeled", "unlabeled") and label != "timing"


def test_other_label_event_can_never_produce_a_ci_result():
    """GitHub counts a skipped required check as passing and the newest run of a commit wins, so a run started by
    some other label must not contain a check named `ci` at all, must skip every job, and must not share a
    concurrency group with (and so cancel or be cancelled by) the real run."""
    import yaml
    wf = yaml.safe_load((TESTS.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = wf["jobs"]
    on = wf[True]  # YAML reads the key `on` as True
    assert on["pull_request"]["types"] == ["opened", "synchronize", "reopened", "labeled", "unlabeled"]
    # every job but the gate is skipped by the same condition; the gate is skipped by it too
    for name, job in jobs.items():
        cond = job["if"]
        assert f"!{NOOP}" in cond, f"{name} must be skipped on the other-label event"
    # the check named `ci` comes only from the gate, whose name is `ci` only when this is not that event
    assert jobs["gate"]["name"] == f"${{{{ {NOOP} && 'ci (other label, not a result)' || 'ci' }}}}"
    assert [n for n, j in jobs.items() if j.get("name") == "ci" or n == "ci"] == []  # no fallback to a job id `ci`
    assert wf["concurrency"]["group"] == (
        f"${{{{ {NOOP} && format('ci-label-{{0}}', github.run_id) || "
        "format('ci-{0}', github.event.pull_request.number || github.ref) }}")
    # the Python twin agrees with the table of events
    for action, label, want in [("labeled", "bug", True), ("unlabeled", "bug", True), ("labeled", "timing", False),
                                ("unlabeled", "timing", False), ("opened", None, False), ("synchronize", None, False),
                                ("reopened", None, False), (None, None, False)]:
        assert noop(action, label) is want
