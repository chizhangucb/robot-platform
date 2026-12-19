"""The CI split: timing modules are found, shards partition the suite, and the count check refuses gaps."""

import subprocess
import sys
from pathlib import Path

import ci_shards  # tests/ is on sys.path: tests/conftest.py imports it from there
import pytest
import shard_count as sc

TESTS = Path(__file__).resolve().parents[1]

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
    ids = [ci_shards.module_id(m) for m in MODULES]
    d = ci_shards.load_durations(ci_shards.REST_DURATIONS, modules=True)
    a = ci_shards.pack(ids, n, d, default=ci_shards.REST_DEFAULT_S)
    assert set(a) == set(ids) and all(1 <= k <= n for k in a.values())
    assert a == ci_shards.pack(list(reversed(ids)), n, d, default=ci_shards.REST_DEFAULT_S)


def test_module_id_does_not_depend_on_the_checkout_path():
    """Same module, same id on a laptop and on the runner: it takes the path inside tests/ only."""
    assert ci_shards.module_id(TESTS / "store" / "test_quota.py") == "tests/store/test_quota.py"


def test_module_outside_tests_is_refused(tmp_path):
    p = tmp_path / "test_x.py"
    p.write_text("def test_x(): pass\n")
    with pytest.raises(pytest.UsageError, match="outside"):
        ci_shards.module_id(p)
    with pytest.raises(pytest.UsageError, match="outside"):
        ci_shards.is_timing_module(p)


# ---- which modules run alone ----


@pytest.mark.parametrize(
    "rel",
    [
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
    ],
)
def test_timing_modules_are_marked(rel):
    assert ci_shards.is_timing_module(TESTS / rel)


@pytest.mark.parametrize("rel", ["rules/test_rules.py", "conformance/test_blob.py", "api/test_access_interleavings.py"])
def test_plain_modules_are_not_marked(rel):
    assert not ci_shards.is_timing_module(TESTS / rel)


def test_every_module_asserting_on_the_clock_is_marked():
    """Any module that reads a wall clock for a figure, or sleeps to order threads, runs alone. New perf tests
    get this for free."""
    clocky = [
        m for m in MODULES if any(w in m.read_text(encoding="utf-8") for w in ("perf_counter", "monotonic", "sleep("))
    ]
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
            f'<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="{n}" skipped="1"/></testsuites>'
        )


def test_count_ok(tmp_path):
    write_results(tmp_path, shards={"timing-1": 703, "timing-2": 394, "rest-1": 1252, "rest-2": 945})
    assert sc.check(tmp_path, 4).startswith("ok: shards ran 3294 tests")


def test_count_ignores_what_else_a_shard_uploads(tmp_path):
    """A timing shard's artifact also holds its exit code, calibration and perf log; only the junit counts."""
    write_results(tmp_path, shards={"timing-1": 3000, "rest-1": 294})
    for f in ("exit-timing-1.txt", "calibration-timing-1.json", "perf-timing-1.log"):
        (tmp_path / "junit-timing-1" / f).write_text("1\n")
    (tmp_path / "timing-retry").mkdir()
    (tmp_path / "timing-retry" / "junit-fresh-retry.xml").write_text('<testsuite tests="7"/>')
    assert sc.check(tmp_path, 2).startswith("ok: shards ran 3294 tests")


def test_count_accepts_collect_line_with_warnings(tmp_path):
    write_results(tmp_path, collected="3 tests collected, 1 warning in 2.00s", shards={"a": 1, "b": 2})
    assert sc.check(tmp_path).startswith("ok")


@pytest.mark.parametrize(
    "shards,match",
    [
        ({"timing-1": 703, "timing-2": 394, "rest-1": 1252, "rest-2": 944}, "ran 3293 tests"),  # one lost
        ({"timing-1": 703, "timing-2": 394, "rest-1": 1252, "rest-2": 946}, "ran 3295 tests"),  # one twice
        ({"timing-1": 703, "timing-2": 394, "rest-1": 2197}, "expected 4 shard results, found 3"),  # a shard missing
        ({}, "no shard results"),
    ],
)
def test_count_mismatch_is_refused(tmp_path, shards, match):
    write_results(tmp_path, shards=shards)
    with pytest.raises(sc.CountRefused, match=match):
        sc.check(tmp_path, 4)


@pytest.mark.parametrize(
    "collected,match",
    [
        (None, "missing"),
        ("", "ambiguous"),
        ("no tests ran in 0.01s", "unreadable"),
        ("ERROR collecting tests/x.py", "unreadable"),
        ("3294 tests collected in 1s\n3294 tests collected in 1s", "ambiguous"),
        ("1 test collected, 1 error in 0.04s", "collection errors"),  # an unimportable module is not counted
        ("3294 tests collected, 2 errors in 1s", "collection errors"),
    ],
)
def test_bad_collected_count_is_refused(tmp_path, collected, match):
    write_results(tmp_path, collected=collected, shards={"a": 3294})
    with pytest.raises(sc.CountRefused, match=match):
        sc.check(tmp_path)


@pytest.mark.parametrize(
    "xml,match",
    [
        ("not xml", "unreadable"),
        ("<testsuites/>", "no testsuite"),
        ('<testsuites><testsuite name="pytest"/></testsuites>', "no test count"),
        ('<testsuites><testsuite name="pytest" tests="NaN"/></testsuites>', "no test count"),
    ],
)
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
    matrix = jobs["test"]["strategy"]["matrix"]["include"]
    seen = []
    for entry in matrix:
        m = re.fullmatch(
            r'-m "(timing|not timing) and not slow" --shard ([0-9]+)/([0-9]+)( -n auto --dist worksteal)?',
            entry["args"],
        )
        assert m, entry
        timing = m.group(1) == "timing"
        assert timing == (m.group(4) is None), f"timing shards run serially, the rest with xdist: {entry}"
        seen.append((timing, int(m.group(2)), int(m.group(3))))
    for timing in (True, False):
        ns = {n for t, _, n in seen if t == timing}
        assert len(ns) == 1, f"one shard count per group, got {ns}"
        n = ns.pop()
        assert sorted(k for t, k, _ in seen if t == timing) == list(range(1, n + 1))
    count_step = jobs["ci"]["steps"][-1]["run"]
    assert count_step == f"python3 tests/rules/shard_count.py results {len(matrix)}"
    assert jobs["ci"]["name"] == "ci" and set(jobs["ci"]["needs"]) == set(jobs) - {"ci"}
    assert all(j["timeout-minutes"] == 25 for name, j in jobs.items() if name != "test")
    # the test job's cap comes per shard: 25 min each, now that each timing shard holds about 10.5 min (CHI-1003)
    assert jobs["test"]["timeout-minutes"] == "${{ matrix.timeout }}"
    assert {e["shard"]: e["timeout"] for e in matrix} == {
        **{f"timing-{k}": 25 for k in range(1, 6)},
        "rest-1": 25,
        "rest-2": 25,
        "rest-3": 25,
    }


def _workflow():
    import yaml

    return yaml.safe_load((TESTS.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))


def test_timing_tests_run_in_five_shards():
    """CHI-1003: timing shards enough that no one of them is the long pole; five keep each under the plan's 10 min
    per job (C13: three held 10 to 12 min of tests each)."""
    matrix = _workflow()["jobs"]["test"]["strategy"]["matrix"]["include"]
    assert sorted(e["shard"] for e in matrix if e["args"].startswith('-m "timing and not slow" ')) == [
        f"timing-{k}" for k in range(1, 6)
    ]
    assert all(e["args"].endswith(f"--shard {e['shard'][-1]}/5") for e in matrix if e["shard"].startswith("timing"))


def test_every_timing_job_prints_its_runner_and_keeps_its_exit_code():
    """CHI-1021: the CPU and the calibration go in every timing job's log before its tests, and the exit code and
    calibration go up with its junit, for the fresh-runner retry to read."""
    jobs = _workflow()["jobs"]
    steps = jobs["test"]["steps"]
    names = [s.get("name") for s in steps]
    cal = steps[names.index("Runner calibration")]
    assert cal["if"] == "startsWith(matrix.shard, 'timing-')"
    assert "lscpu" in cal["run"] and "tests/timing_calibration.py --out" in cal["run"]
    assert "RPLAT_TIMING_CALIBRATION=" in cal["run"] and "RPLAT_PERF_LOG=" in cal["run"]
    assert names.index("Runner calibration") < names.index("Tests")
    run = steps[names.index("Tests")]["run"]
    assert (
        "set +e" in run
        and 'echo "$code $GITHUB_RUN_ATTEMPT" > exit-${{ matrix.shard }}.txt' in run
        and run.rstrip().endswith('exit "$code"')
    )
    assert steps[-1]["with"]["overwrite"] is True  # a rerun of failed jobs replaces the earlier attempt's results
    up = steps[-1]["with"]["path"].splitlines()
    assert up == [
        "junit-${{ matrix.shard }}.xml",
        "exit-${{ matrix.shard }}.txt",
        "calibration-${{ matrix.shard }}.json",
        "perf-${{ matrix.shard }}.log",
    ]


def test_the_fresh_runner_retry_job_names_every_shard_and_ci_accepts_it_only_after_a_shard_failed():
    jobs = _workflow()["jobs"]
    retry = jobs["timing-retry"]
    assert retry["needs"] == ["test"] and retry["if"] == "${{ always() && needs.test.result == 'failure' }}"
    attempts = retry["strategy"]["matrix"]["attempt"]
    assert attempts == [1, 2] and retry["strategy"]["fail-fast"] is False
    shards = [e["shard"] for e in jobs["test"]["strategy"]["matrix"]["include"]]
    run = next(s["run"] for s in retry["steps"] if s.get("name", "").startswith("Rerun the failed timing tests"))
    assert run.split() == ["uv", "run", "python", "tests/fresh_retry.py", "run", "results", *shards]
    up = retry["steps"][-1]["with"]
    assert up["overwrite"] is True
    assert up["name"] == "timing-retry-${{ matrix.attempt }}" and up["path"].splitlines()[0] == "verdict.json"
    steps = jobs["ci"]["steps"]
    gate = next(s["run"] for s in steps if s.get("name", "").startswith("Lint, every shard"))
    # every result of the matrix and the retry is named; nothing but success, or a judged failure, gets through
    assert 'case "${{ needs.test.result }}" in' in gate and "success) ;;" in gate
    assert 'case "${{ needs.timing-retry.result }}" in' in gate and "success | failure) ;;" in gate
    assert gate.count("exit 1 ;;") == 2
    assert f"python3 tests/fresh_retry.py judge results {len(attempts)} {' '.join(shards)} ;;" in gate
    # the verdicts are on disk before the gate reads them
    names = [s.get("uses") or s.get("name") for s in steps]
    assert names.index("actions/download-artifact@v4") < names.index(next(n for n in names if n.startswith("Lint")))
    # the retry's own report is not a shard: the count check reads junit-*/junit-*.xml only
    assert not up["name"].startswith("junit-")


# ---- timing tests split by how long they take (CHI-1003) ----


def test_pack_is_a_partition_the_same_every_time():
    ids = [f"tests/x/test_m.py::test_{i}" for i in range(50)]
    d = {ids[0]: 400.0, ids[1]: 250.0, ids[2]: 230.0, ids[3]: 5.0}
    a = ci_shards.pack(ids, 3, d)
    assert a == ci_shards.pack(list(reversed(ids)), 3, d) and set(a) == set(ids)
    assert all(1 <= k <= 3 for k in a.values())
    assert len({a[ids[0]], a[ids[1]], a[ids[2]]}) == 3  # the three longest never share a shard


def test_pinned_tests_all_go_to_the_first_shard_and_the_rest_fill_around_them():
    ids = [f"tests/x/test_m.py::test_{i}" for i in range(30)]
    d = {i: 10.0 for i in ids}
    pinned = set(ids[:4])
    a = ci_shards.pack(ids, 3, d, pinned)
    assert {a[i] for i in pinned} == {1}
    load = [sum(d[i] for i in ids if a[i] == k) for k in (1, 2, 3)]
    assert load == [100.0, 100.0, 100.0]
    assert ci_shards.pack(ids, 3, d, pinned | {"tests/x/test_m.py::not_collected"}) == a


def test_every_loop_and_stop_budget_test_lands_in_timing_1():
    """One runner's class decides every budget test (CHI-1021): collected for real, with the real marks."""
    mods = [
        "tests/station/test_agent_perf.py",
        "tests/rescue/test_takeover_perf.py",
        "tests/rescue/test_monitor_perf.py",
        "tests/station/test_collect_perf.py",
        "tests/station/test_station_jitter_perf.py",
        "tests/store/test_quota.py",
    ]
    got = {}
    for k in (1, 2, 3):
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                "-m",
                "timing",
                "--shard",
                f"{k}/3",
                *mods,
            ],
            cwd=TESTS.parent,
            capture_output=True,
            text=True,
            timeout=300,
        )
        got[k] = [ln for ln in r.stdout.splitlines() if "::" in ln]
    budget = [n for k in got for n in got[k] if "quota" not in n]
    assert len(budget) == 6 and set(budget) <= set(got[1]), got
    assert sum(len(v) for v in got.values()) == len(set().union(*map(set, got.values())))


def test_the_split_of_the_real_durations_is_balanced():
    d = ci_shards.load_durations()
    a = ci_shards.pack(list(d), 3, d)
    load = [sum(t for k, t in d.items() if a[k] == j) for j in (1, 2, 3)]
    assert max(load) <= 1.05 * min(load), load
    assert max(load) < 0.4 * sum(load), load


def _rest_shards() -> int:
    matrix = _workflow()["jobs"]["test"]["strategy"]["matrix"]["include"]
    return len([e for e in matrix if e["args"].startswith('-m "not timing and not slow" ')])


def test_the_rest_runs_in_three_shards():
    """CHI-1157: two rest shards ran past their 25 min cap once the C04 rounds joined the v1 stage test."""
    matrix = _workflow()["jobs"]["test"]["strategy"]["matrix"]["include"]
    rest = [e for e in matrix if e["args"].startswith('-m "not timing and not slow" ')]
    assert [e["shard"] for e in rest] == ["rest-1", "rest-2", "rest-3"]
    # worksteal (CHI-1157 follow-up): a worker that runs out takes tests queued on a busy one. With the default
    # load mode each worker got a fixed block up front, so the C04 round tests ran one after another on one worker
    # and rest-1 reached its 25 min cap at 97% on main (66d3cd8).
    assert all(
        e["args"] == f'-m "not timing and not slow" --shard {e["shard"][-1]}/3 -n auto --dist worksteal' for e in rest
    )


def test_the_real_rest_split_is_balanced_by_module():
    """CHI-1157: collected for real, as CI splits it. Every not-timing module lands whole in one shard, and by the
    recorded durations no shard holds much more than another. A hash of the path put the v1 stage test (15 min on
    CI) and the C04 rounds in one shard of two, which ran past its 25 min cap. A module whose long tests are slow
    (C13) weighs only its quick tests here: counted whole, it left one PR shard 2 min and the others 7."""
    n = _rest_shards()
    d = ci_shards.rest_durations(slow=False)
    got: dict[int, set[str]] = {}
    for k in range(1, n + 1):
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                "-m",
                "not timing and not slow",
                "--shard",
                f"{k}/{n}",
            ],
            cwd=TESTS.parent,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        got[k] = {ln.split("::", 1)[0] for ln in r.stdout.splitlines() if "::" in ln}
    every = set().union(*got.values())
    assert sum(len(v) for v in got.values()) == len(every), "a module was split across shards"
    assert set(d) - {m for m in ci_shards.SLOW if "::" not in m} <= every  # a module all slow runs nightly
    assert all(d[m] == ci_shards.REST_DEFAULT_S for m in ci_shards.SLOW_FIXTURES if m in d)
    load = [sum(d.get(m, ci_shards.REST_DEFAULT_S) for m in got[k]) for k in range(1, n + 1)]
    assert max(load) <= 1.1 * min(load), load
    longest = sorted(set(d) & every, key=lambda m: -d[m])[:n]
    assert len({k for k in got for m in longest if m in got[k]}) == n, "two of the longest modules share a shard"


def test_the_rest_durations_file_names_plain_modules_that_exist():
    """A module renamed or gone: refresh the file (``python tests/ci_shards.py rest-durations junit-rest-*.xml``)."""
    for mod in ci_shards.load_durations(ci_shards.REST_DURATIONS, modules=True):
        path = TESTS.parent / mod
        assert path.is_file() and not ci_shards.is_timing_module(path), mod


@pytest.mark.parametrize(
    "text,match",
    [
        (None, "unreadable"),
        ("{}", "non-empty mapping"),
        ('{"tests/a.py::t": 3}', "bad entry"),  # a node id, not a module
        ('{"a/test_x.py": 3}', "bad entry"),  # not under tests/
        ('{"tests/a": 3}', "bad entry"),
        ('{"tests/a.py": 0}', "bad entry"),
        ('{"tests/a.py": NaN}', "bad entry"),
        ('{"tests/a.py": false}', "bad entry"),
    ],
)
def test_bad_rest_durations_are_refused(tmp_path, text, match):
    p = tmp_path / "d.json"
    if text is not None:
        p.write_text(text)
    with pytest.raises(pytest.UsageError, match=f"rest durations.*{match}"):
        ci_shards.load_durations(p, modules=True)


def test_rest_durations_come_from_junit_by_module(tmp_path):
    j = tmp_path / "j.xml"
    j.write_text(
        '<testsuites><testsuite tests="4">'
        '<testcase classname="tests.e2e.test_v1" name="test_a" time="931.3"/>'
        '<testcase classname="tests.e2e.test_v1" name="test_b" time="32.1"/>'
        '<testcase classname="tests.store.test_quota" name="test_fast" time="0.2"/>'
        '<testcase classname="tests.rules.test_ci_shards" name="test_c" time="9.9"/>'
        "</testsuite></testsuites>"
    )
    assert ci_shards.module_durations_from_junit([j]) == {"tests/e2e/test_v1.py": 963}


def test_the_durations_file_names_timing_modules_that_exist():
    """A module renamed or gone: refresh the file (``python tests/ci_shards.py durations junit-timing-*.xml``)."""
    for nid in ci_shards.load_durations():
        mod = TESTS.parent / nid.split("::")[0]
        assert mod.is_file() and ci_shards.is_timing_module(mod), nid


@pytest.mark.parametrize(
    "text,match",
    [
        (None, "unreadable"),
        ("not json", "unreadable"),
        ("{}", "non-empty mapping"),
        ("[]", "non-empty mapping"),
        ('{"tests/a.py::t": -1}', "bad entry"),
        ('{"tests/a.py::t": 0}', "bad entry"),
        ('{"tests/a.py::t": NaN}', "bad entry"),
        ('{"tests/a.py::t": Infinity}', "bad entry"),
        ('{"tests/a.py::t": true}', "bad entry"),
        ('{"tests/a.py::t": "3"}', "bad entry"),
        ('{"tests/a.py": 3}', "bad entry"),
    ],
)
def test_bad_durations_are_refused(tmp_path, text, match):
    p = tmp_path / "d.json"
    if text is not None:
        p.write_text(text)
    with pytest.raises(pytest.UsageError, match=match):
        ci_shards.load_durations(p)


def test_durations_come_from_junit_by_node_id(tmp_path):
    j = tmp_path / "j.xml"
    j.write_text(
        '<testsuites><testsuite tests="3">'
        '<testcase classname="tests.station.test_agent_perf" name="test_the_sync_worker_adds_no_loop_lateness"'
        ' time="15.64"/><testcase classname="tests.station.test_collect_perf" '
        'name="test_loop_jitter_at_50_hz_on_sim6_with_teleop_in_the_loop[sim_leader]" time="6.0"/>'
        '<testcase classname="tests.store.test_quota" name="test_fast" time="0.2"/></testsuite></testsuites>'
    )
    assert ci_shards.durations_from_junit([j]) == {
        "tests/station/test_agent_perf.py::test_the_sync_worker_adds_no_loop_lateness": 15.6,
        "tests/station/test_collect_perf.py::test_loop_jitter_at_50_hz_on_sim6_with_teleop_in_the_loop[sim_leader]": 6.0,
    }


# ---- slow tests run nightly, not per PR (C13) ----


def test_a_selected_collect_line_counts_what_runs(tmp_path):
    """``-m "not slow"`` makes pytest say ``N/M tests collected (K deselected)``: N is what the shards must run."""
    write_results(
        tmp_path, collected="3200/3294 tests collected (94 deselected) in 16.53s", shards={"a": 3000, "b": 200}
    )
    assert sc.check(tmp_path, 2).startswith("ok: shards ran 3200 tests")
    with pytest.raises(sc.CountRefused, match="ran 3294 tests"):
        write_results(
            tmp_path / "all", collected="3200/3294 tests collected (94 deselected)", shards={"a": 3094, "b": 200}
        )
        sc.check(tmp_path / "all", 2)


@pytest.mark.parametrize(
    "nodeid,fixtures,want",
    [
        ("tests/e2e/test_v1.py::test_x", (), True),
        ("tests/e2e/test_v1.py::test_x[a-1]", (), True),
        ("tests/e2e/test_v10.py::test_x", (), False),
        ("tests/station/test_collect_cli.py::test_live_collect_twenty_episodes_with_the_scripted_expert", (), True),
        (
            "tests/station/test_collect_cli.py::test_live_collect_twenty_episodes_with_the_scripted_expert_too",
            (),
            False,
        ),
        ("tests/e2e/test_v0.py::test_y", ("tmp_path", "demo"), True),
        ("tests/e2e/test_v0.py::test_y", ("tmp_path",), False),
        ("tests/e2e/test_v2.py::test_y", ("demo",), False),
    ],
)
def test_is_slow(nodeid, fixtures, want):
    assert ci_shards.is_slow(nodeid, fixtures) is want


def _collect(*args: str) -> list[str]:
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        cwd=TESTS.parent,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return [ln.strip() for ln in r.stdout.splitlines() if "::" in ln]


def test_every_slow_entry_names_tests_and_slow_and_the_rest_split_the_suite():
    """Collected for real: every entry of SLOW and SLOW_FIXTURES marks at least one test, and the PR suite (not slow)
    and the nightly one (slow) together are the whole suite, each test in exactly one."""
    slow = _collect("-m", "slow")
    rest = _collect("-m", "not slow")
    every = _collect()
    assert not set(slow) & set(rest) and sorted(slow + rest) == sorted(every)
    for entry in ci_shards.SLOW:
        assert any(t == entry or t.startswith((entry + "::", entry + "[")) for t in slow), entry
    for module in ci_shards.SLOW_FIXTURES:
        assert any(t.startswith(module + "::") for t in slow), module
        assert any(t.startswith(module + "::") for t in rest), f"{module}: its quick tests should stay per PR"


def test_the_pr_suite_counts_and_runs_only_tests_not_slow():
    jobs = _workflow()["jobs"]
    count = next(s["run"] for s in jobs["lint"]["steps"] if s.get("name") == "Count every collected test")
    assert count == 'uv run pytest --collect-only -q -m "not slow" | tail -n 1 | tee collected.txt'
    assert all(
        e["args"].startswith(('-m "timing and not slow" ', '-m "not timing and not slow" '))
        for e in jobs["test"]["strategy"]["matrix"]["include"]
    )


def test_the_nightly_workflow_runs_every_slow_test_and_checks_the_count():
    import yaml

    wf = yaml.safe_load((TESTS.parent / ".github" / "workflows" / "nightly.yml").read_text(encoding="utf-8"))
    on = wf[True]  # YAML reads the key `on` as true
    assert on["schedule"] and "workflow_dispatch" in on
    # every change to code, tests, recipes, dependencies or workflows (round 1 of C13: a narrower list let changes
    # to the MCAP writer, the slow tests' own files and most of src merge without the slow tests)
    assert on["pull_request"] == {
        "paths": [
            "src/**",
            "tests/**",
            "recipes/**",
            "pyproject.toml",
            "uv.lock",
            ".python-version",
            ".github/workflows/**",
        ]
    }
    matrix = wf["jobs"]["slow"]["strategy"]["matrix"]["include"]
    assert [(e["shard"], e["args"]) for e in matrix] == [
        ("timing-1", '-m "timing and slow" --shard 1/2'),
        ("timing-2", '-m "timing and slow" --shard 2/2'),
        ("rest-1", '-m "not timing and slow" --shard 1/2 -n auto --dist worksteal'),
        ("rest-2", '-m "not timing and slow" --shard 2/2 -n auto --dist worksteal'),
    ]
    gate = wf["jobs"]["slow-all"]
    assert gate["needs"] == ["slow"] and gate["if"] == "${{ always() }}"
    run = gate["steps"][-1]["run"]
    assert 'test "${{ needs.slow.result }}" = success' in run
    assert "uv run pytest --collect-only -q -m slow | tail -n 1" in run
    assert run.rstrip().endswith(f"python3 tests/rules/shard_count.py results {len(matrix)}")


@pytest.mark.parametrize(
    "path",
    [
        "src/rplat/adapters/mcap_io.py",
        "src/rplat/adapters/robot/so101.py",
        "src/rplat/data/revision.py",
        "src/rplat/eval/compare.py",
        "src/rplat/store/sync.py",
        "src/rplat/twin/fidelity.py",
        "src/rplat/cli/twin.py",
        "src/rplat/cli/round.py",
        "src/rplat/cli/accept.py",
        "src/rplat/api/routes/rescue.py",
        "src/rplat/assets/x.xml",
        "src/rplat/schema/__init__.py",
        "src/rplat/slots/x.py",
        "src/rplat/platform.py",
        "src/rplat/config.py",
        "recipes/distill.yaml",
        "pyproject.toml",
        "uv.lock",
        "tests/station/test_collect_review_round4.py",
        "tests/station/test_collect_review_round5.py",
        "tests/station/test_collect_cli.py",
        "tests/improve/test_c04_round.py",
        "tests/web/test_rescue_live.py",
        "tests/web/web_kit.py",
        "tests/conftest.py",
        "tests/perf_retry.py",
        ".github/workflows/ci.yml",
    ],
)
def test_a_change_the_slow_tests_guard_runs_them_on_the_pr(path):
    """Every path round 1 of C13 found missing from the nightly trigger now runs it."""
    import fnmatch

    import yaml

    wf = yaml.safe_load((TESTS.parent / ".github" / "workflows" / "nightly.yml").read_text(encoding="utf-8"))
    # GitHub's paths filter: `**` matches any depth, `*` none of `/`; fnmatch's `*` crosses `/`, which these
    # patterns (all `dir/**` or a file name) do not depend on
    assert any(fnmatch.fnmatch(path, p) for p in wf[True]["pull_request"]["paths"]), path


# ---- the stop and Ctrl-C sweeps gate `ci` (C13 round 1) ----


def test_every_sweep_is_a_slow_test_and_the_ci_sweeps_job_runs_exactly_them():
    import sweep_scope

    slow = set(_collect("-m", "slow"))
    assert set(sweep_scope.SWEEPS) <= slow
    jobs = _workflow()["jobs"]
    sweeps = jobs["sweeps"]
    assert [e["test"] for e in sweeps["strategy"]["matrix"]["include"]] == list(sweep_scope.SWEEPS)
    assert sweeps["needs"] == ["sweep-scope"] and sweeps["if"] == "${{ needs.sweep-scope.outputs.run == 'true' }}"
    assert sweeps["timeout-minutes"] == 25 and sweeps["strategy"]["fail-fast"] is False
    run = next(s["run"] for s in sweeps["steps"] if s.get("name") == "Sweep")
    assert run == 'uv run pytest -rs --junitxml=sweep.xml "${{ matrix.test }}"'


def test_the_sweep_scope_job_diffs_against_the_base_with_no_third_party_action():
    scope = _workflow()["jobs"]["sweep-scope"]
    assert scope["outputs"] == {"run": "${{ steps.scope.outputs.run }}"}
    uses = [s["uses"] for s in scope["steps"] if "uses" in s]
    assert uses == ["actions/checkout@v4"] and scope["steps"][0]["with"]["fetch-depth"] == 0
    run = scope["steps"][-1]["run"]
    assert "python3 tests/sweep_scope.py" in run and "github.event.pull_request.base.sha" in run
    assert run.rstrip().endswith('| tee -a "$GITHUB_OUTPUT"')


def test_ci_needs_the_sweeps_and_fails_unless_they_passed_or_nothing_they_guard_changed():
    ci = _workflow()["jobs"]["ci"]
    assert {"sweep-scope", "sweeps"} <= set(ci["needs"])
    run = next(s["run"] for s in ci["steps"] if s.get("name", "").startswith("The stop and Ctrl-C sweeps"))
    assert 'test "${{ needs.sweep-scope.result }}" = success' in run
    assert "true/success | false/skipped) ;;" in run and "exit 1" in run


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _repo_with(tmp_path, monkeypatch, *paths):
    import sweep_scope

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.invalid")
    _git(repo, "config", "user.name", "ci")
    (repo / "README.md").write_text("x\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    for p in paths:
        f = repo / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("changed\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "change")
    monkeypatch.setattr(sweep_scope, "ROOT", repo)
    return base, _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    "path",
    [
        "src/rplat/station/loop.py",
        "src/rplat/safety/system0.py",
        "src/rplat/stop_signals.py",
        "src/rplat/data/session.py",
        "src/rplat/adapters/mcap_io.py",
        "pyproject.toml",
        "uv.lock",
        "tests/station/test_collect_review_round4.py",
        "tests/station/test_collect_review_round5.py",
        "tests/station/collect_kit.py",
        "tests/conftest.py",
        "tests/sweep_scope.py",
        ".github/workflows/ci.yml",
    ],
)
def test_a_change_to_what_the_sweeps_guard_runs_them(tmp_path, monkeypatch, path):
    import sweep_scope

    base, head = _repo_with(tmp_path, monkeypatch, "docs/x.md", path)
    run, why = sweep_scope.decide(base, head)
    assert run is True and path in why


@pytest.mark.parametrize(
    "path",
    [
        "docs/status.md",
        "src/rplat/fleet/rollout.py",
        "src/rplat/data/sessions.py",
        "src/rplat/stationery.py",
        "tests/station2/x.py",
        "tests/faults/fault_table.py",
    ],
)
def test_a_change_outside_what_the_sweeps_guard_skips_them(tmp_path, monkeypatch, path):
    import sweep_scope

    base, head = _repo_with(tmp_path, monkeypatch, path)
    assert sweep_scope.decide(base, head) == (False, "none of 1 changed path(s) is watched: the sweeps are skipped")


def _repo_moving(tmp_path, monkeypatch, src, dst, *, copy=False, config=()):
    """A repo whose base holds ``src`` (60 lines) and whose head renames it to ``dst`` (or, with ``copy``, adds
    ``dst`` as a copy of it), with one line changed so the move is not exact. ``config`` is set on the repo first
    (``diff.renames=copies`` turns on copy detection for a plain ``git diff``)."""
    import sweep_scope

    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.invalid")
    _git(repo, "config", "user.name", "ci")
    for kv in config:
        _git(repo, "config", *kv.split("=", 1))
    body = "".join(f"line {i}\n" for i in range(60))
    (repo / src).parent.mkdir(parents=True, exist_ok=True)
    (repo / src).write_text(body)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / dst).parent.mkdir(parents=True, exist_ok=True)
    (repo / dst).write_text(body + "one more\n")
    if not copy:
        (repo / src).unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "move")
    monkeypatch.setattr(sweep_scope, "ROOT", repo)
    return base, _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("config", [(), ("diff.renames=true",), ("diff.renames=copies",)])
@pytest.mark.parametrize(
    "src,dst",
    [
        ("src/rplat/station/loop.py", "docs/loop.py"),  # out of what they guard (round 2: run=false before)
        ("docs/loop.py", "src/rplat/station/loop2.py"),  # into it
        ("src/rplat/data/index.py", "src/rplat/data/index_old.py"),  # out, by a file name only
    ],
)
def test_a_rename_counts_both_its_paths(tmp_path, monkeypatch, src, dst, config):
    import sweep_scope

    base, head = _repo_moving(tmp_path, monkeypatch, src, dst, config=config)
    assert _git(tmp_path / "repo", "diff", "--name-status", "-M", f"{base}...{head}").startswith("R")  # a rename
    assert sorted(sweep_scope.changed(base, head)) == sorted([src, dst])
    assert sweep_scope.decide(base, head)[0] is True


@pytest.mark.parametrize("config", [(), ("diff.renames=copies",)])
def test_a_copy_into_what_the_sweeps_guard_runs_them_and_a_copy_out_of_it_does_not(tmp_path, monkeypatch, config):
    """A copy leaves its source as it was: only the new path changed, so it runs them only when that path is
    watched."""
    import sweep_scope

    base, head = _repo_moving(
        tmp_path / "in", monkeypatch, "docs/loop.py", "src/rplat/station/loop2.py", copy=True, config=config
    )
    assert sweep_scope.decide(base, head)[0] is True
    base, head = _repo_moving(
        tmp_path / "out", monkeypatch, "src/rplat/station/loop.py", "docs/loop.py", copy=True, config=config
    )
    assert sweep_scope.changed(base, head) == ["docs/loop.py"]
    assert sweep_scope.decide(base, head)[0] is False


def test_a_watched_path_git_would_quote_is_seen(tmp_path, monkeypatch):
    """``git diff --name-only`` quotes a path with a non-ASCII byte (core.quotePath), which no watched prefix
    matches; the scope reads raw paths (``-z``)."""
    import sweep_scope

    base, head = _repo_with(tmp_path, monkeypatch, "src/rplat/station/été.py")
    assert sweep_scope.changed(base, head) == ["src/rplat/station/été.py"]
    assert sweep_scope.decide(base, head)[0] is True


@pytest.mark.parametrize(
    "path",
    [
        "src/rplat/data/index.py",
        "src/rplat/data/msgs.py",
        "src/rplat/data/cdr.py",
        "src/rplat/adapters/teleop/_path.py",
        "tests/perf_retry.py",
        ".python-version",
    ],
)
def test_what_round_2_added_to_the_watch_runs_the_sweeps(tmp_path, monkeypatch, path):
    """The indexer decides what the Ctrl-C sweep checks (``Index.rows`` after ``index_pending``); msgs and cdr
    encode every record the session writer appends and decode what the sweep reads back; ``_path`` is the sim
    leader's own trajectory; ``perf_retry`` holds the conftest hooks that may rerun a failed test and rewrite its
    outcome; ``.python-version`` is what they run on."""
    import sweep_scope

    base, head = _repo_with(tmp_path, monkeypatch, path)
    run, why = sweep_scope.decide(base, head)
    assert run is True and path in why


@pytest.mark.parametrize("base", ["", "0000000000000000000000000000000000000000", "deadbeef" * 5])
def test_a_base_that_cannot_be_diffed_runs_the_sweeps(tmp_path, monkeypatch, base):
    import sweep_scope

    _, head = _repo_with(tmp_path, monkeypatch, "docs/x.md")
    run, why = sweep_scope.decide(base, head)
    assert run is True and why.endswith("running the sweeps")


def test_the_scope_prints_one_github_output_line(tmp_path, monkeypatch, capsys):
    import sweep_scope

    base, head = _repo_with(tmp_path, monkeypatch, "docs/x.md")
    assert sweep_scope.main([base, head]) == 0
    assert capsys.readouterr().out == "run=false\n"
    assert sweep_scope.main([base]) == 2
