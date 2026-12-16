"""CHI-1148: which PRs run the timing shards, and the `ci` gate that accepts them skipped only then."""

import itertools
import subprocess
import sys
from pathlib import Path

import pytest
import shard_count as sc
import timing_paths as tp
from ci_gate import verdict

ROOT = Path(__file__).resolve().parents[2]


def un(s):
    """Spell a path without the words ci_shards.TIMING_WORDS looks for, so this module stays a plain (non-timing) one."""
    return s.replace("~", "")


def run(changed, labels=(), event="pull_request"):
    return tp.decide(event, list(labels), list(changed), ROOT)


# ---- the decision ----


@pytest.mark.parametrize("path", [
    "src/rplat/station/loop.py",
    "src/rplat/station/collect.py",
    "src/rplat/safety/system0.py",
    "src/rplat/rescue/takeover.py",
    "src/rplat/adapters/robot/sim6.py",
    "src/rplat/adapters/teleop/_path.py",
    "src/rplat/slots/base.py",
    "src/rplat/schema/actions.py",
    "src/rplat/data/session.py",
    "src/rplat/stop_signals.py",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".github/workflows/ci.yml",
    ".github/workflows/anything.yml",
    "tests/conftest.py",
    "tests/api/conftest.py",
    "tests/ci_shards.py",
    "tests/timing_modules.py",
    un("tests/pe~rf_retry.py"),
    "tests/rules/shard_count.py",
    "tests/rules/timing_paths.py",
    "tests/rules/ci_gate.py",
    "tests/station/loop_kit.py",
    "tests/station/collect_kit.py",
    "tests/station/test_station_loop.py",
    "tests/rescue/takeover_kit.py",  # imported by a timing module
    "tests/_helpers/system0_rig.py",  # imported by tests/safety/conftest.py
    un("tests/rescue/test_takeover_pe~rf.py"),  # a timing module outside tests/station
    un("tests/store/test_d1_store_open_pe~rf.py"),
])
def test_risky_path_runs_timing(path):
    d = run([path])
    assert d.timing, path
    assert any(r.startswith(path) for r in d.reasons)


@pytest.mark.parametrize("paths", [
    ["src/rplat/fleet/registry.py"],  # C01 fleet-only
    ["src/rplat/fleet/registry.py", "tests/data/test_cdr.py", "docs/adr/0042-fleet.md"],
    ["src/rplat/eval/compare.py", "tests/eval/test_stats.py"],  # C09 eval-only
    ["src/rplat/improve/jobs.py", "src/rplat/api/routes/jobs.py"],
    ["README.md", "docs/agents/domain.md", "GLOSSARY.md", "PLAN.md"],
    ["tests/rules/test_adr_numbers.py"],  # a rules test that names no clock
    [".gitignore"],
    [".githubx/workflows/ci.yml"],  # lookalike folder
    ["src/rplat/stationery/x.py"],  # prefix needs the slash
])
def test_safe_paths_skip_timing(paths):
    d = run(paths)
    assert not d.timing, d.reasons


def test_non_timing_test_module_skips(tmp_path):
    (tmp_path / "tests" / "fleet").mkdir(parents=True)
    (tmp_path / "tests" / "fleet" / "test_a.py").write_text("def test_a():\n    assert 1\n")
    assert not tp.decide("pull_request", [], ["tests/fleet/test_a.py"], tmp_path).timing
    (tmp_path / "tests" / "fleet" / "test_a.py").write_text("import time\ndef test_a():\n    time." + "mono" + "tonic()\n")
    assert tp.decide("pull_request", [], ["tests/fleet/test_a.py"], tmp_path).timing  # now it reads a clock


def test_a_kit_is_risky_only_when_a_timing_module_uses_it(tmp_path):
    t = tmp_path / "tests" / "x"
    t.mkdir(parents=True)
    (t / "test_a.py").write_text(un("# pe~rf\nfrom used_kit import K\n"))
    (t / "test_plain.py").write_text("from other_kit import K\n")
    (t / "used_kit.py").write_text("")
    (t / "other_kit.py").write_text("")
    (t / "used_kit_2.py").write_text("")
    assert tp.decide("pull_request", [], ["tests/x/used_kit.py"], tmp_path).timing
    assert not tp.decide("pull_request", [], ["tests/x/other_kit.py"], tmp_path).timing
    assert not tp.decide("pull_request", [], ["tests/x/used_kit_2.py"], tmp_path).timing  # whole names only


def test_a_deleted_test_module_leaves_nothing_to_time(tmp_path):
    (tmp_path / "tests").mkdir()
    assert not tp.decide("pull_request", [], ["tests/fleet/test_gone.py"], tmp_path).timing


def test_every_listed_kit_and_timing_module_in_the_repo_is_risky():
    """Real repo: each tests/ file a timing module imports is caught, so a kit edit cannot slip through."""
    for kit in ("tests/station/loop_kit.py", "tests/station/collect_kit.py", "tests/rescue/takeover_kit.py"):
        assert run([kit]).timing, kit


def test_a_mixed_pr_is_risky_if_any_path_is(tmp_path):
    d = run(["src/rplat/fleet/a.py", "src/rplat/safety/latch.py", "README.md"])
    assert d.timing and len(d.reasons) == 1


def test_push_runs_timing():
    d = tp.decide("push", None, [], ROOT)
    assert d.timing and "push" in d.reasons[0]


def test_label_runs_timing_even_for_a_safe_change():
    d = run(["src/rplat/fleet/registry.py"], labels=["bug", "timing"])
    assert d.timing and "label" in d.reasons[0]
    assert not run(["src/rplat/fleet/registry.py"], labels=["bug", "timing2", "Timing"]).timing  # exact name only


@pytest.mark.parametrize("event,labels,changed", [
    ("pull_request", None, ["README.md"]),  # labels unreadable
    ("pull_request", [], None),  # git diff failed
    ("pull_request", [], []),  # empty diff: cannot tell
    ("", [], ["README.md"]),  # no event
    ("workflow_dispatch", [], ["README.md"]),
    ("schedule", [], []),
])
def test_anything_unclear_runs_timing(event, labels, changed):
    assert tp.decide(event, labels, changed, ROOT).timing


def test_labels_parse():
    assert tp.parse_labels('["a", "timing"]') == ["a", "timing"]
    assert tp.parse_labels("[]") == []
    for bad in ("null", "", "{}", '[1]', "nope", None):
        assert tp.parse_labels(bad) is None


# ---- the script, against a real git history ----


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "a.txt").write_text("a")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "base")
    return tmp_path


def sha(repo, ref="HEAD"):
    return subprocess.run(["git", "-C", str(repo), "rev-parse", ref], check=True, capture_output=True,
                          text=True).stdout.strip()


def test_changed_paths_uses_the_merge_base_and_lists_renames_both_ways(repo):
    base = sha(repo)
    git(repo, "checkout", "-qb", "pr")
    (repo / "src").mkdir()
    (repo / "src" / "b.py").write_text("b")
    git(repo, "mv", "a.txt", "c.txt")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "pr")
    head = sha(repo)
    git(repo, "checkout", "-q", "main")
    (repo / "other.txt").write_text("x")  # main moved on: not part of the PR
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "main moves")
    assert sorted(tp.changed_paths(base, head, repo)) == ["a.txt", "c.txt", "src/b.py"]
    assert sorted(tp.changed_paths(sha(repo), head, repo)) == ["a.txt", "c.txt", "src/b.py"]  # a newer base too


@pytest.mark.parametrize("base,head", [("", ""), ("HEAD", "HEAD"), ("zz", "zz"), ("0" * 40, "1" * 40), ("a;b", "c")])
def test_bad_shas_are_unreadable(repo, base, head):
    assert tp.changed_paths(base, head, repo) is None


def run_cli(*args, tmp_path):
    out = tmp_path / "gh_output"
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "rules" / "timing_paths.py"), *args], capture_output=True,
                       text=True, env={"GITHUB_OUTPUT": str(out), "PATH": "/usr/bin:/bin"})
    return r, out.read_text() if out.exists() else ""


def test_cli_prints_matched_paths_and_writes_the_output(tmp_path):
    r, out = run_cli("--event", "push", tmp_path=tmp_path)
    assert r.returncode == 0 and r.stdout.startswith("timing=true\n") and out == "timing=true\n"
    r, out = run_cli("--event", "pull_request", "--labels-json", "null", tmp_path=tmp_path)
    assert out.endswith("timing=true\n") and "unreadable" in r.stdout


def test_cli_with_no_shas_on_a_pr_runs_timing(tmp_path):
    r, out = run_cli("--event", "pull_request", "--labels-json", "[]", tmp_path=tmp_path)
    assert r.returncode == 0 and out == "timing=true\n" and "unreadable" in r.stdout


# ---- the `ci` gate ----

RESULTS = ("success", "failure", "cancelled", "skipped", "")


def test_gate_passes_exactly_two_ways():
    assert verdict("success", "true", "success", "success", "success", "success") == []
    assert verdict("success", "false", "success", "success", "skipped", "success") == []


def test_gate_truth_table():
    """Every combination of results: it passes only on the two lines above."""
    passing = {("success", "true", "success", "success", "success", "success"),
               ("success", "false", "success", "success", "skipped", "success")}
    for combo in itertools.product(RESULTS, ("true", "false", "", "TRUE"), RESULTS, RESULTS, RESULTS, RESULTS):
        assert (verdict(*combo) == []) == (combo in passing), combo


@pytest.mark.parametrize("combo,why", [
    (("success", "true", "failure", "success", "success", "success"), "lint"),
    (("success", "true", "success", "failure", "success", "success"), "test must"),
    (("success", "false", "success", "failure", "skipped", "success"), "test must"),
    (("success", "false", "success", "success", "skipped", "failure"), "postgres"),
    (("success", "true", "success", "success", "failure", "success"), "timing shards"),
    (("success", "true", "success", "success", "cancelled", "success"), "timing shards"),
    (("success", "true", "success", "success", "skipped", "success"), "timing is required"),  # a skip never passes
    (("success", "false", "success", "success", "success", "success"), "must be skipped"),
    (("failure", "", "skipped", "skipped", "skipped", "skipped"), "changes"),  # changes broke: nothing is trusted
    (("success", "", "success", "success", "skipped", "success"), "'true' or 'false'"),
    (("success", "false", "skipped", "success", "skipped", "success"), "lint"),  # lint skipped is not a pass
])
def test_gate_names_the_reason(combo, why):
    problems = verdict(*combo)
    assert problems and any(why in p for p in problems), problems


def test_gate_cli_exit_codes():
    script = str(ROOT / "tests" / "rules" / "ci_gate.py")

    def code(*a):
        return subprocess.run([sys.executable, script, *a], capture_output=True, text=True).returncode

    assert code("success", "false", "success", "success", "skipped", "success") == 0
    assert code("success", "true", "success", "success", "skipped", "success") == 1
    assert code("success", "true") == 2


# ---- the count check with the timing shards skipped ----


def test_count_without_timing_compares_only_the_non_timing_tests(tmp_path):
    results = tmp_path / "r"
    (results / "collected").mkdir(parents=True)
    (results / "collected" / "collected.txt").write_text("7/10 tests collected (3 deselected) in 1s\n")
    for name, n in (("rest-1", 4), ("rest-2", 3)):
        d = results / f"junit-{name}"
        d.mkdir()
        (d / f"junit-{name}.xml").write_text(f'<testsuites><testsuite tests="{n}"/></testsuites>')
    assert sc.check(results, 2, timing=False).startswith("ok")
    with pytest.raises(sc.CountRefused, match="ran 7 tests .* but 10 were collected"):
        sc.check(results, 2, timing=True)
    with pytest.raises(sc.CountRefused, match="expected 4 shard results, found 2"):
        sc.check(results, 4, timing=True)


@pytest.mark.parametrize("line,timing,want", [
    ("7/10 tests collected (3 deselected) in 1s", True, 10),
    ("7/10 tests collected (3 deselected) in 1s", False, 7),
    ("1/1 test collected (0 deselected)", False, 1),
    ("10 tests collected in 1s", True, 10),
    ("10 tests collected in 1s", False, 10),  # nothing deselected: no timing tests exist
])
def test_collected_line_forms(tmp_path, line, timing, want):
    p = tmp_path / "c.txt"
    p.write_text(line + "\n")
    assert sc.collected_count(p, timing) == want
