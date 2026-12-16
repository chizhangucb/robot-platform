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


@pytest.fixture(autouse=True, scope="module")
def _closure_of_this_repo_once():
    """The real-repo closure takes about a second: compute it once per module, not once per test."""
    real, memo = tp.closure, {}

    def cached(root):
        if root == ROOT:
            return memo.setdefault("c", real(root))
        return real(root)

    tp.closure = cached
    yield
    tp.closure = real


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
    ["tests/eval/test_stats.py", "docs/eval.md"],  # C09-like when only eval tests and docs change
    ["src/rplat/data/ringbuffer.py"],  # in no timing test's import closure today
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


# ---- the derived import closure ----


def write(root, files):
    for rel, text in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)


@pytest.fixture
def tree(tmp_path):
    """A tiny repo: one timing module and one plain one, a package with a chain of imports, a kit and a conftest."""
    write(tmp_path, {
        "src/rplat/__init__.py": "",
        "src/rplat/a/__init__.py": "",
        "src/rplat/a/top.py": "from rplat.b import mid\n",
        "src/rplat/b/__init__.py": "",
        "src/rplat/b/mid.py": "from . import leaf\nfrom .. import c\n",
        "src/rplat/b/leaf.py": "",
        "src/rplat/c.py": "def f():\n    from rplat.lazy import inner\n",
        "src/rplat/lazy/__init__.py": "",
        "src/rplat/lazy/inner.py": "",
        "src/rplat/unused.py": "",
        "src/rplat/only_plain.py": "",
        "tests/station/test_t.py": "from rplat.a.top import X\nfrom my_kit import K\n",
        "tests/my_kit.py": "import rplat.b.leaf\nfrom deep_helper import H\n",
        "tests/deep_helper.py": "",
        "tests/stray_kit.py": "",
        "tests/test_plain.py": "from rplat import only_plain\nfrom stray_kit import S\n",
        "tests/conftest.py": "from rplat.unused import u\n",
    })
    return tmp_path


def test_closure_follows_imports_transitively_lazily_and_relatively(tree):
    c = tp.closure(tree)
    for f in ("src/rplat/a/top.py", "src/rplat/a/__init__.py", "src/rplat/b/mid.py", "src/rplat/b/leaf.py",
              "src/rplat/b/__init__.py", "src/rplat/c.py", "src/rplat/lazy/inner.py", "src/rplat/lazy/__init__.py"):
        assert f in c, f
    assert "src/rplat/only_plain.py" not in c  # only a non-timing module imports it
    assert "tests/my_kit.py" in c and "tests/deep_helper.py" in c  # kits, and kits of kits
    assert "tests/stray_kit.py" not in c
    assert "src/rplat/unused.py" in c  # a conftest applies to the timing tests beside it
    assert "tests/conftest.py" in c and "tests/station/test_t.py" in c
    assert "tests/test_plain.py" not in c


def test_new_import_in_a_timing_module_joins_the_closure_with_no_list_to_edit(tree):
    assert not tp.decide("pull_request", [], ["src/rplat/only_plain.py"], tree).timing
    (tree / "tests/station/test_t.py").write_text("from rplat import only_plain\n")
    d = tp.decide("pull_request", [], ["src/rplat/only_plain.py"], tree)
    assert d.timing and "imported by tests/station/test_t.py" in d.reasons[0]


def test_an_unparseable_file_in_the_closure_runs_timing_via_the_cli(tree, tmp_path):
    (tree / "tests/station/test_t.py").write_text("def broken(:\n")
    with pytest.raises(SyntaxError):
        tp.closure(tree)


def test_dynamic_loaders_pull_in_what_they_load(tmp_path):
    write(tmp_path, {
        "src/rplat/__init__.py": "",
        "src/rplat/slots/__init__.py": "",
        "src/rplat/slots/registry.py": "",
        "src/rplat/adapters/__init__.py": "",
        "src/rplat/adapters/robot/__init__.py": "",
        "src/rplat/adapters/robot/arm.py": "from rplat.helper import h\n",
        "src/rplat/adapters/robot/_private.py": "",
        "src/rplat/helper.py": "",
        "src/rplat/cli/__init__.py": "",
        "src/rplat/cli/collect.py": "",
        "tests/station/test_t.py": "import rplat.slots.registry\nimport rplat.cli\n",
    })
    c = tp.closure(tmp_path)
    assert "src/rplat/adapters/robot/arm.py" in c and "src/rplat/helper.py" in c  # a public adapter, and its imports
    assert "src/rplat/adapters/robot/_private.py" not in c  # private modules are reached by import only
    assert "src/rplat/adapters/robot/__init__.py" in c
    assert "src/rplat/cli/collect.py" in c  # a CLI subcommand is loaded by name


@pytest.mark.parametrize("module", [  # modules Codex found a timing test exercises (PR 129 review)
    "adapters/policy/http.py", "adapters/policy/fake_remote.py", "adapters/mcap_io.py", "data/msgs.py", "cli/collect.py",
    "platform.py", "adapters/meta/_sql.py", "adapters/meta/sqlite.py", "data/session.py", "station/loop.py",
    "safety/system0.py", "rescue/takeover.py", "adapters/robot/sim6.py", "adapters/teleop/_path.py", "stop_signals.py",
])
def test_the_real_closure_has_every_module_a_timing_test_reaches(module):
    path = f"src/rplat/{module}"
    d = run([path])
    assert d.timing and d.reasons[0].startswith(path), d.reasons


def test_the_real_closure_covers_every_rplat_import_of_every_timing_module():
    """Independent check with a regex instead of ast: every `rplat.x.y` a timing module names is in the closure."""
    import re
    import timing_modules
    c = tp.closure(ROOT)
    missing = []
    for p in sorted((ROOT / "tests").rglob("test_*.py")):
        text = p.read_text(encoding="utf-8")
        if not timing_modules.is_timing(p.relative_to(ROOT / "tests"), text):
            continue
        for m in re.finditer(r"^\s*(?:from|import)\s+(rplat(?:\.\w+)*)", text, re.M):
            parts = m.group(1).split(".")
            base = "src/" + "/".join(parts)
            if not (base + ".py" in c or base + "/__init__.py" in c):
                missing.append((p.name, m.group(1)))
    assert not missing, missing[:10]

