"""The v2 fault-injection pass (plan C13) holds together: every seeded fault in ``fault_table.py`` names a check that
exists and tests that exist, has a mutation (``mutations.py``) that removes exactly its checks, and docs/status.md
shows the same table, findings included."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fault_table import FAULTS, FINDINGS, ROOT, ids  # noqa: E402
from mutations import MUTATIONS, edits  # noqa: E402

STATUS = ROOT / "docs" / "status.md"


def resolve(dotted: str):
    """The object at ``dotted``: the longest importable module prefix, then attributes."""
    parts = dotted.split(".")
    for k in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:k]))
        except ModuleNotFoundError:
            continue
        for name in parts[k:]:
            obj = getattr(obj, name)
        return obj
    raise ModuleNotFoundError(dotted)


def markdown() -> str:
    """The fault table and the findings as docs/status.md shows them."""
    lines = ["| Area | Seeded fault | Caught by | Tests |", "| --- | --- | --- | --- |"]
    for f in FAULTS:
        tests = "<br>".join(f"`{t}`" for t in f.tests)
        caught = "<br>and ".join(f"`{c}`" for c in (f.check, *f.also))
        lines.append(f"| {f.area} | {f.fault} | {caught} | {tests} |")
    lines += ["", "| Area | Fault no check catches | What happens | Shown by |", "| --- | --- | --- | --- |"]
    for x in FINDINGS:
        lines.append(f"| {x.area} | {x.fault} | {x.what_happens} | `{x.evidence}` |")
    return "\n".join(lines)


def test_every_fault_is_named_once_with_a_check_and_tests():
    assert len({(f.area, f.fault) for f in FAULTS}) == len(FAULTS)
    for f in FAULTS:
        assert f.area and f.fault and f.check.startswith("rplat.") and f.tests, f
        assert all(t.startswith("tests/") and "::" in t for t in f.tests), f


@pytest.mark.parametrize("check", sorted({c for f in FAULTS for c in (f.check, *f.also)}))
def test_every_check_exists(check):
    assert resolve(check) is not None


def test_every_test_id_is_collected():
    """Collect exactly the listed ids: a renamed or deleted test fails here, not silently in the table."""
    listed = ids() + [x.evidence for x in FINDINGS]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *listed],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    got = {line.strip() for line in r.stdout.splitlines() if "::" in line}
    missing = [t for t in listed if t not in got and not any(g.startswith(t + "[") for g in got)]
    assert not missing, missing


def test_the_status_doc_shows_this_table_and_every_finding():
    text = STATUS.read_text(encoding="utf-8")
    assert markdown() in text, "docs/status.md is out of date: paste markdown() from tests/faults/test_v2_fault_pass.py"


if __name__ == "__main__":
    print(markdown())


def test_every_fault_has_a_mutation_and_no_mutation_is_left_over():
    assert sorted(MUTATIONS) == sorted(f.fault for f in FAULTS)


@pytest.mark.parametrize("fault", FAULTS, ids=lambda f: f.fault)
def test_each_mutation_removes_its_rows_checks_and_nothing_else(fault):
    """Each edit's text is found once in its file, inside the source of one of the row's checks, and changes that
    check's code (round 2: not only a comment, whitespace, a docstring or dead code), and every check of the row is
    edited: the sweep (``uv run python tests/faults/mutations.py run``) then shows the row's tests fail
    with exactly those checks gone. A check renamed, moved or rewritten fails here until its mutation follows it."""
    got = edits(fault)
    assert {e.check for e in got} == {fault.check, *fault.also}


@pytest.mark.parametrize(
    "bad,why",
    [
        (
            {"check": "rplat.safety.system0.System0.command", "edit": ("        out += self._read_pose()[1]\n", "")},
            "in 0 of its checks",
        ),
        ({"check": "rplat.safety.system0.System0.gate_problems", "edit": ("x" * 40, "")}, "in 0 of its checks"),
        ({"check": "rplat.safety.system0.System0.gate_problems", "edit": ("out", "")}, "in 0 of its checks"),
        (
            {
                "check": "rplat.safety.system0.System0.gate_problems",
                "edit": ("        out += self._read_pose()[1]\n", "        out += self._read_pose()[1]\n"),
            },
            "changes nothing",
        ),
    ],
)
def test_a_mutation_outside_its_check_is_refused(monkeypatch, bad, why):
    import mutations
    from fault_table import Fault

    f = Fault("safety", "probe", bad["check"], ("tests/x.py::t",))
    monkeypatch.setitem(mutations.MUTATIONS, "probe", (bad["edit"],))
    with pytest.raises(ValueError, match=why):
        mutations.edits(f)


def test_a_row_whose_also_check_is_left_whole_is_refused(monkeypatch):
    import mutations
    from fault_table import Fault

    f = Fault(
        "safety",
        "probe",
        "rplat.safety.system0.System0.gate_problems",
        ("tests/x.py::t",),
        also=("rplat.safety.system0.System0.start",),
    )
    monkeypatch.setitem(
        mutations.MUTATIONS,
        "probe",
        (
            (
                "        if real and token is None:\n            out.append(",
                "        if False:\n            out.append(",
            ),
        ),
    )
    with pytest.raises(ValueError, match="no edit removes rplat.safety.system0.System0.start"):
        mutations.edits(f)


def test_a_mutation_that_does_not_compile_is_refused(monkeypatch):
    """Tests failing on a syntax error would count as a check proven; the mutant must compile."""
    import mutations
    from fault_table import Fault

    f = Fault("safety", "probe", "rplat.safety.system0.System0.gate_problems", ("tests/x.py::t",))
    monkeypatch.setitem(
        mutations.MUTATIONS,
        "probe",
        (
            (
                "        if real and token is None:\n            out.append(",
                "        if real and token is None\n            out.append(",
            ),
        ),
    )
    with pytest.raises(ValueError, match="does not compile"):
        mutations.edits(f)


JOINT_CLIP = "            a = np.minimum(np.maximum(a, lo), hi)  # final clip"


@pytest.mark.parametrize(
    "edit",
    [
        (JOINT_CLIP, JOINT_CLIP + "ping"),  # comment only (round 2's repro: `# final clip` to `# final clipping`)
        (JOINT_CLIP, "            a = np.minimum( np.maximum(a,lo),  hi)  # final clip"),  # whitespace only
    ],
    ids=["comment", "whitespace"],
)
def test_a_mutation_that_changes_no_code_is_refused(monkeypatch, edit):
    """Every edit must change its check's code: an edit that leaves the check's syntax tree as it was is refused,
    even when another edit of the row changes it."""
    import mutations

    f = next(x for x in FAULTS if x.fault == "command outside joint limits")
    first, second = mutations.MUTATIONS[f.fault]
    assert second[0] == JOINT_CLIP
    monkeypatch.setitem(mutations.MUTATIONS, f.fault, (first, edit))
    with pytest.raises(ValueError, match="changes no code in rplat.safety.system0.System0.command"):
        mutations.edits(f)


GATE_END = "                                  workspace_id=self.workspace_id, session_id=self.session_id)\n        return out\n"
ARMED = '            out.append("motion is already started")\n'


@pytest.mark.parametrize(
    "edit",
    [
        ('        """Every reason motion cannot start now;', '        """Each reason motion cannot start now;'),
        (ARMED, ARMED + '            "a bare string does nothing"\n'),
        (ARMED, ARMED + "            if False:\n                out = []\n"),
        (GATE_END, GATE_END + "        out = []\n"),
    ],
    ids=["docstring", "bare-string", "if-false", "after-return"],
)
def test_a_mutation_of_a_docstring_or_of_dead_code_is_refused(monkeypatch, edit):
    import mutations
    from fault_table import Fault

    f = Fault("safety", "probe", "rplat.safety.system0.System0.gate_problems", ("tests/x.py::t",))
    monkeypatch.setitem(mutations.MUTATIONS, "probe", (edit,))
    with pytest.raises(ValueError, match="changes no code in rplat.safety.system0.System0.gate_problems"):
        mutations.edits(f)


def test_a_mutation_that_changes_code_next_to_a_comment_is_kept(monkeypatch):
    import mutations
    from fault_table import Fault

    f = Fault("safety", "probe", "rplat.safety.system0.System0.gate_problems", ("tests/x.py::t",))
    monkeypatch.setitem(
        mutations.MUTATIONS, "probe", ((ARMED, "            pass  # was: motion is already started\n"),)
    )
    assert [e.check for e in mutations.edits(f)] == [f.check]
