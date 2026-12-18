"""The v2 fault-injection pass (plan C13) holds together: every seeded fault in ``fault_table.py`` names a check that
exists and tests that exist, and docs/status.md shows the same table, findings included."""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fault_table import FAULTS, FINDINGS, ROOT, ids  # noqa: E402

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
        lines.append(f"| {f.area} | {f.fault} | `{f.check}` | {tests} |")
    lines += ["", "| Area | Fault no check catches | What happens | Shown by |", "| --- | --- | --- | --- |"]
    for x in FINDINGS:
        lines.append(f"| {x.area} | {x.fault} | {x.what_happens} | `{x.evidence}` |")
    return "\n".join(lines)


def test_every_fault_is_named_once_with_a_check_and_tests():
    assert len({(f.area, f.fault) for f in FAULTS}) == len(FAULTS)
    for f in FAULTS:
        assert f.area and f.fault and f.check.startswith("rplat.") and f.tests, f
        assert all(t.startswith("tests/") and "::" in t for t in f.tests), f


@pytest.mark.parametrize("check", sorted({f.check for f in FAULTS}))
def test_every_check_exists(check):
    assert resolve(check) is not None


def test_every_test_id_is_collected():
    """Collect exactly the listed ids: a renamed or deleted test fails here, not silently in the table."""
    listed = ids() + [x.evidence for x in FINDINGS]
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *listed],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    got = {line.strip() for line in r.stdout.splitlines() if "::" in line}
    missing = [t for t in listed if t not in got and not any(g.startswith(t + "[") for g in got)]
    assert not missing, missing


def test_the_status_doc_shows_this_table_and_every_finding():
    text = STATUS.read_text(encoding="utf-8")
    assert markdown() in text, "docs/status.md is out of date: paste markdown() from tests/faults/test_v2_fault_pass.py"


if __name__ == "__main__":
    print(markdown())
