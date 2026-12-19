"""ADR numbers: one file per number, and every ``ADR NNNN`` the code or tests name is a file that exists.

Two PRs that both take the next number clash only once both merge, so this checks the tree as it stands."""

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADR = ROOT / "docs" / "adr"
NAMED = re.compile(r"\bADR (\d{4})\b")


def numbers() -> Counter:
    return Counter(p.name[:4] for p in ADR.glob("[0-9][0-9][0-9][0-9]-*.md"))


def test_every_adr_number_is_used_once():
    taken = numbers()
    clashes = {n: sorted(p.name for p in ADR.glob(f"{n}-*.md")) for n, c in taken.items() if c > 1}
    assert not clashes, f"two ADRs share a number: {clashes}"


def test_every_adr_the_code_names_exists():
    taken = numbers()
    missing = []
    for top in ("src", "tests"):
        for path in (ROOT / top).rglob("*.py"):
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                missing += [
                    f"{path.relative_to(ROOT)}:{line_no} ADR {n}" for n in NAMED.findall(line) if n not in taken
                ]
    assert not missing, "names an ADR with no file: " + "; ".join(missing)


def test_imported_rights_is_adr_0016():
    assert (ADR / "0016-imported-rights.md").read_text(encoding="utf-8").startswith("# 0016. ")
    assert not list(ADR.glob("*-imported-rights.md"))[1:]
