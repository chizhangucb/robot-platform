"""CI check: the test shards together ran every collected test, no more and no fewer.

Usage: python3 tests/rules/shard_count.py RESULTS_DIR

RESULTS_DIR holds ``collected/collected.txt`` (the last line of ``pytest --collect-only -q``) and one
``junit-*/junit-*.xml`` per shard. Standard library only, so the aggregate job needs no install.
Anything missing, unreadable or ambiguous is refused with a named reason and exit code 1.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

#: ``N tests collected`` or, with a ``-m`` selection, ``N/M tests collected (K deselected)``: N is what runs
COLLECTED = re.compile(r"^([0-9]+)(?:/[0-9]+)? tests? collected\b")


class CountRefused(Exception):
    pass


def collected_count(path: Path) -> int:
    if not path.is_file():
        raise CountRefused(f"collected count missing: {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise CountRefused(f"collected count ambiguous: expected one line in {path}, got {len(lines)}")
    if re.search(r"\berrors?\b", lines[0]):
        raise CountRefused(f"collection errors: {lines[0]!r}")
    m = COLLECTED.match(lines[0])
    if not m:
        raise CountRefused(f"collected count unreadable: {lines[0]!r}")
    return int(m.group(1))


def junit_count(path: Path) -> int:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as e:
        raise CountRefused(f"junit unreadable: {path}: {e}") from None
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        raise CountRefused(f"junit has no testsuite: {path}")
    total = 0
    for s in suites:
        v = s.get("tests")
        if v is None or not v.isdigit():
            raise CountRefused(f"junit testsuite has no test count: {path}")
        total += int(v)
    return total


def check(results: Path, expected_shards: int | None = None) -> str:
    want = collected_count(results / "collected" / "collected.txt")
    xmls = sorted(results.glob("junit-*/junit-*.xml"))
    if not xmls:
        raise CountRefused(f"no shard results under {results}")
    if expected_shards is not None and len(xmls) != expected_shards:
        raise CountRefused(f"expected {expected_shards} shard results, found {len(xmls)}")
    per = {p.stem.removeprefix("junit-"): junit_count(p) for p in xmls}
    got = sum(per.values())
    detail = ", ".join(f"{k}={v}" for k, v in per.items())
    if got != want:
        raise CountRefused(f"shards ran {got} tests ({detail}) but {want} were collected")
    return f"ok: shards ran {got} tests ({detail}), {want} collected"


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    try:
        print(check(Path(argv[1]), int(argv[2]) if len(argv) == 3 else None))
    except (CountRefused, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
