"""CI check: the `ci` job's verdict on the other jobs' results (CHI-1148).

Usage: python3 tests/rules/ci_gate.py CHANGES TIMING LINT TEST TIMING_TEST POSTGRES

Each argument is a job result (success, failure, cancelled, skipped) except TIMING, the `changes` job's output.
Passes only when `changes`, lint, test and postgres succeeded, TIMING is exactly "true" or "false", and the timing
shards either succeeded (TIMING is "true") or were skipped (TIMING is "false"). Everything else fails: a failed,
cancelled or skipped job, an empty output, a timing shard that ran when it should not, or one that was skipped when it
should have run. A skipped required check counts as passing on GitHub, so `ci` itself must never be skippable: it runs
`always()` and this script is what fails it. Standard library only.
"""

from __future__ import annotations

import sys

NAMES = ("changes", "timing", "lint", "test", "timing-test", "postgres")


def verdict(changes: str, timing: str, lint: str, test: str, timing_test: str, postgres: str) -> list[str]:
    """The reasons `ci` must fail. Empty means pass."""
    problems = []
    for name, got in (("changes", changes), ("lint", lint), ("test", test), ("postgres", postgres)):
        if got != "success":
            problems.append(f"{name} must succeed, got {got!r}")
    if timing not in ("true", "false"):
        problems.append(f"the timing decision must be 'true' or 'false', got {timing!r}")
    elif timing == "true" and timing_test != "success":
        problems.append(f"timing is required, so both timing shards must succeed, got {timing_test!r}")
    elif timing == "false" and timing_test != "skipped":
        problems.append(f"timing is not required, so the timing shards must be skipped, got {timing_test!r}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 1 + len(NAMES):
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    problems = verdict(*argv[1:])
    print(", ".join(f"{n}={v!r}" for n, v in zip(NAMES, argv[1:])))
    for p in problems:
        print(f"refused: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
