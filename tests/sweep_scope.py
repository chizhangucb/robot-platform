"""Whether a change must run the station's stop and Ctrl-C sweeps before the required `ci` check passes (C13).

The sweeps (``SWEEPS``) are slow, so the per-PR shards leave them out (tests/ci_shards.py ``SLOW``) and nightly runs
them. They guard the stop path of a running station, so a pull request that changes what they watch or the code they
guard runs them in ci.yml's ``sweeps`` job, and ``ci`` fails unless they pass. A change that touches none of
``WATCHED`` skips them and keeps the PR suite under the plan's 10 min.

Usage: python3 tests/sweep_scope.py BASE HEAD

Prints ``run=true`` or ``run=false`` (append it to ``$GITHUB_OUTPUT``) and, on stderr, why. Fails closed: a base it
cannot diff against (a new branch, a force push that dropped it, git missing) means run them. Standard library only,
so the job needs no install.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The sweeps, by node id: each is one job of ci.yml's ``sweeps`` matrix.
SWEEPS = (
    "tests/station/test_collect_review_round4.py::"
    "test_a_ctrl_c_at_every_line_of_the_guarded_write_path_never_indexes_a_file_missing_data",
    "tests/station/test_collect_review_round5.py::"
    "test_a_stop_signal_at_every_line_of_the_armed_loop_latches_at_once_and_loses_no_applied_tick[SIGINT]",
    "tests/station/test_collect_review_round5.py::"
    "test_a_stop_signal_at_every_line_of_the_armed_loop_latches_at_once_and_loses_no_applied_tick[SIGTERM]",
)

#: What the sweeps watch or guard. An entry ending in ``/`` is a folder (everything under it), any other is one file.
WATCHED = (
    # the code they guard: the station's loop, collect and stop path, System 0, the stop signals, the session writer
    "src/rplat/station/",
    "src/rplat/safety/",
    "src/rplat/stop_signals.py",
    "src/rplat/data/session.py",
    "src/rplat/adapters/mcap_io.py",
    # the sim arm and leader they drive
    "src/rplat/adapters/robot/sim6.py",
    "src/rplat/adapters/teleop/sim_leader.py",
    # what they run on
    "pyproject.toml",
    "uv.lock",
    # the sweeps, their helpers and fixtures
    "tests/station/test_collect_review_round4.py",
    "tests/station/test_collect_review_round5.py",
    "tests/station/collect_kit.py",
    "tests/station/loop_kit.py",
    "tests/station/conftest.py",
    "tests/_helpers/station_world.py",
    "tests/conftest.py",
    "tests/ci_shards.py",
    "tests/timing_calibration.py",
    # this gate
    "tests/sweep_scope.py",
    ".github/workflows/ci.yml",
)


def watched(path: str) -> bool:
    return any(path.startswith(w) if w.endswith("/") else path == w for w in WATCHED)


def changed(base: str, head: str) -> list[str] | str:
    """The paths changed from the merge base of ``base`` and ``head`` to ``head``, or why they cannot be known."""
    if not base.strip("0") or not head.strip("0"):
        return f"no base to compare against ({base or 'empty'}..{head or 'empty'})"
    try:
        r = subprocess.run(["git", "diff", "--name-only", f"{base}...{head}"], cwd=ROOT, capture_output=True,
                           text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        return f"git diff failed: {e}"
    if r.returncode != 0:
        return f"git diff {base}...{head} failed: {r.stderr.strip()[-500:]}"
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def decide(base: str, head: str) -> tuple[bool, str]:
    paths = changed(base, head)
    if isinstance(paths, str):
        return True, f"{paths}: running the sweeps"
    hit = [p for p in paths if watched(p)]
    if hit:
        return True, f"{len(hit)} watched path(s) changed, first {hit[:5]}: running the sweeps"
    return False, f"none of {len(paths)} changed path(s) is watched: the sweeps are skipped"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: sweep_scope.py BASE HEAD", file=sys.stderr)
        return 2
    run, why = decide(*argv)
    print(why, file=sys.stderr)
    print(f"run={'true' if run else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
