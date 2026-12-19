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
    # the indexer: the Ctrl-C sweep checks what ``Index.rows("session")`` lists after ``index_pending``, so the indexer
    # decides what it checks (round 2)
    "src/rplat/data/index.py",
    # the message codecs: they encode every record the session writer appends and decode what the sweeps read back
    # to find missing data (round 2)
    "src/rplat/data/msgs.py",
    "src/rplat/data/cdr.py",
    # the sim arm and leader they drive (the leader's trajectory is in _path)
    "src/rplat/adapters/robot/sim6.py",
    "src/rplat/adapters/teleop/sim_leader.py",
    "src/rplat/adapters/teleop/_path.py",
    # what they run on
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    # the sweeps, their helpers and fixtures
    "tests/station/test_collect_review_round4.py",
    "tests/station/test_collect_review_round5.py",
    "tests/station/collect_kit.py",
    "tests/station/loop_kit.py",
    "tests/station/conftest.py",
    "tests/_helpers/station_world.py",
    "tests/conftest.py",
    "tests/ci_shards.py",
    "tests/perf_retry.py",  # tests/conftest.py's hooks: a retry may rerun a failed test and rewrite its outcome
    "tests/timing_calibration.py",
    # this gate
    "tests/sweep_scope.py",
    ".github/workflows/ci.yml",
)


def watched(path: str) -> bool:
    return any(path.startswith(w) if w.endswith("/") else path == w for w in WATCHED)


def changed(base: str, head: str) -> list[str] | str:
    """The paths changed from the merge base of ``base`` and ``head`` to ``head``, or why they cannot be known.

    A rename counts as both its paths (``--no-renames``: a deletion and an addition, whatever ``diff.renames`` says):
    with rename detection git lists only the new path, so a watched file moved out of the watch was missed (round 2).
    A copy leaves its source as it was, so only the new path is listed. Paths are read raw (``-z``): git quotes a
    path with a non-ASCII byte (``core.quotePath``), which no watched prefix would match."""
    if not base.strip("0") or not head.strip("0"):
        return f"no base to compare against ({base or 'empty'}..{head or 'empty'})"
    try:
        r = subprocess.run(
            ["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...{head}"],
            cwd=ROOT,
            capture_output=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return f"git diff failed: {e}"
    if r.returncode != 0:
        return f"git diff {base}...{head} failed: {r.stderr.decode(errors='replace').strip()[-500:]}"
    try:
        out = r.stdout.decode()
    except UnicodeDecodeError as e:
        return f"git diff {base}...{head} listed a path that is not UTF-8: {e}"
    return [p for p in out.split("\0") if p]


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
