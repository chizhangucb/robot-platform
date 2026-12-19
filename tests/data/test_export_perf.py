"""Export rate: 200 episodes in 10 sessions through the checked view into a LeRobot dataset. Fails below 20 times
real time (seconds of recorded robot time exported per second of wall time). Run
``uv run pytest tests/data/test_export_perf.py -s`` to print the numbers."""

import time

from dataset_helpers import EpSpec, World
from export_helpers import allow

from rplat.data import loader
from rplat.data.export import export_revision

MIN_REALTIME = 20.0
STEP_NS = 33_333_333  # exactly 30 Hz: 200-frame episodes at the helpers' default 33 ms would drift past a period
STEP_S = STEP_NS / 1e9


def test_the_export_runs_at_least_20_times_real_time(tmp_path):
    w = World(tmp_path / "w")
    ids = []
    for k in range(10):
        ids += w.add([EpSpec(lead=20, move=160, trail=20) for _ in range(20)], name=f"s{k}", step_ns=STEP_NS)
    allow(w, ids, ("lerobot",))
    rev = w.revise([{"step": "curate"}]).revision
    loader._CACHE.clear()  # every raw file is read from disk
    t0 = time.perf_counter()
    done = export_revision(w.ds, rev, "lerobot", tmp_path / "lr")
    took = time.perf_counter() - t0
    robot_s = done.frames * STEP_S
    rate = robot_s / took
    print(
        f"\nexport {done.episodes} episodes, {done.frames} frames ({robot_s:.0f} s of robot time) in {took:.2f} s: "
        f"{rate:.0f}x real time (floor {MIN_REALTIME:g}x)"
    )
    assert done.episodes == 200 and done.frames > 0
    assert rate >= MIN_REALTIME
