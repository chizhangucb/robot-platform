"""Import rate: fails below 10 times real time.

A SO-101 sized dataset (6 joints, 30 Hz) of 40 episodes of 300 frames is 400 s of data. The whole import is timed:
reading the tables, writing a sealed raw session per episode, indexing it and running the integrity gate on it
(the download is not part of it). Run ``uv run pytest tests/data/test_import_perf.py -s`` to print the numbers.
"""

import time

from import_helpers import do_import, write_dataset

MIN_RATE = 10.0


def test_import_runs_at_least_ten_times_real_time(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=40, frames=300, fps=30.0)
    t0 = time.perf_counter()
    src, idx, results = do_import(root, tmp_path / "home")
    took = time.perf_counter() - t0
    data_s = sum(r.written.data_seconds for r in results)
    rate = data_s / took
    print(
        f"\nimported {len(results)} sessions, {data_s:.0f} s of data, in {took:.2f} s: {rate:.0f}x real time "
        f"(floor {MIN_RATE:g}x)"
    )
    assert len(results) == 40 and all(r.gate_passed for r in results)
    assert abs(data_s - 40 * 299 / 30.0) < 1.0
    assert rate >= MIN_RATE


def test_a_wide_fast_dataset_is_also_fast_enough(tmp_path):
    """14 joints at 50 Hz (an ALOHA sized table): the same floor."""
    joints = [f"j{i}" for i in range(14)]
    root = write_dataset(tmp_path / "ds", episodes=20, frames=400, fps=50.0, joints=joints, video=False)
    t0 = time.perf_counter()
    _, _, results = do_import(root, tmp_path / "home", group="dataset")
    took = time.perf_counter() - t0
    data_s = sum(r.written.data_seconds for r in results)
    print(f"\n14 joints at 50 Hz, one session: {data_s:.0f} s of data in {took:.2f} s: {data_s / took:.0f}x real time")
    assert results[0].gate_passed and data_s / took >= MIN_RATE
