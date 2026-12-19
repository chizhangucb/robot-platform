"""Deriving a 200 episode revision, then reading its training view. Fails above 30 s for both together.

200 episodes of 200 control steps in 10 sessions, through the integrity gate, trim idle, curate, mix, split and
stats; then every training frame, with the fresh use check at every episode boundary and after every read. Run ``uv run pytest tests/data/test_dataset_perf.py -s`` to print the numbers.
"""

import time

from dataset_helpers import EpSpec, World

from rplat.data import loader
from rplat.data.loader import training_view

BUDGET_S = 30.0
STEPS = [
    {"step": "integrity"},
    {"step": "trim_idle"},
    {"step": "curate"},
    {"step": "mix", "params": {"weights": {"sim": 1.0}}},
    {"step": "split"},
    {"step": "stats"},
]


def test_a_200_episode_revision_derives_inside_the_budget(tmp_path):
    w = World(tmp_path)
    for k in range(10):
        w.add([EpSpec(lead=20, move=160, trail=20) for _ in range(20)], name=f"s{k}")
    loader._CACHE.clear()  # read every raw file from disk
    t0 = time.perf_counter()
    done = w.revise(STEPS)
    took = time.perf_counter() - t0
    print(
        f"\nderive 200 episodes ({len(done.revisions)} revisions, stats {done.stats.id}): {took:.2f} s "
        f"(budget {BUDGET_S:g} s)"
    )
    assert len(done.revision.episode_ids) == 200 and done.stats is not None
    loader._CACHE.clear()
    t1 = time.perf_counter()
    view = training_view(w.ds, done.revision)
    n = sum(1 for _ in view.frames())
    read = time.perf_counter() - t1
    print(
        f"read the training view ({len(view.episodes)} episodes, {n} frames): {read:.2f} s; "
        f"total {took + read:.2f} s (budget {BUDGET_S:g} s)"
    )
    assert n > 0
    assert took + read < BUDGET_S
