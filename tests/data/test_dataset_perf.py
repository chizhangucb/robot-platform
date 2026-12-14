"""Deriving a 200 episode revision. Fails above 30 s.

200 episodes of 200 control steps in 10 sessions, through the integrity gate, trim idle, curate, mix, split and
stats. Run ``uv run pytest tests/data/test_dataset_perf.py -s`` to print the numbers.
"""
import time

from dataset_helpers import EpSpec, World

from rplat.data import loader

BUDGET_S = 30.0
STEPS = [{"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"},
         {"step": "mix", "params": {"weights": {"sim": 1.0}}}, {"step": "split"}, {"step": "stats"}]


def test_a_200_episode_revision_derives_inside_the_budget(tmp_path):
    w = World(tmp_path)
    for k in range(10):
        w.add([EpSpec(lead=20, move=160, trail=20) for _ in range(20)], name=f"s{k}")
    loader._CACHE.clear()  # read every raw file from disk
    t0 = time.perf_counter()
    done = w.revise(STEPS)
    took = time.perf_counter() - t0
    print(f"\nderive 200 episodes ({len(done.revisions)} revisions, stats {done.stats.id}): {took:.2f} s "
          f"(budget {BUDGET_S:g} s)")
    assert len(done.revision.episode_ids) == 200 and done.stats is not None
    assert took < BUDGET_S
