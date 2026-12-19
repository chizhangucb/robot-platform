"""Perf: stats for 10,000 trials. Fails above 1 s."""

import time

from rplat.eval.compare import compare


def test_compare_over_10000_trials_under_one_second(world):
    plan = world.plan(5000)  # 10,000 trials
    trials = world.trials(plan, lambda c, p: p % 3 != 0 or c == world.b)
    assert len(trials) == 10_000
    t0 = time.perf_counter()
    r = compare(plan, trials, world.a, world.b, meta=world.meta)
    dt = time.perf_counter() - t0
    print(f"compare over {len(trials)} trials: {dt * 1000:.0f} ms")
    assert r.pairs.n == 5000
    assert dt < 1.0
