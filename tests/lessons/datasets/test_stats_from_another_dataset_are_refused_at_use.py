"""Lesson: normalizing with the mean and spread of a different dataset shifts every input silently. Stats name
their revision and episodes, and are checked against them each time they are used."""

import pytest

from rplat.data.revision import add_episodes
from rplat.data.stats import StaleStats, stats_for, verify_stats


def test_stats_follow_their_revision_and_stale_ones_are_refused(world, spec):
    for _ in range(4):
        world.add([spec() for _ in range(2)])
    done = world.revise([{"step": "curate"}, {"step": "split"}, {"step": "stats"}])
    rev, ns = done.revision, done.stats
    verify_stats(world.ds, ns, rev, recompute=True)

    world.add([spec(move=60)])
    extra = next(i for i in world.ds.captured() if i not in {e for e in rev.episode_ids})
    newer = add_episodes(world.ds, rev, [extra])
    assert stats_for(world.ds, newer) is None  # a new revision has no stats until they are made for it
    with pytest.raises(StaleStats, match="made for revision"):
        verify_stats(world.ds, ns, newer)
