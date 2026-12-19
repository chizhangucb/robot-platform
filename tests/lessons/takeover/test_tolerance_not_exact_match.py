"""Lesson (takeover): the leader matches the follower within a tolerance, never by exact equality."""

import pytest
from takeover_kit import ScriptedOperator, rig

from rplat.rescue.takeover import TakeoverTimeout


def test_a_noisy_leader_matches_within_the_tolerance(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0)
    r.run()
    cued = next(e for e in r.machine.log if e["to"] == "cued")
    assert 0.0 < cued["error"] <= cued["tol"] == r.machine.settings.match_tol  # matched, not equal


def test_an_exact_match_is_never_what_it_waits_for(tmp_path):
    """With a tolerance below the leader's tremor the match never comes: the takeover times out in sync."""
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 1.0), episode_s=5.0, settings={"match_tol": 1e-9, "sync_s": 0.5})
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    assert e.value.state == "sync"
