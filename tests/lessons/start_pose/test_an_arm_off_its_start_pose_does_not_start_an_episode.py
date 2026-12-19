"""Lesson: an episode starts only at the start pose (A06). Off it, the loop homes the arm through System 0 or, with
auto-home off or a home move that cannot arrive, the episode does not start, and nothing is recorded as one."""

import numpy as np
import pytest

from rplat.adapters.robot.sim6 import HOME
from rplat.schema import InitialCondition
from rplat.station.startpose import StartPoseBlocked

OFF = (0.4, 0.2, 1.1, 0.5, 0.2, 0.1)  # every joint well past the 0.05 tolerance of HOME


def off_pose():
    return InitialCondition(seed=0, arm_start={"follower": list(OFF)})


def test_off_the_start_pose_with_auto_home_off_blocks_and_moves_nothing(bench):
    b = bench(auto_home=False)
    with pytest.raises(StartPoseBlocked) as e:
        b.loop.run_episode(off_pose())
    assert any("start pose" in r for r in e.value.reasons)
    assert not b.s0.latch.is_set  # a blocked start is not a fault
    assert b.policy.progress == 0.0  # the policy was never asked
    r = b.read()
    assert not [e for e in r.events() if e["type"] == "episode_start"]
    assert not list(r.messages(["/policy/chunk"]))
    # the arm never moved: every command recorded is the pose it was reset to
    for m in r.messages(["/arm/follower/action/commanded"]):
        assert np.allclose(m.data["position"], OFF)


def test_auto_home_moves_the_arm_through_system0_then_the_episode_starts_at_the_start_pose(bench):
    b = bench(auto_home=True)
    res = b.loop.run_episode(off_pose())
    assert res.end_reason == "finished" and res.home_ticks > 10
    r = b.read()
    frames = list(r.frames())
    home = [f for f in frames if f.control_source == "scripted_skill"]
    ep = [f for f in frames if f.episode_id]
    assert home and ep and home[-1].step < ep[0].step
    assert all(f.episode_id is None for f in home)  # homing is not part of the episode
    lim = b.s0.limits
    for prev, f in zip(home, home[1:]):  # System 0 limits applied to every homing step
        assert np.all(np.abs(np.asarray(f.applied) - prev.applied) <= np.asarray(lim.max_step) + 1e-9)
    start = next(e for e in r.events() if e["type"] == "start_pose")
    assert np.allclose(start["data"]["pose"], HOME, atol=0.05)


def test_a_home_move_that_cannot_arrive_blocks_the_episode(bench):
    # System 0 lets the arm move 0.01 rad/s: the home move never arrives within the settle time
    b = bench(auto_home=True, settings={"max_speed": 0.01})
    with pytest.raises(StartPoseBlocked):
        b.loop.run_episode(off_pose())
    r = b.read()
    assert not [e for e in r.events() if e["type"] == "episode_start"]
    assert {f.control_source for f in r.frames()} == {"scripted_skill"}
