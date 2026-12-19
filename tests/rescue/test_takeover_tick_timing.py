"""Ticks that do not come exactly one period apart. System 0's speed limit counts from the real gap between two
writes, so the takeover's per-tick cap must too: a tick that comes early after a late one is not clamped. And a
leader read once per tick (stamped with the control clock, no time of its own) is read once per tick."""

import numpy as np
import pytest
from takeover_kit import FOLLOWER_WP0, Holds, ScriptedOperator, rig, ticks

from rplat.slots import TeleopReading

LATE = 0.75  # of a period: under one period late, so the loop keeps the tick and the next comes early


def late_once_in(r, state):
    """The first tick in ``state`` goes out ``LATE`` of a period late."""
    real = r.clock.sleep_until
    done = []
    period = int(r.loop.settings.period_ns)

    def sleep_until(t_ns):
        if r.machine.state == state and not done:
            done.append(1)
            return real(int(t_ns) + int(LATE * period))
        return real(t_ns)

    r.clock.sleep_until = sleep_until
    return done


def hand_leads(r):
    """The hand stays near the follower through the cue, then keeps one joint ahead of the follower by more than
    the cap (under System 0's step limit), so every correcting tick moves at the cap."""
    real = r.device.read

    def read():
        if r.machine.state in ("sync", "cued"):
            r.device.pose = np.asarray(r.machine._held[r.machine._idx], dtype=float) + 0.01
            r.device.goal = None
        elif r.machine.state == "correcting" and r.machine._last is not None:
            pose = np.asarray(r.machine._last.values, dtype=float)
            pose[2] += 0.08
            r.device.pose = pose
            r.device.goal = None
        return real()

    r.device.read = read


@pytest.mark.parametrize("state", ["correcting", "blend_out"])
def test_a_tick_that_comes_early_after_a_late_one_is_not_clamped(tmp_path, state):
    if state == "correcting":
        r = rig(tmp_path, device="hand", leader_drive=False, operator=ScriptedOperator(0.4, 2.0), episode_s=6.0)
        hand_leads(r)
    else:  # the policy holds home, the person left the arm far from it: the blend back moves at the cap
        r = rig(
            tmp_path,
            operator=ScriptedOperator(0.4, 2.0),
            episode_s=8.0,
            policy=Holds(),
            leader_waypoints=(FOLLOWER_WP0,),
            settings={"settle_s": 2.0},
        )
    done = late_once_in(r, state)
    assert r.run()[0].end_reason == "finished"
    assert done
    rows = ticks(r.read())
    moved = [x for x in rows if x["phase"] in ("correcting", "blend")]
    assert moved
    assert not [x for x in rows if x["phase"] != "autonomous" and "clamped" in x["flags"]]


@pytest.mark.parametrize("device,drive", [("hand", False), ("sim_leader", True)])
def test_a_leader_with_one_reading_time_per_tick_is_read_once_per_tick(tmp_path, device, drive):
    r = rig(tmp_path, device=device, leader_drive=drive, operator=ScriptedOperator(0.5, 1.0), episode_s=5.0)
    real = r.device.read
    if device == "hand":
        hand_leads(r)
        real = r.device.read

    def read():  # the control clock's time: the same for every read in one tick
        x = real()
        return TeleopReading(time_ns=int(r.clock.mono_ns()), values=x.values, engaged=x.engaged)

    r.device.read = read
    assert r.run()[0].end_reason == "finished"
    assert [e["to"] for e in r.machine.log][-1] == "autonomous"
