"""Lesson (takeover): every transition is time-bounded, and a timeout names what timed out. The waiting states
(sync, blend in, correcting, waiting for the policy, blend out) each time out on their own bound; the cue, the first
person tick and the handback last a fixed time by construction."""

import numpy as np
import pytest
from takeover_kit import FOLLOWER_WP0, RATE, Hand, Holds, ScriptedOperator, events, rig, ticks

from rplat.rescue.takeover import TakeoverTimeout


def hand_near(r, after_release=None):
    """The person brings the leader near the follower; after release, to ``after_release`` (a pose)."""
    real = r.device.read

    def read():
        if r.machine.state in ("sync", "cued") and r.machine._held is not None:
            r.device.goal = r.machine._held[r.machine._idx] + 0.01
        elif after_release is not None:
            r.device.goal = np.asarray(after_release)
        return real()

    r.device.read = read


def timed_out(r):
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    rd = r.read()
    assert r.s0.latched  # held, like any fault: a person clears it
    assert [x["data"]["reason"] for x in events(rd, "episode_end")] == ["aborted"]
    last = events(rd, "takeover_transition")[-1]["data"]
    assert last["to"] == "timed_out" and last["from"] == e.value.state and last["limit_s"] == e.value.limit_s
    return e.value


def test_sync_times_out_naming_the_joint_left_off(tmp_path):
    r = rig(
        tmp_path,
        device="hand",
        leader_drive=False,
        operator=ScriptedOperator(0.5, 1.0),
        episode_s=5.0,
        settings={"sync_s": 0.4},
    )  # nobody brings the leader to the follower
    e = timed_out(r)
    assert e.state == "sync" and e.limit_s == 0.4
    assert "the person did not bring the leader within 0.05 of the follower" in str(e)
    assert "follower/" in str(e) and " off" in str(e)


def test_sync_with_leader_drive_times_out_naming_the_drive(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 1.0), episode_s=5.0, settings={"sync_s": 0.3, "match_tol": 1e-9})
    e = timed_out(r)
    assert e.state == "sync" and "the leader drive did not bring the leader" in str(e)


def test_blend_in_times_out_when_the_follower_cannot_reach_the_leader(tmp_path):
    r = rig(
        tmp_path,
        device="hand",
        leader_drive=False,
        operator=ScriptedOperator(0.5, 9.0),
        episode_s=6.0,
        settings={"step_margin": 0.002, "settle_s": 0.2},
    )
    hand_near(r)
    e = timed_out(r)
    assert e.state == "blend_in" and e.limit_s == pytest.approx(0.7)
    assert "behind the leader on follower/" in str(e) and "per tick" in str(e)


def test_correcting_times_out_when_the_person_never_hands_back(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 99.0), episode_s=8.0, settings={"correct_s": 0.5})
    e = timed_out(r)
    assert e.state == "correcting" and "the person did not hand back" in str(e)


def test_waiting_for_the_policy_times_out_when_its_first_rows_never_come(tmp_path):
    slow = {"on": False}
    r = rig(
        tmp_path,
        operator=ScriptedOperator(0.5, 0.5),
        episode_s=8.0,
        settings={"policy_s": 0.5},
        sim_latency_s=lambda i: 9.0 if slow["on"] else 0.0,
    )
    real = r.machine._go

    def go(to, t, why, **kw):
        slow["on"] = slow["on"] or to == "wait_policy"
        return real(to, t, why, **kw)

    r.machine._go = go
    e = timed_out(r)
    assert e.state == "wait_policy" and "the policy's first call after its reset gave no row" in str(e)


def test_blend_out_times_out_when_the_policy_stays_out_of_reach(tmp_path):
    """The policy holds home; the person took the arm 1.3 rad away from it. At the cap's pace that takes longer than
    the blend's 0.5 s plus 0.2 s to settle."""
    r = rig(
        tmp_path,
        operator=ScriptedOperator(0.5, 2.0),
        episode_s=8.0,
        policy=Holds(),
        leader_waypoints=(FOLLOWER_WP0,),
        settings={"settle_s": 0.2},
    )
    e = timed_out(r)
    assert e.state == "blend_out" and "from the policy's row on follower/" in str(e)


def test_the_cue_the_first_person_tick_and_the_handback_last_a_fixed_time(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0)
    r.run()
    rows = ticks(r.read())
    n = {p: sum(1 for x in rows if x["phase"] == p) for p in ("takeover_start", "handback")}
    assert n == {"takeover_start": 1, "handback": 1}
    log = {e["to"]: e["t_ns"] for e in r.machine.log}
    assert (log["blend_in"] - log["cued"]) / 1e9 == pytest.approx(r.machine.settings.release_s, abs=1.5 / RATE)
    assert not isinstance(r.device, Hand)
