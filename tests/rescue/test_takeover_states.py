"""The takeover state machine on a sim6 arm in sim time: every state, requests in every state, bad readings, stops,
wiring refusals and the episode boundary. The lesson tests (``tests/lessons/takeover``) cover the main path, the
timeouts and the no-jump bound."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from takeover_kit import FOLLOWER_WP0, ROLE, Hand, Holds, ScriptedOperator, events, rig, runs, states, ticks

from rplat.rescue.takeover import (
    STATES,
    TAGS,
    Takeover,
    TakeoverLoop,
    TakeoverSettings,
)
from rplat.station.collect import TeleopRefused
from rplat.station.executor import ChunkExecutor, LoadRefused
from rplat.station.loop import Stopped

FULL = ["sync", "cued", "blend_in", "takeover_start", "correcting", "handback", "wait_policy", "policy_reset",
        "blend_out", "autonomous"]


def on_state(r, state, fn):
    """Call ``fn()`` on the first leader reading made in ``state`` (the machine reads the leader every takeover
    tick from sync on)."""
    real = r.device.read
    done = []

    def read():
        if r.machine.state == state and not done:
            done.append(1)
            fn()
        return real()

    r.device.read = read


def test_a_takeover_goes_through_every_state_in_order_and_records_it(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0)
    assert r.run()[0].end_reason == "finished"
    assert states(r.machine) == FULL
    rd = r.read()
    assert [e["data"] for e in events(rd, "takeover_start")] == [{"arm": ROLE}]
    assert [e["data"] for e in events(rd, "takeover_end")] == [{"arm": ROLE}]
    moves = [(e["data"]["from"], e["data"]["to"]) for e in events(rd, "takeover_transition")]
    assert moves == list(zip(["autonomous"] + [s for s in FULL if s != "policy_reset"][:-1],
                             [s for s in FULL if s != "policy_reset"]))
    rows = ticks(rd)
    assert runs([(x["source"], x["phase"]) for x in rows])[1:] == [
        ("policy", "autonomous"), TAGS["sync"], TAGS["cued"], TAGS["blend_in"], TAGS["takeover_start"],
        TAGS["correcting"], TAGS["handback"], TAGS["wait_policy"], TAGS["blend_out"], ("policy", "autonomous")]
    assert set(TAGS) == set(STATES)


def test_the_policy_is_reset_at_the_handback_and_not_called_while_the_person_drives(tmp_path):
    pol = Holds(pose=FOLLOWER_WP0)
    calls = []
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0, policy=pol)
    real = pol.infer
    pol.infer = lambda inp: (calls.append(r.machine.state), real(inp))[1]
    r.run()
    assert pol.resets == 2  # the warm-up's, then the handback's
    assert set(calls) <= {"autonomous", "wait_policy", "blend_out"}, set(calls)
    assert "wait_policy" in calls


@pytest.mark.parametrize("state", ["sync", "cued", "blend_in"])
def test_a_handback_before_the_person_has_the_arm_cancels_the_takeover(tmp_path, state):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=5.0)
    on_state(r, state, r.machine.request_handback)
    assert r.run()[0].end_reason == "finished"
    s = states(r.machine)
    assert s[s.index(state) + 1] == "wait_policy" and "correcting" not in s and s[-1] == "autonomous"
    assert not {"takeover_start", "correcting", "handback"} & {x["phase"] for x in ticks(r.read())}
    why = [e["why"] for e in r.machine.log if e["to"] == "wait_policy"][0]
    assert "cancelled" in why
    assert r.device.torque is (state != "blend_in")  # held where it is (a real leader let go with no hand falls)


def test_a_leader_held_by_an_episode_that_ended_mid_sync_stays_held_and_the_next_takeover_drives_it(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=4.0, settings={"match_tol": 1e-9})
    r.machine.operator = None  # one takeover, asked once, in the first episode only
    r.machine.request_takeover()
    r.run()
    assert r.machine.state == "sync" and r.device.torque is True  # the episode ended while the drive held it
    r.machine.operator = ScriptedOperator(0.5, 0.5)
    r.machine.settings = type(r.machine.settings)(leader_drive=True)
    r.run()
    assert r.device.torque is False  # released at the next takeover's release, as always
    assert states(r.machine)[-1] == "autonomous" and states(r.machine).count("cued") == 1



def test_a_person_letting_go_hands_back_and_a_release_during_blend_in_cancels(tmp_path):
    r = rig(tmp_path, device="hand", leader_drive=False, operator=ScriptedOperator(0.5, 99.0), episode_s=6.0)
    real = r.device.read
    n = {"correcting": 0}

    def read():
        if r.machine.state in ("sync", "cued"):
            r.device.goal = r.machine._held[r.machine._idx] + 0.01
        if r.machine.state == "correcting":
            n["correcting"] += 1
            r.device.engaged = n["correcting"] < 10
        return real()

    r.device.read = read
    assert r.run()[0].end_reason == "finished"
    s = states(r.machine)
    assert s[s.index("correcting") + 1] == "handback"
    assert next(e for e in r.machine.log if e["to"] == "handback")["why"] == "the person released the leader"

    (tmp_path / "b").mkdir()
    r2 = rig(tmp_path / "b", device="hand", leader_drive=False, operator=ScriptedOperator(0.5, 99.0), episode_s=6.0)
    real2 = r2.device.read

    def read2():
        if r2.machine.state in ("sync", "cued"):
            r2.device.goal = r2.machine._held[r2.machine._idx] + 0.01
        r2.device.engaged = r2.machine.state not in ("blend_in",)
        return real2()

    r2.device.read = read2
    assert r2.run()[0].end_reason == "finished"
    s2 = states(r2.machine)
    assert s2[s2.index("blend_in") + 1] == "wait_policy" and "correcting" not in s2


def test_a_takeover_asked_while_the_policy_comes_back_starts_again_from_where_the_arm_is(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 0.5), episode_s=8.0)
    real = r.machine._go

    def go(to, t, why, **kw):
        out = real(to, t, why, **kw)
        if to == "blend_out" and states(r.machine).count("blend_out") == 1:
            r.machine.request_takeover()
        return out

    r.machine._go = go
    assert r.run()[0].end_reason == "finished"
    s = states(r.machine)
    assert s.count("sync") == 2 and s.count("correcting") == 2 and s[-1] == "autonomous"
    i = s.index("blend_out")
    assert s[i + 1] == "sync"


def test_a_leader_that_leaves_the_tolerance_before_release_goes_back_to_sync(tmp_path):
    r = rig(tmp_path, device="hand", leader_drive=False, operator=ScriptedOperator(0.5, 0.5), episode_s=8.0)
    real = r.device.read
    k = {"cued": 0}

    def read():
        st = r.machine.state
        if st == "cued":
            k["cued"] += 1
        if st in ("sync", "cued"):
            off = 0.2 if st == "cued" and k["cued"] == 5 else 0.01  # the hand slips once during the cue
            r.device.pose = r.machine._held[r.machine._idx] + off
            r.device.goal = None
        return real()

    r.device.read = read
    assert r.run()[0].end_reason == "finished"
    s = states(r.machine)
    assert s[:4] == ["sync", "cued", "sync", "cued"]
    assert next(e for e in r.machine.log if e.get("frm") == "cued" and e["to"] == "sync")["why"].startswith(
        "the leader left the tolerance")


@pytest.mark.parametrize("bad,reason", [
    ({"values": (0.0,) * 5}, "wrong_shape"), ({"values": (0.0, math.nan, 0, 0, 0, 0)}, "not_finite"),
    ({"values": ("a",) * 6}, "not_finite"), ({"time_ns": 5}, "time_not_increasing"),
    ({"time_ns": math.inf}, "time_not_finite"), ({"engaged": 1}, "wrong_shape"),
])
def test_a_bad_leader_reading_is_refused_by_name_and_holds(tmp_path, bad, reason):
    r = rig(tmp_path, device="hand", leader_drive=False, operator=ScriptedOperator(0.5, 1.0), episode_s=5.0)
    r.device.script[3] = bad
    with pytest.raises(TeleopRefused) as e:
        r.run()
    assert e.value.reason == reason
    assert r.s0.latched
    assert [x["data"]["reason"] for x in events(r.read(), "episode_end")] == ["aborted"]


def test_a_leader_reading_that_jumps_past_the_step_limit_after_release_is_refused(tmp_path):
    r = rig(tmp_path, device="hand", leader_drive=False, operator=ScriptedOperator(0.5, 9.0), episode_s=6.0)
    real = r.device.read

    def read():
        if r.machine.state in ("sync", "cued"):
            r.device.pose = r.machine._held[r.machine._idx] + 0.01
            r.device.goal = None
        elif r.machine.state == "correcting":
            r.device.pose = r.device.pose + np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0])  # a glitch: 0.5 rad in a tick
        return real()

    r.device.read = read
    with pytest.raises(TeleopRefused) as e:
        r.run()
    assert e.value.reason == "jump" and "follower/elbow_flex" in str(e.value)
    assert r.s0.latched
    rows = ticks(r.read())
    jumped = max(abs(b["commanded"][2] - a["commanded"][2]) for a, b in zip(rows, rows[1:]) if b["commanded"])
    assert jumped < 0.1  # the glitch never reached the arm


@pytest.mark.parametrize("state", ["sync", "cued", "correcting", "wait_policy", "blend_out"])
def test_a_stop_during_a_takeover_stops_at_once_and_nothing_more_is_written(tmp_path, state):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 0.5), episode_s=6.0)
    seen = {}

    def stop():
        seen["writes"] = r.s0.arm_writes
        r.s0.hold("operator stop")

    if state in ("wait_policy", "blend_out"):
        real = r.machine._go

        def go(to, t, why, **kw):
            out = real(to, t, why, **kw)
            if to == state and not seen:
                stop()
            return out

        r.machine._go = go
    else:
        on_state(r, state, stop)
    with pytest.raises(Stopped):
        r.run()
    assert r.s0.arm_writes == seen["writes"]  # not one arm write after the latch
    assert r.s0.latched
    assert [x["data"]["reason"] for x in events(r.read(), "episode_end")] == ["stop_latch"]


def test_a_stop_latch_frame_keeps_its_source_and_names_the_phase(tmp_path):
    r = rig(tmp_path, device="hand", leader_drive=False, operator=ScriptedOperator(0.5, 9.0), episode_s=6.0)
    real = r.device.read

    def read():
        if r.machine.state in ("sync", "cued"):
            r.device.goal = r.machine._held[r.machine._idx] + 0.01
        if r.machine.state == "correcting":
            r.s0.latch._trip("button", "test")  # set after the reading, before this tick's command
        return real()

    r.device.read = read
    with pytest.raises(Stopped):
        r.run()
    last = ticks(r.read())[-1]
    assert last["source"] == "safety_override" and last["phase"] == "correcting" and "stop_latch" in last["flags"]


def test_an_episode_that_ends_mid_takeover_leaves_the_next_one_autonomous(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=3.0)
    res = r.run(2)
    assert [x.end_reason for x in res] == ["finished", "finished"]
    rows = ticks(r.read())
    first_ep_end = next(i for i, x in enumerate(rows) if x["phase"] == "correcting")
    later = rows[first_ep_end:]
    second = [x for x in later if x["phase"] == "autonomous"]
    assert second and second[0]["source"] == "scripted_skill"  # the second episode's auto-home tick, untagged
    assert states(r.machine).count("sync") == 2  # the operator asked again in the second episode


def test_a_request_between_episodes_waits_for_the_next_episode(tmp_path):
    r = rig(tmp_path, episode_s=2.0)
    r.run()
    assert states(r.machine) == []
    r.machine.request_takeover()
    r.run()
    assert states(r.machine)[0] == "sync"


def test_a_request_that_means_nothing_in_its_state_is_dropped(tmp_path):
    r = rig(tmp_path, episode_s=2.0)
    r.machine.request_handback()  # nothing to hand back
    assert r.run()[0].end_reason == "finished"
    assert states(r.machine) == []


# ---------------------------------------------------------------- wiring refusals


def test_the_loop_refuses_a_takeover_with_a_human_source(tmp_path):
    r = rig(tmp_path, episode_s=1.0)
    with pytest.raises(LoadRefused, match="source is policy"):
        TakeoverLoop(takeover=Takeover(r.device, TakeoverSettings(leader_drive=False)), writer=r.writer,
                     robot=r.robot, system0=r.s0, policy=Holds(), profile={}, settings=None, clock=r.clock,
                     checkpoint=None, control_source="human")


def test_a_takeover_binds_once_and_only_to_a_one_arm_station(tmp_path):
    r = rig(tmp_path, episode_s=1.0)
    with pytest.raises(LoadRefused, match="already bound"):
        r.machine.bind(r.loop)
    arms = [SimpleNamespace(role="left", joints=[]), SimpleNamespace(role="right", joints=[])]
    fake = SimpleNamespace(robot=SimpleNamespace(equipment=lambda: SimpleNamespace(arms=arms)))
    with pytest.raises(LoadRefused, match="takeover drives one arm"):
        Takeover(r.device, TakeoverSettings(leader_drive=False)).bind(fake)


def test_a_device_for_another_arm_is_refused(tmp_path):
    r = rig(tmp_path, episode_s=1.0)
    other = Hand(r.clock.mono_ns)
    other.action_spec = lambda: type(r.device).action_spec(SimpleNamespace(arm="left", joints=r.device.joints))
    with pytest.raises(LoadRefused, match="teleop joint_names"):
        Takeover(other, TakeoverSettings(leader_drive=False)).bind(r.loop)


def test_an_unbound_takeover_refuses_to_pick():
    m = Takeover(Hand(lambda: 1), TakeoverSettings(leader_drive=False))
    with pytest.raises(LoadRefused, match="not bound"):
        m.pick(None, 0, 0, np.zeros(6))


@pytest.mark.parametrize("kw", [{"leader_drive": None}, {"leader_drive": 1}, {"leader_drive": True, "match_tol": 0},
                                {"leader_drive": True, "release_s": math.nan}, {"leader_drive": True, "blend_s": -1},
                                {"leader_drive": True, "sync_s": math.inf}, {"leader_drive": True, "policy_s": True},
                                {"leader_drive": True, "step_margin": 0}, {"leader_drive": True, "step_margin": 2}])
def test_settings_refuse_what_is_not_a_setting(kw):
    with pytest.raises(ValueError):
        TakeoverSettings(**kw)


def test_settings_must_be_given_and_the_operator_checked():
    with pytest.raises(TypeError):
        TakeoverSettings()  # leader drive is never assumed
    with pytest.raises(ValueError):
        Takeover(Hand(lambda: 1), {"leader_drive": False})
    for bad in ((-1, 1), (math.nan, 1), (1, 0), (True, 1)):
        with pytest.raises(ValueError):
            ScriptedOperator(*bad)


def test_waiting_for_a_call_in_flight_times_out_naming_it(tmp_path, monkeypatch):
    from rplat.rescue.takeover import TakeoverTimeout

    r = rig(tmp_path, operator=ScriptedOperator(0.5, 0.5), episode_s=6.0, settings={"policy_s": 0.4})
    real = r.machine._go

    def go(to, t, why, **kw):
        if to == "wait_policy":  # from here the policy's last call never comes back
            monkeypatch.setattr(ChunkExecutor, "in_flight", property(lambda self: True))
        return real(to, t, why, **kw)

    r.machine._go = go
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    assert e.value.state == "wait_policy" and "a policy call from before the takeover was still running" in str(e.value)
    assert "policy_reset" not in states(r.machine)
