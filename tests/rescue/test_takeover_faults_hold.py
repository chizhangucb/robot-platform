"""Every takeover fault holds System 0 first, then the file says why. Whatever a takeover tick raises (System 0
refusing a leader outside its limits, a disconnected leader, a policy error while the policy comes back, a timeout)
latches System 0 before anything is recorded, then a ``takeover_transition`` names the cause and a ``takeover_end``
closes the take. An episode that ends with a take on closes it too, and a file whose takeover has no ``takeover_end``
is never marked whole. Leader torque after a fault stays on if it was on (a held leader stays held), and a released one
comes back on (``test_takeover_leader_torque_at_every_way_out.py``)."""

import numpy as np
import pytest
from takeover_kit import ROLE, ScriptedOperator, events, rig

from rplat.rescue.takeover import TakeoverTimeout
from rplat.safety import SafetyError
from rplat.station.executor import PolicyError
from rplat.station.loop import WHOLE


def leader_mode(r, mode, when):
    """From the first leader reading where ``when(machine)`` holds, the leader reads ``mode``."""
    real = r.device.read
    on = {"v": False}

    def read():
        on["v"] = on["v"] or when(r.machine)
        x = real()
        if not on["v"]:
            return x
        if mode == "gripper_below_limit":  # resting a hair below the gripper's lower limit
            v = list(x.values)
            v[5] = r.limits.lo[5] - 0.001
            return type(x)(time_ns=x.time_ns, values=tuple(v), engaged=x.engaged)
        if mode == "disconnected":
            r.device.connected = False
            return real()
        raise AssertionError(mode)

    r.device.read = read


def file_order(rd):
    """The events in the order they were written (the sim rig's stop latch stamps real time, its ticks sim time)."""
    evs = sorted((e for e in rd.events() if e["topic"] == "/session/events"), key=lambda e: e["sequence"])
    return [
        (e["type"], e["data"].get("to"))
        for e in evs
        if e["type"] in ("stop_latch", "takeover_start", "takeover_end", "takeover_transition")
    ]


def whole(r):
    r.loop.close()
    ok = r.loop.mark_whole()
    rd = r.read()
    return ok, rd


def check_fault(r, rd, cause):
    """Held first, then named, then ended: the stop_latch event comes before the fault's transition."""
    assert r.s0.latched and r.s0.holds, "System 0 was not held"
    order = file_order(rd)
    i_stop = order.index(("stop_latch", None))
    i_fault = next(i for i, x in enumerate(order) if x[0] == "takeover_transition" and x[1] in ("faulted", "timed_out"))
    assert i_stop < i_fault, order
    fault = [e["data"] for e in events(rd, "takeover_transition") if e["data"]["to"] in ("faulted", "timed_out")][-1]
    assert cause in fault["why"], fault
    assert len(events(rd, "takeover_start")) == len(events(rd, "takeover_end")) >= 1
    assert order[-1] == ("takeover_end", None) or order.index(("takeover_end", None)) > i_fault
    assert [x["data"]["reason"] for x in events(rd, "episode_end")] == ["aborted"]
    return fault


def test_a_leader_outside_its_limits_at_the_first_takeover_holds_and_is_recorded(tmp_path):
    """The live lane's grip_neg_first_takeover: System 0's leader sync refuses the leader (SafetyError, no latch of
    its own); the takeover holds System 0 itself."""
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 1.0), episode_s=4.0)
    leader_mode(r, "gripper_below_limit", lambda m: True)
    with pytest.raises(SafetyError, match="outside the arm's joint limits"):
        r.run()
    ok, rd = whole(r)
    fault = check_fault(r, rd, "outside the arm's joint limits")
    assert fault["to"] == "faulted" and fault["error"] == "SafetyError" and fault["from"] == "sync"
    assert fault["leader_torque"] == "on" and r.device.torque is True  # held where it is, as at a timeout
    assert ok is True and any(e["type"] == WHOLE for e in rd.events())  # every take has its end: whole


def test_a_leader_outside_its_limits_at_a_retake_holds_and_ends_both_takes(tmp_path):
    """The live lane's oob_then_retake: a takeover, then a second asked during blend out with the leader outside its
    limits."""
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 0.5), episode_s=6.0)
    real = r.machine._go

    def go(to, t, why, **kw):
        out = real(to, t, why, **kw)
        if to == "blend_out":
            r.machine.request_takeover()
        return out

    r.machine._go = go
    leader_mode(r, "gripper_below_limit", lambda m: m._takes >= 2)  # from the second takeover on
    with pytest.raises(SafetyError):
        r.run()
    ok, rd = whole(r)
    check_fault(r, rd, "outside the arm's joint limits")
    assert len(events(rd, "takeover_start")) == 2 and len(events(rd, "takeover_end")) == 2
    assert ok is True


def test_a_leader_that_disconnects_while_the_person_drives_holds_and_is_recorded(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 2.0), episode_s=5.0)
    leader_mode(r, "disconnected", lambda m: m.state == "correcting")
    with pytest.raises(Exception):  # noqa: B017 (whatever the leader raises)
        r.run()
    ok, rd = whole(r)
    fault = check_fault(r, rd, "")
    assert fault["from"] == "correcting" and fault["to"] == "faulted"
    assert ok is True


def test_a_policy_error_while_the_policy_comes_back_holds_and_is_recorded(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 0.5), episode_s=5.0)
    inner = r.loop.executor._inner
    real = inner.pick

    def pick(*a, **kw):
        if r.machine.state in ("wait_policy", "blend_out"):
            raise PolicyError("the policy broke while coming back")
        return real(*a, **kw)

    inner.pick = pick
    with pytest.raises(PolicyError):
        r.run()
    ok, rd = whole(r)
    fault = check_fault(r, rd, "the policy broke while coming back")
    assert fault["error"] == "PolicyError"


def test_a_timeout_is_held_before_it_is_recorded(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 99.0), episode_s=8.0, settings={"correct_s": 0.5})
    with pytest.raises(TakeoverTimeout):
        r.run()
    ok, rd = whole(r)
    fault = check_fault(r, rd, "the person did not hand back")
    assert fault["to"] == "timed_out" and fault["limit_s"] == 0.5


def test_an_episode_that_ends_during_a_takeover_records_the_end(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=3.0)
    assert r.run()[0].end_reason == "finished"
    assert not r.s0.latched  # its time ran out: not a fault
    ok, rd = whole(r)
    ended = [e["data"] for e in events(rd, "takeover_transition") if e["data"]["to"] == "ended"]
    assert len(ended) == 1 and "the episode ended (finished)" in ended[0]["why"]
    assert [e["data"] for e in events(rd, "takeover_end")] == [{"arm": ROLE}]
    assert ok is True


def test_a_file_whose_takeover_has_no_end_is_never_marked_whole(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 0.5), episode_s=4.0)
    real = r.machine._emit_raw
    r.machine._emit_raw = lambda type_, data, t: False if type_ == "takeover_end" else real(type_, data, t)
    assert r.run()[0].end_reason == "finished"
    assert r.machine.unended == {1}
    ok, rd = whole(r)
    assert ok is False
    assert not any(e["type"] == WHOLE for e in rd.events())
    assert any("takeover_unended" in str(e["data"]) for e in rd.events() if e["type"] == "record_failed")


def test_every_take_has_its_end_across_episodes_and_retakes(tmp_path):
    """Two episodes, the first with a retake during blend out: every takeover_start has a takeover_end."""
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 0.5), episode_s=6.0)
    real = r.machine._go
    asked = []

    def go(to, t, why, **kw):
        out = real(to, t, why, **kw)
        if to == "blend_out" and not asked:
            asked.append(1)
            r.machine.request_takeover()
        return out

    r.machine._go = go
    assert [x.end_reason for x in r.run(2)] == ["finished", "finished"]
    ok, rd = whole(r)
    kinds = [e["type"] for e in rd.events() if e["type"] in ("takeover_start", "takeover_end")]
    assert kinds == ["takeover_start", "takeover_end"] * (len(kinds) // 2) and len(kinds) >= 6
    assert ok is True and np.isfinite(len(kinds))
