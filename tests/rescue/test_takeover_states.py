"""The takeover state machine on a sim6 arm in sim time: every state, requests in every state, bad readings, stops,
wiring refusals and the episode boundary. The lesson tests (``tests/lessons/takeover``) cover the main path, the
timeouts and the no-jump bound."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from takeover_kit import (
    FOLLOWER_WP0,
    ROLE,
    Hand,
    Holds,
    ScriptedOperator,
    engaged_when,
    events,
    rig,
    runs,
    states,
    ticks,
    watch_torque,
)

from rplat.rescue.takeover import (
    STATES,
    TAGS,
    Takeover,
    TakeoverLoop,
    TakeoverSettings,
    TakeoverTimeout,
)
from rplat.safety import NotStarted
from rplat.station.collect import TeleopRefused
from rplat.station.executor import ChunkExecutor, LoadRefused
from rplat.station.loop import Stopped
from rplat.stop_signals import Terminated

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
    assert r.device.torque is True  # held where it is, released or not (a real leader let go with no hand falls)


def test_a_leader_held_by_an_episode_that_ended_mid_sync_stays_held_and_the_next_takeover_drives_it(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=4.0, settings={"match_tol": 1e-9})
    r.machine.operator = None  # one takeover, asked once, in the first episode only
    r.machine.request_takeover()
    r.run()
    assert r.machine.state == "sync" and r.device.torque is True  # the episode ended while the drive held it
    r.machine.operator = ScriptedOperator(0.5, 0.5)
    r.machine.settings = type(r.machine.settings)(leader_drive=True)
    r.run()
    assert r.device.torque is True  # released at the next takeover's release, on again at its handback
    assert states(r.machine)[-1] == "autonomous" and states(r.machine).count("cued") == 1
    assert next(e for e in r.machine.log if e["to"] == "blend_in")["leader_torque"] == "off"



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


# ---------------------------------------------------------------- leader torque: off only in a person's hand


def word(on: bool) -> str:
    return "on" if on else "off"


def assert_records_match(seen):
    """Every record, the first takeover's sync record too, says what the leader really was as it was written."""
    assert [(to, logged) for to, logged, _ in seen["at"]] == [(to, word(real)) for to, _, real in seen["at"]]


def test_the_first_takeovers_sync_record_names_the_torque_written_before_it(tmp_path, monkeypatch):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    assert r.machine._torque is None  # a new machine does not know the leader's torque
    assert r.run()[0].end_reason == "finished"
    assert seen["at"][0] == ("sync", "on", True)  # torque on first, then the record
    assert_records_match(seen)


def test_a_leader_with_no_hand_on_it_is_never_released_and_the_cue_times_out_held(tmp_path, monkeypatch):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=5.0, settings={"sync_s": 2.0})
    seen = watch_torque(r, monkeypatch)
    engaged_when(r, lambda m: False)  # nobody takes the leader
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    assert e.value.state == "cued" and "never held the leader" in str(e.value)
    assert seen["writes"] == [True]  # on at the takeover, never off
    assert r.machine._torque is True and r.device.torque is True
    assert "blend_in" not in states(r.machine)
    assert seen["at"][-1] == ("timed_out", "on", True)
    assert_records_match(seen)
    assert r.s0.latched


def test_the_release_waits_for_the_person_to_hold_the_leader(tmp_path, monkeypatch):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    late_s = 1.5  # the person takes the leader half a second after the release was due
    engaged_when(r, lambda m: m.state != "cued" or (m._clock() - m._t_state) / 1e9 >= late_s)
    assert r.run()[0].end_reason == "finished"
    log = {e["to"]: e for e in r.machine.log}
    assert (log["blend_in"]["t_ns"] - log["cued"]["t_ns"]) / 1e9 >= late_s
    assert seen["writes"][:2] == [True, False]
    assert ("blend_in", "off", False) in seen["at"]  # released into the person's hand, and the record says so
    assert_records_match(seen)


def _cancel_in_blend_in(r):
    on_state(r, "blend_in", r.machine.request_handback)


def _let_go_in_blend_in(r):
    engaged_when(r, lambda m: m.state != "blend_in")


def _let_go_in_correcting(r):
    n = {"correcting": 0}

    def holds(m):
        n["correcting"] += m.state == "correcting"
        return n["correcting"] < 10

    engaged_when(r, holds)


@pytest.mark.parametrize("path,correct_s,out", [
    ("cancel_in_blend_in", 99.0, "wait_policy"),
    ("let_go_in_blend_in", 99.0, "wait_policy"),
    ("let_go_in_correcting", 99.0, "handback"),
    ("handback_asked", 1.0, "handback"),
])
def test_every_way_out_of_the_persons_hands_turns_leader_torque_back_on_first(tmp_path, monkeypatch, path, correct_s,
                                                                                out):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, correct_s), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    {"cancel_in_blend_in": _cancel_in_blend_in, "let_go_in_blend_in": _let_go_in_blend_in,
     "let_go_in_correcting": _let_go_in_correcting, "handback_asked": lambda r: None}[path](r)
    assert r.run()[0].end_reason == "finished"
    s = states(r.machine)
    assert s[-1] == "autonomous" and s[s.index("blend_in") + 1 + 2 * (out == "handback")] == out
    assert seen["writes"] == [True, False, True]  # on at the takeover, off at the release, on at the way out
    moves = [to for to, _, _ in seen["at"]]
    i = moves.index("blend_in")
    assert seen["at"][i] == ("blend_in", "off", False)
    assert seen["at"][moves.index(out, i)] == (out, "on", True)  # on before the machine got there
    assert_records_match(seen)
    assert r.machine._torque is True and r.device.torque is True


def _let_go_in_takeover_start(r):
    engaged_when(r, lambda m: m.state != "takeover_start")


def _handback_in_takeover_start(r):
    real = r.machine._go

    def go(to, t, why, **kw):
        out = real(to, t, why, **kw)
        if to == "takeover_start":
            r.machine.request_handback()  # pending for the next tick, the one takeover_start runs
        return out

    r.machine._go = go


@pytest.mark.parametrize("path,why", [
    ("let_go", "the person released the leader"),
    ("handback", "handback asked"),
])
def test_a_let_go_or_handback_in_takeover_start_hands_back_with_torque_on_first(tmp_path, monkeypatch, path, why):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    {"let_go": _let_go_in_takeover_start, "handback": _handback_in_takeover_start}[path](r)
    assert r.run()[0].end_reason == "finished"
    s = states(r.machine)
    assert s[s.index("takeover_start") + 1] == "handback" and "correcting" not in s and s[-1] == "autonomous"
    assert next(e for e in r.machine.log if e["to"] == "handback")["why"] == why
    assert seen["writes"] == [True, False, True]
    assert ("handback", "on", True) in seen["at"]
    assert_records_match(seen)


TORQUE = "torque_leader"  # the leader's torque write, named as a string: only System 0 calls it (tests/rules)


def _now_ns(r):
    return r.clock.mono_ns() + r.clock.offset_ns


def test_a_let_go_read_that_returns_past_the_bound_turns_torque_on_before_the_timeout(tmp_path, monkeypatch):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0, settings={"correct_s": 0.5})
    seen = watch_torque(r, monkeypatch)
    real = r.device.read
    late = []

    def read():
        m = r.machine
        if m.state == "correcting" and (_now_ns(r) - m._t_state) / 1e9 >= 0.45 and not late:
            r.clock.tick(0.1)  # the read that says the person let go returns past the bound
            late.append(1)
        out = real()
        return replace(out, engaged=not late)

    r.device.read = read
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    assert late and e.value.state == "correcting"
    assert seen["writes"] == [True, False, True]
    assert seen["at"][-1] == ("timed_out", "on", True)
    assert r.device.torque is True and r.s0.latched


def test_a_let_go_reading_that_jumps_is_refused_with_torque_on_first(tmp_path, monkeypatch):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    real = r.device.read
    n = {"correcting": 0}

    def read():
        out = real()
        if r.machine.state == "correcting":
            n["correcting"] += 1
            if n["correcting"] == 5:  # the person lets go and the reading glitches: 0.5 rad in a tick
                vals = list(out.values)
                vals[2] += 0.5
                return replace(out, values=tuple(vals), engaged=False)
        return out

    r.device.read = read
    with pytest.raises(TeleopRefused) as e:
        r.run()
    assert e.value.reason == "jump"
    assert seen["writes"] == [True, False, True]
    assert seen["at"][-1] == ("faulted", "on", True)
    assert r.device.torque is True and r.s0.latched


def _bad_after_release(over):
    """In correcting, the fifth reading says the person let go and is refused for ``over`` (a TeleopReading field
    -> a function of the real reading)."""
    def script(r):
        real = r.device.read
        n = {"correcting": 0}

        def read():
            out = real()
            if r.machine.state == "correcting":
                n["correcting"] += 1
                if n["correcting"] == 5:
                    return replace(out, engaged=False, **{k: f(out) for k, f in over.items()})
            return out

        r.device.read = read
    return script


@pytest.mark.parametrize("case,settings,script,error", [
    ("tick_overdue_in_correcting", {"correct_s": 0.5}, None, TakeoverTimeout),
    ("read_overdue_in_blend_in", {"blend_s": 0.05, "settle_s": 0.05}, "stall_blend_in", TakeoverTimeout),
    ("repeated_time", {}, _bad_after_release({"time_ns": lambda o: 5}), TeleopRefused),
    ("wrong_shape", {}, _bad_after_release({"values": lambda o: o.values[:5]}), TeleopRefused),
    ("not_finite", {}, _bad_after_release({"values": lambda o: (math.nan, *o.values[1:])}), TeleopRefused),
])
def test_a_fault_after_release_turns_leader_torque_on_before_the_hold(tmp_path, monkeypatch, case, settings, script,
                                                                      error):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0, settings=settings)
    seen = watch_torque(r, monkeypatch)
    order = []
    real_hold = r.s0.hold
    r.s0.hold = lambda why: (order.append(("hold", r.device.torque)), real_hold(why))[1]
    if script == "stall_blend_in":
        real = r.device.read

        def read():
            if r.machine.state == "blend_in":
                r.clock.tick(0.09)  # the read returns past blend_in's bound (0.1 s from entry)
            return real()

        r.device.read = read
    elif script is not None:
        script(r)
    with pytest.raises(error):
        r.run()
    assert "blend_in" in states(r.machine)  # released first
    assert seen["writes"] == [True, False, True]
    assert order[0] == ("hold", True)  # on before System 0 held
    assert seen["at"][-1][1:] == ("on", True) and seen["at"][-1][0] in ("timed_out", "faulted")
    assert r.device.torque is True and r.s0.latched


def _let_go_in_blend_in_jumps(r):
    real = r.device.read
    n = {"blend_in": 0}

    def read():
        out = real()
        if r.machine.state == "blend_in":
            n["blend_in"] += 1
            if n["blend_in"] == 2:  # the person lets go and the reading glitches: 0.5 rad in a tick
                return replace(out, values=(out.values[0], out.values[1], out.values[2] + 0.5, *out.values[3:]),
                               engaged=False)
        return out

    r.device.read = read


def _let_go_in_blend_in_reads_late(r):
    real = r.device.read

    def read():
        if r.machine.state == "blend_in":
            r.clock.tick(0.09)  # the let-go read returns past blend_in's bound (0.1 s from entry)
            return replace(real(), engaged=False)
        return real()

    r.device.read = read


@pytest.mark.parametrize("case,settings,script,error,to", [
    ("jump", {}, _let_go_in_blend_in_jumps, TeleopRefused, "faulted"),
    ("late", {"blend_s": 0.05, "settle_s": 0.05}, _let_go_in_blend_in_reads_late, TakeoverTimeout, "timed_out"),
])
def test_a_let_go_in_blend_in_that_jumps_or_reads_late_turns_torque_on_before_the_hold(tmp_path, monkeypatch, case,
                                                                                       settings, script, error, to):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0, settings=settings)
    seen = watch_torque(r, monkeypatch)
    order = []
    real_hold = r.s0.hold
    r.s0.hold = lambda why: (order.append(("hold", r.device.torque)), real_hold(why))[1]
    script(r)
    with pytest.raises(error) as e:
        r.run()
    assert states(r.machine)[-2:] == ["blend_in", to]  # nothing of the let-go reading was taken
    if error is TakeoverTimeout:
        assert e.value.state == "blend_in"
    else:
        assert e.value.reason == "jump"
    assert seen["writes"] == [True, False, True]
    assert order[0] == ("hold", True)  # on before System 0 held
    assert seen["at"][-1] == (to, "on", True)
    assert r.device.torque is True and r.s0.latched


def test_a_stop_the_loop_sees_after_release_turns_leader_torque_back_on(tmp_path, monkeypatch):
    """A stop from another thread while the person drives: the loop's next write meets the latch and the episode
    ends. The leader's torque comes back on, on a latched System 0 (ADR 0022), and the record names it."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    on_state(r, "correcting", lambda: r.s0.hold("operator stop"))
    with pytest.raises(Stopped):
        r.run()
    assert seen["writes"] == [True, False, True]  # on again after the stop, once
    assert seen["at"][-1] == ("ended", "on", True)  # the record says what the leader is
    assert r.device.torque is True and r.s0.latched and not r.s0.armed


def _let_go_as(r, act):
    """In correcting, the fifth reading says the person let go; ``act()`` runs while that reading is out."""
    real = r.device.read
    n = {"correcting": 0}

    def read():
        if r.machine.state == "correcting":
            n["correcting"] += 1
            if n["correcting"] == 5:
                act()
                return replace(real(), engaged=False)
        return real()

    r.device.read = read


def test_a_stop_before_a_let_go_reading_still_hands_back_with_torque_on(tmp_path, monkeypatch):
    """The stop lands while the let-go reading is out: the handback's torque on goes out on the latched System 0
    (ADR 0022), the handback is recorded with it on, and the loop's next write meets the latch and ends the episode
    with the take recorded ended."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    picked = []
    real_pick = r.machine.pick

    def pick(*a, **kw):
        try:
            return real_pick(*a, **kw)
        except BaseException as e:
            picked.append(e)
            raise

    r.machine.pick = pick
    _let_go_as(r, lambda: r.s0.hold("operator stop"))
    with pytest.raises(Stopped):
        r.run()
    assert picked == []  # the tick handed back; the loop's write met the stop
    assert seen["writes"] == [True, False, True]  # the handback's torque on went out; no second one at the end
    assert ("handback", "on", True) in seen["at"] and seen["at"][-1] == ("ended", "on", True)
    assert r.machine._torque is True and r.device.torque is True and r.s0.latched


def test_a_torque_on_while_motion_is_stopped_goes_out(tmp_path, monkeypatch):
    """Motion stopped (no latch) while the let-go reading is out: the handback's torque on still goes out on the
    stopped System 0 (ADR 0022) and is recorded on; the loop's next write is refused and the episode ends held."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    _let_go_as(r, r.s0.stop)
    with pytest.raises(NotStarted):
        r.run()
    assert seen["writes"] == [True, False, True]  # the handback's torque on went out; none again at the end
    assert ("handback", "on", True) in seen["at"] and seen["at"][-1] == ("ended", "on", True)
    assert r.machine._torque is True and r.device.torque is True and r.s0.latched


def _fault_after_release_with_torque_raising(r, error):
    """A let-go reading that jumps (``TeleopRefused``) after release; the fault's torque on (the third write)
    raises ``error``."""
    real = getattr(r.device, TORQUE)
    calls = []

    def torque(on):
        calls.append(on)
        if len(calls) == 3:
            raise error
        return real(on)

    setattr(r.device, TORQUE, torque)
    _bad_after_release({"values": lambda o: (o.values[0] + 0.5, *o.values[1:])})(r)
    return calls


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), Terminated(15)])
def test_an_interrupt_in_the_fault_torque_write_still_holds_records_and_ends_the_take(tmp_path, monkeypatch,
                                                                                    interrupt):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    holds = []
    real_hold = r.s0.hold
    r.s0.hold = lambda why: (holds.append(why), real_hold(why))[1]
    calls = _fault_after_release_with_torque_raising(r, interrupt)
    with pytest.raises(type(interrupt)) as raised:  # CHI-1449: the interrupt is never swallowed
        r.run()
    assert isinstance(raised.value.__context__, TeleopRefused)  # the fault it landed in rides along
    assert calls == [True, False, True]
    assert any(h.startswith("takeover fault in correcting") for h in holds)  # System 0's hold still ran
    rd = r.read()
    fault = [e["data"] for e in events(rd, "takeover_transition") if e["data"]["to"] == "faulted"]
    assert [(f["error"], f["leader_torque"]) for f in fault] == [("TeleopRefused", "unknown")]
    assert len(events(rd, "takeover_end")) == 1 and not r.machine.unended
    assert r.s0.latched


def test_a_fault_torque_write_that_fails_latches_on_it_and_raises_the_fault(tmp_path, monkeypatch):
    """The fault's torque on fails: System 0 holds on that failure first, so its latch names the torque write; the
    takeover record names the fault, and the fault is what is raised."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    calls = _fault_after_release_with_torque_raising(r, OSError("leader bus gone mid write"))
    with pytest.raises(TeleopRefused) as e:
        r.run()
    assert e.value.reason == "jump"
    assert calls == [True, False, True]
    assert r.s0.latched and r.s0.latch.reason.startswith("leader torque failed: OSError")
    fault = [x["data"] for x in events(r.read(), "takeover_transition") if x["data"]["to"] == "faulted"]
    assert [(f["error"], f["leader_torque"]) for f in fault] == [("TeleopRefused", "unknown")]
    assert r.machine._torque is None


def test_a_slow_torque_on_at_the_handback_still_hands_back(tmp_path, monkeypatch):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=6.0, settings={"correct_s": 1.05})
    real = getattr(r.device, TORQUE)
    calls = []

    def torque(on):
        calls.append(on)
        out = real(on)
        if len(calls) == 3:
            r.clock.tick(0.1)  # the handback's torque on returns past correcting's bound: nothing of it is taken
        return out

    setattr(r.device, TORQUE, torque)
    assert r.run()[0].end_reason == "finished"
    assert calls == [True, False, True] and states(r.machine)[-1] == "autonomous"
    assert "timed_out" not in states(r.machine) and r.device.torque is True


def test_a_torque_write_that_fails_records_the_torque_unknown(tmp_path, monkeypatch):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=6.0)
    real = getattr(r.device, TORQUE)
    calls = []

    def torque(on):
        calls.append(on)
        if len(calls) >= 3:  # the handback's torque on fails part way (some servos may be on), and so does the retry
            raise OSError("leader bus gone mid write")
        return real(on)

    setattr(r.device, TORQUE, torque)
    with pytest.raises(OSError):
        r.run()
    assert calls == [True, False, True, True] and r.s0.latched  # tried once more at the fault, on a latched System 0
    fault = [e["data"] for e in events(r.read(), "takeover_transition") if e["data"]["to"] == "faulted"]
    assert [f["leader_torque"] for f in fault] == ["unknown"]
    assert r.machine._torque is None


def test_a_torque_write_that_fails_at_the_takeover_start_faults_from_sync_and_ends_the_take(tmp_path):
    """Torque goes on before the sync record; a write that fails there still enters sync (torque unknown) before it
    raises, so the take faults from sync, as every take starts, never from the state it was asked in. The take
    still ends in the file."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    calls = []

    def torque(on):
        calls.append(on)
        raise OSError("leader bus gone")

    setattr(r.device, TORQUE, torque)
    with pytest.raises(OSError):
        r.run()
    assert calls == [True, True] and r.s0.latched  # tried once more at the fault, on a latched System 0
    rd = r.read()
    moves = [(d["from"], d["to"], d["leader_torque"]) for d in (e["data"] for e in events(rd, "takeover_transition"))]
    assert moves == [("autonomous", "sync", "unknown"), ("sync", "faulted", "unknown")]
    assert r.s0.latch.reason.startswith("leader torque failed: OSError")
    assert len(events(rd, "takeover_start")) == len(events(rd, "takeover_end")) == 1 and not r.machine.unended


def test_an_episode_that_ends_while_the_person_drives_turns_leader_torque_back_on(tmp_path, monkeypatch):
    """The episode's time runs out while the person drives: System 0 is stopped by then, and still takes torque on
    (ADR 0022). The ended record names it."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=3.0)
    seen = watch_torque(r, monkeypatch)
    assert r.run()[0].end_reason == "finished"
    assert r.machine.state == "correcting"
    ended = [d["data"] for d in events(r.read(), "takeover_transition") if d["data"]["to"] == "ended"]
    assert [d["leader_torque"] for d in ended] == [word(r.device.torque)] == ["on"]
    assert seen["writes"] == [True, False, True] and not r.s0.armed and not r.s0.latched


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
