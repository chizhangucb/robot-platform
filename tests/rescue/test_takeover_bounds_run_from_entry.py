"""Every takeover state's bound runs from entering it, and nothing resets it: sync and its cue are one bound from the
takeover start, so a match, a cue or a drift back to sync never extends it, and a match, a release or a policy row
that comes past a bound is not taken. Past a bound: System 0 held, the timeout named, no release, no follower move."""

import numpy as np
import pytest
from takeover_kit import ScriptedOperator, events, rig, ticks

from rplat.rescue.takeover import TakeoverTimeout


def moved_after(rows, t_ns):
    """The largest follower move between two ticks next to each other from ``t_ns`` on."""
    after = [x for x in rows if x["t"] >= t_ns and x["applied"]]
    return max(
        (float(np.abs(np.asarray(b["applied"]) - np.asarray(a["applied"])).max()) for a, b in zip(after, after[1:])),
        default=0.0,
    )


def held_and_named(r, state, limit_s):
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    assert e.value.state == state and e.value.limit_s == pytest.approx(limit_s)
    assert r.s0.latched
    rd = r.read()
    last = events(rd, "takeover_transition")[-1]["data"]
    assert last["to"] == "timed_out" and last["from"] == state
    assert "blend_in" not in [x["to"] for x in r.machine.log]  # never released
    assert [x["data"]["reason"] for x in events(rd, "episode_end")] == ["aborted"]
    return e.value, rd


def test_a_match_that_comes_past_the_sync_bound_is_not_taken(tmp_path):
    """Codex probe 1: sync_s 0.39, the hand matches at 0.4 s."""
    r = rig(
        tmp_path,
        device="hand",
        leader_drive=False,
        operator=ScriptedOperator(0.5, 0.5),
        episode_s=5.0,
        settings={"sync_s": 0.39},
    )
    real = r.device.read

    def read():
        m = r.machine
        if m.state == "sync" and m._held is not None:
            age = (r.clock.mono_ns() + r.clock.offset_ns - m._sync_t0) / 1e9
            r.device.pose = m._held[m._idx] + (0.01 if age >= 0.4 else 0.3)
            r.device.goal = None
        return real()

    r.device.read = read
    e, rd = held_and_named(r, "sync", 0.39)
    assert "cued" not in [x["to"] for x in r.machine.log]
    assert "follower/" in e.detail and " off" in e.detail  # what was missing, from the last tick


def test_a_leader_that_matches_then_drifts_cannot_extend_sync_and_the_cue(tmp_path):
    """Codex probe 2: with sync_s 5 the hand matches on every sync tick and drifts 0.10 rad on every cue tick for six
    seconds, then settles. Sync and its cue share one bound from the takeover start (5 s plus the 1 s release), so the
    takeover times out at that bound, never releases and never moves the follower."""
    r = rig(tmp_path, device="hand", leader_drive=False, operator=ScriptedOperator(0.5, 0.5), episode_s=11.0)
    real = r.device.read

    def read():
        m = r.machine
        if m._held is not None and m.state in ("sync", "cued"):
            age = (r.clock.mono_ns() + r.clock.offset_ns - m._sync_t0) / 1e9
            r.device.pose = m._held[m._idx] + (0.10 if m.state == "cued" and age < 6 else 0.01)
            r.device.goal = None
        return real()

    r.device.read = read
    with pytest.raises(TakeoverTimeout) as ei:
        r.run()
    e = ei.value
    s = r.machine.settings
    assert (e.state, e.limit_s) in (("sync", s.sync_s), ("cued", s.sync_s + s.release_s))
    assert r.s0.latched
    log = r.machine.log
    syncs = [x for x in log if x["to"] == "sync"]
    assert len(syncs) > 2  # it went back and forth
    out = next(x for x in log if x["to"] == "timed_out")
    assert (out["t_ns"] - syncs[0]["t_ns"]) / 1e9 <= s.sync_s + s.release_s + 0.05
    assert "blend_in" not in [x["to"] for x in log]
    rows = ticks(r.read())
    assert moved_after(rows, syncs[0]["t_ns"]) == 0.0  # the follower held from the takeover start to the end


def test_a_drift_back_to_sync_keeps_the_sync_clock(tmp_path):
    """Matched at once, drifts out in the cue at 4.9 s, matches again at once: that match is past sync_s from the
    takeover start, so it is not taken."""
    r = rig(
        tmp_path,
        device="hand",
        leader_drive=False,
        operator=ScriptedOperator(0.5, 0.5),
        episode_s=9.0,
        settings={"sync_s": 2.0, "release_s": 3.0},
    )
    real = r.device.read

    def read():
        m = r.machine
        if m._held is not None and m.state in ("sync", "cued"):
            age = (r.clock.mono_ns() + r.clock.offset_ns - m._sync_t0) / 1e9
            r.device.pose = m._held[m._idx] + (0.3 if m.state == "cued" and 2.5 <= age < 2.6 else 0.01)
            r.device.goal = None
        return real()

    r.device.read = read
    e, _ = held_and_named(r, "sync", 2.0)
    assert [x["to"] for x in r.machine.log][:3] == ["sync", "cued", "sync"]


def test_a_policy_row_that_comes_past_the_wait_bound_is_not_taken(tmp_path):
    """The first call after the handback's reset answers 0.09 s later: its row is first there 0.12 s after entering
    wait_policy (sim time, 50 Hz), the first tick past a 0.11 s bound. It is not blended into."""
    slow = {"on": False}
    r = rig(
        tmp_path,
        operator=ScriptedOperator(0.5, 0.5),
        episode_s=8.0,
        settings={"policy_s": 0.11},
        sim_latency_s=lambda i: 0.09 if slow["on"] else 0.0,
    )
    real = r.machine._go

    def go(to, t, why, **kw):
        slow["on"] = slow["on"] or to == "wait_policy"
        return real(to, t, why, **kw)

    r.machine._go = go
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    assert e.value.state == "wait_policy" and e.value.limit_s == 0.11
    assert "blend_out" not in [x["to"] for x in r.machine.log]
    assert r.s0.latched
    out = next(x for x in r.machine.log if x["to"] == "timed_out")
    entered = next(x for x in r.machine.log if x["to"] == "wait_policy")
    assert (out["t_ns"] - entered["t_ns"]) / 1e9 == pytest.approx(0.12)  # the tick the row came back on


# ---------------------------------------------------------------- B04 round 2, F2: the bound again after leader I/O


TORQUE = "torque_leader"  # the leader's torque write, named as a string: only System 0 calls it (tests/rules)


def now_ns(r):
    return r.clock.mono_ns() + r.clock.offset_ns


def test_a_match_read_that_returns_past_the_sync_bound_is_not_taken(tmp_path):
    """Codex probe: sync_s 0.39; the read that starts at 0.38 s returns at 0.42 s with a match. The bound is checked
    again on a fresh clock after the read, so the match is not taken: held, named, no cue, no release."""
    r = rig(
        tmp_path,
        device="hand",
        leader_drive=False,
        operator=ScriptedOperator(0.5, 0.5),
        episode_s=5.0,
        settings={"sync_s": 0.39},
    )
    real = r.device.read
    late = []

    def read():
        m = r.machine
        if m.state == "sync" and m._held is not None:
            age = (now_ns(r) - m._sync_t0) / 1e9
            if age >= 0.38 and not late:
                r.clock.tick(0.04)  # the read takes 40 ms
                late.append(m._prev_t)
            r.device.pose = m._held[m._idx] + (0.01 if late else 0.3)
            r.device.goal = None
        return real()

    r.device.read = read
    e, _ = held_and_named(r, "sync", 0.39)
    assert late and "cued" not in [x["to"] for x in r.machine.log]
    assert "returned" in e.detail and "past the bound" in e.detail
    assert next(x for x in r.machine.log if x["to"] == "timed_out")["t_ns"] == late[0]  # on the read's own tick


def test_a_cue_read_that_returns_past_the_cue_bound_never_releases(tmp_path):
    """sync_s 0.39, release_s 0.2: the hand matches at 0.36 s, so the release tick is at 0.56 s, inside the 0.59 s
    bound. That tick's read returns at 0.60 s: past the bound, so the leader is not released and nothing blends."""
    r = rig(
        tmp_path,
        device="hand",
        leader_drive=False,
        operator=ScriptedOperator(0.5, 0.5),
        episode_s=5.0,
        settings={"sync_s": 0.39, "release_s": 0.2},
    )
    real = r.device.read
    late = []

    def read():
        m = r.machine
        if m._held is not None and m.state in ("sync", "cued"):
            age = (now_ns(r) - m._sync_t0) / 1e9
            if m.state == "cued" and (now_ns(r) - m._t_state) / 1e9 >= 0.2 - 1e-9 and not late:
                r.clock.tick(0.04)
                late.append(m._prev_t)
            r.device.pose = m._held[m._idx] + (0.01 if age >= 0.36 - 1e-9 else 0.3)
            r.device.goal = None
        return real()

    r.device.read = read
    e, _ = held_and_named(r, "cued", 0.59)
    assert late and [x["to"] for x in r.machine.log][:2] == ["sync", "cued"]
    assert "past the bound" in e.detail


def test_a_torque_off_that_returns_past_the_cue_bound_never_blends(tmp_path):
    """Leader drive on: the release's torque-off returns past the cue bound. The follower never blends to it: held,
    named, and the leader's torque back on before the hold (the record says so). A first run finds when the sim
    leader matches; the second sets sync_s 30 ms past that, so the release tick is 30 ms inside the bound and the
    torque-off takes 40 ms."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = rig(tmp_path / "a", operator=ScriptedOperator(0.5, 0.5), episode_s=12.0)
    first.run()
    waited = next(x for x in first.machine.log if x["to"] == "cued")["waited_s"]
    r = rig(
        tmp_path / "b",
        operator=ScriptedOperator(0.5, 0.5),
        episode_s=12.0,
        settings={"sync_s": round(waited + 0.03, 6)},
    )
    real = getattr(r.device, TORQUE)
    late = []

    def torque(on):
        out = real(on)
        if not on and r.machine.state == "cued":
            r.clock.tick(0.04)
            late.append(r.machine._prev_t)
        return out

    setattr(r.device, TORQUE, torque)
    s = r.machine.settings
    _, rd = held_and_named(r, "cued", s.sync_s + s.release_s)
    assert late
    assert events(rd, "takeover_transition")[-1]["data"]["leader_torque"] == "on" and r.device.torque is True


def test_a_correcting_read_that_returns_past_the_bound_is_not_driven(tmp_path):
    """correct_s 0.3: the read that starts just inside the bound returns past it. Its values never drive the
    follower: the timeout is on that read's own tick."""
    r = rig(
        tmp_path,
        device="hand",
        leader_drive=False,
        operator=ScriptedOperator(0.5, 5.0),
        episode_s=8.0,
        settings={"correct_s": 0.3},
    )
    real = r.device.read
    late = []

    def read():
        m = r.machine
        if m._held is not None:
            if m.state in ("sync", "cued"):
                r.device.pose = m._held[m._idx] + 0.01
                r.device.goal = None
            elif m.state in ("blend_in", "takeover_start"):
                r.device.goal = m._held[m._idx] + 0.2
            elif m.state == "correcting" and (now_ns(r) - m._t_state) / 1e9 >= 0.28 - 1e-9 and not late:
                r.clock.tick(0.04)
                late.append(m._prev_t)
        return real()

    r.device.read = read
    with pytest.raises(TakeoverTimeout) as e:
        r.run()
    assert e.value.state == "correcting" and r.s0.latched and late
    assert "past the bound" in e.value.detail
    assert next(x for x in r.machine.log if x["to"] == "timed_out")["t_ns"] == late[0]
