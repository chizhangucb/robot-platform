"""A07 round 7 review: the stop path with more than one episode or System 0 in a process.

1. An episode that ended thawed and collected the whole heap while another was still armed. A full collection holds
   the interpreter lock, so the stop thread could not latch until it ended (64.7 ms at load 4.4). Freezing, thawing
   and collecting are now counted across threads, and the thaw and collection run only when no System 0 in the
   process is armed (and none can arm until they are done).
2. An episode off the main thread armed with no stop handler: ``watching()`` cannot put one in place there, so a
   process-directed SIGINT latched nothing and arm writes went on. Now it arms only while a main thread scope has the
   handler in place with the stop thread taking the signals, and holds at its next tick if that scope ends.
3. With an older inactive System 0 sharing the station latch, its stop hook ran first and recorded its own empty
   write state: the stop event said ``write_in_flight: null`` while a write followed the latch. Now each System 0's
   event names its own write in flight, read for every System 0 at the latch, whichever one set it.

Each test failed on bd89427 unless its docstring says it is a guard.
"""
import gc
import os
import signal
import sys
import threading
import time

import numpy as np
import pytest
import test_collect_review_round6 as round6
from collect_kit import LATCH_MS, teleop_rig

from rplat import slots, stop_signals
from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.teleop.sim_leader import SimLeader
from rplat.safety import SafetyLimits, System0, reset_stations
from rplat.schema import InitialCondition, new_id
from rplat.station import loop as loop_mod

IC = InitialCondition(seed=0, arm_start={"follower": list(HOME)})


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def term_noted():
    got = []
    old = signal.signal(signal.SIGTERM, lambda s, f: got.append(s))
    yield got
    signal.signal(signal.SIGTERM, old)


def _rig(tmp_path, name, episode_s=0.2):
    (tmp_path / name).mkdir()
    return teleop_rig(tmp_path / name, SimLeader(waypoints=[(0.2,) * 6]), episode_s=episode_s)


def _close(*rigs):
    for rig in rigs:
        rig.loop.close()
        rig.writer.close()
        rig.driver.device.disconnect()
        rig.robot.disconnect()


def _run(rig, box, key):
    try:
        rig.loop.run_episode(IC)
        box[key] = "returned"
    except BaseException as e:  # noqa: BLE001
        box[key] = type(e).__name__
        box[key + "_msg"] = str(e)


WRITE = "act"  # System 0's own arm write, spied on by name as rounds 2 and 6 do, never a write of ours


def _on_write(robot, before):
    """Run ``before()`` at the start of each of System 0's arm writes to ``robot``."""
    original = getattr(robot, WRITE)

    def spy(q):
        before()
        return original(q)

    setattr(robot, WRITE, spy)


def _spy_heap(monkeypatch, *rigs):
    """Every thaw and collection the control loop runs: (which, any of ``rigs`` armed, thread name)."""
    calls = []
    real = {"collect": gc.collect, "unfreeze": gc.unfreeze}

    def spy(name):
        def fn(*a, **k):
            if sys._getframe(1).f_globals.get("__name__") == "rplat.station.loop":
                calls.append((name, any(r.s0.armed for r in rigs), threading.current_thread().name))
            return real[name](*a, **k)
        return fn

    monkeypatch.setattr(gc, "collect", spy("collect"))
    monkeypatch.setattr(gc, "unfreeze", spy("unfreeze"))
    return calls


# ---------------------------------------------------------------- 1. no heap walk while anything is armed


def test_an_episode_that_ends_while_another_is_armed_never_thaws_or_collects_the_heap(tmp_path, monkeypatch):
    """Codex's and Grok's overlap: a short episode on another thread starts and ends while a long one on the main
    thread is armed (held inside one of its arm writes). Its end must leave the heap frozen; the long one, ending
    last with nothing armed, thaws and collects."""
    long, short = _rig(tmp_path, "long"), _rig(tmp_path, "short")
    calls = _spy_heap(monkeypatch, long, short)
    box = {}

    def before():
        if long.s0.armed and "short" not in box:
            box["short"] = "started"
            th = threading.Thread(target=_run, args=(short, box, "short"), name="short-episode")
            th.start()
            th.join(60)

    _on_write(long.robot, before)
    try:
        _run(long, box, "long")
    finally:
        monkeypatch.undo()
        _close(long, short)
    assert box["short"] == "returned" and box["long"] == "returned", box
    assert [c for c in calls if c[1]] == [], f"the heap was thawed or walked while an episode was armed: {calls}"
    assert ("unfreeze", False, "MainThread") in calls and ("collect", False, "MainThread") in calls, calls
    assert getattr(loop_mod._FrozenHeap, "_users", 0) == 0


def test_the_last_episode_to_end_leaves_the_heap_frozen_while_any_system0_is_armed(tmp_path, monkeypatch):
    """No System 0 in the process may be armed during the walk, not only the episodes' own: one armed outside any
    episode keeps the heap frozen until a later episode ends with nothing armed."""
    first, second, other = _rig(tmp_path, "first"), _rig(tmp_path, "second"), _rig(tmp_path, "other")
    calls = _spy_heap(monkeypatch, first, second, other)
    box = {}
    try:
        other.s0.start()  # armed outside any episode
        _run(first, box, "first")
        frozen_while_armed = gc.get_freeze_count()
        thawed_while_armed = list(calls)
        other.s0.stop()
        _run(second, box, "second")
    finally:
        monkeypatch.undo()
        other.s0.stop()
        _close(first, second, other)
        gc.unfreeze()
    assert box == {"first": "returned", "second": "returned"}, box
    assert thawed_while_armed == [], thawed_while_armed
    assert frozen_while_armed > 1000
    assert ("collect", False, "MainThread") in calls  # the next episode, ending with nothing armed, collected


def test_a_stop_signal_while_an_episode_counts_itself_out_latches_and_leaves_the_count_right(tmp_path, monkeypatch):
    """Guard (the count is new): a stop signal whose handler runs while the episode takes itself off the heap count
    (``_FrozenHeap.__exit__``, inside the episode's scope) latches at once; its interrupt waits for the scope's end
    (``stop_signals.wait_in``), so the count is put back and the end collection still runs."""
    rig = _rig(tmp_path, "r")
    real_lock = loop_mod._FrozenHeap._lock
    exit_code = loop_mod._FrozenHeap.__exit__.__code__
    hit = []

    class Lock:
        def __enter__(self):
            if sys._getframe(1).f_code is exit_code and not hit:
                hit.append(True)
                os.kill(os.getpid(), signal.SIGINT)
                end = time.monotonic() + 1.0
                while not rig.s0.latched and time.monotonic() < end:
                    pass
                for _ in range(100_000):  # bytecodes: the main thread's handler runs here, inside the exit
                    pass
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

    monkeypatch.setattr(loop_mod._FrozenHeap, "_lock", Lock())
    calls = _spy_heap(monkeypatch, rig)
    box = {}
    try:
        _run(rig, box, "r")
    finally:
        monkeypatch.undo()
        _close(rig)
    assert hit and rig.s0.latched
    assert box["r"] == "KeyboardInterrupt", box  # raised once the scope ended, not inside the count
    assert loop_mod._FrozenHeap._users == 0
    assert ("collect", False, "MainThread") in calls  # the end collection ran all the same
    assert not stop_signals._st.installed


# ---------------------------------------------------------------- 2. off the main thread: a stop path or no arming


def test_an_episode_off_the_main_thread_with_no_stop_handler_never_arms(tmp_path):
    """Grok's OFF_MAIN probe: a process-directed SIGINT never latched an episode on another thread, and its arm writes
    went on (1 to 51 at load 3.4). With no scope open on the main thread it now refuses before System 0 starts."""
    rig = _rig(tmp_path, "off")
    acts = []
    _on_write(rig.robot, lambda: acts.append(rig.s0.armed))
    box = {}
    try:
        th = threading.Thread(target=_run, args=(rig, box, "off"), name="episode")
        th.start()
        th.join(60)
    finally:
        _close(rig)
    assert box["off"] == "NoStopPath", box
    assert "main thread" in box["off_msg"]
    assert acts == [] and rig.s0.arm_writes == 0
    assert not any(e["type"] == "motion_started" for e in rig.s0.events)
    assert not rig.s0.latched  # nothing armed, nothing to hold


def test_an_episode_off_the_main_thread_holds_when_the_main_threads_scope_ends(tmp_path):
    """Armed under a main thread scope, then the scope ends mid-episode: the stop path is gone, so it holds at its
    next tick. The one write in flight as the scope ended is the last."""
    rig = _rig(tmp_path, "off", episode_s=1.0)
    armed, ended = threading.Event(), threading.Event()
    seen = {}

    def before():
        if rig.s0.armed and not armed.is_set():
            armed.set()
            assert ended.wait(30)
            seen["writes"] = rig.s0.arm_writes

    _on_write(rig.robot, before)
    box = {}
    try:
        with stop_signals.watching():
            th = threading.Thread(target=_run, args=(rig, box, "off"), name="episode")
            th.start()
            assert armed.wait(30)
        ended.set()
        th.join(60)
    finally:
        ended.set()
        _close(rig)
    assert box["off"] == "NoStopPath", box
    assert rig.s0.latched and not rig.s0.armed  # held
    assert rig.s0.arm_writes == seen["writes"], "an arm write after the stop path was gone"


def test_an_episode_off_the_main_thread_under_a_main_scope_latches_a_stop_signal_at_once(tmp_path):
    """Guard (the rule's allowed case): with the main thread's scope open, a process-directed SIGINT while the
    episode thread is stuck in an arm write latches its System 0 within the bound, and no write follows."""
    rig = _rig(tmp_path, "off", episode_s=1.0)
    stuck, release = threading.Event(), threading.Event()
    seen = {}

    def before():
        if rig.s0.armed and not stuck.is_set():
            seen["writes"] = rig.s0.arm_writes
            stuck.set()
            release.wait(30)

    _on_write(rig.robot, before)
    box = {}
    try:
        with stop_signals.watching():
            th = threading.Thread(target=_run, args=(rig, box, "off"), name="episode")
            th.start()
            assert stuck.wait(30)
            assert stop_signals.stop_path() is None
            t_kill = time.monotonic_ns()
            try:
                os.kill(os.getpid(), signal.SIGINT)
                end = time.monotonic() + 1.0
                while not rig.s0.latched and time.monotonic() < end:
                    pass
            except KeyboardInterrupt:
                seen["main"] = "KeyboardInterrupt"
            release.set()
            th.join(60)
    except KeyboardInterrupt:
        seen["main"] = "KeyboardInterrupt"
    finally:
        release.set()
        _close(rig)
    sets = [e for e in rig.s0.events if e["type"] == "stop_latch_set"]
    assert sets, "the latch was never set"
    ms = (sets[0]["t_ns"] - t_kill) / 1e6
    print(f"\nSIGINT to an episode off the main thread, load average {os.getloadavg()[0]:.2f}: latch after {ms:.3f} ms")
    assert ms < LATCH_MS
    assert box["off"] == "Stopped", box
    assert rig.s0.arm_writes == seen["writes"]  # the stuck write was counted before its call; none after
    assert seen.get("main") == "KeyboardInterrupt"  # the signal's own effect, on the main thread


# ---------------------------------------------------------------- 3. the armed System 0's write in flight


def _rig_with_an_older_system0(*args, **kwargs):
    """Codex's probe: the rig's System 0 kept alive but inactive, and a newer one sharing its station latch runs the
    episode. The older one's stop hook runs first (registered first)."""
    rig = teleop_rig(*args, **kwargs)
    older = rig.s0
    older._user_event = lambda e: None
    active = System0(rig.robot, older.limits, station_id=older.station_id, workspace_id=older.workspace_id,
                     session_id=older.session_id, clock_ns=rig.clock.mono_ns, on_event=rig.loop.on_system0_event)
    rig.older = older
    rig.s0 = rig.loop.s0 = active
    return rig


@pytest.mark.parametrize("line,in_flight", [(round6.ACT, "out"), (round6.GATE, "refused")],
                         ids=["past_the_final_gate", "at_the_final_gate"])
def test_an_inactive_system0_at_the_station_never_masks_the_armed_ones_write_in_flight(tmp_path, monkeypatch,
                                                                                       term_noted, line, in_flight):
    monkeypatch.setattr(round6, "teleop_rig", _rig_with_an_older_system0)
    s = round6._toctou(tmp_path, signal.SIGTERM, line)
    assert s["acts_after_latch"] == (1 if in_flight == "out" else 0)
    # a write its gate refused is not in flight (round 8: the write decides)
    flight = {"arm_write": s["writes_at_latch"], "step": s["step"]} if in_flight == "out" else None
    assert s["events"] == [{"reason": "operator stop: SIGTERM", "by": "signal", "write_in_flight": flight}]


def _fake_s0(station_id):
    r = slots.create("robot", "fake", clock=time.monotonic)
    r.connect()
    s0 = System0(r, SafetyLimits.from_equipment(r.equipment(), watchdog_s=2.0, max_step=10.0), station_id=station_id)
    return s0, r


@pytest.mark.parametrize("by", ["signal", "hold"])
def test_with_several_system0s_armed_each_records_its_own_write_in_flight(by):
    """Two System 0s at one station armed, each inside an arm write on its own thread (``a`` on its 3rd, ``b`` on its
    1st), and an older inactive one there too, which sets the latch: by its stop hook, or by a hold. Each armed one's
    event names its own write; the inactive one's names none."""
    sta = new_id("sta")
    older, _ = _fake_s0(sta)
    (a, ra), (b, rb) = _fake_s0(sta), _fake_s0(sta)
    a.start()
    b.start()
    for _ in range(2):
        a.command(np.asarray(ra.observe().joints))
    inside = {a: threading.Event(), b: threading.Event()}
    go = threading.Event()

    _on_write(ra, lambda: (inside[a].set(), go.wait(30)))
    _on_write(rb, lambda: (inside[b].set(), go.wait(30)))
    errs = []

    def write(s0, r):
        try:
            s0.command(np.asarray(r.observe().joints))
        except BaseException as e:  # noqa: BLE001
            errs.append(type(e).__name__)

    ts = [threading.Thread(target=write, args=(s0, r)) for s0, r in ((a, ra), (b, rb))]
    try:
        for t in ts:
            t.start()
        assert inside[a].wait(30) and inside[b].wait(30)
        if by == "signal":
            tell = older._stop_signal("SIGTERM")
            assert tell is not None
            tell()
        else:
            older.hold("an older System 0 at the station held")
    finally:
        go.set()
        for t in ts:
            t.join(30)
        for s0 in (older, a, b):
            s0.stop()

    def flight(s0):
        sets = [e for e in s0.events if e["type"] == "stop_latch_set"]
        assert len(sets) == 1
        return sets[0]["write_in_flight"]

    assert flight(a) == {"arm_write": 3}
    assert flight(b) == {"arm_write": 1}
    assert flight(older) is None
    assert all("_system0_writes_in_flight" not in e and "_trip" not in e for s0 in (older, a, b) for e in s0.events)
