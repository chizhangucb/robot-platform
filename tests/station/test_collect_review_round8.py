"""A07 round 8 review: two rules, each enforced in one place.

R1. A stop path lives as long as anything that relies on it is armed. An episode off the main thread armed under the
    main thread's scope; when that scope ended, nothing latched it, and it went on until its next tick checked the
    path: one moving arm write (Codex), or a scene reset that teleported the arm (Grok), with no stop path. Now each
    time the handler is put in place it gets a number, a System 0 arming under it keeps that number, and the scope's
    end latches every System 0 armed under it before any handler goes back; one arming as the scope ends sees it
    gone and latches itself. Nothing relies on a per-tick check.
R2. The write path records its own write in flight. The stop event read every System 0's write state from a shared
    ``WeakSet`` on the stop thread: a System 0 made meanwhile raised "Set changed size during iteration" (swallowed,
    the event had no ``write_in_flight``, the file was marked complete), and a write that ended before the walk read
    as none. Now each arm write passes its final latch gate and marks itself open in one locked step, and lists
    itself as it ends if the latch was set meanwhile; each System 0 names its own write from that. The stop path
    iterates nothing that can raise or miss an entry, and a stop event the file cannot hold as it was is a recording
    problem.

Each test failed on ad88c2f unless its docstring says it is a guard.
"""
import dis
import sys
import threading
import time
import weakref

import numpy as np
import pytest
import test_collect_review_round6 as round6
import test_collect_review_round7 as round7

from rplat import stop_signals
from rplat.adapters.robot.sim6 import HOME
from rplat.data.session import SessionReader
from rplat.safety import StopLatched, System0, reset_stations
from rplat.safety import system0 as s0_mod
from rplat.safety.latch import StopLatch
from rplat.schema import InitialCondition, new_id

IC = InitialCondition(seed=0, arm_start={"follower": list(HOME)})
MOVED = InitialCondition(seed=0, arm_start={"follower": [0.3, 0.0, 1.4, 0.3, 0.0, 0.0]})


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def _off_main(rig, ic=IC):
    box = {}

    def run():
        try:
            rig.loop.run_episode(ic)
            box["off"] = "returned"
        except BaseException as e:  # noqa: BLE001
            box["off"] = type(e).__name__
            box["off_msg"] = str(e)

    return box, threading.Thread(target=run, name="episode")


def _spy_put_back(monkeypatch, rig, seen):
    """Whether ``rig``'s System 0 was latched at the moment the scope started putting the handlers back."""
    real = stop_signals._put_back

    def put_back(old):
        seen.setdefault("latched_at_put_back", rig.s0.latched)
        return real(old)

    monkeypatch.setattr(stop_signals, "_put_back", put_back)


# ---------------------------------------------------------------- R1. the scope ends only after its System 0s latch


@pytest.mark.parametrize("where", ["between_ticks", "inside_an_arm_write"])
def test_the_main_scope_ending_latches_an_off_main_episode_before_its_handler_goes_back(tmp_path, monkeypatch, where):
    """Codex's probe: the episode thread waits past its tick's stop path check (in the tick guard), or inside an arm
    write with System 0's lock held; the main thread's scope ends. Its System 0 is latched before the handlers go
    back, and no arm write follows. Inside a write, that write is named in flight."""
    rig = round7._rig(tmp_path, "off", episode_s=1.0)
    waiting, release = threading.Event(), threading.Event()
    seen = {}

    def wait_here():
        if rig.s0.armed and not waiting.is_set():
            seen["writes"] = rig.s0.arm_writes
            waiting.set()
            assert release.wait(30)

    if where == "between_ticks":
        guard = rig.loop._tick_guard
        rig.loop._tick_guard = lambda now: (wait_here(), guard(now))
    else:
        round7._on_write(rig.robot, wait_here)
    _spy_put_back(monkeypatch, rig, seen)
    box, th = _off_main(rig)
    try:
        with stop_signals.watching():
            th.start()
            assert waiting.wait(30)
        seen["latched_after_scope"] = rig.s0.latched
        release.set()
        th.join(60)
    finally:
        release.set()
        monkeypatch.undo()
        round7._close(rig)
    assert seen["latched_at_put_back"] is True, "the handler went back with an armed System 0 unlatched"
    assert seen["latched_after_scope"] is True
    assert rig.s0.arm_writes == seen["writes"], "an arm write after the stop scope ended"
    assert box["off"] in ("Stopped", "NoStopPath"), box
    sets = [e for e in rig.s0.events if e["type"] == "stop_latch_set"]
    assert [e["by"] for e in sets] == ["stop_scope"]
    flight = {"arm_write": seen["writes"]} if where == "inside_an_arm_write" else None
    assert sets[0]["write_in_flight"] == flight


def test_a_scene_reset_after_the_main_scope_ended_never_moves_the_arm(tmp_path):
    """Grok's probe: the episode thread is at its scene reset (armed, a teleport to the initial condition) when the
    main thread's scope ends. The reset is refused: the arm stays where it was."""
    rig = round7._rig(tmp_path, "off", episode_s=1.0)
    entered, release = threading.Event(), threading.Event()
    seen = {}
    real_reset = rig.s0.scene_reset

    def scene_reset(ic=None):
        seen["q_before"] = list(rig.robot.observe().joints)
        entered.set()
        assert release.wait(30)
        return real_reset(ic)

    rig.s0.scene_reset = scene_reset
    box, th = _off_main(rig, MOVED)
    try:
        with stop_signals.watching():
            th.start()
            assert entered.wait(30)
        seen["latched_after_scope"] = rig.s0.latched
        release.set()
        th.join(60)
        seen["q_after"] = list(rig.robot.observe().joints)
    finally:
        release.set()
        round7._close(rig)
    assert seen["latched_after_scope"] is True
    assert rig.robot.resets == [], "the scene reset moved the arm with no stop path"
    assert seen["q_after"] == seen["q_before"]
    assert box["off"] == "Stopped", box


@pytest.mark.parametrize("pause", ["self._armed = True", "self._watchdog.arm(now)"],
                         ids=["before_it_is_armed", "after_it_is_armed"])
def test_a_system0_arming_as_its_scope_ends_is_latched(pause):
    """The check then act inside ``start``: a System 0 on another thread arming under the main thread's scope is paused
    just before it marks itself armed (it has read the handler's number) or just after; the scope ends meanwhile.
    Either the scope's end latches it or it latches itself: never armed and unlatched."""
    s0, robot = round7._fake_s0(new_id("sta"))
    line = round6._line_of(System0.start, pause)
    at, go = threading.Event(), threading.Event()
    out = {}

    def trace(frame, event, arg):
        if frame.f_code is not System0.start.__code__:
            return None

        def local(frame, event, arg):
            if event == "line" and frame.f_lineno == line and not at.is_set():
                at.set()
                go.wait(30)
            return local
        return local

    def arm():
        sys.settrace(trace)
        try:
            s0.start()
            out["start"] = "returned"
        except BaseException as e:  # noqa: BLE001
            out["start"] = type(e).__name__
        finally:
            sys.settrace(None)

    th = threading.Thread(target=arm)
    try:
        with stop_signals.watching():
            th.start()
            assert at.wait(30)
        go.set()
        th.join(30)
    finally:
        go.set()
        s0.stop()
    assert s0.latched, "armed under a scope that ended, and not latched"
    assert out["start"] == "StopLatched" and not s0.armed


def test_an_off_main_episode_whose_scope_ends_before_it_arms_holds_before_any_write(tmp_path):
    """The loop's check then act: the scope ends between the episode's stop path check and System 0's start. System 0
    arms with no handler in place; the episode holds before its first write (the scene reset)."""
    rig = round7._rig(tmp_path, "off", episode_s=1.0)
    at, go = threading.Event(), threading.Event()
    real_start = rig.s0.start

    def start(token=None):
        at.set()
        assert go.wait(30)
        return real_start(token)

    rig.s0.start = start
    box, th = _off_main(rig, MOVED)
    try:
        with stop_signals.watching():
            th.start()
            assert at.wait(30)
        go.set()
        th.join(60)
    finally:
        go.set()
        round7._close(rig)
    assert box["off"] == "NoStopPath", box
    assert rig.robot.resets == [] and rig.s0.arm_writes == 0
    assert rig.s0.latched and not rig.s0.armed  # held


def test_a_scope_end_latches_with_the_session_writer_lock_held(tmp_path, monkeypatch):
    """Latch first on the scope's end: the episode thread is inside an arm write, and another thread holds the
    session file's lock. The scope's end latches System 0 before the handlers go back all the same; the stop event
    is written once the lock is free."""
    rig = round7._rig(tmp_path, "off", episode_s=1.0)
    waiting, release, held, free = (threading.Event() for _ in range(4))
    seen = {}

    def wait_here():
        if rig.s0.armed and not waiting.is_set():
            seen["writes"] = rig.s0.arm_writes
            waiting.set()
            assert release.wait(30)

    def hold_writer():
        with rig.loop.w._lock:
            held.set()
            free.wait(30)

    round7._on_write(rig.robot, wait_here)
    _spy_put_back(monkeypatch, rig, seen)
    box, th = _off_main(rig)
    holder = threading.Thread(target=hold_writer)
    timer = threading.Timer(0.3, free.set)
    try:
        with stop_signals.watching():
            th.start()
            assert waiting.wait(30)
            holder.start()
            assert held.wait(30)
            timer.start()
            t0 = time.monotonic_ns()
        seen["scope_ms"] = (time.monotonic_ns() - t0) / 1e6
        release.set()
        th.join(60)
    finally:
        release.set()
        free.set()
        timer.cancel()
        holder.join(30)
        monkeypatch.undo()
        round7._close(rig)
    assert seen["latched_at_put_back"] is True
    assert rig.s0.arm_writes == seen["writes"]
    events = [e["data"] for e in SessionReader(rig.path).events() if e["type"] == "stop_latch"]
    assert [e["by"] for e in events] == ["stop_scope"]


def test_a_system0_armed_with_no_handler_in_place_is_not_latched_by_a_later_scope():
    """Guard: a System 0 armed outside any scope never relied on one (``proof.py`` and ``sim_generator`` arm this
    way, CHI-1069), so a held block opened and closed meanwhile (a session write) latches nothing."""
    s0, robot = round7._fake_s0(new_id("sta"))
    s0.start()
    try:
        assert getattr(s0, "stop_scope", None) is None
        with stop_signals.held():
            pass
        with stop_signals.watching():
            pass
        assert not s0.latched and s0.armed
        s0.command(np.asarray(robot.observe().joints))
    finally:
        s0.stop()


def test_an_episode_on_the_main_thread_ends_its_scope_with_nothing_latched(tmp_path):
    """Guard: the normal case. An episode disarms inside its scope, so the scope's end latches nothing."""
    rig = round7._rig(tmp_path, "main")
    try:
        rig.loop.run_episode(IC)
    finally:
        round7._close(rig)
    assert not rig.s0.latched and not rig.s0.armed


# ---------------------------------------------------------------- R2. each write names itself


def _pause_trip_after_set(at, go):
    """A tracer that pauses ``StopLatch._trip`` right after it set the latch, before it builds its event."""
    line = round6._line_of(StopLatch._trip, 'e = {"type": "stop_latch_set"')  # past the claim, which is the set

    def trace(frame, event, arg):
        if frame.f_code is not StopLatch._trip.__code__:
            return None

        def local(frame, event, arg):
            if event == "line" and frame.f_lineno == line and not at.is_set():
                at.set()
                go.wait(30)
            return local
        return local
    return trace


def test_a_write_that_ends_before_the_stop_event_is_built_is_still_named():
    """Codex's probe: the stop thread sets the latch during an arm write, then is held up before it reads the write
    state; the write returns and clears its own state first. The write named itself as it ended."""
    s0, robot = round7._fake_s0(new_id("sta"))
    s0.start()
    s0.command(np.asarray(robot.observe().joints))  # write 1
    at, go = threading.Event(), threading.Event()
    out = {}

    def stop_thread():
        sys.settrace(_pause_trip_after_set(at, go))
        try:
            out["tell"] = s0._stop_signal("SIGTERM")
        finally:
            sys.settrace(None)

    th = threading.Thread(target=stop_thread, name="rplat-stop-signals-stand-in")

    def during_write():
        if not th.is_alive() and "started" not in out:
            out["started"] = True
            th.start()
            assert at.wait(30)  # the latch is set now, mid write

    round7._on_write(robot, during_write)
    try:
        s0.command(np.asarray(robot.observe().joints))  # write 2: the latch lands during it, it returns
    finally:
        go.set()
        th.join(30)
        s0.stop()
    assert s0.latched
    out["tell"]()
    sets = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert sets[0]["write_in_flight"] == {"arm_write": 2}


def _on_registry_walk(make):
    """A tracer that calls ``make()`` once, inside any walk over System 0's registry once it has taken its first
    entry (a ``WeakSet`` before round 8). Inside a tracer nothing is traced, so ``make`` runs plainly, mid walk."""
    weakset_iter = weakref.WeakSet.__iter__.__code__
    inside = round6._line_of(weakref.WeakSet.__iter__, "item = itemref()")
    done = []

    def trace(frame, event, arg):
        if frame.f_code is not weakset_iter or frame.f_locals.get("self") is not s0_mod._ALL:
            return None

        def local(frame, event, arg):
            if event == "line" and frame.f_lineno == inside and not done:
                done.append(make())
            return local
        return local
    return trace, done


def test_a_system0_made_during_a_stop_neither_breaks_the_event_nor_hides_the_write():
    """Codex's probe: a System 0 made on another thread while the stop walks the registry. The walk raised "Set
    changed size during iteration", swallowed into ``listener_errors``, and the event had no ``write_in_flight``."""
    s0, robot = round7._fake_s0(new_id("sta"))
    s0.start()
    made = []
    trace, _ = _on_registry_walk(lambda: made.append(round7._fake_s0(new_id("sta"))))
    out = {}

    def during_write():
        if "tell" not in out:
            sys.settrace(trace)
            try:
                out["tell"] = s0._stop_signal("SIGTERM")
            finally:
                sys.settrace(None)
            if not made:
                made.append(round7._fake_s0(new_id("sta")))  # made during the stop all the same

    round7._on_write(robot, during_write)
    try:
        s0.command(np.asarray(robot.observe().joints))
    finally:
        s0.stop()
    out["tell"]()
    assert s0.latch.listener_errors == []
    sets = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert sets[0]["write_in_flight"] == {"arm_write": 1}


def test_a_system0_made_during_the_armed_check_never_breaks_the_heap_cleanup():
    """The same walk in ``run_if_none_armed`` (an episode's end collection): a System 0 made meanwhile raised out of
    the episode's ``finally``."""
    trace, _ = _on_registry_walk(lambda: round7._fake_s0(new_id("sta")))
    ran = []
    sys.settrace(trace)
    try:
        assert s0_mod.run_if_none_armed(lambda: ran.append(True)) is True
    finally:
        sys.settrace(None)
    assert ran == [True]


def test_a_stop_hook_registered_while_another_registers_is_never_lost():
    """``on_stop_signal`` pruned its list and put it back: a hook added in between (another System 0 made on another
    thread) was dropped, and a stop signal never latched that System 0. Made here at the store itself."""
    made, busy = [], []
    code = stop_signals.on_stop_signal.__code__
    stores = {i.offset for i in dis.get_instructions(code) if i.opname in ("STORE_SLICE", "STORE_SUBSCR")}
    mon = sys.monitoring
    tool = next(t for t in range(6) if mon.get_tool(t) is None)

    def at(c, offset):  # right before the instruction runs
        if offset in stores and not busy:
            busy.append(True)
            made.append(round7._fake_s0(new_id("sta"))[0])

    first, _ = round7._fake_s0(new_id("sta"))
    mon.use_tool_id(tool, "round8")
    try:
        mon.register_callback(tool, mon.events.INSTRUCTION, at)
        mon.set_local_events(tool, code, mon.events.INSTRUCTION)
        second, _ = round7._fake_s0(new_id("sta"))
    finally:
        mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.INSTRUCTION, None)
        mon.free_tool_id(tool)
    if not made:
        made.append(round7._fake_s0(new_id("sta"))[0])  # made as the second registers, all the same
    hooks = stop_signals._hooks
    bound = [r() for r in (hooks.values() if isinstance(hooks, dict) else hooks)]
    owners = [getattr(b, "__self__", None) for b in bound]
    assert [any(o is s for o in owners) for s in (first, second, made[0])] == [True, True, True], \
        "a System 0 whose stop hook is gone: a stop signal would not latch it"


@pytest.mark.parametrize("fault", ["undecided", "not_recorded"])
def test_a_stop_event_the_file_cannot_hold_as_it_was_is_a_recording_problem(tmp_path, monkeypatch, fault):
    """Any failure to record a stop event is a recording problem, never swallowed: System 0 could not decide its
    write in flight (the event says so), or the loop could not write the event. Before, both were swallowed and the
    file was marked complete."""
    rig = round7._rig(tmp_path, "r")
    if fault == "undecided":
        def broken(trip):
            raise RuntimeError("injected")
        monkeypatch.setattr(rig.s0, "_flight_at", broken, raising=False)
    else:
        real = rig.loop.w.event

        def event(name, data, **kw):
            if name == "stop_latch":
                raise ValueError("injected")
            return real(name, data, **kw)
        rig.loop.w.event = event

    def during_write():
        if rig.s0.armed and not rig.s0.latched and rig.s0.arm_writes >= 3:
            rig.s0.latch.set("a stop button")

    round7._on_write(rig.robot, during_write)
    box = {}
    try:
        round7._run(rig, box, "r")
        rig.loop.close()
        whole = rig.loop.mark_whole()
    finally:
        rig.writer.close()
        rig.driver.device.disconnect()
        rig.robot.disconnect()
    assert box["r"] == "Stopped", box
    assert whole is False
    events = list(SessionReader(rig.path).events())
    assert not any(e["type"] == "recording_complete" for e in events)
    failed = [e["data"] for e in events if e["type"] == "record_failed"]
    assert [f["part"] for f in failed] == ["stop_event"], failed
    if fault == "undecided":
        sets = [e["data"] for e in events if e["type"] == "stop_latch"]
        assert sets[0]["write_in_flight"] == {"undetermined": "RuntimeError: injected"}


def test_a_stop_by_anything_names_the_write_in_flight():
    """Guard (the rule now covers every setter): a latch set by something other than System 0 (a button, a monitor)
    during an arm write still names that write; set with no write in flight, it names none."""
    s0, robot = round7._fake_s0(new_id("sta"))
    s0.start()
    round7._on_write(robot, lambda: s0.latch.set("a stop button") if not s0.latched else None)
    try:
        s0.command(np.asarray(robot.observe().joints))
        with pytest.raises(StopLatched):
            s0.command(np.asarray(robot.observe().joints))
    finally:
        s0.stop()
    sets = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert sets[0]["write_in_flight"] == {"arm_write": 1} and sets[0]["by"] == "system0"
    other, _ = round7._fake_s0(new_id("sta"))
    other.latch.set("a stop button")
    assert [e["write_in_flight"] for e in other.events if e["type"] == "stop_latch_set"] == [None]


def test_a_stop_event_recorded_after_the_episode_moved_on_names_its_writes_step(tmp_path):
    """Found rerunning Codex's probe on the fix: the loop kept one slot, the latest tick's (write, step), so a stop
    event recorded after the next tick had begun (an episode off the main thread, the main thread draining late)
    named its write with no step. Now each write's step is kept by its number."""
    rig = round7._rig(tmp_path, "r")
    out = {}

    def during_write():
        if rig.s0.armed and "tell" not in out and rig.s0.arm_writes >= 3:
            out["write"], out["step"] = rig.s0.arm_writes, rig.loop._step
            out["tell"] = rig.s0._stop_signal("SIGTERM")  # set now, told later (the stop thread's follow-up)

    round7._on_write(rig.robot, during_write)
    box = {}
    try:
        round7._run(rig, box, "r")  # the next tick meets the latch: Stopped
        out["tell"]()
    finally:
        round7._close(rig)
    assert box["r"] == "Stopped", box
    sets = [e["data"] for e in SessionReader(rig.path).events() if e["type"] == "stop_latch"]
    assert sets[0]["write_in_flight"] == {"arm_write": out["write"], "step": out["step"]}
