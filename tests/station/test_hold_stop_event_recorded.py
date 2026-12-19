"""A hold latches before its stop event is written (CHI-1130), so the loop can see the latch, end the episode and
finish the file while the hold's thread is still telling the listeners. The file is never marked whole without that
``stop_latch`` event: ``mark_whole`` waits for a stop event on its way (at most ``STOP_EVENT_WAIT_S``) and names one
that never came (round 1, Codex high). The same check covers a stop whose event was never built (an interrupt as the
latch built it), which lost the event in a whole file on main too.

Each test failed on 646200b; the last one (round 2) on 1c7c65f.
"""

import sys
import threading
from dataclasses import replace

import pytest
from loop_kit import rig

from rplat.adapters.robot.sim6 import HOME
from rplat.data.session import SessionWriter
from rplat.safety import reset_stations
from rplat.safety.latch import StopLatch
from rplat.schema import InitialCondition, new_id
from rplat.slots import Identity
from rplat.station import loop as loop_mod
from rplat.station.loop import ControlLoop

IC = InitialCondition(seed=0, arm_start={"follower": list(HOME)})
WAIT_S = 5.0  # a bound on a thread that is ready to run, never a measurement
PERSON = Identity(kind="person", subject="usr_test")


def _hold_with_slow_listener(r, at_command=10):
    """At the loop's ``at_command``-th command a monitor holds from its own thread; its stop event waits at
    ``release`` before it reaches the loop (a slow session file write, a thread the OS paused)."""
    entered, release = threading.Event(), threading.Event()
    real_event, real_command = r.s0._user_event, r.s0.command
    threads, n = [], [0]

    def delayed(e):
        if e["type"] == "stop_latch_set":
            entered.set()
            release.wait(WAIT_S)
        real_event(e)

    def command(*a, **kw):
        n[0] += 1
        if n[0] == at_command:
            h = threading.Thread(target=r.s0.hold, args=("monitor hold",), name="monitor")
            threads.append(h)
            h.start()
            assert entered.wait(WAIT_S)  # latched, its event not yet told
        return real_command(*a, **kw)

    r.s0._user_event = delayed
    r.s0.command = command
    return release, threads


def _finish(r, release, threads, interrupted=False):
    r.loop.close()
    whole = r.loop.mark_whole(interrupted=interrupted)
    release.set()
    for h in threads:
        h.join(WAIT_S)
    r.writer.close()
    types = [e["type"] for e in r.read().events()]
    return whole, types


def _done(r):
    r.robot.disconnect()
    reset_stations()


def test_a_stop_event_still_on_its_way_is_waited_for_and_lands_before_the_file_is_whole(tmp_path):
    """The hold's event is released as ``mark_whole`` starts waiting: it lands, then the marker. On 646200b the
    file was marked whole first and the event was refused after it."""
    r = rig(tmp_path, auto_home=False)
    try:
        release, threads = _hold_with_slow_listener(r)
        real = r.loop._untold_stops

        def untold(wait_s):
            release.set()  # the listener goes on as the wait begins
            return real(wait_s)

        r.loop._untold_stops = untold
        with pytest.raises(loop_mod.Stopped):
            r.loop.run_episode(IC)
        whole, types = _finish(r, release, threads)
        assert whole and "stop_latch" in types, types
        seq = {e["type"]: e["sequence"] for e in r.read().events() if e["topic"] == "/session/events"}
        assert seq["stop_latch"] < seq["recording_complete"], seq  # written first (its t_ns is the latch's clock)
        assert r.writer.refused == []
    finally:
        _done(r)


def test_a_stop_event_that_never_comes_keeps_the_file_from_being_whole(tmp_path, monkeypatch):
    """The listener stays stuck past the wait: the file is not marked whole, with a named ``stop_event`` problem,
    never whole without its stop event. On 646200b: whole, sealed, no ``stop_latch``, nothing named."""
    monkeypatch.setattr(loop_mod, "STOP_EVENT_WAIT_S", 0.05)
    r = rig(tmp_path, auto_home=False)
    try:
        release, threads = _hold_with_slow_listener(r)
        with pytest.raises(loop_mod.Stopped):
            r.loop.run_episode(IC)
        whole, types = _finish(r, release, threads)
        assert not whole and "recording_complete" not in types, types
        assert r.writer.problem is not None and "stop_event" in str(r.writer.problem), r.writer.problem
    finally:
        _done(r)


def test_a_stop_whose_event_was_never_built_keeps_the_file_from_being_whole(tmp_path, monkeypatch):
    """An interrupt as the latch builds its event (its clock read): the latch is set, the start ended, and no event
    was ever told. The file is not whole. On main and on 646200b: whole, with no ``stop_latch`` and nothing named."""
    monkeypatch.setattr(loop_mod, "STOP_EVENT_WAIT_S", 0.05)
    r = rig(tmp_path, auto_home=False)
    try:
        r.s0.start()
        real = r.s0.latch._clock_ns

        def clock():
            r.s0.latch._clock_ns = real
            raise KeyboardInterrupt

        r.s0.latch._clock_ns = clock
        with pytest.raises(KeyboardInterrupt):
            r.s0.hold("review: an interrupt as the event is built")
        assert r.s0.latched and not r.s0.armed
        whole, types = _finish(r, threading.Event(), [], interrupted=True)
        assert not whole and "stop_latch" not in types and "recording_complete" not in types, types
        assert "stop_event" in str(r.writer.problem), r.writer.problem
    finally:
        _done(r)


def _trip_lines():
    code = StopLatch._trip.__code__
    return sorted({ln for _, _, ln in code.co_lines() if ln is not None and ln > code.co_firstlineno})


@pytest.mark.parametrize("line", _trip_lines())
def test_a_hold_from_before_a_clear_never_leaves_a_whole_file_without_its_stop_event(tmp_path, monkeypatch, line):
    """Round 2 (Codex, the stale entry; Grok high, the late count): a monitor's hold is paused at ``line`` of the
    latch's set while another stop sets it, a person clears it, a new recording begins and the run starts again. The
    monitor's hold then goes on, its stop event (if it has one) held back in its listener, and the new file is
    finished. A set of the latch the new file owes is never missing from a file marked whole, and the new run is ended
    only by a set still in place. On 1c7c65f, paused before the set, the late hold set the latch again under the
    cleared set's number: the new file was marked whole with no ``stop_latch``."""
    monkeypatch.setattr(loop_mod, "STOP_EVENT_WAIT_S", 0.05)
    r = rig(tmp_path, auto_home=False)
    code = StopLatch._trip.__code__
    at, go, heard, deliver, done = (threading.Event() for _ in range(5))
    late: list = []

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return tracer if event == "call" and frame.f_code.co_name == "_trip" else None
        if event == "line" and frame.f_lineno == line and not at.is_set():
            at.set()
            assert go.wait(WAIT_S)
        return tracer

    def monitor():
        sys.settrace(tracer)
        try:
            r.s0.hold("late monitor stop")
        finally:
            sys.settrace(None)
            done.set()

    try:
        h = threading.Thread(target=monitor, name="monitor", daemon=True)
        late.append(h)
        h.start()
        while not (at.is_set() or done.is_set()):
            at.wait(0.001)
        r.s0.hold("earlier stop")
        if r.s0.latched:
            r.s0.clear_latch(PERSON)
        old = r.loop
        r.writer.close()
        r.path = r.path.with_name(f"{new_id('ses')}.mcap")
        r.writer = SessionWriter(
            r.path,
            replace(r.writer.meta, session_id=new_id("ses")),
            clock_ns=lambda: r.clock.mono_ns() + r.clock.offset_ns,
        )
        r.loop = ControlLoop(
            robot=r.robot,
            system0=r.s0,
            policy=old.policy,
            writer=r.writer,
            profile=r.profile,
            settings=old.settings,
            clock=r.clock,
            checkpoint=old.checkpoint,
            threaded=False,
        )
        r.s0._user_event = r.loop.on_system0_event
        r.loop.setup()
        r.s0.start()
        holds = len(r.s0.holds)

        def slow(e):
            if e["type"] == "stop_latch_set" and threading.current_thread() is h:
                heard.set()
                assert deliver.wait(WAIT_S)
            r.loop.on_system0_event(e)

        r.s0._user_event = slow
        go.set()
        while not (heard.is_set() or done.is_set()):
            heard.wait(0.001)
        latched = r.s0.latched
        r.loop.close()
        whole = r.loop.mark_whole()
        deliver.set()
        h.join(WAIT_S)
        assert not h.is_alive()
        armed, latched_after, new_holds = r.s0.armed, r.s0.latched, len(r.s0.holds) - holds
        r.writer.close()
        types = [e["type"] for e in r.read().events()]
        if whole:
            assert not latched or "stop_latch" in types, (line, types)
        else:
            assert "stop_event" in str(r.writer.problem), (line, r.writer.problem)
        if not armed:
            assert latched_after and new_holds >= 1, (line, latched_after, new_holds)
        assert r.s0.latch._untold_since(0) == [], line
    finally:
        go.set()
        deliver.set()
        for t in late:
            t.join(WAIT_S)
        r.s0.stop()  # the new run is still armed: nothing left armed for later tests (run_if_none_armed)
        _done(r)
