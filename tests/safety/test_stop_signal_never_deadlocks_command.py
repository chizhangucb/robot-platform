"""A stop signal never deadlocks ``System0.command`` (CHI-1162).

The main thread's Python handler runs between any two bytecodes of the code it interrupts. About once per 500 stop
signals it ran inside ``command`` while that thread held the write's flight lock (the stop thread had set the latch
during ``robot.act``); the handler told the latch's listeners, which read the flight record under that same lock,
and waited for it for good: the arm stayed latched and still, but the process hung and its session was never sealed.

The class of bug: code a stop signal's handler runs (its follow-ups: the listeners, the session write) must never
wait on a lock the interrupted thread can hold. ``command`` now holds stop signals on the main thread, so the handler
only latches there and its follow-ups run once the call is done; the flight lock is re-entrant and a reader waits for
another thread at most ``FLIGHT_WAIT_S``, so no reader can wait on itself. The handler runs at exact lines here: the
flight lock is replaced by one that refuses at once (instead of waiting for good) when the thread holding it asks
for it again, so the old code fails these tests rather than hanging them.
"""

import os
import sys
import signal
import threading
import time
from collections import deque

import numpy as np
import pytest

from rplat import stop_signals
from rplat.adapters.robot.fake import FakeArm
from rplat.data.session import SessionWriter
from rplat.safety import SafetyLimits, System0
from rplat.safety.latch import _Tell
from rplat.station.loop import _GuardedWriter

WAIT_S = 5.0  # a bound on a thread that is ready to run, never a measurement
K = 5  # the write the stop comes in on


class AskedByHolder(Exception):
    pass


class NoWaitOnItself:
    """System 0's flight lock, refusing at once when the thread that holds it asks for it again (a plain lock waits
    for good there: the hang). Every such ask is listed in ``asked_by_holder``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.owner: int | None = None
        self.asked_by_holder: list[str] = []

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        me = threading.get_ident()
        if self.owner == me:
            self.asked_by_holder.append(threading.current_thread().name)
            raise AskedByHolder("the flight lock was asked for by the thread that holds it")
        ok = self._lock.acquire(blocking, timeout)
        if ok:
            self.owner = me
        return ok

    def release(self) -> None:
        self.owner = None
        self._lock.release()

    def __enter__(self) -> "NoWaitOnItself":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def _handler_runs_here() -> None:
    """A stop signal to this process, then spin until the main thread's handler has run (here, at this line): the
    stop thread takes it (the main thread blocks the stop signals in a scope) and the main thread's handler runs at
    its next bytecode."""
    os.kill(os.getpid(), signal.SIGINT)
    end = time.monotonic() + WAIT_S
    while not stop_signals._st.came and time.monotonic() < end:
        pass


class LatchDuringWrite(FakeArm):
    """The ``K``th write: the stop thread latches while it is on the bus (its follow-ups wait for the main thread)."""

    FAKE = True

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0

    def act(self, action: object) -> None:
        self.writes += 1
        if self.writes == K:
            t = threading.Thread(target=stop_signals._latch_all, args=("SIGINT",), name="stop-thread")
            t.start()
            t.join(WAIT_S)
        t = self._target(action)  # FakeArm's own write, as ``GatedArm`` does it
        self.sent.append(t.copy())
        self.q = t.copy()


class HandlerAsTheWriteEnds(deque):
    """The write's end lists it (a set came during it): the main thread's handler runs right there, inside the
    flight lock. Where the hunt caught it."""

    def append(self, x: object) -> None:
        _handler_runs_here()
        super().append(x)


class HandlerAtTheGate(System0):
    """The ``K``th write's final gate passed and marks it open: the stop signal comes in, and the main thread's
    handler runs right there, inside the flight lock."""

    @property
    def _open(self):
        return self.__dict__["_open"]

    @_open.setter
    def _open(self, v):
        self.__dict__["_open"] = v
        if v is not None and v[0] == K:
            _handler_runs_here()


def _rig(where: str) -> tuple[System0, FakeArm, NoWaitOnItself]:
    arm = LatchDuringWrite() if where == "end" else FakeArm()
    arm.connect()
    cls = HandlerAtTheGate if where == "gate" else System0
    s0 = cls(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    lock = s0._flight_lock = NoWaitOnItself()
    if where == "end":
        s0._flown = HandlerAsTheWriteEnds(maxlen=16)
    return s0, arm, lock


@pytest.mark.parametrize("where", ["end", "gate"])
def test_a_stop_signal_handled_inside_the_write_record_never_waits_on_it(where):
    """The handler runs inside ``command`` while this thread holds the flight lock: it latches and returns, the call
    finishes its write and returns, then the listeners run (the stop event names the write in flight) and the
    interrupt is raised. On ae1621b the listeners ran inside the lock and asked for it again: a hang."""
    s0, arm, lock = _rig(where)
    q = np.asarray(arm.observe().joints, dtype=float)
    with pytest.raises(KeyboardInterrupt):
        with stop_signals.armed(s0):
            for _ in range(2 * K):
                s0.command(q)
    assert lock.asked_by_holder == [], "the handler's listeners asked for the flight lock this thread held"
    assert s0.latched and s0.latch.reason == "operator stop: SIGINT"
    assert s0.counts["commands"] == K, "the write the stop came in on returned its step before the interrupt"
    assert s0.arm_writes == K and len(arm.sent) == K, "the one write past its gate goes out, nothing after"
    stops = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert [e["write_in_flight"] for e in stops] == [{"arm_write": K}]
    assert not s0.armed and len(s0.holds) == 1
    assert s0.latch._untold_since(0) == []


def test_a_listener_inside_a_flight_record_read_on_the_same_thread_never_waits_on_itself():
    """A handler that runs inside ``_flight_at`` (a hold's listener reading the record on the main thread) and tells
    another stop's listeners: they read the record again on the same thread. The lock is re-entrant and a reader
    changes nothing, so both answer at once. On ae1621b the inner read waited for good."""
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    answers, inside = [], []

    class ReadAgainInside(deque):
        def __reversed__(self):
            if not inside:
                inside.append(True)
                answers.append(s0._flight_at(3))
            return super().__reversed__()

    s0._flown = ReadAgainInside([(1, 3, 7)], maxlen=16)
    out = {}
    t = threading.Thread(target=lambda: out.update(outer=s0._flight_at(3)), daemon=True)
    t.start()
    t.join(WAIT_S)
    assert not t.is_alive(), "the inner read waited on the lock its own thread held"
    assert out["outer"] == answers[0] == {"arm_write": 7}


def test_a_listener_inside_a_write_deciding_on_the_same_thread_says_undetermined_and_never_waits():
    """Inside the write's own change to its record (its gate decision or its end) nothing can say yet whether that
    write goes out: a listener run there on the same thread records undetermined, never a guess, and never waits.
    ``command`` holds stop signals on the main thread, so only a foreign handler could run one there."""
    tells = []

    class LatchUntold(FakeArm):
        """Each write: the latch is set while it is on the bus, its listeners not told yet."""

        FAKE = True

        def act(self, action: object) -> None:
            tells.append(s0.latch._trip("a stop during the write", "test").tell)
            t = self._target(action)
            self.sent.append(t.copy())
            self.q = t.copy()

    class TellInside(deque):
        def append(self, x):
            tells[0]()  # the listeners, as a handler on this thread would run them
            super().append(x)

    arm = LatchUntold()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    s0._flown = TellInside(maxlen=16)
    s0.start()
    q = np.asarray(arm.observe().joints, dtype=float)
    t = threading.Thread(target=lambda: s0.command(q), daemon=True)
    t.start()
    t.join(WAIT_S)
    assert not t.is_alive(), "the listener waited on the flight lock its own thread held"
    (e,) = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert set(e["write_in_flight"]) == {"undetermined"}
    assert "not known yet" in e["write_in_flight"]["undetermined"]
    s0.stop()


def test_a_flight_record_held_by_another_thread_is_waited_for_a_bounded_time(monkeypatch):
    """Another thread's write is waited for, at most ``FLIGHT_WAIT_S``: then undetermined, never a hang."""
    import rplat.safety.system0 as s0mod

    monkeypatch.setattr(s0mod, "FLIGHT_WAIT_S", 0.05)
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    held, done = threading.Event(), threading.Event()

    def holder():
        with s0._flight_lock:
            held.set()
            done.wait(WAIT_S)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    assert held.wait(WAIT_S)
    try:
        trip = s0.latch._trip("stop", "test")
        trip.tell()
    finally:
        done.set()
        t.join(WAIT_S)
    (e,) = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert "undetermined" in e["write_in_flight"] and "locked" in e["write_in_flight"]["undetermined"]


def test_every_lock_on_a_stop_signals_follow_up_path_is_re_entrant(tmp_path):
    """The follow-ups a stop signal's handler runs on the main thread take these locks, and only these: the
    latch's teller, System 0's flight record, the loop's guarded writer and the session writer. Each is re-entrant,
    so a handler that ran inside a holder on the same thread never waits on itself."""
    from rplat.data.session import SessionMeta
    from rplat.schema.ids import new_id

    rlock = type(threading.RLock())
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
    )
    w = SessionWriter(tmp_path / "s.mcap", meta)
    try:
        assert isinstance(s0._flight_lock, rlock)
        assert isinstance(_Tell(lambda: None)._lock, rlock)
        assert isinstance(_GuardedWriter(w, time.monotonic_ns)._lock, rlock)
        assert isinstance(w._lock, rlock)
        assert isinstance(stop_signals._latched._lock, rlock)
    finally:
        w.close()


# Round 1 (Codex high): a held stop signal never waits on a device for good; the flight record's busy flag is never
# left set by an interrupt. Each test failed on b165e01.


class NeverReturns(FakeArm):
    """The ``K``th write never answers: it polls its bus (giving the interpreter back) until ``CAP_S``, a bound on
    the test only. ``capped``: the write ran to that bound, so nothing cut it short."""

    FAKE = True
    CAP_S = 10.0

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0
        self.entered = threading.Event()
        self.capped = False

    def act(self, action: object) -> None:
        self.writes += 1
        if self.writes == K:
            self.entered.set()
            end = time.monotonic() + self.CAP_S
            while time.monotonic() < end:
                time.sleep(0.001)
            self.capped = True
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()


def _stuck_rig(tmp_path):
    from rplat.data.session import SessionMeta
    from rplat.schema.ids import new_id

    arm = NeverReturns()
    arm.connect()
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
    )
    path = tmp_path / "s.mcap"
    w = SessionWriter(path, meta)

    def on_event(e):
        t = e.get("type", "system0")
        w.event({"stop_latch_set": "stop_latch"}.get(t, t), {k: v for k, v in e.items() if k not in ("type", "t_ns")})

    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0), on_event=on_event)
    return s0, arm, w, path


def _run_stuck(s0, arm, send):
    """Command back to back inside ``armed`` while ``send`` (on its own thread) stops the run once the stuck write is
    on the bus. Returns the interrupt and how long it took to land after the write got stuck."""
    q = np.asarray(arm.observe().joints, dtype=float)
    t = threading.Thread(target=send, name="sender", daemon=True)
    t.start()
    got = None
    try:
        with stop_signals.armed(s0):
            for _ in range(2 * K):
                s0.command(q)
    except KeyboardInterrupt as e:
        got = e
    t.join(WAIT_S)
    return got


def _check_stuck_stop(s0, arm, w, path, got, kind):
    from rplat.data.session import SessionReader

    assert isinstance(got, kind), f"the stop was not delivered: {got!r}"
    assert not arm.capped, "the interrupt waited for the stuck write instead of cutting it short"
    assert s0.latched and s0.arm_writes == K and len(arm.sent) == K - 1, "nothing written after the stuck write"
    stops = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert [e["write_in_flight"] for e in stops] == [{"arm_write": K}], "the stuck write is named as in flight"
    assert not s0.armed and s0.latch._untold_since(0) == []
    w.close()
    r = SessionReader(path)
    assert r.sealed, "the session is sealed"
    (ev,) = [e for e in r.events() if e.get("type") == "stop_latch"]
    assert ev["data"]["write_in_flight"] == {"arm_write": K}


@pytest.mark.parametrize("signame", ["SIGINT", "SIGTERM"])
def test_a_write_that_never_returns_is_cut_short_and_the_session_sealed(tmp_path, monkeypatch, signame):
    """A held stop signal waits for the call it came in, but never for good: a write that never returns is cut short
    ``CUT_SHORT_S`` after the signal (here 50 ms) and the run ends sealed. The latch is set at once. On b165e01 the
    interrupt waited for the write, here for ``CAP_S`` (in the field: for good, the session never sealed)."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    sig = getattr(signal, signame)
    old = signal.signal(signal.SIGTERM, stop_signals._raise_terminated)  # as ``as_interrupt``: never the default
    try:
        s0, arm, w, path = _stuck_rig(tmp_path)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), sig)

        got = _run_stuck(s0, arm, send)
    finally:
        signal.signal(signal.SIGTERM, old)
    _check_stuck_stop(s0, arm, w, path, got, stop_signals.Terminated if signame == "SIGTERM" else KeyboardInterrupt)
    assert s0.latch.reason == f"operator stop: {signame}"


def test_a_second_stop_signal_cuts_a_held_write_short_at_once(tmp_path, monkeypatch):
    """A second stop signal while one is held lands at once, however long the bound: an operator who presses Ctrl-C
    again is never kept waiting. On b165e01 both waited for the stuck write."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 3600.0, raising=False)
    s0, arm, w, path = _stuck_rig(tmp_path)

    def send():
        assert arm.entered.wait(WAIT_S)
        os.kill(os.getpid(), signal.SIGINT)
        end = time.monotonic() + WAIT_S
        while not stop_signals._st.came and time.monotonic() < end:  # the main thread's handler held the first
            time.sleep(0.001)
        os.kill(os.getpid(), signal.SIGINT)

    got = _run_stuck(s0, arm, send)
    _check_stuck_stop(s0, arm, w, path, got, KeyboardInterrupt)


@pytest.mark.parametrize("site", ["gate", "end"])
def test_an_interrupt_right_after_the_flight_record_is_marked_busy_never_leaves_it_busy(site):
    """No handler in place (a plain Ctrl-C, nothing held): an interrupt on the line right after ``_flight_busy`` is
    set (the final gate, or the write's end) must not leave it set, nor the write open, for good. On b165e01 the
    flag was set before its ``try`` and stayed set: every later stop of that System 0 said undetermined."""
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    s0.start()
    q = np.asarray(arm.observe().joints, dtype=float)
    want = 1 if site == "gate" else 2
    seen = {"busy": False, "starts": 0}

    def local(f, ev, a):
        if ev == "line":
            busy = s0._flight_busy
            if busy and not seen["busy"]:
                seen["starts"] += 1
                if seen["starts"] == want:
                    seen["busy"] = busy
                    raise KeyboardInterrupt
            seen["busy"] = busy
        return local

    def tracer(frame, event, arg):
        if frame.f_code is System0.command.__code__:
            frame.f_trace_lines = True
            return local
        return None

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        with pytest.raises(KeyboardInterrupt):
            s0.command(q)
    finally:
        sys.settrace(old)
    assert seen["starts"] == want
    assert s0._flight_busy is False and s0._open is None
    s0.hold("a later stop")
    (e,) = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert e["write_in_flight"] is None, "a later stop reads the record: no write in flight"
    s0.stop()


def test_no_stop_signal_code_runs_between_the_write_gate_and_the_bus():
    """From the final gate on the latch to the bus, a held write runs no more code than before round 1: a stop that
    latches just as the gate passes finds the write already on its way no more often (the round 5 sweep). The device
    call is entered before the gate. On 438f894 its entry ran in that window."""
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    q = np.asarray(arm.observe().joints, dtype=float)
    seen = {"gate": False, "bus": False, "between": []}

    def local(f, ev, a):
        if ev == "line" and not seen["gate"] and f.f_locals.get("passed") is True:
            seen["gate"] = True
        return local

    def tracer(frame, event, arg):
        code = frame.f_code
        if code is System0.command.__code__:
            frame.f_trace_lines = True
            return local
        if seen["gate"] and not seen["bus"]:
            if frame.f_locals.get("self") is arm:  # the first call into the arm after the gate: the write
                seen["bus"] = True
            else:
                seen["between"].append(f"{code.co_filename.rsplit('/', 1)[-1]}:{code.co_name}")
        return None

    with stop_signals.armed(s0):
        assert stop_signals.handler_here(), "a held write: the handler is in place"
        old = sys.gettrace()
        sys.settrace(tracer)
        try:
            s0.command(q)
        finally:
            sys.settrace(old)
    assert seen["gate"] and seen["bus"] and len(arm.sent) == 1
    assert [c for c in seen["between"] if c.startswith("stop_signals.py")] == []


# Round 2 (Codex high, the live lane): a cut's interrupt is delivered once it is seen leaving the device call, and
# raised again if it was not; the stop thread's wake never runs a signal's effect a second time. Each test failed on
# 615d09f.


class DropsTheCut(FakeArm):
    """The ``K``th write: the first cut lands where Python drops it ("Exception ignored"): inside a finalizer
    (``__del__``), a weakref callback or a gc callback, each spinning until it is cut (or ``CAP_S``). The write then
    polls its bus until ``CAP_S``. ``capped``: nothing cut it after the drop."""

    FAKE = True
    CAP_S = 3.0

    def __init__(self, where: str) -> None:
        super().__init__()
        self.where = where
        self.writes = 0
        self.entered = threading.Event()
        self.capped = False

    @staticmethod
    def _spin_until_cut(*_: object) -> None:
        end = time.monotonic() + DropsTheCut.CAP_S
        while time.monotonic() < end:  # a cut raised here ends this loop and is dropped by Python
            time.sleep(0.001)

    def _drop_point(self) -> None:
        import gc
        import weakref

        class Finalized:
            def __del__(self) -> None:
                DropsTheCut._spin_until_cut()

        class Target:
            pass

        if self.where == "del":
            Finalized()  # freed at once: its ``__del__`` runs here
        elif self.where == "weakref":
            t = Target()
            ref = weakref.ref(t, DropsTheCut._spin_until_cut)
            del t  # the callback runs here
            assert ref() is None
        else:
            gc.callbacks.append(DropsTheCut._spin_until_cut)
            try:
                gc.collect()  # the callback runs here
            finally:
                gc.callbacks.remove(DropsTheCut._spin_until_cut)

    def act(self, action: object) -> None:
        self.writes += 1
        if self.writes == K:
            self.entered.set()
            self._drop_point()
            end = time.monotonic() + self.CAP_S
            while time.monotonic() < end:
                time.sleep(0.001)
            self.capped = True
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()


def _dropped_rig(tmp_path, arm):
    from rplat.data.session import SessionMeta
    from rplat.schema.ids import new_id

    arm.connect()
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
    )
    path = tmp_path / "s.mcap"
    w = SessionWriter(path, meta)

    def on_event(e):
        t = e.get("type", "system0")
        w.event({"stop_latch_set": "stop_latch"}.get(t, t), {k: v for k, v in e.items() if k not in ("type", "t_ns")})

    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0), on_event=on_event)
    return s0, w, path


class _Runs:
    """A stop signal's previous handler that counts its runs and raises the interrupt, as Python's own does."""

    def __init__(self, exc: type[BaseException] = KeyboardInterrupt) -> None:
        self.exc = exc
        self.n = 0

    def __call__(self, signum: int, frame: object) -> None:
        self.n += 1
        raise self.exc()


@pytest.mark.parametrize("where", ["del", "weakref", "gc"])
def test_a_cut_python_drops_inside_a_finalizer_is_raised_again(tmp_path, monkeypatch, where):
    """The cut lands while the write runs a finalizer (``__del__``), a weakref callback or a gc callback: Python
    reports the interrupt as unraisable and drops it. It is still owed, so it is raised again at the next cut check
    and the run ends, sealed, the stuck write named in flight; the signal's effect ran once. On 615d09f the drop was
    the end of it: the write ran on to ``CAP_S`` and returned, and the run carried on latched with no interrupt."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    dropped: list[str] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: dropped.append(type(u.exc_value).__name__))
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    try:
        arm = DropsTheCut(where)
        s0, w, path = _dropped_rig(tmp_path, arm)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), signal.SIGINT)

        got = _run_stuck(s0, arm, send)
    finally:
        signal.signal(signal.SIGINT, old)
    # a gc callback runs twice (its start and stop phases): the raise again can be dropped once more
    assert dropped and set(dropped) == {"KeyboardInterrupt"}, "the cut landed where Python drops it"
    _check_stuck_stop(s0, arm, w, path, got, KeyboardInterrupt)
    assert runs.n == 1, "the signal's effect ran once: the same interrupt was raised again"
    assert stop_signals._st.out is None and stop_signals._st.came == []


def test_a_cut_dropped_while_the_stop_thread_waited_on_nothing_is_still_raised_again(tmp_path, monkeypatch):
    """The stop thread works out how long to wait while the cut is being raised: the signal is no longer listed
    (its effect is running) and the cut is not yet owed, so it waits on its pipe with no time limit. The cut is then
    dropped in a weakref callback. Owing it wakes the stop thread, so it still cuts the write short again. On
    01f5b8a and 8dc60ba nothing woke it: the write ran on to ``CAP_S`` (seen once on a slow CI runner, made certain
    here by holding the main thread in that gap until the stop thread has waited)."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    monkeypatch.setattr(sys, "unraisablehook", lambda u: None)
    real = stop_signals._effects

    def effects():
        r = real()
        stop_signals._poke()  # the stop thread works its wait out again now: nothing listed, nothing owed
        time.sleep(0.2)
        return r

    monkeypatch.setattr(stop_signals, "_effects", effects)
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    try:
        arm = DropsTheCut("weakref")
        s0, w, path = _dropped_rig(tmp_path, arm)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), signal.SIGINT)

        got = _run_stuck(s0, arm, send)
    finally:
        signal.signal(signal.SIGINT, old)
    _check_stuck_stop(s0, arm, w, path, got, KeyboardInterrupt)
    assert runs.n == 1, "the signal's effect ran once"
    assert stop_signals._st.out is None and stop_signals._st.came == []


class CatchesTheCut(FakeArm):
    """The ``K``th write catches whatever its bus wait raises: it swallows it and returns (``swallow``), or raises
    a bus error from it (``wrap``). ``caught``: the cut landed in its wait."""

    FAKE = True

    def __init__(self, how: str) -> None:
        super().__init__()
        self.how = how
        self.writes = 0
        self.entered = threading.Event()
        self.caught: list[str] = []
        self.capped = False

    def act(self, action: object) -> None:
        self.writes += 1
        if self.writes == K:
            self.entered.set()
            try:
                end = time.monotonic() + NeverReturns.CAP_S
                while time.monotonic() < end:
                    time.sleep(0.001)
                self.capped = True
            except BaseException as e:  # noqa: BLE001 (the device code under test catches everything)
                self.caught.append(type(e).__name__)
                if self.how == "wrap":
                    raise OSError("bus error") from e
                return  # swallowed: the write "returns"
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()


@pytest.mark.parametrize("how", ["swallow", "wrap"])
def test_a_cut_the_device_code_catches_is_raised_as_the_call_returns(tmp_path, monkeypatch, how):
    """The cut lands in a write that catches it: one that swallows it and returns, or raises a bus error from it.
    The interrupt never left the call, so it leaves with it: the run ends on the interrupt, once. On 615d09f a
    swallowed cut was lost (the run carried on latched) and a wrapped one ended the run as a bus error."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    try:
        arm = CatchesTheCut(how)
        s0, w, path = _dropped_rig(tmp_path, arm)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), signal.SIGINT)

        got = None
        try:
            got = _run_stuck(s0, arm, send)
        except OSError as e:  # 615d09f: the bus error ended the run
            got = e
    finally:
        signal.signal(signal.SIGINT, old)
    assert arm.caught == ["KeyboardInterrupt"]
    assert isinstance(got, KeyboardInterrupt), f"the run ended on {got!r}, not the interrupt"
    assert runs.n == 1 and stop_signals._st.out is None
    assert s0.latched and not s0.armed and s0.arm_writes == K and len(arm.sent) == K - 1
    stops = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert [e["write_in_flight"] for e in stops] == [{"arm_write": K}]
    w.close()


def test_a_dropped_sigterm_raised_again_is_never_raised_a_third_time_by_its_scope(tmp_path, monkeypatch):
    """SIGTERM under ``watching`` raises ``Terminated``; dropped in a finalizer, ``watching`` notes it lost and would
    raise it again at its end. The cut raises it again first, and the run catches it inside the scope: the scope
    must not raise it once more. On 615d09f it was never raised in the call (the write ran to ``CAP_S``)."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    dropped: list[str] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: dropped.append(type(u.exc_value).__name__))
    arm = DropsTheCut("del")
    s0, w, path = _dropped_rig(tmp_path, arm)
    q = np.asarray(arm.observe().joints, dtype=float)

    def send():
        assert arm.entered.wait(WAIT_S)
        os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=send, daemon=True)
    t.start()
    caught, by_scope = [], []
    try:
        with stop_signals.watching():  # raises nothing more at its end
            s0.start()
            try:
                for _ in range(2 * K):
                    s0.command(q)
            except stop_signals.Terminated as e:
                caught.append(e.signum)
                s0.hold("terminated")
    except stop_signals.Terminated as e:  # 615d09f: only the scope's end raised it
        by_scope.append(e.signum)
    t.join(WAIT_S)
    assert by_scope == [], "the scope's end raised it: the call never delivered it, or the scope raised it twice"
    assert dropped == ["Terminated"] and caught == [signal.SIGTERM] and not arm.capped
    assert s0.latched and s0.arm_writes == K
    w.close()


def test_the_stop_threads_wake_never_runs_a_signals_effect_twice(tmp_path, monkeypatch):
    """The stop thread reads the held signal and wakes the main thread's handler to cut; meanwhile a second stop
    signal makes the main thread cut at once and the list is empty. The wake's run must list nothing: on 615d09f it
    listed the signal again and its effect ran a second time at the held block's end. The window (a switch of the
    interpreter between the read and the wake) is widened here: the wake waits until the main thread has cut."""
    import types

    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    real = stop_signals._thread.interrupt_main
    waking = threading.Event()
    widened = []

    def late_wake(*a):
        waking.set()
        end = time.monotonic() + WAIT_S
        while stop_signals._st.came and time.monotonic() < end:
            time.sleep(0.0005)
        widened.append(not stop_signals._st.came)
        real(*a)

    monkeypatch.setattr(stop_signals, "_thread", types.SimpleNamespace(interrupt_main=late_wake))
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    try:
        s0, arm, w, path = _stuck_rig(tmp_path)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), signal.SIGINT)
            assert waking.wait(WAIT_S), "the stop thread woke the main thread to cut"
            os.kill(os.getpid(), signal.SIGINT)  # the second: the main thread cuts at once

        got = _run_stuck(s0, arm, send)
        late = []
        end = time.monotonic() + 0.3  # a late interrupt from a second run would land here
        while time.monotonic() < end:
            try:
                time.sleep(0.01)
            except KeyboardInterrupt:
                late.append("late")
    finally:
        signal.signal(signal.SIGINT, old)
    assert widened == [True], "the wake came after the main thread had cut"
    assert runs.n == 1 and late == [], f"the effect ran {runs.n} times"
    _check_stuck_stop(s0, arm, w, path, got, KeyboardInterrupt)


def test_a_wake_that_finds_the_effect_gone_lists_nothing():
    """The wake's run itself (``asked``): it finds the signal's effect already run (the list empty, nothing owed)
    and lists nothing, inside a device call or not."""
    st = stop_signals._st
    listed, raised = [], []
    try:
        with stop_signals.held():
            with stop_signals.device_call():
                st.asked = int(signal.SIGINT)
                stop_signals._handler(signal.SIGINT, sys._getframe())
                listed = list(st.came)
    except KeyboardInterrupt:  # 615d09f: listed as a new signal, raised at the held block's end
        raised.append("KeyboardInterrupt")
    assert listed == [] and raised == [] and st.asked == 0 and st.cut == []


def test_a_second_stop_never_lands_inside_refuse_while_system0s_lock_is_held(monkeypatch):
    """Round 2 note: a second stop signal could raise inside ``_refuse`` (System 0's lock held) only if ``_refuse``
    ran inside a device call. It runs after the write's device call has ended: a second signal there latches and its
    interrupt waits for the held block's end."""
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    q = np.asarray(arm.observe().joints, dtype=float)
    seen = {"refuse": 0, "raised_in_refuse": [], "innermost": []}

    def busy_set(v):
        s0.__dict__["_flight_busy"] = v
        if v and not stop_signals._st.came:  # the final gate: a first stop comes in, held (no cut yet)
            stop_signals._handler(signal.SIGINT, sys._getframe())

    def tracer(frame, event, arg):
        if event == "call" and frame.f_code is System0._refuse.__code__:
            seen["refuse"] += 1
            b = stop_signals._st.blocks
            seen["innermost"].append(type(b[-1]).__name__ if b else None)
            try:
                stop_signals._handler(signal.SIGINT, frame)  # a second stop signal, inside ``_refuse``
            except BaseException as e:  # noqa: BLE001
                seen["raised_in_refuse"].append(type(e).__name__)
        return None

    monkeypatch.setattr(
        System0,
        "_flight_busy",
        property(lambda self: self.__dict__.get("_flight_busy", False), lambda self, v: busy_set(v)),
        raising=False,
    )
    with pytest.raises(KeyboardInterrupt):
        with stop_signals.armed(s0):
            old = sys.gettrace()
            sys.settrace(tracer)
            try:
                s0.command(q)
            finally:
                sys.settrace(old)
    assert seen["refuse"] >= 1 and "_IO" not in seen["innermost"], "_refuse runs outside any device call"
    assert seen["raised_in_refuse"] == [], "the second stop's interrupt never landed inside _refuse"
    assert len(arm.sent) == 0 and s0.latched


class CleansUpAfterTheCut(FakeArm):
    """The ``K``th write's bus wait is cut; its ``finally`` then cleans up for ``CLEANUP_S`` (several of the stop
    thread's wakes) while the interrupt is on its way out. ``cleaned``: the cleanup ran to its end."""

    FAKE = True
    CLEANUP_S = 0.3

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0
        self.entered = threading.Event()
        self.cleaned = False
        self.capped = False

    def act(self, action: object) -> None:
        self.writes += 1
        if self.writes == K:
            self.entered.set()
            try:
                end = time.monotonic() + NeverReturns.CAP_S
                while time.monotonic() < end:
                    time.sleep(0.001)
                self.capped = True
            finally:
                end = time.monotonic() + self.CLEANUP_S
                while time.monotonic() < end:
                    time.sleep(0.001)
                self.cleaned = True
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()


def test_a_cut_on_its_way_out_is_never_raised_again_into_the_cleanup_it_runs(tmp_path, monkeypatch):
    """While the cut's interrupt unwinds the write (a ``finally`` that takes longer than the stop thread's retry,
    within ``CLEANUP_S``), it is owed but on its way out: the stop thread's wakes leave it alone, so the cleanup runs
    to its end and the interrupt leaves once."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    monkeypatch.setattr(stop_signals, "CLEANUP_S", 2.0, raising=False)
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    try:
        arm = CleansUpAfterTheCut()
        s0, w, path = _dropped_rig(tmp_path, arm)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), signal.SIGINT)

        got = _run_stuck(s0, arm, send)
    finally:
        signal.signal(signal.SIGINT, old)
    assert isinstance(got, KeyboardInterrupt) and arm.cleaned and not arm.capped
    assert runs.n == 1 and stop_signals._st.out is None
    w.close()


# Round 3 (Codex high, the live lane): an owed cut stays owed until it leaves the outermost device call, device code
# that catches it and carries on is cut again, and every further stop signal raises it at once. Each test failed on
# 01f5b8a: the write ran on to its ``CAP_S`` (in the field: for good, unsealed, and further Ctrl-Cs did nothing).


def _spin(cap_s: float) -> bool:
    """Poll a bus that never answers until ``cap_s`` (a bound on the test only). True if it ran to that bound."""
    end = time.monotonic() + cap_s
    while time.monotonic() < end:
        time.sleep(0.001)
    return True


class NestsTheCut(FakeArm):
    """The ``K``th write opens a device call inside its own, where the cut lands: from a finalizer the write runs
    (``fin``: Python drops what leaves it), or itself, catching what leaves the inner call and then polling on
    (``catch_spin``) or returning (``catch_ret``). ``capped``: nothing cut the write after that."""

    FAKE = True
    CAP_S = 3.0

    def __init__(self, how: str) -> None:
        super().__init__()
        self.how = how
        self.writes = 0
        self.entered = threading.Event()
        self.caught: list[str] = []
        self.capped = False

    def act(self, action: object) -> None:
        self.writes += 1
        if self.writes == K:
            self.entered.set()
            if self.how == "fin":

                class Finalized:
                    def __del__(self) -> None:
                        with stop_signals.device_call():
                            _spin(NestsTheCut.CAP_S)

                Finalized()  # freed at once: its ``__del__`` runs here, its device call inside this write's
                self.capped = _spin(self.CAP_S)
            else:
                try:
                    with stop_signals.device_call():
                        _spin(self.CAP_S)
                except KeyboardInterrupt as e:
                    self.caught.append(type(e).__name__)
                if self.how == "catch_ret":
                    return  # swallowed: the write "returns"
                self.capped = _spin(self.CAP_S)
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()


@pytest.mark.parametrize("how", ["fin", "catch_spin", "catch_ret"])
def test_a_cut_that_leaves_an_inner_device_call_stays_owed_until_it_leaves_the_outermost(tmp_path, monkeypatch, how):
    """The cut lands in a device call opened inside the write's: by a finalizer (Python drops the interrupt as it
    leaves the finalizer), or by the write's own code, which catches it and polls on or returns. The interrupt left
    the inner call but not the write's, so it is still owed: raised again at the next cut check, or as the write
    returns, and the run ends sealed, the effect run once. On 01f5b8a the inner call's exit took it as delivered."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    dropped: list[str] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: dropped.append(type(u.exc_value).__name__))
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    try:
        arm = NestsTheCut(how)
        s0, w, path = _dropped_rig(tmp_path, arm)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), signal.SIGINT)

        got = _run_stuck(s0, arm, send)
    finally:
        signal.signal(signal.SIGINT, old)
    if how == "fin":
        assert dropped == ["KeyboardInterrupt"], "the cut left the finalizer, where Python drops it"
    else:
        assert arm.caught == ["KeyboardInterrupt"] and dropped == []
    _check_stuck_stop(s0, arm, w, path, got, KeyboardInterrupt)
    assert runs.n == 1, "the signal's effect ran once: the same interrupt was raised again"
    assert stop_signals._st.out is None and stop_signals._st.came == []


class HandlesTheCut(FakeArm):
    """The ``K``th write's bus wait is cut, and the device code handles the interrupt without letting it go: it
    catches it and retries its wait inside the ``except`` (``retry``: once, ``retry2``: catching the retry's too),
    or runs a ``finally`` cleanup that never ends (``cleanup``). ``caught``: each interrupt it caught, as it did."""

    FAKE = True
    CAP_S = 3.0

    def __init__(self, how: str) -> None:
        super().__init__()
        self.how = how
        self.writes = 0
        self.entered = threading.Event()
        self.caught: list[float] = []
        self.capped = False

    def _retry(self, times: int) -> None:
        try:
            _spin(self.CAP_S)
        except KeyboardInterrupt:
            self.caught.append(time.monotonic())
            if times > 1:
                self._retry(times - 1)
            self.capped = _spin(self.CAP_S)  # the device retries its bus wait while handling the error

    def act(self, action: object) -> None:
        self.writes += 1
        if self.writes == K:
            self.entered.set()
            if self.how == "cleanup":
                try:
                    _spin(self.CAP_S)
                finally:
                    self.caught.append(time.monotonic())
                    self.capped = _spin(self.CAP_S)
            else:
                self._retry(2 if self.how == "retry2" else 1)
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()


@pytest.mark.parametrize("how", ["retry", "cleanup"])
def test_a_cut_the_device_code_keeps_handling_is_raised_again_after_cleanup_s(tmp_path, monkeypatch, how):
    """The cut lands in a write that catches it and retries inside its ``except``, or runs a ``finally`` that never
    ends: the interrupt is being handled but never leaves. It is left alone for ``CLEANUP_S``, then raised again, and
    the run ends sealed, the effect run once. On 01f5b8a it was taken as on its way out and never raised again: the
    write ran on to ``CAP_S`` (one Ctrl-C hangs a scope-less run here too; this is better than that)."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    monkeypatch.setattr(stop_signals, "CLEANUP_S", 0.1, raising=False)
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    try:
        arm = HandlesTheCut(how)
        s0, w, path = _dropped_rig(tmp_path, arm)

        def send():
            assert arm.entered.wait(WAIT_S)
            os.kill(os.getpid(), signal.SIGINT)

        got = _run_stuck(s0, arm, send)
    finally:
        signal.signal(signal.SIGINT, old)
    assert len(arm.caught) == 1
    _check_stuck_stop(s0, arm, w, path, got, KeyboardInterrupt)
    assert runs.n == 1 and stop_signals._st.out is None and stop_signals._st.came == []


@pytest.mark.parametrize("how, signals", [("retry", 2), ("retry2", 3), ("cleanup", 2)])
def test_every_further_stop_signal_raises_an_owed_cut_at_once(tmp_path, monkeypatch, how, signals):
    """However the device code handles the cut (catching it and retrying, again and again, or a cleanup that never
    ends), every further stop signal raises it at once, as without a scope a second Ctrl-C raises: the last one
    gets out. ``CLEANUP_S`` is out of reach here, and past what the monotonic clock reads (a CI machine booted
    minutes ago reads minutes). The interrupt reaches the caller once and the effect runs once. On 01f5b8a no further
    Ctrl-C got out: the write ran on to ``CAP_S``. On eca8c7a a further signal marked the owed cut with time 0, which
    counts as old only once the clock reads past ``CLEANUP_S``: on a just booted CI runner it did not, and none got
    out."""
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.05, raising=False)
    monkeypatch.setattr(stop_signals, "CLEANUP_S", time.monotonic() + 3600.0, raising=False)
    runs = _Runs()
    old = signal.signal(signal.SIGINT, runs)
    sent: list[float] = []
    try:
        arm = HandlesTheCut(how)
        s0, w, path = _dropped_rig(tmp_path, arm)

        def send():
            assert arm.entered.wait(WAIT_S)
            for k in range(signals):
                if k:  # each further one once the device code has caught (or is cleaning up after) the last
                    end = time.monotonic() + WAIT_S
                    while len(arm.caught) < k and time.monotonic() < end:
                        time.sleep(0.001)
                    if len(arm.caught) < k:
                        return
                sent.append(time.monotonic())
                os.kill(os.getpid(), signal.SIGINT)

        got = _run_stuck(s0, arm, send)
        landed = time.monotonic()
    finally:
        signal.signal(signal.SIGINT, old)
    assert len(sent) == signals and len(arm.caught) == signals - 1, f"caught {len(arm.caught)} of {len(sent)}"
    assert landed - sent[-1] < 1.0, "the last stop signal got out at once"
    _check_stuck_stop(s0, arm, w, path, got, KeyboardInterrupt)
    assert runs.n == 1 and stop_signals._st.out is None and stop_signals._st.came == []
