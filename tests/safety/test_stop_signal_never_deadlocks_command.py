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
    meta = SessionMeta(session_id=new_id("ses"), workspace_id=new_id("ws"), station_id=new_id("sta"),
                       snapshot_id=new_id("snap"), snapshot_digest="0" * 64, mode="sim")
    w = SessionWriter(tmp_path / "s.mcap", meta)
    try:
        assert isinstance(s0._flight_lock, rlock)
        assert isinstance(_Tell(lambda: None)._lock, rlock)
        assert isinstance(_GuardedWriter(w, time.monotonic_ns)._lock, rlock)
        assert isinstance(w._lock, rlock)
        assert isinstance(stop_signals._latched._lock, rlock)
    finally:
        w.close()
