"""A hold sets the stop latch first, before it waits for System 0's command lock (CHI-1130).

``command()`` holds that lock for its whole body, the arm write included. A caller commanding back to back re-takes it
within microseconds (``threading.Lock`` does not queue waiters fairly), so a hold that took the lock before latching
waited up to a quarter of the watchdog time while thousands of writes went out. Now the latch is set lock free, as a
stop signal sets it, and every write's final gate refuses after it. The order is checked here with a lock that logs
who asked for it and when, so no test here depends on how fast a thread is scheduled.
"""

import inspect
import sys
import threading

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.robot.fake import FakeArm
from rplat.safety import NotStarted, SafetyLimits, StopLatched, System0
from rplat.safety.latch import StopLatch
from rplat.slots import Identity

PERSON = Identity(kind="person", subject="usr_test")

WAIT_S = 5.0  # a bound on a thread that is ready to run, never a measurement


class LoggedLock:
    """System 0's command lock, logging each thread's ask for it in ``log`` before it waits."""

    def __init__(self, log: list):
        self._lock = threading.Lock()
        self.log = log

    def acquire(self, blocking=True, timeout=-1):
        self.log.append(("lock", threading.current_thread().name))
        return self._lock.acquire(blocking, timeout)

    def release(self):
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


class GatedArm(FakeArm):
    """A fake arm whose writes wait at ``gate`` while ``stall`` is set: a write in flight, holding the lock."""

    FAKE = True

    def __init__(self):
        super().__init__()
        self.stall = False
        self.entered = threading.Event()
        self.gate = threading.Event()
        self.writes_started = 0

    def act(self, target):
        self.writes_started += 1
        if self.stall:
            self.entered.set()
            assert self.gate.wait(WAIT_S)
        t = self._target(target)
        self.sent.append(t.copy())
        self.q = t.copy()


def build(arm, log=None):
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    if log is not None:
        s0._lock = LoggedLock(log)
    return s0


def spy_latch(s0, log):
    """Log the moment the latch is set, from whichever thread sets it; ``set`` fires once it is."""
    real = s0.latch._trip
    done = threading.Event()

    def trip(*a, **k):
        out = real(*a, **k)
        log.append(("latch", threading.current_thread().name))
        done.set()
        return out

    s0.latch._trip = trip
    return done


def test_hold_sets_the_latch_before_it_asks_for_the_command_lock():
    """On main the hold thread asked for the lock first and latched only after a quarter of the watchdog time."""
    log: list = []
    s0 = build(FakeArm(), log)
    s0.start()
    s0.command(np.zeros(6))
    latched = spy_latch(s0, log)
    log.clear()
    with s0._lock:  # a write in flight, or a caller between two of its back to back commands
        h = threading.Thread(target=s0.hold, args=("monitor",), name="holder")
        h.start()
        assert latched.wait(WAIT_S)  # set while this thread still holds the lock
        assert s0.latched and s0.latch.reason == "monitor"
    h.join(WAIT_S)
    assert not h.is_alive()
    mine = [e for e in log if e[1] == "holder"]
    assert mine[:2] == [("latch", "holder"), ("lock", "holder")], log
    assert not s0.armed and len(s0.holds) == 1 and s0.holds[0]["reason"] == "monitor"


def test_a_write_in_flight_completes_and_nothing_after_the_latch_reaches_the_arm():
    """The write past its final gate when the latch is set still goes out (ADR 0007: at most one) and is named in
    the stop event; the next command is refused at its gate and never reaches the arm."""
    arm = GatedArm()
    s0 = build(arm)
    events: list = []
    s0._user_event = events.append
    s0.start()
    s0.command(np.zeros(6))
    arm.stall = True
    raised: list = []

    def back_to_back():
        try:
            while True:
                s0.command(np.zeros(6))
        except (StopLatched, NotStarted) as e:
            raised.append(e)

    c = threading.Thread(target=back_to_back, name="commander")
    c.start()
    assert arm.entered.wait(WAIT_S)  # a write is in flight and holds the lock
    started = arm.writes_started
    h = threading.Thread(target=s0.hold, args=("monitor",), name="holder")
    latched = spy_latch(s0, [])
    h.start()
    assert latched.wait(WAIT_S)  # the latch is set while the write still holds the lock
    arm.stall = False
    arm.gate.set()
    c.join(WAIT_S)
    h.join(WAIT_S)
    assert not c.is_alive() and not h.is_alive()
    assert raised and isinstance(raised[0], StopLatched)
    assert arm.writes_started == started and len(arm.sent) == started  # the one in flight; none after it
    assert not s0.armed and len(s0.holds) == 1
    stop = [e for e in events if e["type"] == "stop_latch_set"]
    assert len(stop) == 1 and stop[0]["write_in_flight"] == {"arm_write": started}
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    assert len(arm.sent) == started


def test_a_hold_that_cannot_get_the_lock_has_still_latched_and_the_holder_ends_the_start():
    """The lock stays busy past a quarter of the watchdog time: hold() returns with the latch set and the watchdog
    stopped, and the lock holder ends the start as it next checks the latch."""
    log: list = []
    s0 = build(FakeArm(), log)
    s0.start()
    latched = spy_latch(s0, log)
    with s0._lock:
        h = threading.Thread(target=s0.hold, args=("monitor",), name="holder")
        h.start()
        assert latched.wait(WAIT_S)
        h.join(WAIT_S)  # gives up on the lock after watchdog_s / 4
        assert not h.is_alive()
        assert s0.latched and not s0._watchdog.alive and len(s0.holds) == 1
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    assert not s0.armed and len(s0.holds) == 1


def test_a_listener_that_raises_never_keeps_a_hold_from_ending_the_start():
    """An interrupt inside a listener (a second Ctrl-C while the stop event is written) is raised, and the start is
    ended all the same. On main the listener ran before the end of the start, which it then skipped: still armed."""
    for under_lock in (False, True):
        s0 = build(FakeArm())
        s0.start()

        def listener(e):
            if e["type"] == "stop_latch_set":
                raise KeyboardInterrupt

        s0._user_event = listener
        with pytest.raises(KeyboardInterrupt):
            if under_lock:
                with s0._lock:
                    s0._hold("a failure past the gate")
            else:
                s0.hold("monitor")
        assert s0.latched and not s0.armed and len(s0.holds) == 1 and not s0._watchdog.alive, under_lock


# ---------------------------------------------------------------- self-check (Grok) findings: every write path


class CountingArm(FakeArm):
    """A fake arm that counts its torque and scene writes, and can set the latch as it is read (a stop landing
    inside the motion gate, after start read the trip count)."""

    FAKE = True

    def __init__(self):
        super().__init__()
        self.torque_writes: list[bool] = []
        self.resets = 0
        self.latch_on_read = None
        self.during_reset = None

    def observe(self):
        if self.latch_on_read is not None:
            latch, self.latch_on_read = self.latch_on_read, None
            latch.set("button", "test")
        return super().observe()

    def set_torque(self, on):
        self.torque_writes.append(on)
        self.torque_on = bool(on)  # what FakeArm does (its write is not named here: tests/rules)

    def reset_scene(self, initial_condition=None):
        self.resets += 1
        if self.during_reset is not None:
            self.during_reset()
        self.q[:] = 0.0  # what FakeArm does
        self.scene = initial_condition


def test_a_stop_inside_the_motion_gate_turns_no_torque_on():
    """A hold no longer waits for start to finish: one landing in the gate refuses start before its first write
    (torque on) and nothing arms. On main the torque write went out after the latch."""
    arm = CountingArm()
    s0 = build(arm)
    arm.latch_on_read = s0.latch
    with pytest.raises(StopLatched):
        s0.start()
    assert arm.torque_writes == [] and not s0.armed and not s0._watchdog.alive


def stop_after_write_gate(s0):
    """Set the latch right after ``_write_gate``'s own latch check (inside its watchdog check), as a hold from
    another thread lands now that it does not wait for the lock."""
    real = s0._watchdog.expired

    def expired(now):
        s0.latch.set("monitor", "test")
        s0._watchdog.expired = real
        return real(now)

    s0._watchdog.expired = expired


def test_a_stop_after_the_write_gate_refuses_a_scene_reset():
    arm = CountingArm()
    s0 = build(arm)
    s0.start()
    stop_after_write_gate(s0)
    with pytest.raises(StopLatched):
        s0.scene_reset()
    assert arm.resets == 0 and not s0.armed


class CountingPLC(type(slots.create("line_io", "fake"))):
    FAKE = True

    def __init__(self, during=None):
        super().__init__()
        self.writes = 0
        self.during = during

    def write_output(self, signal, value):
        self.writes += 1
        if self.during is not None:
            self.during()
        self._values[signal] = value  # "done" is a bool output


def test_a_stop_after_the_write_gate_refuses_a_line_write():
    plc = CountingPLC()
    plc.connect()
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0), line=plc)
    s0.start()
    stop_after_write_gate(s0)
    with pytest.raises(StopLatched):
        s0.line_output("done", True)
    assert plc.writes == 0 and not s0.armed


def test_a_stop_during_a_line_or_scene_write_ends_the_start_as_the_write_returns():
    """A hold that could not take the lock (the write held it) left System 0 armed after the write returned, with
    its watchdog stopped: now the write's own return ends the start, as an arm write's does."""
    plc = CountingPLC()
    plc.connect()
    arm = CountingArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0), line=plc)
    plc.during = lambda: s0.latch.set("monitor", "test")
    s0.start()
    s0.line_output("done", True)  # it started before the stop: it goes out
    assert plc.writes == 1 and s0.latched and not s0.armed and len(s0.holds) == 1

    s0.clear_latch(PERSON)
    s0.start()
    arm.during_reset = lambda: s0.latch.set("monitor", "test")
    s0.scene_reset()
    assert s0.latched and not s0.armed and len(s0.holds) == 2


def test_one_stop_is_recorded_once_when_a_timed_out_hold_and_the_lock_holder_record_it_together():
    """The record's check and store are one step: a hold that gave up on the lock and the lock holder both record
    the same stop, interleaved at the store. On main both passed the check and the stop was recorded twice."""
    s0 = build(FakeArm())
    s0.start()
    store = (
        next(
            i
            for i, line in enumerate(inspect.getsourcelines(System0._record_hold)[0])
            if "self._held_trips = trips" in line
        )
        + System0._record_hold.__code__.co_firstlineno
    )
    first_in, second_done = threading.Event(), threading.Event()
    holder_ident: list[int] = []

    def tracer(frame, event, arg):
        if frame.f_code is System0._record_hold.__code__:
            if event == "line" and frame.f_lineno == store and threading.get_ident() == holder_ident[0]:
                first_in.set()
                second_done.wait(1.0)  # a bound: with the record lock the second waits for this one
            return tracer
        return tracer if event == "call" and frame.f_code.co_name == "_record_hold" else None

    def hold():
        holder_ident.append(threading.get_ident())
        sys.settrace(tracer)
        try:
            s0.hold("monitor")  # gives up on the lock (held below) and records
        finally:
            sys.settrace(None)

    with s0._lock:
        h = threading.Thread(target=hold)
        h.start()
        assert first_in.wait(WAIT_S)
        s0._end_start("lock holder")  # the lock holder sees the stop and records it too
        second_done.set()
    h.join(WAIT_S)
    assert not h.is_alive()
    assert len(s0.holds) == 1 and not s0.armed, s0.holds


def test_an_interrupt_as_the_latch_is_set_still_ends_the_start():
    """The latch sets its flag, then builds its event: an interrupt there (the event's clock read) is raised and
    the start is ended all the same, by ``hold`` and by a hold under the lock."""
    for under_lock in (False, True):
        s0 = build(FakeArm())
        s0.start()

        def clock():
            s0.latch._clock_ns = lambda: 0
            raise KeyboardInterrupt

        s0.latch._clock_ns = clock
        with pytest.raises(KeyboardInterrupt):
            if under_lock:
                with s0._lock:
                    s0._hold("a failure past the gate")
            else:
                s0.hold("monitor")
        assert s0.latched and not s0.armed and len(s0.holds) == 1 and not s0._watchdog.alive, under_lock


# ---------------------------------------------------------------- round 1: no gate passes while the latch is set or being set


class TorqueArm(CountingArm):
    """``has`` can run a callback (a stop landing as start asks the arm what it can do)."""

    FAKE = True

    def __init__(self):
        super().__init__()
        self.on_has = None

    def has(self, capability):
        if self.on_has is not None and capability == "torque_control":
            fn, self.on_has = self.on_has, None
            fn()
        return super().has(capability)


def rig_with_line():
    plc = CountingPLC()
    plc.connect()
    arm = TorqueArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0), line=plc)
    return s0, arm, plc


def every_write(s0):
    """Try start (if not armed) and one of each write: what went through, by name."""
    out = []
    if not s0.armed:
        try:
            s0.start()
            out.append("start")
        except (StopLatched, NotStarted, Exception):  # noqa: BLE001 (a refusal is what is checked)
            pass
    for name, call in (
        ("command", lambda: s0.command(np.zeros(6))),
        ("scene_reset", s0.scene_reset),
        ("line_output", lambda: s0.line_output("done", True)),
    ):
        try:
            call()
            out.append(name)
        except (StopLatched, NotStarted):
            pass
    return out


def _lines(fn):
    code = fn.__code__
    return sorted({ln for _, _, ln in code.co_lines() if ln is not None and ln > code.co_firstlineno})


def _acquire_line():
    src, first = inspect.getsourcelines(System0.hold)
    return first + next(i for i, line in enumerate(src) if "self._lock.acquire" in line)


def _interleave(line):
    """Pause a hold on another thread at ``line`` of ``StopLatch._trip`` (before the line runs), then at the line of
    ``hold`` that asks for the command lock (the latch set, the listeners told). At each pause this thread tries a
    start and every write. Returns (latch set at the first pause, what went through there, what went through at the
    second, final state) or None if the hold never ran ``line``."""
    s0, arm, plc = rig_with_line()
    trip_code, hold_code, acquire = StopLatch._trip.__code__, System0.hold.__code__, _acquire_line()
    at = {"trip": threading.Event(), "lock": threading.Event()}
    go = {"trip": threading.Event(), "lock": threading.Event()}
    done = threading.Event()

    def tracer(frame, event, arg):
        code = frame.f_code
        if code is not trip_code and code is not hold_code:
            return tracer if event == "call" and code.co_name in ("_trip", "hold") else None
        if event == "line":
            key = (
                "trip"
                if code is trip_code and frame.f_lineno == line
                else ("lock" if code is hold_code and frame.f_lineno == acquire else None)
            )
            if key is not None and not at[key].is_set():
                at[key].set()
                go[key].wait(WAIT_S)
        return tracer

    def holder():
        sys.settrace(tracer)
        try:
            s0.hold("monitor")
        finally:
            sys.settrace(None)
            done.set()

    h = threading.Thread(target=holder, name="holder")
    h.start()
    while not (at["trip"].is_set() or at["lock"].is_set() or done.is_set()):
        at["trip"].wait(0.01)
    if not at["trip"].is_set():  # this line never runs on the way a first hold takes
        go["lock"].set()
        h.join(WAIT_S)
        return None
    set_at_pause = s0.latch.is_set
    first = every_write(s0)
    torque_at_pause = list(arm.torque_writes)
    go["trip"].set()
    assert at["lock"].wait(WAIT_S)
    assert s0.latched
    second = every_write(s0)
    go["lock"].set()
    h.join(WAIT_S)
    assert not h.is_alive()
    return set_at_pause, first, torque_at_pause, second, (s0.armed, s0.latched, len(s0.holds))


@pytest.mark.parametrize("line", _lines(StopLatch._trip))
def test_no_start_or_write_passes_while_a_hold_sets_the_latch(line):
    """Forced interleaving at every line of the latch's set (fix 1, Grok high). A start and a write that run while the
    hold is paused there: with the latch not set yet they go through (they came first); with it set nothing does. Once
    the latch is set, nothing goes through, whatever the start saw. On 646200b the set counted the trip, then raised
    the flag: a start in between armed under the new count, and every write after the latch passed its gate."""
    got = _interleave(line)
    if got is None:
        pytest.skip(f"line {line} does not run for a first hold")
    set_at_pause, first, torque_at_pause, second, (armed, latched, holds) = got
    if set_at_pause:
        assert first == [] and torque_at_pause == [], (line, first)
    assert second == [], (line, second)  # the latch is set: no start, no write, of any kind
    assert latched and not armed and holds <= 1, (line, armed, holds)


def test_no_write_passes_while_a_hold_and_a_start_race_with_no_tracer():
    """The same race, run hot: a hold and a start with commands, every scene reset and line write, at a tiny switch
    interval. Once the hold has returned, nothing goes through and nothing is armed. A guard: it passes on 646200b too
    (the gap is a few bytecodes wide), the forced interleaving above is the test that fails there."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for trial in range(300):
            s0, arm, plc = rig_with_line()
            go = threading.Event()
            h = threading.Thread(target=lambda: (go.wait(WAIT_S), s0.hold("monitor")))
            b = threading.Thread(target=lambda: (go.wait(WAIT_S), every_write(s0)))
            h.start()
            b.start()
            go.set()
            h.join(WAIT_S)
            b.join(WAIT_S)
            assert s0.latched
            after = every_write(s0)
            assert after == [] and not s0.armed, (trial, after)
    finally:
        sys.setswitchinterval(old)


def test_every_gate_refuses_while_the_latch_reads_set_whatever_its_count(monkeypatch):
    """Every gate reads the flag, not only the count: a latch that reads set with the count a start saw (on 646200b
    the flag-up count-old moment had no such reader) refuses a start, an arm write, a scene reset and a line write."""
    s0, arm, plc = rig_with_line()
    s0.start()
    s0.command(np.zeros(6))
    sent, resets, writes = len(arm.sent), arm.resets, plc.writes
    monkeypatch.setattr(StopLatch, "is_set", property(lambda self: True))
    assert s0.latch.trips == s0._trips_at_start
    assert every_write(s0) == []
    assert (len(arm.sent), arm.resets, plc.writes) == (sent, resets, writes)
    assert not s0.armed


def test_a_stop_as_start_asks_the_arm_for_torque_control_turns_no_torque_on():
    """``robot.has`` runs before start's last latch check (Codex note): a stop landing there refuses the start and
    no torque write goes out. On 646200b ``has`` ran after the check and torque came on with the latch set."""
    s0, arm, _ = rig_with_line()
    arm.on_has = lambda: s0.hold("stop during the capability check")
    with pytest.raises(StopLatched):
        s0.start()
    assert arm.torque_writes == [] and not s0.armed and s0.latched


def test_a_hold_from_a_handler_inside_a_timed_out_holds_record_does_not_deadlock():
    """A hold that gave up on the lock records the stop; a custom handler (a signal on this thread) holds again as it
    reads the clock inside that record. The record lock is re-entrant and the outer record keeps the stop: one record,
    no wait. On 646200b the nested hold waited on the record lock its own thread held, for good."""
    s0 = build(FakeArm())
    s0.start()
    real = s0._clock_ns
    nested = []

    def clock():
        s0._clock_ns = real
        nested.append("in")
        s0.hold("nested hold, as from a signal handler")
        nested.append("out")
        return real()

    out = {}

    def run():
        with s0._lock:  # the lock holder holds: the inner hold() cannot get the lock, gives up and records
            s0._clock_ns = clock
            s0.hold("hold inside the command lock")
        out["done"] = True

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(WAIT_S)
    assert out.get("done"), "the nested hold deadlocked on the record lock"
    assert nested == ["in", "out"] and s0.latched and len(s0.holds) == 1, (nested, s0.holds)


def test_a_slow_hold_never_ends_a_start_made_after_a_person_cleared_its_latch():
    """A hold's listener is slow (the session file write); meanwhile a person clears the latch and starts again. The
    stale hold then finds the lock and must leave the new run alone: it ends only a start from before its own set.
    On 646200b it ended the new run with no latch, no hold record and no ``motion_stopped`` (live review lane)."""
    s0 = build(FakeArm())
    s0.start()
    s0.command(np.zeros(6))
    in_listener, release = threading.Event(), threading.Event()

    def slow(e):
        if e["type"] == "stop_latch_set":
            in_listener.set()
            release.wait(WAIT_S)

    s0._user_event = slow
    h = threading.Thread(target=s0.hold, args=("monitor",), name="holder")
    h.start()
    assert in_listener.wait(WAIT_S)
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))  # the stop ends the first run here
    s0._user_event = lambda e: None
    s0.clear_latch(PERSON)
    s0.start()
    release.set()
    h.join(WAIT_S)
    assert not h.is_alive()
    assert s0.armed and not s0.latched and s0._watchdog.alive and len(s0.holds) == 1
    s0.command(np.zeros(6))  # the new run goes on


def test_a_slow_hold_that_gives_up_on_the_lock_never_stops_a_new_starts_watchdog():
    """The same, with the lock busy when the stale hold asks for it: it leaves the new run's watchdog running."""
    s0 = build(FakeArm())
    s0.start()
    in_listener, release = threading.Event(), threading.Event()

    def slow(e):
        if e["type"] == "stop_latch_set":
            in_listener.set()
            release.wait(WAIT_S)

    s0._user_event = slow
    h = threading.Thread(target=s0.hold, args=("monitor",), name="holder")
    h.start()
    assert in_listener.wait(WAIT_S)
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    s0._user_event = lambda e: None
    s0.clear_latch(PERSON)
    s0.start()
    with s0._lock:  # busy past a quarter of the watchdog time: the stale hold gives up on it
        release.set()
        h.join(WAIT_S)
        assert not h.is_alive()
    assert s0.armed and s0._watchdog.alive and len(s0.holds) == 1
    s0.command(np.zeros(6))


@pytest.fixture(autouse=True)
def _nothing_left_armed():
    """A test here may end with its System 0 armed (a new run left going on purpose): stop it, since one left armed
    keeps a later episode in this process from thawing the heap (``run_if_none_armed``)."""
    from rplat.safety import system0

    before = set(system0._ALL.copy())
    yield
    for k, ref in system0._ALL.copy().items():
        s = ref()
        if k not in before and s is not None and s.armed:
            s.stop()
