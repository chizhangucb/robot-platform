"""A call that sets the stop latch belongs to the set it began in, and a clear covers it (CHI-1130, round 2).

Two holds race to set the latch. On 1c7c65f the one that lost the race still counted the trip, as its last step: paused
before it, while the winner set the latch, told the listeners, a person cleared it and a new run started, it then set
the latch again with no one told (Grok high). The new run was ended, and a recording that began after the clear was
marked whole with no ``stop_latch`` event for that set. A call that began before a clear could also make a new set
under the number of the cleared one, so the recording that owed its event did not wait for it (Codex).

Here each racer is paused at every line of the latch's set in turn (``sys.settrace``, before the line runs), with a
person's clear and a new start between the first racer's end and the second's. At every point:

- no command reaches the arm while the latch is set;
- a recording is never marked whole while a set of the latch since it began has no ``stop_latch`` event in it;
- a new run is ended only by a set of the latch that is still in place, with its hold recorded;
- once every set is told nothing stale is owed: a file that holds every stop event is marked whole.

The same for a person's clear paused at each of its lines while another stop sets the latch, and for a hold that gave
up on the command lock while a person clears and starts again (the live review lane's notes, round 2).
"""

import inspect
import itertools
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from rplat.adapters.robot.fake import FakeArm
from rplat.safety import NotStarted, SafetyLimits, StopLatched, System0
from rplat.safety.latch import StopLatch
from rplat.slots import Identity
from rplat.station import loop as loop_mod
from rplat.station.loop import ControlLoop

PERSON = Identity(kind="person", subject="usr_test")
WAIT_S = 5.0  # a bound on a thread that is ready to run, never a measurement
NO_PAUSE = None


def _trip_lines():
    code = StopLatch._trip.__code__
    return sorted({ln for _, _, ln in code.co_lines() if ln is not None and ln > code.co_firstlineno})


class Recording:
    """A recording that began at ``base`` (the latch's count then), held to ``ControlLoop.mark_whole``'s own check:
    whole, or a named problem. Its file is the stop events recorded since it began."""

    def __init__(self, s0, file):
        self.s0, self.file, self.start = s0, file, len(file)
        self.base = s0.latch.trips
        self.latched_before = s0.latch.is_set

    def whole(self):
        problems, marked = [], []
        s0 = self.s0
        ns = SimpleNamespace(
            _closed_with=SimpleNamespace(record_failure=None),
            _writes_base=s0.arm_writes,
            _applied_recorded=0,
            _event_problems=[],
            _latch_base=self.base,
            _episodes=1,
            s0=s0,
            _latched_before=self.latched_before,
            _s0_recorded={e["type"] for e in self.file[self.start :]},
        )
        ns.w = SimpleNamespace(failure=None, _lock=threading.RLock(), problem=lambda *a: problems.append(a))
        ns.unrecorded_writes = lambda: ControlLoop.unrecorded_writes(ns)
        ns._untold_stops = lambda wait_s: ControlLoop._untold_stops(ns, wait_s)
        ns._tell_stop = lambda wait=False: ControlLoop._tell_stop(ns, wait)
        ns._stop_unrecorded = lambda: ControlLoop._stop_unrecorded(ns)
        ns._event = lambda *a, **k: marked.append(a[0]) or True
        whole = ControlLoop.mark_whole(ns)
        assert whole or any(p[0] == "stop_event" for p in problems), problems
        return whole

    def stop_events(self):
        return sum(1 for e in self.file[self.start :] if e["type"] == "stop_latch_set")


class Racer:
    """A hold on its own thread, paused before ``line`` of ``StopLatch._trip`` runs (once), and, if ``in_listener``,
    as its own stop event reaches the listener (before it is in the file)."""

    def __init__(self, s0, name, line):
        self.s0, self.name, self.line = s0, name, line
        self.at, self.go = threading.Event(), threading.Event()
        self.heard, self.on = threading.Event(), threading.Event()
        self.done = threading.Event()
        self.in_listener = False
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)

    def _run(self):
        code = StopLatch._trip.__code__

        def tracer(frame, event, arg):
            if frame.f_code is not code:
                return tracer if event == "call" and frame.f_code.co_name == "_trip" else None
            if event == "line" and frame.f_lineno == self.line and not self.at.is_set():
                self.at.set()
                assert self.go.wait(WAIT_S)
            return tracer

        if self.line is not NO_PAUSE:
            sys.settrace(tracer)
        try:
            self.s0.hold(f"hold {self.name}")
        finally:
            sys.settrace(None)
            self.done.set()

    def begin(self):
        self.thread.start()
        while not (self.at.is_set() or self.done.is_set() or self.heard.is_set()):
            self.at.wait(0.001)

    def release(self):
        self.go.set()
        while not (self.done.is_set() or self.heard.is_set()):
            self.done.wait(0.001)

    def finish(self):
        self.on.set()
        self.thread.join(WAIT_S)
        assert not self.thread.is_alive()


def race(early_line, late_line, clear=True):
    """``early`` and ``late`` both hold, each paused at its line; ``early`` is let go to its end; a person clears the
    latch (unless not ``clear``), a new recording and a new run begin and command; then ``late`` is let go. Returns
    what was seen."""
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    file: list = []
    early, late = Racer(s0, "early", early_line), Racer(s0, "late", late_line)

    def listener(e):
        if e["type"] == "stop_latch_set" and threading.current_thread() is late.thread:
            late.heard.set()
            assert late.on.wait(WAIT_S)
        file.append(e)

    s0._user_event = listener
    seen = {"wrote_while_set": [], "checks": []}

    def command():
        before, set_before = len(arm.sent), s0.latched
        try:
            s0.command(np.zeros(6))
        except (StopLatched, NotStarted):
            pass
        if len(arm.sent) != before and (set_before or s0.latched):
            seen["wrote_while_set"].append((set_before, s0.latched))

    def check(*recordings):
        for rec, sets in recordings:
            whole = rec.whole()
            seen["checks"].append((whole, sets(), rec.stop_events()))

    first = Recording(s0, file)
    s0.start()
    command()
    early.begin()
    late.begin()
    early.release()
    early.finish()
    command()
    clears = 0
    if clear and s0.latched:
        s0.clear_latch(PERSON)
        clears = 1
    second = Recording(s0, file)
    started_again = not s0.latched
    if started_again:
        s0.start()
    holds_at_start = len(s0.holds)
    command()
    # sets since each began: with no clear the one set came before the second recording began
    both = ((first, lambda: clears + s0.latched), (second, lambda: int(s0.latched) if clears else 0))
    late.release()
    if late.heard.is_set():  # its event is on its way: neither recording may be whole without it
        check(*both)
    late.finish()
    command()
    check(*both)
    seen.update(
        started_again=started_again,
        armed=s0.armed,
        latched=s0.latched,
        new_run_holds=len(s0.holds) - holds_at_start,
        second_stop_events=second.stop_events(),
        untold=s0.latch._untold_since(0),
    )
    s0.hold("end of test")
    return seen


PAIRS = list(itertools.product([NO_PAUSE, *_trip_lines()], repeat=2))


@pytest.fixture(autouse=True)
def _short_wait(monkeypatch):
    monkeypatch.setattr(loop_mod, "STOP_EVENT_WAIT_S", 0.002)  # a set still untold here is untold for good


@pytest.mark.parametrize("clear", [True, False], ids=["clear", "no_clear"])
@pytest.mark.parametrize(("early_line", "late_line"), PAIRS)
def test_a_set_from_before_a_clear_never_changes_the_latch_after_it(early_line, late_line, clear):
    """With no clear between them: two stops at once (the live lane's note, a stale owed entry made a file that
    holds its stop event wait the full second and say it is not whole)."""
    seen = race(early_line, late_line, clear)
    assert seen["wrote_while_set"] == [], seen  # no command reaches the arm while the latch is set
    for whole, sets, events in seen["checks"]:  # never whole while a set since it began has no event in it
        assert not whole or events >= sets, seen
    if not seen["started_again"]:
        assert seen["latched"] and not seen["armed"], seen
    elif not seen["armed"]:  # the new run was ended: only by a set still in place, recorded as a hold
        assert seen["latched"] and seen["new_run_holds"] >= 1, seen
        assert seen["second_stop_events"] >= 1 or not seen["checks"][-1][0], seen
    else:
        assert not seen["latched"], seen
    assert seen["untold"] == [], seen  # every set made was told
    assert all(whole for whole, _, _ in seen["checks"][-2:]), seen  # and nothing stale is owed: both files whole


def test_a_handler_that_sets_the_latch_inside_a_set_on_its_own_thread_makes_one_set():
    """A signal handler runs on the thread it interrupts: at every line of a hold's set, a second hold runs to its end
    on the same thread (no lock to wait on). One set, one event, one hold, the run ended, nothing owed."""
    code = StopLatch._trip.__code__
    for line in _trip_lines():
        arm = FakeArm()
        arm.connect()
        s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
        file: list = []
        s0._user_event = file.append
        s0.start()
        fired = []

        def tracer(frame, event, arg, line=line, s0=s0, fired=fired):
            if frame.f_code is not code:
                return tracer if event == "call" and frame.f_code.co_name == "_trip" else None
            if event == "line" and frame.f_lineno == line and not fired:
                fired.append(line)
                s0.hold("handler")
            return tracer

        sys.settrace(tracer)
        try:
            s0.hold("interrupted")
        finally:
            sys.settrace(None)
        sets = [e for e in file if e["type"] == "stop_latch_set"]
        assert s0.latched and not s0.armed and len(sets) == 1 and len(s0.holds) == 1, (line, sets, s0.holds)
        assert s0.latch._untold_since(0) == [] and s0.latch.trips == 1, line


def _lines(fn):
    code = fn.__code__
    return sorted({ln for _, _, ln in code.co_lines() if ln is not None and ln > code.co_firstlineno})


@pytest.mark.parametrize("line", _lines(StopLatch.clear))
def test_a_clear_paused_at_any_line_never_hides_a_set(line):
    """A person's clear is paused at ``line`` while a monitor sets the latch: before the clear's store it joins the
    set being cleared, after it it makes a new one. Either way every set has its one event and nothing is owed
    (the live lane saw 8 in 20000 hot runs leave a set with no event and nothing owed, on 1c7c65f and main)."""
    latch = StopLatch()
    events: list = []
    latch.subscribe(lambda e: events.append(e["type"]))
    latch.set("first", "test")
    code = StopLatch.clear.__code__
    at, go = threading.Event(), threading.Event()

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return tracer if event == "call" and frame.f_code.co_name == "clear" else None
        if event == "line" and frame.f_lineno == line and not at.is_set():
            at.set()
            assert go.wait(WAIT_S)
        return tracer

    def person():
        sys.settrace(tracer)
        try:
            latch.clear(PERSON)
        finally:
            sys.settrace(None)

    t = threading.Thread(target=person, daemon=True)
    t.start()
    while not (at.is_set() or not t.is_alive()):
        at.wait(0.001)
    latch.set("monitor", "test")
    go.set()
    t.join(WAIT_S)
    assert not t.is_alive()
    assert events.count("stop_latch_set") == latch.trips, (line, events, latch.trips)
    assert events.count("stop_latch_cleared") == latch.trips - latch.is_set, (line, events)
    assert latch._untold_since(0) == [], line


def _hold_lines_after_the_lock():
    src, first = inspect.getsourcelines(System0.hold)
    ask = first + next(i for i, s in enumerate(src) if "self._lock.acquire" in s)
    return [ln for ln in _lines(System0.hold) if ln > ask]


@pytest.mark.parametrize("line", _hold_lines_after_the_lock())
def test_a_hold_that_gave_up_on_the_lock_never_stops_a_new_runs_watchdog(line):
    """A hold gives up on the busy lock and is paused at ``line``; its run ends at the lock holder's next check, a
    person clears and starts again, then it goes on. The new run is not its run: its watchdog keeps running, no hold
    is recorded for it, and it commands on. On 1c7c65f the hold had read the old run's count before the new start
    and stopped the new run's watchdog (the live lane's note: the next command held with "watchdog is not running")."""
    arm = FakeArm()
    arm.connect()
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))
    s0.start()
    s0.command(np.zeros(6))
    code = System0.hold.__code__
    at, go, done = threading.Event(), threading.Event(), threading.Event()

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return tracer if event == "call" and frame.f_code.co_name == "hold" else None
        if event == "line" and frame.f_lineno == line and not at.is_set():
            at.set()
            assert go.wait(WAIT_S)
        return tracer

    def monitor():
        sys.settrace(tracer)
        try:
            s0.hold("monitor")
        finally:
            sys.settrace(None)
            done.set()

    t = threading.Thread(target=monitor, daemon=True)
    with s0._lock:  # busy past a quarter of the watchdog time: the hold gives up on it
        t.start()
        while not (at.is_set() or done.is_set()):
            at.wait(0.001)
    if not at.is_set():
        t.join(WAIT_S)
        s0.stop()  # nothing left armed: an armed System 0 keeps the heap frozen for later tests (run_if_none_armed)
        pytest.skip(f"line {line} does not run for a hold that gave up on the lock")
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))  # the lock holder's next check ends the first run
    s0.clear_latch(PERSON)
    s0.start()
    holds = len(s0.holds)
    go.set()
    t.join(WAIT_S)
    assert not t.is_alive()
    assert s0.armed and s0._watchdog.alive and len(s0.holds) == holds, (line, s0.armed, s0._watchdog.alive)
    s0.command(np.zeros(6))  # the new run goes on
    s0.hold("end of test")


@pytest.fixture(autouse=True)
def _nothing_left_armed():
    """Every test here leaves no System 0 it made armed: one left armed keeps a later episode from thawing the heap."""
    from rplat.safety import system0

    before = set(system0._ALL.copy())
    yield
    made = [ref() for k, ref in system0._ALL.copy().items() if k not in before]
    armed = [s for s in made if s is not None and s.armed]
    assert armed == [], f"{len(armed)} System 0 left armed"
