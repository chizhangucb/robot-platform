"""A hold sets the stop latch first, before it waits for System 0's command lock (CHI-1130).

``command()`` holds that lock for its whole body, the arm write included. A caller commanding back to back re-takes it
within microseconds (``threading.Lock`` does not queue waiters fairly), so a hold that took the lock before latching
waited up to a quarter of the watchdog time while thousands of writes went out. Now the latch is set lock free, as a
stop signal sets it, and every write's final gate refuses after it. The order is checked here with a lock that logs
who asked for it and when, so no test here depends on how fast a thread is scheduled.
"""
import threading

import numpy as np
import pytest

from rplat.adapters.robot.fake import FakeArm
from rplat.safety import NotStarted, SafetyLimits, StopLatched, System0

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
