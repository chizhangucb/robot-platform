"""A stop lands within its 10 ms while a caller commands System 0 back to back (CHI-1130).

One thread commands with no gap between calls (sim time on fakes, where nothing paces the loop); another calls
``hold()``. On main the hold waited for the command lock, which the commanding thread re-took within microseconds,
so the latch was set only after a quarter of the watchdog time (p50 64 to 75 ms with a 0.3 s watchdog) while
thousands of writes went out. Now the latch is set first and the final gate refuses every write after it; at most
the one write already past its gate completes (ADR 0007).
"""

import threading
import time

import numpy as np
import pytest

from rplat.adapters.robot.fake import FakeArm
from rplat.safety import NotStarted, SafetyLimits, StopLatched, System0

STOP_MS = 10.0  # what a stop may wait
TRIALS = 40
WATCHDOG_S = 0.3  # the measured case: a hold on main waited up to watchdog_s / 4 = 75 ms


class Clock:
    """Sim time that never moves: the watchdog never trips on its own and nothing paces the commands."""

    def __init__(self):
        self.ns = 1_000_000_000

    def __call__(self):
        return self.ns


class TimedArm(FakeArm):
    """The fake arm, noting when each write starts."""

    FAKE = True

    def __init__(self):
        super().__init__()
        self.starts: list[int] = []

    def act(self, target):
        self.starts.append(time.perf_counter_ns())
        t = self._target(target)
        self.sent.append(t.copy())
        self.q = t.copy()


def one_stop(keep_commanding: bool) -> dict:
    arm = TimedArm()
    arm.connect()
    s0 = System0(
        arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=WATCHDOG_S, max_step=10.0), clock_ns=Clock()
    )
    latched_at: list[int] = []
    trip = s0.latch._trip

    def timed_trip(*a, **k):
        out = trip(*a, **k)
        latched_at.append(time.perf_counter_ns())
        return out

    s0.latch._trip = timed_trip
    s0.start()
    writing, quit_ = threading.Event(), threading.Event()
    q = np.zeros(6)

    def back_to_back():
        while not quit_.is_set():
            try:
                s0.command(q)
            except (StopLatched, NotStarted):
                if not keep_commanding:
                    return
            if len(arm.starts) >= 50:
                writing.set()

    c = threading.Thread(target=back_to_back)
    c.start()
    assert writing.wait(5.0)
    t0 = time.perf_counter_ns()
    s0.hold("monitor")
    t1 = time.perf_counter_ns()
    quit_.set()
    c.join(5.0)
    assert not c.is_alive()
    s0.stop()
    tl = latched_at[0]
    return {
        "latch_ms": (tl - t0) / 1e6,
        "hold_ms": (t1 - t0) / 1e6,
        "after_latch": sum(1 for t in arm.starts if t > tl),
        "armed": s0.armed,
        "holds": len(s0.holds),
    }


def p99(xs: list[float]) -> float:
    return sorted(xs)[max(0, int(round(0.99 * len(xs))) - 1)]


@pytest.mark.stop_budget_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)
def test_a_stop_latches_within_its_budget_while_commands_come_back_to_back():
    """The stop latch is set within 10 ms of hold() (p99), hold() returns within it, and no write starts after the
    latch but the one already past its final gate."""
    runs = [one_stop(keep_commanding=False) for _ in range(TRIALS)]
    latch = [r["latch_ms"] for r in runs]
    held = [r["hold_ms"] for r in runs]
    assert p99(latch) < STOP_MS, sorted(latch)[-5:]
    assert p99(held) < STOP_MS, sorted(held)[-5:]
    assert max(r["after_latch"] for r in runs) <= 1, [r["after_latch"] for r in runs]
    assert not any(r["armed"] for r in runs) and all(r["holds"] == 1 for r in runs)


@pytest.mark.stop_budget_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)
def test_a_caller_that_keeps_commanding_after_the_stop_gets_nothing_to_the_arm():
    """A caller that catches the refusal and commands again: the stop still latches at once and nothing after the
    latch reaches the arm but the write already past its gate. hold() itself may wait for the lock (the caller
    keeps taking it), never past a quarter of the watchdog time."""
    runs = [one_stop(keep_commanding=True) for _ in range(TRIALS)]
    latch = [r["latch_ms"] for r in runs]
    assert p99(latch) < STOP_MS, sorted(latch)[-5:]
    assert max(r["hold_ms"] for r in runs) < WATCHDOG_S / 4 * 1e3 + STOP_MS
    assert max(r["after_latch"] for r in runs) <= 1, [r["after_latch"] for r in runs]
    assert not any(r["armed"] for r in runs) and all(r["holds"] == 1 for r in runs)
