"""System 0 API version 2 (ADR 0014): ``command(..., deadline_ns=)`` refuses a row at or past its deadline, checked
as the last step before the motor write. In memory only."""

import numpy as np
import pytest

from rplat.safety import StopLatched

ROW = [0.1, 0, 0, 0, 0, 0]


def started(make, **kw):
    s0 = make(**kw)
    s0.start()
    return s0


def test_without_a_deadline_nothing_changes(make, clock, robot):
    s0 = started(make)
    clock.tick(0.1)
    st = s0.command(ROW)
    assert not st.stale and np.allclose(robot.sent[-1], ROW) and s0.counts["stale"] == 0


def test_a_row_before_its_deadline_goes_out(make, clock, robot):
    s0 = started(make)
    clock.tick(0.1)
    st = s0.command(ROW, deadline_ns=clock.ns + 1)
    assert not st.stale and np.allclose(st.applied, ROW) and np.allclose(robot.sent[-1], ROW)


@pytest.mark.parametrize("late_ns", [0, 1, 10_000_000])
def test_a_row_at_or_past_its_deadline_is_held(make, clock, robot, late_ns):
    s0 = started(make)
    clock.tick(0.1)
    before = robot.q.copy()
    st = s0.command(ROW, deadline_ns=clock.ns - late_ns)  # 0: exactly at the deadline, strict
    assert st.stale and st.clamped == () and np.allclose(st.applied, before)
    assert np.allclose(robot.sent[-1], before)  # the hold was written: the watchdog stays fed
    assert np.allclose(st.commanded, ROW)  # what was asked stays visible
    assert s0.counts["stale"] == 1 and not s0.latched
    clock.tick(0.1)
    assert not s0.command(ROW, deadline_ns=clock.ns + 1).stale  # not a fault: the next row goes through


def test_a_force_read_that_is_slow_once_cannot_land_a_row_late(make, lim, clock, robot):
    # nothing slow before: the row is in time when command starts, the force read eats the rest
    slow = [False]

    def force():
        if slow[0]:
            clock.tick(0.015)
        return 0.0

    s0 = started(make, limits=lim(max_force=10.0), force=force)
    clock.tick(0.1)
    s0.command(ROW, deadline_ns=clock.ns + 10_000_000)
    clock.tick(0.1)
    slow[0] = True
    before, sent = robot.q.copy(), len(robot.sent)
    st = s0.command([0.2, 0, 0, 0, 0, 0], deadline_ns=clock.ns + 10_000_000)
    assert st.stale and np.allclose(robot.sent[-1], before) and len(robot.sent) == sent + 1


def test_a_slow_forward_kinematics_cannot_land_a_row_late(make, lim, clock, robot):
    def fk(q):
        clock.tick(0.015)
        return np.zeros(3)

    s0 = started(make, limits=lim(workspace=((-1, -1, -1), (1, 1, 1))), fk=fk)
    clock.tick(0.1)
    st = s0.command(ROW, deadline_ns=clock.ns + 10_000_000)
    assert st.stale


def test_a_stop_still_wins_over_a_stale_row(make, clock):
    s0 = started(make)
    clock.tick(0.1)
    s0.hold("operator stop")
    with pytest.raises(StopLatched):
        s0.command(ROW, deadline_ns=clock.ns - 1)
