"""System 0's leader calls (``leader_torque``, ``sync_leader``) do their leader I/O outside the lock ``hold`` takes: a
leader stuck in a read or a write never delays a hold, and a stop that lands before the I/O starts refuses it. Before,
the I/O ran under that lock and a hold waited a quarter of the watchdog time for it (B04 round 1, R1)."""

import threading
import time

import pytest

from rplat import slots
from rplat.safety import StopLatched

SYNC = "sync_to"  # the leader's write, named as a string: only System 0 calls it (tests/rules)


@pytest.fixture
def leader():
    t = slots.create("teleop", "fake")
    t.connect()
    return t


def stall(dev, name, s0, seen):
    """``dev.name`` stalls on its next call until another thread's hold returns (2 s at most)."""
    real = getattr(dev, name)

    def stalled(*a):
        if "hold_s" not in seen:

            def hold():
                t0 = time.monotonic()
                s0.hold("operator stop while the leader is stalled")
                seen["hold_s"] = time.monotonic() - t0

            th = threading.Thread(target=hold)
            th.start()
            th.join(2.0)
            seen["latched_in_stall"] = s0.latched
        return real(*a)

    setattr(dev, name, stalled)


@pytest.mark.parametrize("call,io", [("torque", "torque_leader"), ("sync", "read"), ("sync", "sync_to")])
def test_a_stalled_leader_never_delays_a_hold(make, leader, robot, clock, call, io):
    s0 = make(teleop=leader, limits=None)
    s0.start()
    if call == "sync":
        s0.leader_torque(True)
        if io == "sync_to":
            s0.sync_leader([0.0] * 6)  # the first sync reads the leader; this one only writes
    seen: dict = {}
    stall(leader, io, s0, seen)
    with pytest.raises(StopLatched):
        if call == "torque":
            s0.leader_torque(True)
            s0.leader_torque(False)  # the stalled write went out (it started before the stop); the next is refused
        else:
            clock.tick(0.02)
            s0.sync_leader([0.1] * 6)
            s0.sync_leader([0.1] * 6)
    assert seen["latched_in_stall"] is True
    assert seen["hold_s"] < s0.limits.watchdog_s / 8, seen
    assert s0.holds and not s0.armed


def test_a_stop_during_the_first_sync_read_refuses_the_write(make, leader):
    """The latch is set while the leader is read (a button, from another thread): the write never starts."""
    s0 = make(teleop=leader)
    s0.start()
    s0.leader_torque(True)
    writes = []
    real_read, real_sync = leader.read, getattr(leader, SYNC)

    def read():
        s0.latch.set("button", "test")
        return real_read()

    leader.read = read
    setattr(leader, SYNC, lambda v: (writes.append(v), real_sync(v)))
    with pytest.raises(StopLatched):
        s0.sync_leader([0.0] * 6)
    assert writes == [] and not s0.armed


def test_a_sync_in_flight_across_a_hold_never_restores_the_leader_baseline(make, leader, clock):
    """A hold during the write drops the leader baseline: after a person clears the latch and motion starts again,
    the next sync reads the leader again rather than counting from the write that was in flight."""
    from rplat.slots import Identity

    s0 = make(teleop=leader)
    s0.start()
    s0.leader_torque(True)
    s0.sync_leader([0.0] * 6)
    real = getattr(leader, SYNC)
    setattr(leader, SYNC, lambda v: (s0.hold("stop during the leader write"), real(v)))
    clock.tick(0.02)
    s0.sync_leader([0.1] * 6)  # the write had started: it is not refused, and the hold ends the start
    setattr(leader, SYNC, real)
    assert s0.latched and s0._leader_prev is None
    s0.clear_latch(Identity(kind="person", subject="op"))
    s0.start()
    s0.leader_torque(True)
    reads = []
    real_read = leader.read
    leader.read = lambda: (reads.append(1), real_read())[1]
    s0.sync_leader([0.0] * 6)
    assert reads == [1]
