"""A leader call (``leader_torque``, ``sync_leader``) started before a stop never lands after it. Each call captures
System 0's run (bumped on every start, stop and hold) and the latch's trip count at its gate, and checks both again
right before every leader read or write and right after the first-sync read returns: a stop, or a stop and a new
start, in between refuses the call by name and nothing is written (B04 round 2, F1).

Before, ``stop()`` moved neither the trip count nor anything the call checked, and ``start()`` reset the count the
call compared with, so an old call passed every check in the new run: a stale first-sync read sent the leader a pose
0.8 rad from where it was (max step 0.05), and a torque-off landed after ``stop()`` returned."""

import threading

import numpy as np
import pytest

from rplat import slots
from rplat.safety import NotStarted, StopLatched
from rplat.slots import Identity

SYNC = "sync_to"  # the leader's writes, named as strings: only System 0 calls them (tests/rules)
TORQUE = "torque_leader"


@pytest.fixture
def leader():
    t = slots.create("teleop", "fake")
    t.connect()
    return t


def record(leader):
    """Every leader write from here on: (what, value)."""
    writes = []
    real_sync, real_torque = getattr(leader, SYNC), getattr(leader, TORQUE)
    setattr(leader, SYNC, lambda v: (writes.append(("sync", tuple(v))), real_sync(v))[1])
    setattr(leader, TORQUE, lambda on: (writes.append(("torque", bool(on))), real_torque(on))[1])
    return writes


def test_a_first_sync_read_from_before_a_stop_and_start_never_moves_the_leader(make, leader, lim, clock):
    """Codex probe: the first-sync read stalls near zero; stop(); the person moves the leader to 0.8; start(); the
    old read returns. Its pose is from the run that ended: refused by name, nothing sent, no 0.8 jump."""
    s0 = make(teleop=leader, limits=lim(max_step=0.05))
    s0.start()
    s0.leader_torque(True)
    started, finish = threading.Event(), threading.Event()
    real_read = leader.read

    def stalled_read():
        snap = real_read()
        started.set()
        assert finish.wait(3.0)
        return snap

    leader.read = stalled_read
    writes = record(leader)
    errors = []

    def old_sync():
        try:
            s0.sync_leader([0.0] * 6)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    th = threading.Thread(target=old_sync)
    th.start()
    assert started.wait(3.0)
    s0.stop()
    leader._values = (0.8,) * 6
    clock.tick(0.02)
    s0.start()
    finish.set()
    th.join(3.0)
    assert not th.is_alive()
    assert writes == []
    assert len(errors) == 1 and isinstance(errors[0], NotStarted), errors
    assert "stopped and started again" in str(errors[0]) and "nothing was written" in str(errors[0])
    assert np.allclose(leader._values, 0.8)
    assert s0.armed and not s0.latched  # the new run is untouched
    leader.read = real_read
    s0.sync_leader([0.8] * 6)  # the new run's first sync reads the leader where it really is (the fake drifts)
    assert len(writes) == 1 and writes[0][0] == "sync" and np.allclose(writes[0][1], 0.8, atol=0.05)


@pytest.mark.parametrize("restart", [False, True], ids=["stop", "stop_and_start"])
@pytest.mark.parametrize("site", ["torque_off", "first_sync_read", "sync_write", "cue_write"])
def test_a_stop_before_the_leader_io_starts_refuses_it(make, leader, clock, site, restart):
    """Codex probe: stop() (and, in one case, a new start()) returns between a leader call's gate and its I/O. Every
    leader site refuses: no read, no write, named. Torque on is not among them: it goes out whatever came since its
    gate (ADR 0022, ``test_leader_torque_on_while_stopped.py``)."""
    s0 = make(teleop=leader)
    s0.start()
    s0.leader_torque(True)
    if site in ("sync_write", "cue_write"):
        s0.sync_leader([0.0] * 6)  # the baseline is read: these only write
        if site == "cue_write":
            clock.tick(0.02)
            s0.sync_leader([0.0] * 6)  # the cue holds the leader where it matched: the same write again
    clock.tick(0.02)
    torque_before = leader.torque
    writes, reads = record(leader), []
    real_read = leader.read
    leader.read = lambda: (reads.append(1), real_read())[1]
    real_io = s0._leader_io

    def stop_first(*a, **kw):
        s0.stop()
        if restart:
            s0.start()
        return real_io(*a, **kw)

    s0._leader_io = stop_first
    with pytest.raises(NotStarted) as e:
        if site == "torque_off":
            s0.leader_torque(False)
        else:
            s0.sync_leader([0.05] * 6)
    assert writes == [] and reads == []
    assert leader.torque is torque_before
    assert "since this leader call began" in str(e.value) and "nothing was written" in str(e.value)
    assert s0.armed is restart and not s0.latched


def test_a_latch_set_and_cleared_with_a_new_start_during_the_read_refuses_the_write(make, leader, clock):
    """The latch is set during the first-sync read, a person clears it and motion starts again before the read
    returns: the call names the stop and writes nothing (the trip count moved)."""
    s0 = make(teleop=leader)
    s0.start()
    s0.leader_torque(True)
    writes = record(leader)
    real_read = leader.read

    def read():
        s0.hold("operator stop during the read")
        s0.clear_latch(Identity(kind="person", subject="op"))
        s0.start()
        return real_read()

    leader.read = read
    with pytest.raises(StopLatched) as e:
        s0.sync_leader([0.0] * 6)
    assert writes == []
    assert "operator stop during the read" in str(e.value) and "nothing was written" in str(e.value)
    assert s0.armed and not s0.latched
