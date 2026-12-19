"""System 0 takes ``leader_torque(True)`` while latched and while not started (CHI-1409, ADR 0022).

A person holds a leader with its torque off while they drive. A stop, an interrupt, a fault or an episode end leaves
System 0 latched or not started, and before this it refused torque on, so a real leader with no hand on it fell. On
is the safe direction: the adapter sets each goal to the present pose before torque on, so nothing moves. Off is
still refused while latched or not started, and so is every other write."""
import threading
import time

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.robot._feetech import ADDR_GOAL, ADDR_TORQUE
from rplat.adapters.robot.so101 import SO101FakeBus
from rplat.adapters.teleop.so101_leader import SO101LeaderFakeBus
from rplat.safety import NotStarted, SafetyLimits, StopLatched, System0
from rplat.slots import Identity

TORQUE = "torque_leader"  # the leader's write, named as a string: only System 0 calls it (tests/rules)


@pytest.fixture
def leader():
    t = slots.create("teleop", "fake")
    t.connect()
    return t


@pytest.fixture
def plc():
    p = slots.create("line_io", "fake")
    p.connect()
    return p


def stopped(s0, how):
    """System 0 in the named stopped state: latched mid-run, latched and cleared (not started), stopped, never
    started."""
    if how == "never_started":
        return
    s0.start()
    if how == "latched":
        s0.hold("operator stop while the person drives")
    elif how == "cleared":
        s0.hold("operator stop")
        s0.clear_latch(Identity(kind="person", subject="op"))
    else:
        s0.stop()


STOPPED = ["latched", "cleared", "stopped", "never_started"]


@pytest.mark.parametrize("how", STOPPED)
def test_leader_torque_on_is_written_while_latched_or_not_started(make, leader, how):
    s0 = make(teleop=leader)
    stopped(s0, how)
    assert leader.torque is False
    latched, holds, sent = s0.latched, len(s0.holds), list(s0.robot.sent)
    s0.leader_torque(True)
    assert leader.torque is True
    assert not s0.armed and s0.latched is latched and len(s0.holds) == holds and s0.robot.sent == sent


@pytest.mark.parametrize("how", STOPPED)
def test_leader_torque_off_is_still_refused_while_latched_or_not_started(make, leader, how):
    s0 = make(teleop=leader)
    if how != "never_started":
        s0.start()
        s0.leader_torque(True)
        if how == "latched":
            s0.hold("operator stop")
        elif how == "cleared":
            s0.hold("operator stop")
            s0.clear_latch(Identity(kind="person", subject="op"))
        else:
            s0.stop()
    else:
        leader.torque = True  # in-memory state setup: a leader left on by a past run
    with pytest.raises(StopLatched if how == "latched" else NotStarted):
        s0.leader_torque(False)
    assert leader.torque is True


def test_torque_on_on_a_real_bus_while_latched_holds_the_leader_where_it_is():
    """The SO-101 leader over the fake Feetech bus: torque on while latched sets each goal to the present pose,
    then torque 1, and nothing is sent to the arm."""
    robot = SO101FakeBus()
    robot.connect()
    lead = SO101LeaderFakeBus()
    lead.connect()
    s0 = System0(robot, SafetyLimits.from_equipment(robot.equipment(), watchdog_s=1.0, max_step=0.05), teleop=lead)
    s0.start()
    s0.leader_torque(True)
    s0.leader_torque(False)  # the person has it
    s0.hold("operator stop while the person drives")
    arm_goals = robot.fake_bus.writes(ADDR_GOAL)
    present = {i: s.regs[ADDR_GOAL] for i, s in lead.fake_bus.servos.items()}
    s0.leader_torque(True)
    assert sorted({s.regs[ADDR_TORQUE] for s in lead.fake_bus.servos.values()}) == [1]
    assert {i: s.regs[ADDR_GOAL] for i, s in lead.fake_bus.servos.items()} == present
    assert robot.fake_bus.writes(ADDR_GOAL) == arm_goals and s0.latched and not s0.armed


@pytest.mark.parametrize("how", ["latched", "stopped"])
def test_torque_on_while_latched_writes_outside_the_hold_lock(make, leader, how):
    """A stalled torque-on write while latched or stopped never delays a hold from another thread."""
    s0 = make(teleop=leader)
    stopped(s0, how)
    seen: dict = {}
    real = getattr(leader, TORQUE)

    def stalled(on):
        def hold():
            t0 = time.monotonic()
            s0.hold("another stop while the leader is stalled")
            seen["hold_s"] = time.monotonic() - t0
        th = threading.Thread(target=hold)
        th.start()
        th.join(2.0)
        return real(on)

    setattr(leader, TORQUE, stalled)
    s0.leader_torque(True)
    assert leader.torque is True and s0.latched
    assert seen["hold_s"] < s0.limits.watchdog_s / 8, seen


@pytest.mark.parametrize("how", ["latched", "stopped", "never_started"])
def test_a_failed_torque_on_while_latched_or_not_started_holds_and_is_recorded(make, leader, how):
    events = []
    s0 = make(teleop=leader, on_event=events.append)
    stopped(s0, how)
    leader.disconnect()
    with pytest.raises(RuntimeError, match="not connected"):
        s0.leader_torque(True)
    failed = [e for e in events if e["type"] == "leader_torque_failed"]
    assert len(failed) == 1 and failed[0]["on"] is True and "not connected" in failed[0]["reason"], events
    assert s0.latched and not s0.armed
    if how != "latched":  # the hold set the latch, and its event names the failed write
        assert "leader torque failed" in s0.latch.reason


def test_a_failed_torque_on_in_a_run_holds_and_is_recorded(make, leader):
    events = []
    s0 = make(teleop=leader, on_event=events.append)
    s0.start()
    leader.disconnect()
    with pytest.raises(RuntimeError, match="not connected"):
        s0.leader_torque(True)
    assert "leader torque failed" in s0.holds[-1]["reason"] and s0.latched and not s0.armed
    assert [e["reason"] for e in events if e["type"] == "leader_torque_failed"] == [s0.holds[-1]["reason"]]


def test_a_stop_that_lands_as_a_torque_on_write_fails_never_hides_the_failure(make, leader):
    """Codex r1: a stop from another thread lands after the write failed and before System 0's hold, so the hold
    joins that stop's latch and records nothing of the failure. The failure is still recorded, by name."""
    events = []
    s0 = make(teleop=leader, on_event=events.append)
    s0.start()
    real_hold = s0.hold

    def hold(why):
        if why.startswith("leader torque failed"):  # the failure's own hold: another thread's stop lands first
            th = threading.Thread(target=real_hold, args=("concurrent operator stop",))
            th.start()
            th.join(2.0)
        real_hold(why)

    s0.hold = hold
    setattr(leader, TORQUE, lambda on: (_ for _ in ()).throw(RuntimeError("leader bus gone")))
    with pytest.raises(RuntimeError, match="leader bus gone"):
        s0.leader_torque(True)
    assert [h["reason"] for h in s0.holds] == ["concurrent operator stop"]  # the hold joined it
    failed = [e for e in events if e["type"] == "leader_torque_failed"]
    assert len(failed) == 1 and "leader bus gone" in failed[0]["reason"], events


def test_a_listener_that_raises_never_hides_the_write_error(make, leader):
    def listener(e):
        if e["type"] == "leader_torque_failed":
            raise OSError("session file closed")

    s0 = make(teleop=leader, on_event=listener)
    stopped(s0, "latched")
    leader.disconnect()
    with pytest.raises(RuntimeError, match="not connected"):
        s0.leader_torque(True)
    assert any(e["type"] == "leader_torque_failed" for e in s0.events)


@pytest.mark.parametrize("stop", ["stop", "stop_and_start", "hold"])
def test_a_stop_between_the_gate_and_the_write_never_keeps_torque_on_from_going_out(make, leader, stop):
    """Off is refused by a stop since its gate (``test_leader_call_never_outlives_its_run``); on goes out."""
    s0 = make(teleop=leader)
    s0.start()
    real = getattr(leader, TORQUE)

    def stop_first(on):
        if stop == "hold":
            s0.hold("operator stop as torque on goes out")
        else:
            s0.stop()
            if stop == "stop_and_start":
                s0.start()
        return real(on)

    setattr(leader, TORQUE, stop_first)
    s0.leader_torque(True)
    assert leader.torque is True
    assert s0.armed is (stop == "stop_and_start") and s0.latched is (stop == "hold")


@pytest.mark.parametrize("how", STOPPED)
def test_torque_on_while_stopped_lets_no_other_write_through(make, leader, plc, robot, how):
    """The exit predicate's other half: after torque on while latched or not started, every other write is still
    refused, and nothing reaches the arm, the leader's goals or the line."""
    s0 = make(teleop=leader, line=plc)
    stopped(s0, how)
    sent = list(s0.robot.sent)  # a run that started may have written before it stopped: only what comes after counts
    s0.leader_torque(True)
    refusal = StopLatched if how == "latched" else NotStarted
    values = leader._values
    for write in (lambda: s0.command(robot.q), lambda: s0.sync_leader([0.1] * 6),
                  lambda: s0.line_output("done", True), lambda: s0.leader_torque(False)):
        with pytest.raises(refusal):
            write()
    assert s0.robot.sent == sent
    assert leader._values == values and leader.torque is True and not plc.read("done") and not s0.armed


def test_a_failed_torque_off_holds_and_is_recorded_as_on_is(make, leader):
    """CHI-1449: a failed off write is recorded by name too (``leader_torque_failed``, ``on`` False), so a stop that
    lands as it fails never hides the failure, the same as for on."""
    events = []
    s0 = make(teleop=leader, on_event=events.append)
    s0.start()
    s0.leader_torque(True)
    real_hold = s0.hold

    def hold(why):
        if why.startswith("leader torque failed"):  # the failure's own hold: another thread's stop lands first
            th = threading.Thread(target=real_hold, args=("concurrent operator stop",))
            th.start()
            th.join(2.0)
        real_hold(why)

    s0.hold = hold
    setattr(leader, TORQUE, lambda on: (_ for _ in ()).throw(RuntimeError("leader bus gone")))
    with pytest.raises(RuntimeError, match="leader bus gone"):
        s0.leader_torque(False)
    assert [h["reason"] for h in s0.holds] == ["concurrent operator stop"] and s0.latched and not s0.armed
    failed = [e for e in events if e["type"] == "leader_torque_failed"]
    assert len(failed) == 1 and failed[0]["on"] is False and "leader bus gone" in failed[0]["reason"], events


def test_torque_on_while_latched_still_refuses_a_leader_swapped_since_build():
    """On a fake rig a device that is not the fake it was at build refuses torque on too: System 0 is built again
    for a real one."""
    from rplat.adapters.robot._fake_feetech import FakeFeetechBus

    robot = SO101FakeBus()
    robot.connect()
    lead = SO101LeaderFakeBus()
    lead.connect()
    s0 = System0(robot, SafetyLimits.from_equipment(robot.equipment(), watchdog_s=1.0, max_step=0.05), teleop=lead)
    s0.start()
    s0.hold("operator stop")
    other = FakeFeetechBus.so101(torque=False)
    lead._leader.bus.t = other  # the leader now talks to a bus that is not its own fake bus
    with pytest.raises(StopLatched, match="not the fake it was at build"):
        s0.leader_torque(True)
    assert other.writes(ADDR_TORQUE) == 0 and np.all([s.regs[ADDR_TORQUE] == 0 for s in other.servos.values()])
