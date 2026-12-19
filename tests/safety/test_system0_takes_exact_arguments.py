"""System 0 takes a caller's argument as it is or refuses it by name: it never turns one into a bool or a number.

B13 round 1: ``leader_torque("off")`` went through ``bool(...)`` and turned the leader's torque on. Every leader
torque request that is not exactly True or False (a numpy bool too) is refused before the gate and writes nothing.
The sweep of System 0 found one more coercion of the same kind: ``np.asarray`` reads a True among a command's or a
leader sync's numbers as 1.0, and a bool deadline reads as 1 ns; each is refused by name now."""

import numpy as np
import pytest

from rplat.adapters.robot._feetech import ADDR_GOAL, ADDR_TORQUE
from rplat.adapters.robot.so101 import SO101FakeBus
from rplat.adapters.teleop.so101_leader import SO101LeaderFakeBus
from rplat.safety import NotStarted, SafetyLimits, System0

NOT_BOOLS = [
    "off",
    "on",
    "False",
    "True",
    0,
    1,
    0.0001,
    None,
    [0],
    [],
    (),
    np.bool_(False),
    np.bool_(True),
    np.array(True),
]


@pytest.fixture
def rig():
    robot = SO101FakeBus()
    robot.connect()
    leader = SO101LeaderFakeBus()
    leader.connect()
    s0 = System0(robot, SafetyLimits.from_equipment(robot.equipment(), watchdog_s=1.0, max_step=0.05), teleop=leader)
    yield robot, leader, s0
    s0.stop()


def torque_registers(dev):
    return sorted({s.regs[ADDR_TORQUE] for s in dev.fake_bus.servos.values()})


@pytest.mark.parametrize("on", NOT_BOOLS, ids=repr)
def test_a_leader_torque_request_that_is_not_exactly_true_or_false_is_refused_and_writes_nothing(rig, on):
    robot, leader, s0 = rig
    s0.start()
    with pytest.raises(ValueError, match="leader torque is True or False"):
        s0.leader_torque(on)
    assert leader.fake_bus.writes(ADDR_TORQUE) == 0 and torque_registers(leader) == [0]
    assert s0.armed and not s0.latched  # a caller's mistake, refused before the gate: nothing to stop


@pytest.mark.parametrize("on", ["off", 0, np.bool_(False)], ids=repr)
def test_the_refusal_comes_before_the_gate(rig, on):
    robot, leader, s0 = rig  # not started: the type is refused first, by name
    with pytest.raises(ValueError, match="True or False"):
        s0.leader_torque(on)
    with pytest.raises(NotStarted):
        s0.leader_torque(False)  # on is taken while not started (ADR 0022); off is the gate's to refuse


def test_true_and_false_still_turn_the_leader_on_and_off(rig):
    robot, leader, s0 = rig
    s0.start()
    s0.leader_torque(True)
    assert torque_registers(leader) == [1]
    s0.leader_torque(False)
    assert torque_registers(leader) == [0]


@pytest.mark.parametrize(
    "target",
    [
        [True, 0, 0, 0, 0, 0.1],
        [0, 0, 0, 0, np.bool_(False), 0.1],
        [0, 0, 0, 0, 0, np.array(True)],
        np.ones(6, dtype=bool),
    ],
    ids=repr,
)
def test_a_command_with_a_bool_among_its_numbers_is_refused_and_writes_nothing(rig, target):
    robot, leader, s0 = rig
    s0.start()
    goals = robot.fake_bus.writes(ADDR_GOAL)
    with pytest.raises(ValueError, match="True or False|limits need numbers"):
        s0.command(target)
    assert robot.fake_bus.writes(ADDR_GOAL) == goals and s0.latched  # a bad command holds, as before


def test_a_leader_sync_with_a_bool_among_its_numbers_is_refused(rig):
    robot, leader, s0 = rig
    s0.start()
    s0.leader_torque(True)
    goals = leader.fake_bus.writes(ADDR_GOAL)
    with pytest.raises(ValueError, match="finite numbers"):
        s0.sync_leader([True, 0, 0, 0, 0, 0.1])
    assert leader.fake_bus.writes(ADDR_GOAL) == goals


@pytest.mark.parametrize("deadline", [True, np.bool_(True), 1e18, "1"], ids=repr)
def test_a_deadline_that_is_not_a_whole_number_of_ns_is_refused(rig, deadline):
    robot, leader, s0 = rig
    s0.start()
    goals = robot.fake_bus.writes(ADDR_GOAL)
    with pytest.raises(ValueError, match="deadline_ns"):
        s0.command(np.zeros(6) + [0, 0, 0, 0, 0, 0.1], deadline_ns=deadline)
    assert robot.fake_bus.writes(ADDR_GOAL) == goals


def test_a_whole_number_deadline_still_works(rig):
    robot, leader, s0 = rig
    s0.start()
    assert s0.command(np.zeros(6) + [0, 0, 0, 0, 0, 0.1], deadline_ns=np.int64(2**62)).stale is False
