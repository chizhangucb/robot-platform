"""Robot conformance: equipment profile, observe and act, and each declared capability."""

import numpy as np
import pytest
from harness import assert_may_move, lacks, may_move, needs, needs_motion, slot_targets
from robot_checks import check_robot_basics

from rplat.safety.conformance import fake_act, fake_reset_scene, fake_set_torque
from rplat.slots import Unsupported

pytestmark = slot_targets("robot")


@pytest.fixture
def robot(adapter):
    adapter.connect()
    yield adapter
    adapter.disconnect()


def test_basics(adapter):
    check_robot_basics(adapter, may_move(adapter))
    adapter.disconnect()


def test_a_real_robot_names_its_hardware(adapter):
    if not adapter.FAKE:
        assert any(r.startswith("hardware:") for r in adapter.REQUIRES)


def test_equipment_profile_is_complete(adapter):
    eq = adapter.equipment()
    for arm in eq.arms:
        assert arm.serial.strip(), "bind by unique id, never OS index"
        assert arm.rate_hz > 0 and arm.command_spaces
        for j in arm.joints:
            assert j.lo < j.hi
    assert eq.lo == [j.lo for a in eq.arms for j in a.joints]


def test_devices_bind_every_arm_by_serial(adapter):
    eq = adapter.equipment()
    devs = {d["role"]: d for d in adapter.devices()}
    for arm in eq.arms:
        assert arm.role in devs and devs[arm.role]["serial"] == arm.serial


def test_act_refuses_a_wrong_shape_or_non_finite_target(robot):
    needs_motion(robot)
    assert_may_move(robot)
    dof = robot.equipment().dof
    for bad in (np.zeros(dof + 1), np.zeros(max(dof - 1, 0)), np.full(dof, np.nan), np.full(dof, np.inf)):
        with pytest.raises(ValueError):
            fake_act(robot, bad)


def test_reset_scene(robot):
    needs(robot, "reset_scene")
    needs_motion(robot)
    fake_reset_scene(robot, None)
    q = np.asarray(robot.observe().joints, dtype=float)
    assert np.all(np.isfinite(q))
    fake_act(robot, q)  # torque is still on: a reset never turns it off


def test_success_signal(robot):
    needs(robot, "success_signal")
    assert isinstance(robot.task_success(), bool)


def test_disconnect_keeps_the_pose_and_torque(robot):
    """A disconnect never moves the arm or turns torque off (the LeRobot SO-101 default does: B13 must not)."""
    needs_motion(robot)
    assert_may_move(robot)
    before = np.asarray(robot.observe().joints, dtype=float)
    robot.disconnect()
    robot.connect()
    after = np.asarray(robot.observe().joints, dtype=float)
    assert np.allclose(before, after)
    fake_act(robot, after)  # with torque off this raises RuntimeError


def test_observation_time_is_the_station_monotonic_clock(robot):
    import time

    t = robot.observe().t
    assert abs(time.monotonic() - t) < 1.0


def test_torque_control(robot):
    needs(robot, "torque_control")
    needs_motion(robot)
    assert_may_move(robot)
    q = np.asarray(robot.observe().joints, dtype=float)
    fake_set_torque(robot, False)
    with pytest.raises(RuntimeError):
        fake_act(robot, q)  # torque off: the arm does not move
    fake_set_torque(robot, True)
    fake_act(robot, q)


def test_ee_pose(robot):
    needs(robot, "ee_pose")
    arm = robot.equipment().arms[0]
    q = robot.solve_ik(arm.role, (0.2, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0))
    assert len(q) == len(arm.joints)


@pytest.mark.parametrize(
    "cap,call",
    [
        ("reset_scene", lambda r: fake_reset_scene(r, None)),
        ("success_signal", lambda r: r.task_success()),
        ("ee_pose", lambda r: r.solve_ik("x", (0.0,) * 7)),
        ("torque_control", lambda r: fake_set_torque(r, True)),
    ],
)
def test_undeclared_capabilities_are_refused(robot, cap, call):
    lacks(robot, cap)
    with pytest.raises(Unsupported):
        call(robot)
