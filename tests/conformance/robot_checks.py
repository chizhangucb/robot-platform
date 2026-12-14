"""Robot checks shared by the robot, simulator and renderer conformance tests."""
import numpy as np

from rplat.slots import EquipmentProfile, Observation


def check_robot_basics(robot) -> None:
    eq = robot.equipment()
    assert isinstance(eq, EquipmentProfile)
    assert eq.dof == len(eq.joint_order) == len(set(eq.joint_order))
    robot.connect()
    obs = robot.observe()
    assert isinstance(obs, Observation)
    q = np.asarray(obs.joints, dtype=float)
    assert q.shape == (eq.dof,) and np.all(np.isfinite(q))
    lo, hi = np.asarray(eq.lo), np.asarray(eq.hi)
    target = np.clip(q + 0.01 * (hi - lo), lo, hi)
    robot.act(target)
    after = np.asarray(robot.observe().joints, dtype=float)
    assert after.shape == (eq.dof,) and np.all(np.isfinite(after))
