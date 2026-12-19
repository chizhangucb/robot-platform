"""Robot checks shared by the robot and simulator conformance tests."""

import numpy as np
from harness import assert_may_move

from rplat.safety.conformance import fake_act
from rplat.slots import EquipmentProfile, Observation


def check_robot_basics(robot, may_move: bool) -> None:
    """Profile and observation always; one small move inside the limits only when ``may_move`` (fakes)."""
    eq = robot.equipment()
    assert isinstance(eq, EquipmentProfile)
    assert eq.dof == len(eq.joint_order) == len(set(eq.joint_order))
    robot.connect()
    obs = robot.observe()
    assert isinstance(obs, Observation)
    q = np.asarray(obs.joints, dtype=float)
    assert q.shape == (eq.dof,) and np.all(np.isfinite(q))
    if not may_move:
        return
    assert_may_move(robot)
    lo, hi = np.asarray(eq.lo), np.asarray(eq.hi)
    target = np.clip(q + 0.01 * (hi - lo), lo, hi)
    fake_act(robot, target)
    after = np.asarray(robot.observe().joints, dtype=float)
    assert after.shape == (eq.dof,) and np.all(np.isfinite(after))
