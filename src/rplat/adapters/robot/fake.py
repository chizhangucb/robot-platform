"""In-memory robot: one six-joint arm plus a leader, position control that reaches its target at once."""
from __future__ import annotations

import math
from typing import Any

from rplat.slots import ArmProfile, EquipmentProfile, JointSpec, Observation, Robot, register

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def fake_equipment(role: str = "follower") -> EquipmentProfile:
    joints = tuple(JointSpec(n, -math.pi, math.pi, max_velocity=3.0) for n in JOINTS[:5])
    joints += (JointSpec("gripper", 0.0, 1.0, units="normalized"),)
    arm = ArmProfile(role=role, joints=joints, command_spaces=("joint_position",), rate_hz=100.0,
                     serial=f"fake-{role}-0001", model="fake6")
    return EquipmentProfile(arms=(arm,), model="fake6")


class FakeArm(Robot):
    """The arm itself, unregistered: the fake simulator and renderer build their own."""

    CAPABILITIES = frozenset({"reset_scene", "success_signal", "leader"})

    def __init__(self, role: str = "follower"):
        import numpy as np

        self._eq = fake_equipment(role)
        self.joint_names = [j.name for j in self._eq.arms[0].joints]
        self.q = np.zeros(self._eq.dof)
        self.leader_q = np.zeros(self._eq.dof)
        self.leader_torque = False
        self.connected = False
        self.ticks = 0
        self.scene: Any = None
        self.sent: list[Any] = []

    def equipment(self) -> EquipmentProfile:
        return self._eq

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def _target(self, target: Any) -> Any:
        import numpy as np

        if not self.connected:
            raise RuntimeError("robot is not connected")
        t = np.asarray(target, dtype=float)
        if t.shape != (self._eq.dof,):
            raise ValueError(f"target has shape {t.shape}, this robot takes ({self._eq.dof},)")
        if not np.all(np.isfinite(t)):
            raise ValueError("target holds NaN or infinity")
        return t

    def observe(self) -> Observation:
        if not self.connected:
            raise RuntimeError("robot is not connected")
        self.ticks += 1
        return Observation(t=self.ticks * 0.01, joints=self.q.copy(), leader_joints=self.leader_q.copy())

    def act(self, action: Any) -> None:
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()

    def devices(self) -> list[dict[str, Any]]:
        arm = self._eq.arms[0]
        return [{"role": arm.role, "kind": "arm", "serial": arm.serial},
                {"role": "leader", "kind": "teleop", "serial": "fake-leader-0001"}]

    def reset(self, initial_condition: Any | None = None) -> None:
        self.q[:] = 0.0
        self.scene = initial_condition

    def task_success(self) -> bool | None:
        return bool(self.q[-1] > 0.5)  # "gripper closed" counts as success in the fake

    def torque_leader(self, on: bool) -> None:
        self.leader_torque = bool(on)

    def drive_leader(self, target: Any) -> None:
        if not self.leader_torque:
            raise RuntimeError("leader torque is off")
        self.leader_q = self._target(target).copy()


@register("robot", "fake")
class FakeRobot(FakeArm):
    """In-memory six-joint arm with a leader. Tests only."""

    FAKE = True
