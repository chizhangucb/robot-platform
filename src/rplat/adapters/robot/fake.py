"""In-memory robot: one six-joint arm, position control that reaches its target at once."""
from __future__ import annotations

import math
import time
from typing import Any, Callable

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

    CAPABILITIES = frozenset({"reset_scene", "success_signal", "torque_control"})
    FAKE = True

    def __init__(self, role: str = "follower", clock: Callable[[], float] = time.monotonic):
        import numpy as np

        self._eq = fake_equipment(role)
        self.joint_names = [j.name for j in self._eq.arms[0].joints]
        self.q = np.zeros(self._eq.dof)
        self.connected = False
        self.ticks = 0
        self.scene: Any = None
        self.sent: list[Any] = []
        self.torque_on = True
        self._clock = clock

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
        if not self.torque_on:
            raise RuntimeError("torque is off: the arm does not move")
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
        return Observation(t=self._clock(), joints=self.q.copy())

    def act(self, action: Any) -> None:
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = t.copy()

    def set_torque(self, on: bool) -> None:
        if not self.connected:
            raise RuntimeError("robot is not connected")
        self.torque_on = bool(on)

    def devices(self) -> list[dict[str, Any]]:
        arm = self._eq.arms[0]
        return [{"role": arm.role, "kind": "arm", "serial": arm.serial}]

    def reset_scene(self, initial_condition: Any | None = None) -> None:
        self.q[:] = 0.0
        self.scene = initial_condition

    def task_success(self) -> bool | None:
        return bool(self.q[-1] > 0.5)  # "gripper closed" counts as success in the fake


@register("robot", "fake")
class FakeRobot(FakeArm):
    """In-memory six-joint arm. Tests only."""

    FAKE = True  # stated on every fake class: FAKE is never inherited
