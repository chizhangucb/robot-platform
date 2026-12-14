"""Kinematic arm: pure numpy, no physics, no contacts. Each command is reached at once. Moves nothing real.

Any joint count and any arm role. The scene's goal is a joint pose; ``task_success`` is ground truth for reaching
it. ``clock`` is the station monotonic clock in seconds: ``time.monotonic`` by default, sim time when a station
runs faster than real time (System 0 then reads the same clock).
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from rplat.slots import ArmProfile, EquipmentProfile, JointSpec, Observation, Robot, register

SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _per_joint(v: float | Sequence[float], n: int, what: str) -> tuple[float, ...]:
    vals = (float(v),) * n if isinstance(v, (int, float)) else tuple(float(x) for x in v)
    if len(vals) != n or not all(math.isfinite(x) for x in vals):
        raise ValueError(f"{what}: {n} finite values needed, got {list(vals)}")
    return vals


def kinematic_equipment(role: str = "follower", joints: Sequence[str] = SO101_JOINTS,
                        lo: float | Sequence[float] = -math.pi, hi: float | Sequence[float] = math.pi,
                        max_velocity: float | None = 3.0, rate_hz: float = 100.0) -> EquipmentProfile:
    n = len(joints)
    lo_, hi_ = _per_joint(lo, n, "lo"), _per_joint(hi, n, "hi")
    specs = tuple(JointSpec(j, a, b, max_velocity=max_velocity) for j, a, b in zip(joints, lo_, hi_))
    arm = ArmProfile(role=role, joints=specs, command_spaces=("joint_position",), rate_hz=rate_hz,
                     serial=f"kinematic-{role}", model="kinematic")
    return EquipmentProfile(arms=(arm,), model="kinematic")


@register("robot", "kinematic")
class KinematicArm(Robot):
    """Pure numpy arm, any joint count: a command is reached at once, clipped to the joint limits. Sim only."""

    CAPABILITIES = frozenset({"reset_scene", "success_signal"})
    FAKE = True  # moves nothing real (stated on the class itself: FAKE is never inherited)

    def __init__(self, role: str = "follower", joints: Sequence[str] = SO101_JOINTS,
                 lo: float | Sequence[float] = -math.pi, hi: float | Sequence[float] = math.pi,
                 max_velocity: float | None = 3.0, goal: Sequence[float] | None = None, goal_tol: float = 0.02,
                 clock: Callable[[], float] = time.monotonic):
        import numpy as np

        self._eq = kinematic_equipment(role, joints, lo, hi, max_velocity)
        self.role = role
        self.joint_names = list(joints)
        n = len(self.joint_names)
        self._lo, self._hi = np.asarray(self._eq.lo), np.asarray(self._eq.hi)
        self.goal = np.asarray(_per_joint(0.0 if goal is None else goal, n, "goal"))
        if np.any(self.goal < self._lo) or np.any(self.goal > self._hi):
            raise ValueError("the goal is outside the joint limits")
        if not (math.isfinite(goal_tol) and goal_tol > 0):
            raise ValueError("goal_tol must be finite and > 0")
        self.goal_tol = float(goal_tol)
        self.q = np.clip(np.zeros(n), self._lo, self._hi)
        self.connected = False
        self._clock = clock
        self.sent: list[Any] = []  # every target received, in order: tests count writes against System 0's steps
        self.resets: list[Any] = []  # every initial condition the scene was reset to

    def equipment(self) -> EquipmentProfile:
        return self._eq

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False  # the arm keeps its pose

    def _pose(self, values: Any, what: str) -> Any:
        import numpy as np

        t = np.asarray(values, dtype=float)
        if t.shape != (self._eq.dof,):
            raise ValueError(f"{what} has shape {t.shape}, this arm takes ({self._eq.dof},)")
        if not np.all(np.isfinite(t)):
            raise ValueError(f"{what} holds NaN or infinity")
        return t

    def observe(self) -> Observation:
        if not self.connected:
            raise RuntimeError("robot is not connected")
        return Observation(t=self._clock(), joints=self.q.copy(), extra={"goal": self.goal.copy()})

    def act(self, action: Any) -> None:
        import numpy as np

        if not self.connected:
            raise RuntimeError("robot is not connected")
        t = self._pose(action, "target")
        self.sent.append(t.copy())
        self.q = np.clip(t, self._lo, self._hi)  # the joints stop at their limits

    def devices(self) -> list[dict[str, Any]]:
        arm = self._eq.arms[0]
        return [{"role": arm.role, "kind": "arm", "serial": arm.serial, "adapter": "kinematic",
                 "joint_names": list(self.joint_names), "command_space": "joint_position"}]

    def reset_scene(self, initial_condition: Any | None = None) -> None:
        """The arm to ``arm_start[role]`` of an ``InitialCondition`` (or a mapping with that key), else zeros."""
        import numpy as np

        start = None
        if initial_condition is not None:
            arm_start = (initial_condition.get("arm_start", {}) if isinstance(initial_condition, Mapping)
                         else getattr(initial_condition, "arm_start", {}))
            start = arm_start.get(self.role)
        q = np.clip(np.zeros(self._eq.dof), self._lo, self._hi) if start is None else self._pose(start, "arm_start")
        if np.any(q < self._lo) or np.any(q > self._hi):
            raise ValueError("arm_start is outside the joint limits")
        self.resets.append(initial_condition)
        self.q = q

    def task_success(self) -> bool | None:
        import numpy as np

        return bool(np.all(np.abs(self.q - self.goal) <= self.goal_tol))
