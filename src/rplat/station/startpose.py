"""Start pose: every episode starts from the same pose, checked before it starts.

The start pose and its tolerance come from the station snapshot's safety profile (``rplat.station.limits``), so a
session records what it was checked against. ``StartPose.problems`` names every joint that is off; the control loop
refuses to start an episode while there are any (``StartPoseBlocked``). Auto-home brings the arm there first: a
straight line in joint space at a set speed, every step a command through System 0 like any other, so its limits
apply and the frames are recorded (control source ``scripted_skill``). On a sim station the scene reset already puts
the arm at the episode's ``arm_start``; auto-home covers a reset that does not, and every real arm.

Deriving the start pose from training data (lesson "start pose") needs recorded episodes to read it from: A10.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class StartPoseBlocked(RuntimeError):
    """The arm is not at the start pose: the episode does not start. ``reasons`` names each joint that is off."""

    def __init__(self, reasons: list[str]):
        super().__init__("not at the start pose: " + "; ".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class StartPose:
    joint_order: tuple[str, ...]
    pose: tuple[float, ...]
    tol: float

    def __post_init__(self) -> None:
        if len(self.pose) != len(self.joint_order) or not all(math.isfinite(x) for x in self.pose):
            raise ValueError(f"start pose needs {len(self.joint_order)} finite values")
        if not (math.isfinite(self.tol) and self.tol > 0):
            raise ValueError("start pose tolerance must be > 0")

    @classmethod
    def from_profile(cls, profile: Mapping[str, Any]) -> "StartPose":
        from rplat.station.limits import start_pose_of

        pose, tol = start_pose_of(profile)
        return cls(tuple(profile["joint_order"]), pose, tol)

    def problems(self, q: Sequence[float]) -> list[str]:
        """Every joint further than ``tol`` from the start pose, or [] when the arm is there."""
        q = [float(x) for x in q]
        if len(q) != len(self.pose) or not all(math.isfinite(x) for x in q):
            return [f"arm reads {len(q)} values or NaN, the start pose has {len(self.pose)}"]
        return [f"{n} at {v:.3f}, start pose {p:.3f} (tolerance {self.tol})"
                for n, v, p in zip(self.joint_order, q, self.pose) if abs(v - p) > self.tol]

    def check(self, q: Sequence[float]) -> None:
        bad = self.problems(q)
        if bad:
            raise StartPoseBlocked(bad)

    def path(self, q: Sequence[float], speed: float, period_s: float) -> list[tuple[float, ...]]:
        """Targets from ``q`` to the start pose, one per control period, every joint arriving together, no joint
        faster than ``speed`` (units per second). Empty when the arm is already within tolerance."""
        if not (math.isfinite(speed) and speed > 0 and math.isfinite(period_s) and period_s > 0):
            raise ValueError("auto-home needs a speed and a period > 0")
        q = [float(x) for x in q]
        if not self.problems(q):
            return []
        far = max(abs(p - v) for p, v in zip(self.pose, q))
        n = max(1, math.ceil(far / (speed * period_s)))
        return [tuple(v + (p - v) * (i / n) for v, p in zip(q, self.pose)) for i in range(1, n + 1)]
