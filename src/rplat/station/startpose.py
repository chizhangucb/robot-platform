"""Start pose: every episode starts from the same pose, checked before it starts.

The start pose and its tolerance come from the station snapshot's safety profile (``rplat.station.limits``), so a
session records what it was checked against. ``StartPose.problems`` names every joint that is off; the control loop
refuses to start an episode while there are any (``StartPoseBlocked``). Auto-home brings the arm there first: a
straight line in joint space at a set speed, never faster than System 0's speed limit on any joint nor further than
its step limit in one period, for at most ``HOME_MAX_S``, every step a command through System 0 like any other, so its
limits apply and the frames are recorded (control source ``scripted_skill``). It runs only after the motion gate
passed (``System0.start``), and the episode starts only once the start-pose gate passes after it. On a sim station
the scene reset already puts the arm at the episode's ``arm_start``; auto-home covers a reset that does not, and every
real arm.

Deriving the start pose from training data (lesson "start pose") needs recorded episodes to read it from: A10.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: the longest an auto-home move may run, seconds (the slowest real case: a full wrist roll at 0.5 rad/s, 11 s)
HOME_MAX_S = 15.0


def _positive(x: Any) -> bool:
    """A finite real number > 0; a bool is not one."""
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x > 0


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

    def path(self, q: Sequence[float], speed: float, period_s: float, *, max_speed: Sequence[float],
             max_step: Sequence[float], max_s: float = HOME_MAX_S) -> list[tuple[float, ...]]:
        """Targets from ``q`` to the start pose, one per control period, every joint arriving together. No joint's
        target moves faster than ``speed`` or than that joint's ``max_speed`` (System 0's, units per second), nor
        more than its ``max_step`` in one period: the home move asks System 0 for nothing it would have to clamp.
        At most ``max_s`` of targets: a move that needs longer stops short, and the start-pose gate then refuses
        the episode. Empty when the arm is already within tolerance."""
        n_j = len(self.pose)
        if not all(_positive(x) for x in (speed, period_s, max_s)):
            raise ValueError("auto-home needs a speed, a period and a time budget, each a finite number > 0")
        lims = [tuple(v) for v in (max_speed, max_step)]
        if any(len(v) != n_j or not all(_positive(x) for x in v) for v in lims):
            raise ValueError(f"auto-home needs {n_j} max_speed and max_step values, each a finite number > 0")
        q = [float(x) for x in q]
        if not self.problems(q):
            return []
        per = [min(speed * period_s, s * period_s, m) for s, m in zip(*lims)]  # the most per period, per joint
        n = max(1, max(math.ceil(abs(p - v) / c - 1e-9) for p, v, c in zip(self.pose, q, per)))
        cap = max(1, math.floor(max_s / period_s))  # only the targets that fit the budget are ever built
        return [tuple(v + (p - v) * (i / n) for v, p in zip(q, self.pose)) for i in range(1, min(n, cap) + 1)]
