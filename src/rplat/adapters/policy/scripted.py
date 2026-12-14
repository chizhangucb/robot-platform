"""Scripted policy: moves one arm through fixed joint waypoints at a set speed. The baseline every task starts from.

It reads only the arm's joint state and returns absolute joint position chunks (ADR 0008). Its only state is how far
along the path it is: which leg it is on, counted only forward. Each call it moves on to the leg nearest the arm
(searching from the current leg on), then past any waypoint the arm is within ``tol`` of or beyond along its leg.
So a chunk run only in part (A06 runs a few rows per call), or an arm lagging behind a clamped command, never sends
the arm back to a waypoint it already went past. ``reset`` starts the path again from the next observed pose. It never normalizes, so its checkpoint states no norm stats (``ExecutionSettings.norm_stats_id = None``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from rplat.slots import Policy, PolicyInput, check_input, register

SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@register("policy", "scripted")
class ScriptedPolicy(Policy):
    """Joint waypoints at a set speed, for one arm. No model, no normalization, no artifact."""

    CAPABILITIES = frozenset({"chunks"})

    def __init__(self, arm: str = "follower", joints: Sequence[str] = SO101_JOINTS,
                 waypoints: Sequence[Sequence[float]] | None = None, speed: float = 0.5, tol: float = 0.01,
                 horizon: int = 10, dt: float = 1 / 30, units: str = "rad"):
        self.arm = arm
        self.joints = tuple(joints)
        n = len(self.joints)
        if n == 0 or len(set(self.joints)) != n:
            raise ValueError("joints must name each joint once")
        wps = [(0.0,) * n] if waypoints is None else [tuple(float(x) for x in w) for w in waypoints]
        if not wps or any(len(w) != n or not all(math.isfinite(x) for x in w) for w in wps):
            raise ValueError(f"waypoints must be one or more poses of {n} finite values")
        for what, v in (("speed", speed), ("tol", tol), ("dt", dt)):
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                raise ValueError(f"{what} must be finite and > 0, got {v!r}")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"horizon must be a whole number >= 1, got {horizon!r}")
        self.waypoints = tuple(wps)
        self.speed, self.tol, self.horizon, self.dt, self.units = float(speed), float(tol), horizon, float(dt), units
        self._next = 0
        self._origin = None  # where the first leg starts: the first pose seen after reset

    @property
    def state_key(self) -> str:
        return f"{self.arm}/joint_states"

    def observation_spec(self):
        from rplat.schema import ObservationPart

        return (ObservationPart(key=self.state_key, kind="joint_state", role=self.arm, shape=(len(self.joints),)),)

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute",
                                            units=self.units, components=self.joints)])

    def load(self, artifact_path: str | None) -> None:
        if artifact_path is not None:
            raise ValueError("a scripted policy has no artifact: its waypoints are its configuration")

    def reset(self) -> None:
        self._next = 0
        self._origin = None

    def _leg_start(self, k: int, wps):
        return self._origin if k == 0 else wps[k - 1]

    def _passed(self, k: int, q, wps) -> bool:
        """Has the arm reached waypoint ``k`` or gone past it along the leg that ends there?"""
        import numpy as np

        if np.all(np.abs(q - wps[k]) <= self.tol):
            return True
        start = self._leg_start(k, wps)
        leg = wps[k] - start
        length2 = float(leg @ leg)
        return length2 > 0 and float((q - start) @ leg) >= length2

    def _distance_to_leg(self, k: int, q, wps) -> float:
        import numpy as np

        a, b = self._leg_start(k, wps), wps[k]
        leg = b - a
        length2 = float(leg @ leg)
        t = 0.0 if length2 == 0 else min(1.0, max(0.0, float((q - a) @ leg) / length2))
        return float(np.linalg.norm(q - (a + t * leg)))

    def _advance(self, q, wps) -> None:
        """Move ``_next`` forward to where the arm is. It never moves back."""
        ahead = range(self._next, len(wps))
        dist = [self._distance_to_leg(k, q, wps) for k in ahead]
        nearest = min(dist)
        self._next = next(k for k, d in zip(ahead, dist) if d <= nearest + self.tol)  # the earliest close leg
        while self._next < len(wps) - 1 and self._passed(self._next, q, wps):
            self._next += 1  # reached or went past it: head for the next one

    def infer(self, inp: PolicyInput):
        import numpy as np

        from rplat.schema import ActionChunk

        check_input(self.observation_spec(), inp)
        q = np.asarray(inp.observations[self.state_key], dtype=float)
        wps = [np.asarray(w, dtype=float) for w in self.waypoints]
        if self._origin is None:
            self._origin = q.copy()
        self._advance(q, wps)
        rows, pos, k = [], q.copy(), self._next
        budget = self.speed * self.dt
        for _ in range(self.horizon):
            left = budget
            while True:
                gap = wps[k] - pos
                dist = float(np.max(np.abs(gap)))
                if dist <= left:
                    pos, left = wps[k].copy(), left - dist
                    if k == len(wps) - 1 or left <= 0:
                        break
                    k += 1
                else:
                    pos = pos + gap * (left / dist)  # every joint arrives together
                    break
            rows.append(pos.copy())
        return ActionChunk(names=self.action_spec().names, horizon=self.horizon, dt=self.dt,
                           data=tuple(float(x) for x in np.concatenate(rows)))
