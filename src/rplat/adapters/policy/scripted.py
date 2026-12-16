"""Scripted policy: moves one arm through fixed joint waypoints at a set speed. The baseline every task starts from.

It reads only the arm's joint state and returns absolute joint position chunks (ADR 0008). Its only state is its
progress: arc length along the path from the first pose seen after ``reset`` through every waypoint (lengths in the
max-norm, so every joint arrives together). Each call it projects the observed pose onto the path, only between the
last progress and the end of the last chunk, keeps the later of that and the last progress, and plans the next
chunk forward from there. Progress never decreases, so a chunk run only in part (A06 runs a few rows per call) or an
arm lagging behind a clamped command is never sent back, and the arm always reaches the last waypoint, on paths
that double back too.

Where a path doubles back, one pose can lie on it twice. ``PolicyInput.time_ns`` then says how many rows can have
run since the last call, which bounds the window; without it the later match wins, which can cut a doubled-back
corner short but never goes back. It never normalizes, so its checkpoint states no norm stats
(``ExecutionSettings.norm_stats_id = None``).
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
        self._path = None  # (points, cumulative arc length at each point), built from the first pose seen
        self._s = 0.0  # progress: arc length along the path, never decreasing
        self._planned: tuple[float, ...] = ()  # arc length of each row of the last chunk
        self._t_ns = 0  # capture time of the observation the last chunk was planned from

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

    def identity_settings(self) -> dict:
        """Everything that decides its chunks (it has no artifact file): what a policy server's identity hashes."""
        return {"arm": self.arm, "joints": list(self.joints), "waypoints": [list(w) for w in self.waypoints],
                "speed": self.speed, "tol": self.tol, "horizon": self.horizon, "dt": self.dt, "units": self.units}

    def reset(self) -> None:
        self._path, self._s, self._planned, self._t_ns = None, 0.0, (), 0

    @property
    def progress(self) -> float:
        """Arc length along the path covered so far (max-norm, joint units). Only ever grows until ``reset``."""
        return self._s

    def _build_path(self, q):
        import numpy as np

        pts = [q.copy(), *(np.asarray(w, dtype=float) for w in self.waypoints)]
        arcs = [0.0]
        for a, b in zip(pts, pts[1:]):
            arcs.append(arcs[-1] + float(np.max(np.abs(b - a))))
        self._path = (pts, arcs)

    def _at(self, s: float):
        """The pose on the path at arc length ``s`` (clamped to the path)."""
        pts, arcs = self._path
        if s >= arcs[-1]:
            return pts[-1].copy()
        for k in range(len(pts) - 1):
            if s <= arcs[k + 1] and arcs[k + 1] > arcs[k]:
                t = max(0.0, (s - arcs[k]) / (arcs[k + 1] - arcs[k]))
                return pts[k] + (pts[k + 1] - pts[k]) * t
        return pts[-1].copy()

    def _window_end(self, t_ns: int) -> float:
        """How far along the arm can be: the last chunk's end, or the row its elapsed time reaches (plus one)."""
        if not self._planned:
            return self._s
        rows = len(self._planned)
        if self._t_ns and t_ns > self._t_ns:
            ran = int((t_ns - self._t_ns) / (self.dt * 1e9) + 0.5)
            return self._planned[min(max(ran, 1), rows - 1)]
        return self._planned[-1]

    def _project(self, q, lo: float, hi: float) -> float:
        """The latest arc length in [lo, hi] whose pose is (within ``tol`` of) nearest to ``q``."""
        import numpy as np

        pts, arcs = self._path
        found: list[tuple[float, float]] = []  # (distance, arc length), one per leg crossing the window
        for k in range(len(pts) - 1):
            a0, a1 = arcs[k], arcs[k + 1]
            if a1 <= a0 or a1 < lo or a0 > hi:
                continue
            a, leg = pts[k], pts[k + 1] - pts[k]
            t_lo, t_hi = (max(lo, a0) - a0) / (a1 - a0), (min(hi, a1) - a0) / (a1 - a0)
            t = float((q - a) @ leg) / float(leg @ leg)
            t = min(t_hi, max(t_lo, t))
            found.append((float(np.linalg.norm(q - (a + leg * t))), a0 + t * (a1 - a0)))
        if not found:
            return lo
        nearest = min(d for d, _ in found)
        return max(s for d, s in found if d <= nearest + self.tol)

    def infer(self, inp: PolicyInput):
        import numpy as np

        from rplat.schema import ActionChunk

        check_input(self.observation_spec(), inp)
        q = np.asarray(inp.observations[self.state_key], dtype=float)
        if self._path is None:
            self._build_path(q)
        self._s = max(self._s, self._project(q, self._s, self._window_end(inp.time_ns)))
        total = self._path[1][-1]
        step = self.speed * self.dt
        self._planned = tuple(min(total, self._s + step * (i + 1)) for i in range(self.horizon))
        self._t_ns = inp.time_ns
        rows = [self._at(s) for s in self._planned]
        return ActionChunk(names=self.action_spec().names, horizon=self.horizon, dt=self.dt,
                           data=tuple(float(x) for x in np.concatenate(rows)))
