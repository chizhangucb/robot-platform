"""Shared pieces of the simulated teleop devices: a timed joint path, and a clock that never repeats a time."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class Trajectory:
    """Straight legs through ``waypoints`` from ``start``, at ``speed`` joint units per second in the max-norm (every
    joint arrives together). ``at(t)`` is the pose ``t`` seconds after the start; past the end it stays on the last
    waypoint. A path with no waypoints holds ``start``."""

    def __init__(self, start: Sequence[float], waypoints: Sequence[Sequence[float]], speed: float):
        if not (isinstance(speed, (int, float)) and math.isfinite(speed) and speed > 0):
            raise ValueError(f"speed must be finite and > 0, got {speed!r}")
        self.speed = float(speed)
        self.pts = [tuple(float(x) for x in start)] + [tuple(float(x) for x in w) for w in waypoints]
        n = len(self.pts[0])
        if any(len(p) != n or not all(math.isfinite(x) for x in p) for p in self.pts):
            raise ValueError(f"every pose is {n} finite values")
        self.arcs = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            self.arcs.append(self.arcs[-1] + max(abs(y - x) for x, y in zip(a, b)))

    @property
    def duration_s(self) -> float:
        return self.arcs[-1] / self.speed

    def at(self, t_s: float) -> tuple[float, ...]:
        s = min(max(0.0, t_s) * self.speed, self.arcs[-1])
        for k in range(len(self.pts) - 1):
            if s <= self.arcs[k + 1] and self.arcs[k + 1] > self.arcs[k]:
                f = (s - self.arcs[k]) / (self.arcs[k + 1] - self.arcs[k])
                return tuple(x + (y - x) * f for x, y in zip(self.pts[k], self.pts[k + 1]))
        return self.pts[-1]


class Stamper:
    """Reading times in ns from ``clock_ns``, made strictly increasing (a clock that stands still, as a sim clock
    does between ticks, still gives each reading its own time)."""

    def __init__(self, clock_ns: Callable[[], int] | None = None):
        self.clock_ns = clock_ns or time.monotonic_ns
        self._last = 0

    def now(self) -> int:
        self._last = max(self._last + 1, int(self.clock_ns()))
        return self._last
