"""A coverage map of initial conditions: where the objects really were at the start of each episode.

Counts come from what the session recorded as the episode's initial condition (``Episode.initial_condition.objects``,
set by the control loop from where the scene really was after its reset), never from what a run asked for: a
placement the simulator moved, clipped or never applied is counted where it ended up. An episode with no recorded
placement is counted as ``unplaced``, not guessed. A placement outside the grid is counted as ``outside``.

The grid is over one object's floor position (x, y). ``next_placements`` names the emptiest cells for the next
episodes, so a collection run can fill gaps instead of repeating itself.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Grid:
    """``nx`` by ``ny`` equal cells over the box ``x`` by ``y`` (metres, base frame)."""

    x: tuple[float, float]
    y: tuple[float, float]
    nx: int = 4
    ny: int = 4

    def __post_init__(self) -> None:
        for what, (lo, hi) in (("x", self.x), ("y", self.y)):
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
                raise ValueError(f"grid {what} must be finite with lo < hi, got [{lo}, {hi}]")
        for what, n in (("nx", self.nx), ("ny", self.ny)):
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ValueError(f"grid {what} must be a whole number >= 1, got {n!r}")

    @classmethod
    def parse(cls, text: str, base: "Grid") -> "Grid":
        """``4x3`` (columns by rows) over ``base``'s box."""
        try:
            nx, ny = (int(p) for p in text.lower().split("x"))
        except ValueError:
            raise ValueError(f"grid is COLUMNSxROWS, such as 4x4, got {text!r}") from None
        return cls(base.x, base.y, nx, ny)

    def cell(self, x: float, y: float) -> tuple[int, int] | None:
        if not (self.x[0] <= x <= self.x[1] and self.y[0] <= y <= self.y[1]):
            return None
        i = min(self.nx - 1, int((x - self.x[0]) / (self.x[1] - self.x[0]) * self.nx))
        j = min(self.ny - 1, int((y - self.y[0]) / (self.y[1] - self.y[0]) * self.ny))
        return i, j

    def center(self, i: int, j: int) -> tuple[float, float]:
        return (self.x[0] + (i + 0.5) * (self.x[1] - self.x[0]) / self.nx,
                self.y[0] + (j + 0.5) * (self.y[1] - self.y[0]) / self.ny)

    @property
    def cells(self) -> list[tuple[int, int]]:
        return [(i, j) for j in range(self.ny) for i in range(self.nx)]


#: the ball on sim6: the nominal spot plus or minus the seeded jitter (``rplat.adapters.robot.sim6``)
SIM6_BALL_GRID = Grid(x=(0.17, 0.23), y=(-0.11, -0.05), nx=4, ny=4)


def placement_of(episode: Any, obj: str = "ball") -> tuple[float, float] | None:
    """Where ``obj`` was at the episode's start, as recorded; None when nothing was recorded."""
    p = episode.initial_condition.objects.get(obj)
    if p is None or len(p) < 2 or not all(math.isfinite(v) for v in p[:2]):
        return None
    return float(p[0]), float(p[1])


@dataclass
class Coverage:
    grid: Grid
    obj: str = "ball"
    counts: dict[tuple[int, int], int] = field(default_factory=dict)
    outside: int = 0
    unplaced: int = 0

    @classmethod
    def from_episodes(cls, episodes: Iterable[Any], grid: Grid = SIM6_BALL_GRID, obj: str = "ball") -> "Coverage":
        c = cls(grid, obj)
        for e in episodes:
            c.add(placement_of(e, obj))
        return c

    def add(self, xy: Sequence[float] | None) -> None:
        if xy is None:
            self.unplaced += 1
            return
        cell = self.grid.cell(float(xy[0]), float(xy[1]))
        if cell is None:
            self.outside += 1
        else:
            self.counts[cell] = self.counts.get(cell, 0) + 1

    @property
    def episodes(self) -> int:
        return sum(self.counts.values()) + self.outside + self.unplaced

    @property
    def covered(self) -> int:
        return len(self.counts)

    def empty_cells(self) -> list[tuple[int, int]]:
        return [c for c in self.grid.cells if not self.counts.get(c)]

    def next_placements(self, n: int) -> list[tuple[float, float]]:
        """Centres of the ``n`` emptiest cells, each pick counted before the next (so a cell is not repeated while
        another is emptier). Ties go to the first cell in reading order."""
        have = dict(self.counts)
        out = []
        for _ in range(n):
            cell = min(self.grid.cells, key=lambda c: (have.get(c, 0), c[1], c[0]))
            have[cell] = have.get(cell, 0) + 1
            out.append(self.grid.center(*cell))
        return out

    def summary(self) -> dict[str, Any]:
        cells = self.grid.cells
        return {"object": self.obj, "episodes": self.episodes, "cells": len(cells), "covered": self.covered,
                "empty": [list(c) for c in self.empty_cells()], "outside": self.outside, "unplaced": self.unplaced,
                "grid": {"x": list(self.grid.x), "y": list(self.grid.y), "nx": self.grid.nx, "ny": self.grid.ny},
                "counts": {f"{i},{j}": n for (i, j), n in sorted(self.counts.items(), key=lambda kv: (kv[0][1], kv[0][0]))},
                "min": min((self.counts.get(c, 0) for c in cells), default=0),
                "max": max((self.counts.get(c, 0) for c in cells), default=0)}

    def text(self) -> str:
        g = self.grid
        lines = [f"coverage of {self.obj} placements: {self.covered}/{len(g.cells)} cells covered, "
                 f"{self.episodes} episodes ({self.outside} outside the grid, {self.unplaced} with no placement)",
                 f"  x {g.x[0]:.3f} to {g.x[1]:.3f} m left to right, y {g.y[1]:.3f} (top) to {g.y[0]:.3f} m (bottom)"]
        for j in reversed(range(g.ny)):
            lines.append("  " + " ".join(f"{self.counts.get((i, j), 0):2d}" if self.counts.get((i, j)) else " ." for i in range(g.nx)))
        return "\n".join(lines)
