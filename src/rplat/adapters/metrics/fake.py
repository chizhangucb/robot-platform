"""In-memory metrics."""
from __future__ import annotations

import math
import time

from rplat.slots import Metrics, register


@register("metrics", "fake")
class FakeMetrics(Metrics):
    """Points in a list. Tests only."""

    FAKE = True

    def __init__(self):
        self._points: list[tuple[str, float, float, dict[str, str]]] = []

    def write(self, name: str, value: float, tags: dict[str, str], t: float | None = None) -> None:
        v = float(value)
        t = time.time() if t is None else float(t)
        if not (math.isfinite(v) and math.isfinite(t)):
            raise ValueError("metric value and time must be finite")
        self._points.append((name, t, v, {str(k): str(x) for k, x in tags.items()}))

    def query(self, name: str, tags: dict[str, str] | None = None,
              since: float | None = None) -> list[tuple[float, float, dict[str, str]]]:
        want = tags or {}
        out = [(t, v, dict(tg)) for n, t, v, tg in self._points
               if n == name and (since is None or t >= since) and all(tg.get(k) == x for k, x in want.items())]
        return sorted(out, key=lambda p: p[0])
