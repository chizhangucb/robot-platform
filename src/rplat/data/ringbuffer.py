"""A bounded, time-ordered buffer of recent samples for one stream.

The control loop keeps the last moments of every sensor here: the newest sample for an observation, an older run of
them for a policy that reads history (``ObservationPart.history`` and ``history_dt``, ADR 0011), and the age of the
newest one for a staleness check. Times are ns on the station clock (ADR 0007), the same as ``log_time``.

Sensor streams are assumed to arrive in order. A sample older than the newest one is refused with ``False`` instead
of being slotted in, so a reordered sample never changes what a history read already returned.
"""
from __future__ import annotations

import bisect
from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class RingBuffer(Generic[T]):
    """Keeps at most ``capacity`` samples and drops the oldest first. ``max_age_ns`` also drops samples older than
    that behind the newest."""

    def __init__(self, capacity: int, max_age_ns: int | None = None):
        if capacity < 1:
            raise ValueError("a ring buffer holds at least one sample")
        if max_age_ns is not None and max_age_ns < 0:
            raise ValueError("max_age_ns is not negative")
        self.capacity = capacity
        self.max_age_ns = max_age_ns
        self._times: deque[int] = deque()
        self._items: deque[T] = deque()
        self.dropped_out_of_order = 0

    def __len__(self) -> int:
        return len(self._times)

    def push(self, t_ns: int, item: T) -> bool:
        """Add a sample captured at ``t_ns``. False (and counted) when it is older than the newest sample."""
        if self._times and t_ns < self._times[-1]:
            self.dropped_out_of_order += 1
            return False
        self._times.append(t_ns)
        self._items.append(item)
        while len(self._times) > self.capacity or (
            self.max_age_ns is not None and t_ns - self._times[0] > self.max_age_ns
        ):
            self._times.popleft()
            self._items.popleft()
        return True

    def latest(self) -> tuple[int, T] | None:
        return (self._times[-1], self._items[-1]) if self._times else None

    def age_ns(self, now_ns: int) -> int | None:
        """How old the newest sample is at ``now_ns``; None when the buffer is empty."""
        return now_ns - self._times[-1] if self._times else None

    def at(self, t_ns: int) -> tuple[int, T] | None:
        """The newest sample captured at or before ``t_ns``, or None when every sample is later."""
        i = bisect.bisect_right(self._times, t_ns) - 1
        return (self._times[i], self._items[i]) if i >= 0 else None

    def last_n(self, n: int) -> list[tuple[int, T]]:
        """The newest ``n`` samples, oldest first (fewer when the buffer holds fewer)."""
        if n < 1:
            raise ValueError("n is at least 1")
        k = max(0, len(self._times) - n)
        return [(self._times[i], self._items[i]) for i in range(k, len(self._times))]

    def history(self, n: int, dt_ns: int, t_ns: int | None = None) -> list[tuple[int, T]] | None:
        """``n`` samples spaced ``dt_ns`` apart ending at ``t_ns`` (default: the newest sample), oldest first.

        Each slot takes the newest sample at or before its time. None when the buffer does not reach back far
        enough for the oldest slot, so a policy never reads a history that silently repeats its first sample.
        """
        if n < 1 or dt_ns <= 0:
            raise ValueError("history needs n >= 1 and dt_ns > 0")
        if not self._times:
            return None
        end = self._times[-1] if t_ns is None else t_ns
        out = []
        for k in range(n - 1, -1, -1):
            hit = self.at(end - k * dt_ns)
            if hit is None:
                return None
            out.append(hit)
        return out

    def clear(self) -> None:
        self._times.clear()
        self._items.clear()

