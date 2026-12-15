"""Blending one source of joint targets into another without a jump (B04, takeover and handback).

A blend runs from the pose the follower holds when it starts (``start``) to the targets of whoever takes over, over a
fixed time (``blend_s``, 0.5 s for a takeover): each tick's target is ``start + w * (incoming - start)`` with ``w``
growing linearly from 0 to 1 with the time since the blend began. The incoming target may move while it runs (a
person on the leader, a policy's rows), so the blend follows it.

Every target a blend gives is then moved toward from the last applied command by at most ``cap`` per joint
(``toward``), and kept inside the joint limits: so the command asked of System 0 never steps further than System 0
would let it, and nothing is clamped at a handover. ``cap`` comes from System 0's own limits (``step_cap``): the
smaller of its step limit and its speed limit over one control period, times a margin below 1, since System 0 counts
speed over the real time between two writes, which can be shorter than a period when a late tick is followed by an
on-time one.

A blend is done only when its time is up and the last target was not held back by the cap, so the handover ends on
the incoming target itself, never on a gap the next tick would have to jump. A blend whose incoming target stays out
of reach after its time is up says so (``Blend.overdue``); the caller decides what timed out.

Everything here is arithmetic on finite numbers: a value that is NaN, infinite, of the wrong shape, or a duration
that is not a finite number above 0 is refused (``ValueError``), never blended.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _vec(v: Sequence[float] | np.ndarray, what: str, n: int | None = None) -> np.ndarray:
    try:
        a = np.array(v, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{what} is not a vector of numbers") from None
    if a.ndim != 1 or (n is not None and a.shape != (n,)):
        raise ValueError(f"{what} has shape {a.shape}, needs ({n if n is not None else 'n'},)")
    if not np.isfinite(a).all():
        raise ValueError(f"{what} holds NaN or infinity")
    return a


def _seconds(v: float, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a finite number of seconds > 0, got {v!r}")
    return float(v)


def step_cap(max_step: Sequence[float], max_speed: Sequence[float], period_s: float,
             margin: float = 0.5) -> np.ndarray:
    """The most a blend or a takeover moves a joint in one control tick: ``margin`` times the smaller of System 0's
    step limit and its speed limit over one period, per joint."""
    step = _vec(max_step, "max_step")
    speed = _vec(max_speed, "max_speed", len(step))
    period = _seconds(period_s, "period_s")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not (0 < margin <= 1):
        raise ValueError(f"margin must be a number in (0, 1], got {margin!r}")
    if (step <= 0).any() or (speed <= 0).any():
        raise ValueError("max_step and max_speed must be > 0 on every joint")
    return np.minimum(step, speed * period) * float(margin)


def tick_cap(cap: np.ndarray, max_speed: Sequence[float], gap_s: float, margin: float = 0.5) -> np.ndarray:
    """``cap`` for a tick that comes ``gap_s`` after the last one: System 0's speed limit counts from the real gap
    between two writes, so a tick that comes early (after a late one) moves less. Never above ``cap``."""
    c = _vec(cap, "cap")
    speed = _vec(max_speed, "max_speed", len(c))
    if isinstance(gap_s, bool) or not isinstance(gap_s, (int, float)) or not (math.isfinite(gap_s) and gap_s >= 0):
        raise ValueError(f"gap_s must be a finite number of seconds >= 0, got {gap_s!r}")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not (0 < margin <= 1):
        raise ValueError(f"margin must be a number in (0, 1], got {margin!r}")
    return np.minimum(c, speed * float(gap_s) * float(margin))


def toward(prev: Sequence[float] | np.ndarray, desired: Sequence[float] | np.ndarray, cap: np.ndarray,
           lo: Sequence[float] | None = None, hi: Sequence[float] | None = None) -> tuple[np.ndarray, bool]:
    """``desired`` kept inside ``[lo, hi]``, then reached from ``prev`` by at most ``cap`` per joint. Returns the
    target and whether the cap held it back on any joint (False: the target is ``desired`` within the limits)."""
    p = _vec(prev, "prev")
    n = len(p)
    d = _vec(desired, "desired", n)
    c = _vec(cap, "cap", n)
    if (c < 0).any():
        raise ValueError("cap must be >= 0 on every joint")
    if lo is not None or hi is not None:
        lo_ = _vec(lo, "lo", n) if lo is not None else np.full(n, -np.inf)
        hi_ = _vec(hi, "hi", n) if hi is not None else np.full(n, np.inf)
        d = np.minimum(np.maximum(d, lo_), hi_)
    step = d - p
    held = np.abs(step) > c
    if not held.any():
        return d, False
    return p + np.clip(step, -c, c), True


class Blend:
    """From ``start`` to an incoming target over ``blend_s`` seconds, capped per tick by ``cap`` (see the module
    docstring). ``t0_ns`` is when it began, on the clock every later ``next`` is given."""

    def __init__(self, start: Sequence[float] | np.ndarray, t0_ns: int, blend_s: float, cap: np.ndarray,
                 lo: Sequence[float] | None = None, hi: Sequence[float] | None = None):
        self.start = _vec(start, "start")
        n = len(self.start)
        self.cap = _vec(cap, "cap", n)
        if (self.cap <= 0).any():
            raise ValueError("cap must be > 0 on every joint")
        if isinstance(t0_ns, bool) or not isinstance(t0_ns, (int, np.integer)):
            raise ValueError(f"t0_ns must be a whole number of ns, got {t0_ns!r}")
        self.t0_ns = int(t0_ns)
        self.blend_s = _seconds(blend_s, "blend_s")
        self.lo = None if lo is None else _vec(lo, "lo", n)
        self.hi = None if hi is None else _vec(hi, "hi", n)
        self.done = False

    def weight(self, t_ns: int) -> float:
        """How far the blend is at ``t_ns``: 0 at its start, 1 from ``blend_s`` on."""
        return min(1.0, max(0.0, (int(t_ns) - self.t0_ns) / (self.blend_s * 1e9)))

    def next(self, t_ns: int, incoming: Sequence[float] | np.ndarray,
             prev: Sequence[float] | np.ndarray, cap: np.ndarray | None = None) -> np.ndarray:
        """The target for the tick at ``t_ns``, given the incoming target now and the last applied command.
        ``cap``, if given, is this tick's cap (a tick that comes early may move less); never above the blend's."""
        w = self.weight(t_ns)
        inc = _vec(incoming, "incoming", len(self.start))
        desired = self.start + w * (inc - self.start)
        c = self.cap if cap is None else np.minimum(self.cap, _vec(cap, "cap", len(self.start)))
        target, held = toward(prev, desired, c, self.lo, self.hi)
        self.done = w >= 1.0 and not held
        return target

    def overdue(self, t_ns: int, settle_s: float) -> bool:
        """Not done ``settle_s`` after its time was up: the incoming target stayed out of the cap's reach."""
        return not self.done and (int(t_ns) - self.t0_ns) > (self.blend_s + _seconds(settle_s, "settle_s")) * 1e9
