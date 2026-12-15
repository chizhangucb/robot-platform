"""Recording rate and step timing: one rule for every place that frames episodes by rate (CHI-1014).

An episode's rate is what its control-step streams state (``nominal_hz``), an exact value: it is never measured
from the stamps or rounded to a nearby rate. The stamps are then judged step by step against that stated period
``P``, the way the control loop keeps time (``rplat.station.loop``: tick ``k`` is due at ``t0 + k * P``, a late tick
is issued late, a tick more than a period late makes the loop skip the ticks it missed):

- every stamp is after the one before it;
- a step longer than ``GAP_PERIODS`` periods is a gap (a dropped tick, or several), split the way exports split
  gaps;
- ``GAP_RUN`` or more gaps in a row are not dropped ticks but a run at another period, and refuse;
- inside a gap-free stretch every step is one period, and a stamp's lateness is ``(t_j - t_a) - (j - a) * P``. The
  stamps of a stretch must stay within ``LATE_PERIODS`` periods of lateness of each other (max minus min). A run at
  another period leaves the stated grid and is refused at the step where it has slipped more than that; late ticks
  come back to it.

Why these numbers (measured on sim6, decisions of CHI-1014 round 1): a station under load issues ticks up to just
under a period late, then on time again, so a single step can be anywhere from almost 0 to almost 2 periods and
cannot be judged on its own. What stays bounded is each stamp's place on the grid. Episodes main exports at load 13
to 30 had a lateness spread of at most 0.98 period and never two gaps in a row; every episode over one period or with
two gaps in a row (load 17 to 54) was refused by the export's drift check or the integrity gate already.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

#: A step longer than this many stated periods is a gap (dropped ticks): the episode is split there.
GAP_PERIODS = 1.5
#: The stamps of a gap-free stretch stay within this many periods of lateness of each other.
LATE_PERIODS = 1.0
#: This many gaps in a row are a run at another period, not dropped ticks.
GAP_RUN = 2


def stated_hz(value: Any) -> float | None:
    """A stated rate as a float, or None when it is missing, not a number, not finite or not above 0."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    hz = float(value)
    return hz if math.isfinite(hz) and hz > 0 else None


def _ms(ns: float) -> str:
    return f"{ns / 1e6:.2f} ms"


def timing_problem(t_ns: Any, step: Any, hz: float) -> str | None:
    """The first way the stamps ``t_ns`` of control steps ``step`` (their recorded step numbers, for naming) break
    the stated rate ``hz``, or None. See the module docstring for the rule."""
    t = np.asarray(t_ns, dtype=np.int64)
    s = np.asarray(step)
    if len(t) < 2:
        return None
    period = 1e9 / hz
    stated = f"the stated period is {_ms(period)} ({hz:g} Hz)"
    dt = np.diff(t)
    back = np.nonzero(dt <= 0)[0]
    if back.size:
        i = int(back[0]) + 1
        return f"step {s[i]} is not stamped after step {s[i - 1]}"
    gap = dt > GAP_PERIODS * period
    if gap.any():
        edges = np.diff(np.concatenate(([0], gap.astype(np.int8), [0])))
        for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
            if b - a >= GAP_RUN:
                mean = float(dt[a:b].mean())
                return (f"steps {s[a + 1]} to {s[b]} are {_ms(mean)} apart ({b - a} steps in a row over "
                        f"{GAP_PERIODS:g} periods, about {1e9 / mean:.2f} Hz; {stated}): a run at another period, "
                        "not dropped ticks")
    bounds = [0, *(int(i) + 1 for i in np.nonzero(gap)[0]), len(t)]
    for lo, hi in zip(bounds, bounds[1:]):
        if hi - lo < 2:
            continue
        late = (t[lo:hi] - t[lo]).astype(np.float64) - np.arange(hi - lo) * period
        top, bottom = np.maximum.accumulate(late), np.minimum.accumulate(late)
        over = np.nonzero(top - bottom > LATE_PERIODS * period)[0]
        if not over.size:
            continue
        j = int(over[0])
        m = int(np.argmin(late[:j])) if late[j] > bottom[j - 1] + LATE_PERIODS * period else int(np.argmax(late[:j]))
        run = float(t[lo + j] - t[lo + m]) / (j - m)
        every = f", it slips a period every {max(1, int(period // abs(run - period)))} steps" if run != period else ""
        return (f"step {s[lo + j]} is {(late[j] - late[m]) / 1e6:+.1f} ms off the stated grid kept since step "
                f"{s[lo + m]}, more than {LATE_PERIODS:g} period (the stamps run at a {_ms(run)} period there, about "
                f"{1e9 / run:.2f} Hz{every}; {stated}): a run at another period, not late ticks")
    return None
