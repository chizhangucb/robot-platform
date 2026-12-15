"""Recording rate and step timing: one rule for every place that frames episodes by rate (CHI-1014).

An episode's rate is what its control-step streams state (``nominal_hz``), an exact value: it is never measured
from the stamps or rounded to a nearby rate. The stamps are then checked against the station's schedule grid, the way
the control loop keeps time (``rplat.station.loop``): tick ``k`` is due at ``t0 + k * P``, a late tick is issued late
and the next one catches up, and a tick more than a period late makes the loop skip the ticks it missed, with the
recorded step number skipping with them. So a control step's recorded step number is its slot ``k`` on the grid:

- step numbers strictly increase and so do stamps;
- a skipped step number is a dropped tick: a gap, split the way exports split gaps;
- a step longer than ``GAP_PERIODS`` periods whose step number did not skip is a gap the writer did not count (a
  writer that numbers its steps 0, 1, 2 whatever its clock did); the grid is anchored again after it. ``GAP_RUN`` or
  more of those in a row are not dropped ticks but a run at another period, and refuse;
- between those, every stamp sits on the grid of its stretch, ``t_a + (s_j - s_a) * P``, late by at most
  ``LATE_PERIODS`` periods more than the least late stamp (lateness max minus min). A run at another period leaves
  the grid and is refused at the step where it has slipped more than that; late ticks and catch-up ticks stay on it.

Why these numbers (measured on sim6 under load, decisions of CHI-1014 round 1): judged step to step, a loaded
station's steps are anywhere from almost 0 to over 2 periods (a late tick, then a catch-up), so a step cannot be
judged on its own; its place on the grid can. Episodes main exports had a lateness spread of up to 1.27 periods (load
up to 37) and never two uncounted gaps in a row; loop lateness itself reached 4 periods at load 54, in sessions the
integrity gate or the export's drift check refuse. The export's own contract, that ``frame_index / fps`` is within a
period of every exported frame's stamp, stays with the drift check in ``rplat.data.export.base``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

#: A step longer than this many stated periods is a gap (dropped ticks): the episode is split there.
GAP_PERIODS = 1.5
#: The stamps of a stretch stay within this many periods of lateness of each other on its grid.
LATE_PERIODS = 2.0
#: This many uncounted gaps in a row (step numbers that did not skip) are a run at another period, not dropped ticks.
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
    """The first way the stamps ``t_ns`` of control steps numbered ``step`` (their recorded step numbers, the slot on
    the station's grid) break the stated rate ``hz``, or None. See the module docstring for the rule."""
    t = np.asarray(t_ns, dtype=np.int64)
    s = np.asarray(step, dtype=np.int64)
    if len(t) < 2:
        return None
    period = 1e9 / hz
    stated = f"the stated period is {_ms(period)} ({hz:g} Hz)"
    dt, ds = np.diff(t), np.diff(s)
    back = np.nonzero((dt <= 0) | (ds <= 0))[0]
    if back.size:
        i = int(back[0]) + 1
        what = "stamped" if dt[i - 1] <= 0 else "numbered"
        return f"step {s[i]} is not {what} after step {s[i - 1]}"
    uncounted = (dt > GAP_PERIODS * period) & (ds == 1)
    if uncounted.any():
        edges = np.diff(np.concatenate(([0], uncounted.astype(np.int8), [0])))
        for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
            if b - a >= GAP_RUN:
                mean = float(dt[a:b].mean())
                return (f"steps {s[a + 1]} to {s[b]} are {_ms(mean)} apart ({b - a} steps in a row over "
                        f"{GAP_PERIODS:g} periods, with no tick skipped in their step numbers, about "
                        f"{1e9 / mean:.2f} Hz; {stated}): a run at another period, not dropped ticks")
    bounds = [0, *(int(i) + 1 for i in np.nonzero(uncounted)[0]), len(t)]
    for lo, hi in zip(bounds, bounds[1:]):
        if hi - lo < 2:
            continue
        late = (t[lo:hi] - t[lo]).astype(np.float64) - (s[lo:hi] - s[lo]) * period
        top, bottom = np.maximum.accumulate(late), np.minimum.accumulate(late)
        over = np.nonzero(top - bottom > LATE_PERIODS * period)[0]
        if not over.size:
            continue
        j = int(over[0])
        m = int(np.argmin(late[:j])) if late[j] > bottom[j - 1] + LATE_PERIODS * period else int(np.argmax(late[:j]))
        run = float(t[lo + j] - t[lo + m]) / float(s[lo + j] - s[lo + m])
        every = f", it slips a period every {max(1, int(period // abs(run - period)))} steps" if run != period else ""
        return (f"step {s[lo + j]} is {(late[j] - late[m]) / 1e6:+.1f} ms off the stated grid kept since step "
                f"{s[lo + m]}, more than {LATE_PERIODS:g} periods (the stamps run at a {_ms(run)} period per step "
                f"there, about {1e9 / run:.2f} Hz{every}; {stated}): a run at another period, not late ticks")
    return None
