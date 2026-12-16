"""Factory metrics: cycle time, throughput and interventions per hour, from recorded episodes.

Data shape: one ``Cycle`` per episode (its session, start and end time in ns, how it ended, its decided outcome and
how many times a person took the arm over in it). ``from_index`` builds them from the index: times and end reason
from the episode row, the outcome as decided (labels applied), interventions from the session's
``takeover_transition`` events that reach ``correcting`` inside the episode.

- Cycle time is per successful, timed episode (start to end), in seconds: median, 90th percentile, mean, max.
- Hours are wall time per session, first start to last end, gaps kept: a station that sat idle between episodes
  is slower, never squashed. Several sessions add their hours, so with sessions on several stations the rates are
  per station hour.
- Throughput is successes per hour. Interventions per hour count every takeover in the timed episodes.
- An episode with no start or end time is left out of every rate and named; the result says it is incomplete. An
  end before its start, a negative intervention count, or a session in another workspace is refused by name. An
  episode with no decided outcome is counted as unknown, never as a success.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Cycle", "FactoryMetrics", "FactoryRefused", "metrics", "from_index", "cycles_from_index"]

NS_PER_S = 1_000_000_000
CORRECTING = "correcting"  # rplat.rescue.takeover.CORRECTING: the person has the arm


class FactoryRefused(ValueError):
    """Input that cannot give honest factory metrics. Names the episode or session."""


@dataclass(frozen=True)
class Cycle:
    episode_id: str
    session_id: str
    start_ns: int | None
    end_ns: int | None
    end_reason: str | None
    outcome: str  # success, failure, unknown
    interventions: int = 0


def _quantile(xs: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass(frozen=True)
class FactoryMetrics:
    episodes: int
    timed: int
    successes: int
    failures: int
    unknown: int
    cycle_time_s: Mapping[str, float] | None  # p50, p90, mean, max over successful timed episodes; None if none
    hours: float  # summed wall time of the sessions, first start to last end
    throughput_per_h: float | None  # successes per hour
    interventions: int
    interventions_per_h: float | None
    takt_s: float | None = None
    over_takt: int | None = None  # successful cycles slower than the takt
    untimed: tuple[str, ...] = ()
    sessions: tuple[str, ...] = ()
    complete: bool = True
    reasons: tuple[str, ...] = ()
    per_session: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["cycle_time_s"] = dict(self.cycle_time_s) if self.cycle_time_s is not None else None
        d["per_session"] = {k: dict(v) for k, v in self.per_session.items()}
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

    def text(self) -> str:
        def rate(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.1f}"

        ct = self.cycle_time_s
        lines = [f"{self.episodes} episodes in {len(self.sessions)} session(s) over {self.hours:.3f} h "
                 f"({self.successes} success, {self.failures} failure, {self.unknown} unknown)",
                 "  cycle time " + ("n/a (no successful timed cycle)" if ct is None else
                                    f"median {ct['p50']:.2f} s, 90th percentile {ct['p90']:.2f} s, mean "
                                    f"{ct['mean']:.2f} s, max {ct['max']:.2f} s"),
                 f"  throughput {rate(self.throughput_per_h)} successes per hour",
                 f"  interventions {self.interventions}, {rate(self.interventions_per_h)} per hour"]
        if self.takt_s is not None:
            lines.append(f"  takt {self.takt_s:g} s: {self.over_takt} successful cycles slower")
        if not self.complete:
            lines.append("  INCOMPLETE: " + "; ".join(self.reasons))
        elif self.reasons:
            lines.append("  note: " + "; ".join(self.reasons))
        return "\n".join(lines)


def _int_ns(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def metrics(cycles: Sequence[Cycle], *, takt_s: float | None = None) -> FactoryMetrics:
    """Factory metrics over ``cycles``. Pure."""
    if takt_s is not None and (isinstance(takt_s, bool) or not isinstance(takt_s, (int, float))
                               or not math.isfinite(takt_s) or takt_s <= 0):
        raise FactoryRefused(f"takt must be a number of seconds > 0, got {takt_s!r}")
    if not cycles:
        raise FactoryRefused("no episodes: factory metrics need at least one")
    seen: set[str] = set()
    by_session: dict[str, list[Cycle]] = {}
    untimed: list[str] = []
    for c in cycles:
        if c.episode_id in seen:
            raise FactoryRefused(f"episode {c.episode_id} is listed twice")
        seen.add(c.episode_id)
        if c.outcome not in ("success", "failure", "unknown"):
            raise FactoryRefused(f"episode {c.episode_id} has outcome {c.outcome!r}")
        if isinstance(c.interventions, bool) or not isinstance(c.interventions, int) or c.interventions < 0:
            raise FactoryRefused(f"episode {c.episode_id} has {c.interventions!r} interventions")
        if not (_int_ns(c.start_ns) and _int_ns(c.end_ns)):
            untimed.append(c.episode_id)
            continue
        if c.end_ns < c.start_ns:  # type: ignore[operator]
            raise FactoryRefused(f"episode {c.episode_id} ends before it starts")
        by_session.setdefault(c.session_id, []).append(c)
    timed = [c for cs in by_session.values() for c in cs]
    reasons: list[str] = []
    if untimed:
        reasons.append(f"{len(untimed)} episode(s) have no start or end time and are left out of every rate: "
                       f"{', '.join(untimed[:5])}")
    per: dict[str, dict[str, Any]] = {}
    hours = 0.0
    for sid, cs in sorted(by_session.items()):
        span_h = (max(c.end_ns for c in cs) - min(c.start_ns for c in cs)) / NS_PER_S / 3600  # type: ignore[misc]
        hours += span_h
        per[sid] = {"episodes": len(cs), "successes": sum(c.outcome == "success" for c in cs), "hours": span_h,
                    "interventions": sum(c.interventions for c in cs)}
    wins = [c for c in timed if c.outcome == "success"]
    durations = [(c.end_ns - c.start_ns) / NS_PER_S for c in wins]  # type: ignore[operator]
    ct = None
    if durations:
        ct = {"p50": _quantile(durations, 0.5), "p90": _quantile(durations, 0.9),
              "mean": sum(durations) / len(durations), "max": max(durations)}
    unknown = sum(c.outcome == "unknown" for c in cycles)
    if unknown:
        reasons.append(f"{unknown} episode(s) have no decided outcome: throughput counts successes only")
    interventions = sum(c.interventions for c in timed)
    if hours > 0:
        throughput, ipr = len(wins) / hours, interventions / hours
    else:
        throughput = ipr = None
        reasons.append("no timed wall time: rates per hour cannot be given")
    over = None
    if takt_s is not None:
        over = sum(d > takt_s for d in durations)
    return FactoryMetrics(
        episodes=len(cycles), timed=len(timed), successes=sum(c.outcome == "success" for c in cycles),
        failures=sum(c.outcome == "failure" for c in cycles), unknown=unknown, cycle_time_s=ct, hours=hours,
        throughput_per_h=throughput, interventions=interventions, interventions_per_h=ipr,
        takt_s=float(takt_s) if takt_s is not None else None, over_takt=over, untimed=tuple(untimed),
        sessions=tuple(sorted({c.session_id for c in cycles})), complete=not untimed and hours > 0,
        reasons=tuple(reasons), per_session=per)


def cycles_from_index(idx: Any, session_ids: Sequence[str], workspace_id: str | None = None) -> list[Cycle]:
    """One cycle per episode of each session, from the index. A session not in the index, or in another workspace
    than ``workspace_id`` (or than the first session, when none is given), is refused by name."""
    if not session_ids:
        raise FactoryRefused("name at least one session")
    out: list[Cycle] = []
    ws = workspace_id
    for sid in dict.fromkeys(session_ids):
        try:
            ses = idx.session(sid)
        except KeyError:
            raise FactoryRefused(f"no session {sid} in the index") from None
        ws = ws or ses.workspace_id
        if ses.workspace_id != ws:
            raise FactoryRefused(f"session {sid} is in workspace {ses.workspace_id}, not {ws}")
        eps = sorted(idx.episodes(sid), key=lambda e: e.index)
        takes = [e for e in idx.events(sid, type="takeover_transition")
                 if isinstance(e.data, Mapping) and e.data.get("to") == CORRECTING]
        count = {ep.id: 0 for ep in eps}
        for e in takes:  # each takeover counts once: its own episode, else the first episode whose span holds it
            if e.episode_id is not None:
                if e.episode_id in count:
                    count[e.episode_id] += 1
                continue
            for ep in eps:
                if (_int_ns(e.log_time_ns) and _int_ns(ep.start_time_ns) and ep.start_time_ns <= e.log_time_ns
                        and (ep.end_time_ns is None or e.log_time_ns <= ep.end_time_ns)):
                    count[ep.id] += 1
                    break
        for ep in eps:
            out.append(Cycle(ep.id, sid, ep.start_time_ns, ep.end_time_ns, ep.end_reason, ep.outcome, count[ep.id]))
    return out


def from_index(idx: Any, session_ids: Sequence[str], *, workspace_id: str | None = None,
               takt_s: float | None = None) -> FactoryMetrics:
    return metrics(cycles_from_index(idx, session_ids, workspace_id), takt_s=takt_s)
