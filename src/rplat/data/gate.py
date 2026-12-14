"""The integrity gate over a recorded session.

Six checks read the raw file and name what is wrong with it:

- ``stream_rate``: a sensor stream delivers at least ``min_rate_ratio`` of its nominal rate inside each episode, from
  its first sample on. A stream that never delivers (a dead camera, the thing a commit's ``late_streams`` only hints at,
  ADR 0007) fails here too.
- ``repeated_frames``: a camera hands over the same bytes, or a joint stream the same reading, ``max_repeat_run``
  times in a row while an arm is commanded to move (a frozen driver). A still scene draws identical frames, so a
  repeat during a hold or between episodes is not a fault.
- ``frame_age``: how long a sensor sample sat before it was written (write time minus capture time) is within
  ``max_frame_age_s`` at the 95th percentile, per stream and per episode.
- ``missing_fields``: a sensor message with no data, no frame id, no or short joint values, a non-finite value, or a
  control step with no commanded action.
- ``timestamp_order``: a stream's capture times strictly increase in write order, its in-message stamp equals its
  ``log_time``, and nothing is received before it was captured.
- ``warm_up``: every sensor stream delivers its first sample within ``warm_up_s`` of the first episode start.

The gate blocks at use: ``GateReport.require()`` raises ``GateBlocked`` unless every check passed or is covered by
a recorded ``CheckException``. A covered check is ``excepted``, not passed: the report is not ``clean``, and
``trials_with_exceptions`` puts the exception on the trials it covers so a clean comparison leaves them out.
"""
from __future__ import annotations

import bisect
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rplat.data import msgs
from rplat.data.session import SessionReader, episode_spans
from rplat.schema import CheckException, Trial

CHECKS = ("stream_rate", "repeated_frames", "frame_age", "missing_fields", "timestamp_order", "warm_up")
GATE_VERSION = 1
ALL_CHECKS = "integrity"  # an exception for this name covers every check of the gate

_SENSOR_KINDS = ("joint_states", "camera")
_STATION_KINDS = ("action_commanded", "action_applied", "control_step")
_NS = 1e9


class GateBlocked(Exception):
    """The session failed the integrity gate and no exception covers it."""


@dataclass(frozen=True)
class GateConfig:
    min_rate_ratio: float = 0.8  # delivered samples over nominal, per episode
    max_repeat_run: int = 10  # identical samples in a row
    max_frame_age_s: float = 0.1  # 95th percentile of write time minus capture time
    warm_up_s: float = 1.0  # first sample of every sensor stream, after the first episode starts
    min_age_samples: int = 10  # fewer samples than this in an episode (or between episodes) are not judged for age
    examples: int = 3  # how many samples a finding names


@dataclass(frozen=True)
class Finding:
    check: str
    message: str
    stream: str | None = None
    episode_id: str | None = None  # None: the whole session
    excepted_by: str | None = None  # id of the CheckException that covers it


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # pass, fail, excepted
    findings: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class GateReport:
    session_id: str
    station_id: str
    workspace_id: str
    path: str
    sealed: bool
    duration_s: float | None  # session duration the perf budget is measured against
    gate_s: float  # time the gate took
    checks: tuple[CheckResult, ...]

    @property
    def failed(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if c.status == "fail")

    @property
    def excepted(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if c.status == "excepted")

    @property
    def passed(self) -> bool:
        """No check failed. A covered (excepted) check does not fail the gate."""
        return not self.failed

    @property
    def clean(self) -> bool:
        """Every check passed with no exception. Only a clean session goes into a clean comparison."""
        return all(c.status == "pass" for c in self.checks)

    @property
    def exception_ids(self) -> tuple[str, ...]:
        seen = dict.fromkeys(f.excepted_by for c in self.checks for f in c.findings if f.excepted_by)
        return tuple(seen)

    def failed_for(self, episode_id: str) -> tuple[CheckResult, ...]:
        """Failed checks that name this episode or the whole session."""
        return tuple(c for c in self.failed
                     if any(f.excepted_by is None and f.episode_id in (None, episode_id) for f in c.findings))

    def exceptions_for(self, episode_id: str) -> tuple[str, ...]:
        """Ids of the exceptions that cover a finding naming this episode or the whole session."""
        seen = dict.fromkeys(f.excepted_by for c in self.checks for f in c.findings
                             if f.excepted_by and f.episode_id in (None, episode_id))
        return tuple(seen)

    def require(self) -> "GateReport":
        """Block at use: raise ``GateBlocked`` naming each failed check unless the session passed."""
        if self.failed:
            raise GateBlocked(f"session {self.session_id} failed the integrity gate: "
                              + "; ".join(f"{c.name}: {c.findings[0].stream or 'session'}: {c.findings[0].message}"
                                         for c in self.failed))
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "station_id": self.station_id, "path": self.path,
                "sealed": self.sealed, "passed": self.passed, "clean": self.clean,
                "duration_s": self.duration_s, "gate_s": self.gate_s, "gate_version": GATE_VERSION,
                "exception_ids": list(self.exception_ids),
                "checks": [{"name": c.name, "status": c.status,
                            "findings": [{"stream": f.stream, "episode_id": f.episode_id, "message": f.message,
                                          "excepted_by": f.excepted_by} for f in c.findings]} for c in self.checks]}

    def render(self) -> str:
        if self.clean:
            return f"session {self.session_id}: pass ({len(self.checks)} checks)"
        head = "pass with exceptions" if self.passed else "FAIL"
        lines = [f"session {self.session_id}: {head}"]
        for c in self.checks:
            if c.status == "pass":
                continue
            for f in c.findings:
                where = f" {f.stream}" if f.stream else ""
                ep = f" [{f.episode_id}]" if f.episode_id else ""
                by = f" (excepted by {f.excepted_by})" if f.excepted_by else ""
                lines.append(f"  {c.name}:{where}{ep} {f.message}{by}")
        return "\n".join(lines)


# ---------------------------------------------------------------- the checks


class _Stream:
    """What one pass over a stream collects."""

    def __init__(self, info):
        self.info = info
        self.times: list[int] = []
        self.seqs: list[int] = []
        self.ages: list[int] = []
        self.bad_fields: list[tuple[int, str]] = []
        self.bad_order: list[tuple[int, str]] = []
        self.run = 1  # current run of identical samples
        self.prev: Any = None
        self.runs: list[tuple[int, int, int]] = []  # start time, end time, length of runs at the limit


def _finite(v: Sequence[float]) -> bool:
    return all(math.isfinite(x) for x in v)


def gate_session(path: str | Path, config: GateConfig | None = None, *,
                 exceptions: Iterable[CheckException] = ()) -> GateReport:
    """Run the six checks over one raw session file. ``exceptions`` are recorded ``CheckException`` records: a failed
    check they cover is reported ``excepted`` instead of ``fail``."""
    cfg = config or GateConfig()
    t_start = time.perf_counter()
    reader = SessionReader(path)
    infos = {s.topic: s for s in reader.streams()}
    spans = episode_spans(reader.events())
    episodes = sorted(((v["start"], v["end"], k) for k, v in spans.items()), key=lambda x: x[0])
    starts = [e[0] for e in episodes]

    def episode_at(t: int) -> str | None:
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and (episodes[i][1] is None or t <= episodes[i][1]):
            return episodes[i][2]
        return None

    def episodes_in(lo: int, hi: int) -> list[str | None]:
        """Every episode a time range overlaps (``[None]`` when it sits between episodes)."""
        out = [ep for s, e, ep in episodes if s <= hi and (e is None or e >= lo)]
        return out or [None]

    state = {t: _Stream(i) for t, i in infos.items() if i.kind in _SENSOR_KINDS + _STATION_KINDS}
    decoders = {t: msgs.schema(i.schema_name).decode for t, i in infos.items() if i.kind in _SENSOR_KINDS}
    commanded_times: dict[str, set[int]] = {}
    control_times: dict[str, list[int]] = {}
    write_times = reader.write_times()

    for m in reader.messages(list(state), decode=False):
        st = state[m.topic]
        info = st.info
        t, seq = m.log_time_ns, m.sequence
        st.times.append(t)
        st.seqs.append(seq)
        if info.kind in _SENSOR_KINDS:
            wt = write_times.get((m.topic, seq))
            st.ages.append((wt if wt is not None else m.publish_time_ns) - t)
            if m.publish_time_ns < t:
                st.bad_order.append((t, "received before it was captured"))
            d = decoders[m.topic](m.data)
            if info.kind == "camera":
                _camera(st, d, t, info, cfg)
            else:
                _joint(st, d, t, info, cfg)
        elif info.kind == "action_commanded":
            commanded_times.setdefault(info.role or "", set()).add(t)
        elif info.kind == "control_step":
            control_times.setdefault(info.role or "", []).append(t)

    results = [
        _stream_rate(state, episodes, cfg),
        _repeated(state, reader, episodes_in, cfg),
        _frame_age(state, episode_at, cfg),
        _missing(state, commanded_times, control_times, episode_at, cfg),
        _order(state, episode_at, cfg),
        _warm_up(state, episodes, cfg),
    ]
    results = [_apply(r, exceptions, reader.meta.session_id, reader.meta.station_id) for r in results]
    dur = None
    if reader.ended_at_ns is not None and reader.meta.started_at_ns:
        dur = (reader.ended_at_ns - reader.meta.started_at_ns) / _NS
    elif state:
        times = [t for s in state.values() if s.times for t in (s.times[0], s.times[-1])]
        dur = (max(times) - min(times)) / _NS if times else None
    return GateReport(reader.meta.session_id, reader.meta.station_id, reader.meta.workspace_id, str(path),
                      reader.sealed, dur, time.perf_counter() - t_start, tuple(results))


def _camera(st: _Stream, d: Mapping[str, Any], t: int, info, cfg: GateConfig) -> None:
    data = d["data"]
    missing = [n for n, v in (("data", data), ("frame_id", d["frame_id"]), ("format", d["format"])) if not v]
    if missing:
        st.bad_fields.append((t, "no " + ", ".join(missing)))
    if d["timestamp"] != t:
        st.bad_order.append((t, f"stamp {d['timestamp']} differs from log_time"))
    if data:  # an empty frame is a missing field, not a repeated frame
        _runs(st, data, t, cfg)


def _joint(st: _Stream, d: Mapping[str, Any], t: int, info, cfg: GateConfig) -> None:
    n = len(info.names)
    bad = []
    if list(d["name"]) != list(info.names):
        bad.append("joint names differ from the stream's")
    if len(d["position"]) != n:
        bad.append(f"{len(d['position'])} positions for {n} joints")
    for what in ("velocity", "effort"):
        if len(d[what]) not in (0, n):
            bad.append(f"{len(d[what])} {what} values for {n} joints")
    if not (_finite(d["position"]) and _finite(d["velocity"]) and _finite(d["effort"])):
        bad.append("a value is not finite")
    if bad:
        st.bad_fields.append((t, "; ".join(bad)))
    if msgs.stamp_ns(d["header"]["stamp"]) != t:
        st.bad_order.append((t, "stamp differs from log_time"))
    if d["position"]:
        _runs(st, (tuple(d["position"]), tuple(d["velocity"]), tuple(d["effort"])), t, cfg)


def _runs(st: _Stream, value: Any, t: int, cfg: GateConfig) -> None:
    """Track runs of identical samples; a run that reaches the limit is kept once, with its last time."""
    if st.prev is not None and value == st.prev:
        st.run += 1
        if st.run == cfg.max_repeat_run:
            st.runs.append([st.times[-st.run], t, st.run])  # type: ignore[arg-type]
        elif st.run > cfg.max_repeat_run:
            st.runs[-1][1], st.runs[-1][2] = t, st.run  # type: ignore[index]
    else:
        st.run = 1
    st.prev = value


def _ex(cfg: GateConfig, items: list[tuple[int, str]], episode_at: Callable[[int], str | None],
        what: str, stream: str) -> list[Finding]:
    """One finding per episode that holds some of ``items``, naming the first few."""
    by_ep: dict[str | None, list[tuple[int, str]]] = {}
    for t, why in items:
        by_ep.setdefault(episode_at(t), []).append((t, why))
    out = []
    for ep, rows in by_ep.items():
        ex = "; ".join(f"t={t} ({why})" for t, why in rows[:cfg.examples])
        out.append(Finding("", f"{len(rows)} samples {what}: {ex}", stream, ep))
    return out


def _named(check: str, findings: list[Finding]) -> CheckResult:
    return CheckResult(check, "fail" if findings else "pass",
                       tuple(Finding(check, f.message, f.stream, f.episode_id) for f in findings))


def _stream_rate(state, episodes, cfg: GateConfig) -> CheckResult:
    findings: list[Finding] = []
    sensors = [s for s in state.values() if s.info.kind in _SENSOR_KINDS]
    ends = [s.times[-1] for s in sensors if s.times]
    for st in sensors:
        hz = st.info.nominal_hz
        if not hz:
            continue
        name = st.info.topic
        if not st.times:
            findings.append(Finding("", f"delivered no samples (nominal {hz:g} Hz)", name))
            continue
        first = st.times[0]
        if episodes:
            windows = [(max(s, first), e if e is not None else max(ends), ep) for s, e, ep in episodes]
        else:
            windows = [(first, max(ends), None)]
        for lo, hi, ep in windows:
            span = (hi - lo) / _NS
            expected = span * hz
            if expected < 1:
                continue
            got = bisect.bisect_right(st.times, hi) - bisect.bisect_left(st.times, lo)
            if got < cfg.min_rate_ratio * expected:
                findings.append(Finding("", f"delivered {got / span:.1f} Hz of nominal {hz:g} Hz "
                                        f"({got} samples in {span:.2f} s)", name, ep))
    return _named("stream_rate", findings)


def _repeated(state, reader: SessionReader, episodes_in, cfg: GateConfig) -> CheckResult:
    """Runs of identical samples count only while an arm is commanded to move: a still scene draws identical frames
    and a resting arm repeats its reading, but a stream that repeats while the arm moves is frozen. A run is named
    for every episode it overlaps."""
    findings: list[Finding] = []
    if not any(st.runs for st in state.values()):
        return _named("repeated_frames", findings)
    commanded = {s.info.role: s.info.topic for s in state.values() if s.info.kind == "action_commanded"}
    cmd = {role: _command_track(reader, topic) for role, topic in commanded.items()}
    for st in state.values():
        # a joint stream follows its own arm; a camera follows any arm
        tracks = [cmd[st.info.role]] if st.info.kind == "joint_states" and st.info.role in cmd else list(cmd.values())
        for lo, hi, n in st.runs:
            if not any(_moves(track, lo, hi) for track in tracks):
                continue
            for ep in episodes_in(lo, hi):
                findings.append(Finding("", f"{n} identical samples in a row from t={lo} to t={hi}, while the arm "
                                        "is commanded to move", st.info.topic, ep))
    return _named("repeated_frames", findings)


def _command_track(reader: SessionReader, topic: str) -> tuple[list[int], list[tuple[float, ...]]]:
    rows = [(m.log_time_ns, tuple(m.data["position"] or m.data["velocity"])) for m in reader.messages([topic])]
    return [r[0] for r in rows], [r[1] for r in rows]


def _moves(track, lo: int, hi: int) -> bool:
    """Did the commanded action change between ``lo`` and ``hi``?"""
    times, values = track
    window = values[bisect.bisect_left(times, lo):bisect.bisect_right(times, hi)]
    return bool(window) and any(max(col) - min(col) > 1e-6 for col in zip(*window))


def _frame_age(state, episode_at, cfg: GateConfig) -> CheckResult:
    """The 95th percentile of write time minus capture time, per stream and per episode, so one stale episode among
    many is not averaged away. Samples between episodes are judged together when there are enough of them."""
    findings = []
    for st in state.values():
        if not st.ages:
            continue
        by_ep: dict[str | None, list[int]] = {}
        for t, age in zip(st.times, st.ages):
            by_ep.setdefault(episode_at(t), []).append(age)
        for ep, group in by_ep.items():
            if len(group) < cfg.min_age_samples:
                continue
            ages = sorted(group)
            p95 = ages[min(len(ages) - 1, int(0.95 * len(ages)))] / _NS
            if p95 > cfg.max_frame_age_s:
                findings.append(Finding("", f"95th percentile age {p95 * 1000:.0f} ms, limit "
                                        f"{cfg.max_frame_age_s * 1000:.0f} ms (max {ages[-1] / _NS * 1000:.0f} ms)",
                                        st.info.topic, ep))
    return _named("frame_age", findings)


def _missing(state, commanded: Mapping[str, set[int]], control: Mapping[str, list[int]], episode_at,
             cfg: GateConfig) -> CheckResult:
    findings: list[Finding] = []
    for st in state.values():
        if st.bad_fields:
            findings += _ex(cfg, st.bad_fields, episode_at, "with missing fields", st.info.topic)
    for role, times in control.items():
        have = commanded.get(role, set())
        gone = [(t, "no commanded action at this time") for t in times if t not in have]
        if gone:
            topic = next(s.info.topic for s in state.values() if s.info.kind == "control_step"
                         and (s.info.role or "") == role)
            findings += _ex(cfg, gone, episode_at, "of control steps with no commanded action", topic)
    return _named("missing_fields", findings)


def _order(state, episode_at, cfg: GateConfig) -> CheckResult:
    findings: list[Finding] = []
    for st in state.values():
        items = list(st.bad_order)
        t, q = st.times, st.seqs
        for i in range(1, len(t)):
            if t[i] == t[i - 1]:
                items.append((t[i], "same capture time as the sample before"))
            elif t[i] < t[i - 1] or q[i] < q[i - 1]:
                items.append((t[i], "captured before the sample written before it"))
        if items:
            items.sort()
            findings += _ex(cfg, items, episode_at, "with bad timestamps", st.info.topic)
    return _named("timestamp_order", findings)


def _warm_up(state, episodes, cfg: GateConfig) -> CheckResult:
    sensors = [s for s in state.values() if s.info.kind in _SENSOR_KINDS and s.times]
    if not sensors:
        return CheckResult("warm_up", "pass")
    ref, ep = (episodes[0][0], episodes[0][2]) if episodes else (min(s.times[0] for s in sensors), None)
    findings = []
    for st in sensors:
        lag = (st.times[0] - ref) / _NS
        if lag > cfg.warm_up_s:
            findings.append(Finding("", f"first sample {lag:.2f} s after the first episode started, limit "
                                    f"{cfg.warm_up_s:g} s", st.info.topic, ep))
    return _named("warm_up", findings)


# ---------------------------------------------------------------- exceptions


def covers(exc: CheckException, check: str, finding: Finding, session_id: str, station_id: str) -> bool:
    """Does this recorded exception cover this finding of this session?

    - An episode-scoped exception covers only findings that name that episode.
    - A session-scoped one (no episode) covers the whole session, and only when it names this session.
    - A station-scoped one covers nothing here: the record has no end, so it would excuse every later session on the
      station. Name the session.
    - An exception for another check, or one scoped to a trial, covers nothing here."""
    if exc.check not in (check, ALL_CHECKS):
        return False
    if exc.session_id is not None and exc.session_id != session_id:
        return False
    if exc.station_id is not None and exc.station_id != station_id:
        return False
    if exc.episode_id is not None:
        return finding.episode_id == exc.episode_id
    return exc.session_id == session_id


def _apply(result: CheckResult, exceptions: Iterable[CheckException], session_id: str, station_id: str) -> CheckResult:
    if result.status != "fail":
        return result
    excs = list(exceptions)
    findings = []
    for f in result.findings:
        by = next((e.id for e in excs if covers(e, result.name, f, session_id, station_id)), None)
        findings.append(Finding(f.check, f.message, f.stream, f.episode_id, by))
    status = "excepted" if all(f.excepted_by for f in findings) else "fail"
    return CheckResult(result.name, status, tuple(findings))


def trials_with_exceptions(trials: Sequence[Trial], exceptions: Iterable[CheckException],
                           reports: Mapping[str, GateReport] | None = None,
                           episode_sessions: Mapping[str, str] | None = None) -> list[Trial]:
    """The trials with ``exception_ids`` filled in from the exceptions that covered a failed check.

    ``reports`` are the gate reports (made with these exceptions) by session id, and ``episode_sessions`` maps an
    episode id to its session. A trial gets an exception id only when its episode's report has a finding that
    exception covered, for that episode or the whole session: an exception for a check that passed, for another
    episode or for another session never reaches it. An exception that names the trial itself links directly.
    ``eval.compare`` leaves a trial with ``exception_ids`` out of every clean comparison. Trials already carrying
    ids keep them."""
    known = {e.id: e for e in exceptions}
    reports, sessions = reports or {}, episode_sessions or {}
    out = []
    for t in trials:
        ids = list(t.exception_ids)
        report = reports.get(sessions.get(t.episode_id or "", ""))
        found = report.exceptions_for(t.episode_id) if report is not None and t.episode_id else ()
        for e in known.values():
            if (e.trial_id == t.id or e.id in found) and e.id not in ids:
                ids.append(e.id)
        out.append(t.model_copy(update={"exception_ids": tuple(ids)}) if ids != list(t.exception_ids) else t)
    return out
