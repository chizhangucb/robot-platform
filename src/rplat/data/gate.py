"""The integrity gate over a recorded session.

Six checks read the raw file and name what is wrong with it:

- ``stream_rate``: a sensor stream delivers at least ``min_rate_ratio`` of its nominal rate inside each episode
  (in the first episode, from its first sample on: a late start there is ``warm_up``'s), and is never silent for
  longer than ``max_gap_s`` there, so a long dropout is not averaged away in a long episode. A stream that never
  delivers (a dead camera, the thing a commit's ``late_streams`` only hints at, ADR 0007), or delivers nothing in an
  episode, fails here too, with or without a nominal rate. When the station's own ``control_loop`` event says its loop
  skipped ticks in that episode (the host fell behind the rate, CHI-1019), the finding says so: the data really is
  short, so it still fails, but the cause is named as the station's and not a sensor's. When the ticks the loop did
  run would have met the rate, the stream fell behind on its own (a camera on its own clock, CHI-1155), and the
  finding says that instead.
- ``repeated_frames``: a camera hands over the same bytes, or a joint stream the same reading, ``max_repeat_run``
  times in a row while the arm moves (a frozen driver). A still scene draws identical frames, so a repeat during a
  hold or between episodes is not a fault. See ``_Motion`` for what says the arm moves.
- ``frame_age``: how long a sensor sample sat before it was written (write time minus capture time) is within
  ``max_frame_age_s`` at the 95th percentile, per stream and per episode, however short the episode. A stream fails
  only with at least two late samples in a group, so one late write never decides it (the floor: a group of one
  sample cannot fail).
- ``missing_fields``: a sensor message with no data, no frame id, no or short joint values, a non-finite value, a
  control step with no commanded action, or a ``record_failed`` event: the station could not write a part and wrote
  nothing more for that episode (A06), so whatever follows is missing.
- ``timestamp_order``: a stream's capture times strictly increase in write order, its in-message stamp equals its
  ``log_time``, and nothing is received before it was captured.
- ``warm_up``: every sensor stream delivers its first sample within ``warm_up_s`` of the first episode start.

The gate blocks at use: ``GateReport.require()`` raises ``GateBlocked`` unless every check passed or is covered by
a recorded ``CheckException``. A covered check is ``excepted``, not passed: the report is not ``clean``, and
``trials_with_exceptions`` puts the exception on the trials it covers so a clean comparison leaves them out.
"""
from __future__ import annotations

import bisect
import itertools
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
    max_gap_s: float = 0.5  # longest silence of a sensor stream inside an episode (at least 3 nominal periods)
    max_repeat_run: int = 10  # identical samples in a row
    max_frame_age_s: float = 0.1  # 95th percentile of write time minus capture time
    warm_up_s: float = 1.0  # first sample of every sensor stream, after the first episode starts
    # joint units (rad), about 3 degrees: the arm moved, or a command moved it, by more than noise and more than a
    # coarse sim camera resolves (sim6's 64x48 flat view draws the last 0.02 rad of a stop as one frame)
    motion_tol: float = 0.05
    command_gap: float = 0.1  # joint units (rad): a position command this far from a frozen reading moves the arm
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
        return tuple(c for c in self.failed if open_findings(c, episode_id))

    def exceptions_for(self, episode_id: str) -> tuple[str, ...]:
        """Ids of the exceptions that cover a finding naming this episode or the whole session."""
        seen = dict.fromkeys(f.excepted_by for c in self.checks for f in c.findings
                             if f.excepted_by and f.episode_id in (None, episode_id))
        return tuple(seen)

    def require(self) -> "GateReport":
        """Block at use: raise ``GateBlocked`` naming each failed check unless the session passed."""
        if self.failed:
            raise GateBlocked(f"session {self.session_id} failed the integrity gate: "
                              + "; ".join(f"{c.name}: {f.stream or 'session'}: {f.message}"
                                         for c in self.failed for f in open_findings(c)[:1]))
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


def open_findings(check: CheckResult, episode_id: str | None = None) -> tuple[Finding, ...]:
    """The findings of a check that no exception covers; with ``episode_id``, those naming it or the whole session."""
    return tuple(f for f in check.findings if f.excepted_by is None
                 and (episode_id is None or f.episode_id in (None, episode_id)))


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
        self.positions: list[tuple[int, tuple[float, ...]]] = []  # joint streams: (capture time, positions)
        self.run = 1  # current run of identical samples
        self.prev: Any = None
        self.runs: list[list[Any]] = []  # runs at the limit: first index, last index, the repeated value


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
    all_events = reader.events()
    spans = episode_spans(all_events)
    episodes = sorted(((v["start"], v["end"], k) for k, v in spans.items()), key=lambda x: x[0])
    starts = [e[0] for e in episodes]

    def episode_at(t: int) -> str | None:
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and (episodes[i][1] is None or t <= episodes[i][1]):
            return episodes[i][2]
        return None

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

    loops = _loop_skips(all_events)
    results = [
        _stream_rate(state, episodes, cfg, loops),
        _repeated(state, reader, episode_at, cfg),
        _frame_age(state, episode_at, cfg),
        _missing(state, commanded_times, control_times, episode_at, cfg,
                 [e for e in all_events if e["type"] == "record_failed"]),
        _order(state, episode_at, cfg),
        _warm_up(state, episodes, cfg),
    ]
    excs = list(exceptions)  # any iterable, read once for every check
    results = [_apply(r, excs, reader.meta.session_id, reader.meta.station_id) for r in results]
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
    if data:
        _runs(st, data, cfg)
    else:  # an empty frame is a missing field, and it ends a run of repeated frames
        st.run, st.prev = 1, None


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
    if len(d["position"]) == n and _finite(d["position"]):
        st.positions.append((t, tuple(d["position"])))
    if d["position"]:
        _runs(st, (tuple(d["position"]), tuple(d["velocity"]), tuple(d["effort"])), cfg)


def _runs(st: _Stream, value: Any, cfg: GateConfig) -> None:
    """Track runs of identical samples; a run that reaches the limit is kept once, with its last index."""
    if st.prev is not None and value == st.prev:
        st.run += 1
        last = len(st.times) - 1
        if st.run == cfg.max_repeat_run:
            st.runs.append([last - st.run + 1, last, value])
        elif st.run > cfg.max_repeat_run:
            st.runs[-1][1] = last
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


def _loop_skips(events: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, int, float | None]]:
    """Per episode, what the station's control loop recorded of itself: (ticks run, ticks skipped, rate). Only the
    episodes whose loop skipped ticks; an event with missing or malformed counts says nothing."""
    out: dict[str, tuple[int, int, float | None]] = {}
    for e in events:
        if e["type"] != "control_loop":
            continue
        d = e.get("data") or {}
        ep, ticks, skipped, hz = d.get("episode_id"), d.get("ticks"), d.get("skipped"), d.get("rate_hz")
        if not isinstance(ep, str) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                              for x in (ticks, skipped)):
            continue
        if skipped:
            run, skip, _ = out.get(ep, (0, 0, None))
            rate = float(hz) if isinstance(hz, (int, float)) and not isinstance(hz, bool) and math.isfinite(hz) else None
            out[ep] = (run + ticks, skip + skipped, rate)
    return out


def _behind(loops: Mapping[str, tuple[int, int, float | None]], ep: str | None, need: float | None = None) -> str:
    """The note a ``stream_rate`` finding carries when the station's loop fell behind in that episode. ``need``: the
    samples the stream needed; when the ticks the loop did run would have met it, the skipped ticks are not why the
    stream is short (the stream fell behind on its own, as a camera on its own clock does when it cannot keep up),
    and the note says that instead."""
    if ep is None or ep not in loops:
        return ""
    ticks, skipped, hz = loops[ep]
    if need is not None and ticks >= need:
        return (f"; the station's control loop ran {ticks} of {ticks + skipped} ticks in this episode, enough for the "
                "rate, so the stream itself fell behind (it delivered fewer samples than the loop's ticks), not the "
                "loop")
    rate = f" {hz:g} Hz" if hz else ""
    return (f"; the station's control loop skipped {skipped} of {ticks + skipped} ticks in this episode (the host "
            f"did not keep up with its{rate} rate), so the samples are missing, not late")


def _stream_rate(state, episodes, cfg: GateConfig,
                 loops: Mapping[str, tuple[int, int, float | None]] | None = None) -> CheckResult:
    """Each sensor stream, in each episode. In the first episode the rate counts from the stream's first sample (a
    late start there is ``warm_up``'s); in every later one from the episode start, so a stream that starts late in a
    later episode, or delivers nothing in one, is named for it. A stream with no nominal rate has no rate to meet,
    but its silences are judged against its own median sample period, so an episode it delivers nothing in fails."""
    findings: list[Finding] = []
    sensors = [s for s in state.values() if s.info.kind in _SENSOR_KINDS]
    ends = [max(s.times) for s in sensors if s.times]
    for st in sensors:
        hz = st.info.nominal_hz
        name = st.info.topic
        if not st.times:
            nominal = f"nominal {hz:g} Hz" if hz else "no nominal rate"
            findings.append(Finding("", f"delivered no samples ({nominal})", name))
            continue
        times = sorted(st.times)
        first = times[0]
        if hz:
            period = 1 / hz
        else:  # no nominal rate: the stream's own median period stands in, for silences only
            steps = sorted(b - a for a, b in itertools.pairwise(times))
            period = steps[len(steps) // 2] / _NS if steps else 0.0
        limit = max(cfg.max_gap_s, 3 * period)
        if episodes:
            windows = []
            for k, (s, e, ep) in enumerate(episodes):
                hi = e if e is not None else max(ends)
                lo = max(s, first) if k == 0 and first <= hi else s
                windows.append((lo, hi, ep))
        else:
            windows = [(first, max(ends), None)]
        for lo, hi, ep in windows:
            span = (hi - lo) / _NS
            i, j = bisect.bisect_left(times, lo), bisect.bisect_right(times, hi)
            got = j - i
            if not hz:
                if not got and span > limit:
                    findings.append(Finding("", f"delivered nothing in {span:.2f} s of this episode (no nominal "
                                            "rate)", name, ep))
                    continue
            elif span * hz < 1:
                continue
            elif got < cfg.min_rate_ratio * span * hz:
                need = cfg.min_rate_ratio * span * hz
                findings.append(Finding("", f"delivered {got / span:.1f} Hz of nominal {hz:g} Hz "
                                        f"({got} samples in {span:.2f} s){_behind(loops or {}, ep, need)}", name, ep))
                continue
            edges = [lo, *times[i:j], hi]
            silent, at = max((b - a, a) for a, b in itertools.pairwise(edges))
            if silent / _NS > limit:
                findings.append(Finding("", f"silent for {silent / _NS:.2f} s from t={at} (limit {limit:.2f} s), "
                                        f"though {got / span:.1f} Hz over the episode{_behind(loops or {}, ep)}",
                                        name, ep))
    return _named("stream_rate", findings)


class _Commands:
    """One arm's commanded actions, each in its own form: a joint position, or a joint velocity held until the next
    command."""

    def __init__(self, reader: SessionReader, topic: str):
        rows = sorted((m.log_time_ns, tuple(m.data["position"]), tuple(m.data["velocity"]))
                      for m in reader.messages([topic]))
        n = max((len(p) or len(v) for _, p, v in rows), default=0)
        self.times = [t for t, _, _ in rows]
        self.position = [p or None for _, p, _ in rows]  # None: a velocity command
        self.velocity = [v if not p and len(v) == n else (0.0,) * n for _, p, v in rows]
        self.zero = (0.0,) * n
        self.driven_at = []  # how far the velocity commands drove each joint, at each command time
        acc = self.zero
        for k, t in enumerate(self.times):
            if k:
                acc = tuple(a + x * (t - self.times[k - 1]) / _NS for a, x in zip(acc, self.velocity[k - 1],
                                                                                 strict=True))
            self.driven_at.append(acc)

    def _at(self, t: int) -> int:
        return bisect.bisect_right(self.times, t) - 1

    def position_at(self, t: int) -> tuple[float, ...] | None:
        k = self._at(t)
        return self.position[k] if k >= 0 else None

    def driven(self, t: int) -> tuple[float, ...]:
        """How far the velocity commands have driven each joint by ``t``."""
        k = self._at(t)
        if k < 0:
            return self.zero
        return tuple(a + x * (t - self.times[k]) / _NS for a, x in zip(self.driven_at[k], self.velocity[k],
                                                                       strict=True))


def _far(a: Sequence[float], b: Sequence[float], tol: float) -> bool:
    return any(abs(x - y) > tol for x, y in zip(a, b, strict=False))


class _Motion:
    """What says an arm moved between two times ``a`` and ``b``:

    - its measured joint positions differ by more than ``motion_tol`` (noise stays under it);
    - its position commands differ by more than ``motion_tol``, or its velocity commands drove it more than that;
    - for its own joint stream only, a position command more than ``command_gap`` from the repeated reading (the
      arm is sent somewhere it does not report being). Not for cameras: an arm that sags or presses on something
      holds off its target at rest.

    A camera follows every arm; a joint stream follows its own arm's commands (its readings are what is judged)."""

    def __init__(self, state, reader: SessionReader, cfg: GateConfig):
        self.cfg = cfg
        self.measured: dict[str, tuple[list[int], list[tuple[float, ...]]]] = {}
        for st in state.values():
            if st.info.kind == "joint_states" and st.positions:
                rows = sorted(st.positions)
                self.measured[st.info.role] = ([r[0] for r in rows], [r[1] for r in rows])
        self.commands = {st.info.role: _Commands(reader, st.info.topic) for st in state.values()
                         if st.info.kind == "action_commanded"}

    def _pose(self, role: str, t: int) -> tuple[float, ...] | None:
        times, values = self.measured[role]
        k = bisect.bisect_right(times, t) - 1
        return values[k] if k >= 0 else None

    def _commanded(self, cmd: _Commands, a: int, b: int) -> bool:
        tol = self.cfg.motion_tol
        pa, pb = cmd.position_at(a), cmd.position_at(b)
        return (pa is not None and pb is not None and _far(pa, pb, tol)) or _far(cmd.driven(a), cmd.driven(b), tol)

    def camera(self, a: int, b: int) -> bool:
        for role in self.measured:
            qa, qb = self._pose(role, a), self._pose(role, b)
            if qa is not None and qb is not None and _far(qa, qb, self.cfg.motion_tol):
                return True
        return any(self._commanded(c, a, b) for c in self.commands.values())

    def joint(self, role: str, reading: tuple[float, ...], a: int, b: int) -> bool:
        cmd = self.commands.get(role)
        if cmd is None:
            return False
        target = cmd.position_at(b)
        return self._commanded(cmd, a, b) or (target is not None and _far(target, reading, self.cfg.command_gap))


def _repeated(state, reader: SessionReader, episode_at, cfg: GateConfig) -> CheckResult:
    """A run of identical samples is a fault only while the arm moves: a still scene draws identical frames and a
    resting arm repeats its reading. Motion is judged per episode, for the part of the run inside it: when the arm
    moves more than the tolerance from where it was at that part's first sample, every repeat in the part counts
    (counting only the repeats after the crossing would raise the repeat limit by however many frames the motion
    took). A run with at least ``max_repeat_run - 1`` counted repeats over all its parts is frozen, and named for each
    episode (or the gap between episodes) whose part moved, so an idle episode the run reaches is not blamed for
    motion elsewhere."""
    findings: list[Finding] = []
    if not any(st.runs for st in state.values()):
        return _named("repeated_frames", findings)
    motion = _Motion(state, reader, cfg)
    for st in state.values():
        is_joint = st.info.kind == "joint_states"
        for first, last, value in st.runs:
            times = st.times[first:last + 1]
            parts = []
            for ep, group in itertools.groupby(times, key=episode_at):
                ts = list(group)
                spans = any(motion.joint(st.info.role, value[0], ts[0], t) if is_joint else motion.camera(ts[0], t)
                            for t in ts[1:])
                moved = len(ts) - 1 if spans else 0  # every repeat in a part the arm moved through
                parts.append((ep, moved, ts))
            if sum(p[1] for p in parts) < cfg.max_repeat_run - 1:
                continue
            for ep, moved, ts in parts:
                if moved:
                    findings.append(Finding("", f"{len(times)} identical samples in a row from t={times[0]} to "
                                            f"t={times[-1]}; the arm moved during the {moved + 1} of them from "
                                            f"t={ts[0]} to t={ts[-1]}", st.info.topic, ep))
    return _named("repeated_frames", findings)


def _frame_age(state, episode_at, cfg: GateConfig) -> CheckResult:
    """Per stream and per episode (samples between episodes are one more group), so one stale episode among many
    is not averaged away and a short episode is judged too. A group fails when its 95th percentile age (nearest
    rank: the ceil(0.95 n)-th youngest sample, so 5 of 100 late pass and 6 fail; under 20 samples it is the oldest)
    is over the limit and at least two of its samples are: one late write alone never fails a group, so a group of
    one sample cannot fail."""
    findings = []
    limit = cfg.max_frame_age_s * _NS
    for st in state.values():
        if not st.ages:
            continue
        by_ep: dict[str | None, list[int]] = {}
        for t, age in zip(st.times, st.ages, strict=True):
            by_ep.setdefault(episode_at(t), []).append(age)
        for ep, group in by_ep.items():
            ages = sorted(group)
            p95 = ages[math.ceil(0.95 * len(ages)) - 1]  # nearest rank: 95 of 100 samples at or under it
            late = len(ages) - bisect.bisect_right(ages, limit)
            if p95 > limit and late >= 2:
                findings.append(Finding("", f"95th percentile age {p95 / _NS * 1000:.0f} ms, limit "
                                        f"{cfg.max_frame_age_s * 1000:.0f} ms ({late} of {len(ages)} samples late, "
                                        f"max {ages[-1] / _NS * 1000:.0f} ms)", st.info.topic, ep))
    return _named("frame_age", findings)


def _missing(state, commanded: Mapping[str, set[int]], control: Mapping[str, list[int]], episode_at,
             cfg: GateConfig, record_failed: Sequence[Mapping[str, Any]] = ()) -> CheckResult:
    findings: list[Finding] = []
    for e in record_failed:  # never excepted by a sample count: the episode is incomplete
        d = e["data"]
        findings.append(Finding("", f"the recording failed ({d.get('part')}: {d.get('error')}): nothing after it "
                                    "was written", None, e.get("episode_id") or episode_at(e["log_time_ns"])))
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
    - An exception for another check covers nothing here.
    - One that names a trial covers nothing here either, whatever else it names: the gate cannot tell which samples
      a trial used, and widening it to the trial's episode or session would excuse more than was asked.
      ``trials_with_exceptions`` still puts it on its trial, so a clean comparison leaves that trial out."""
    if exc.check not in (check, ALL_CHECKS) or exc.trial_id is not None:
        return False
    if exc.session_id is not None and exc.session_id != session_id:
        return False
    if exc.station_id is not None and exc.station_id != station_id:
        return False
    if exc.episode_id is not None:
        return finding.episode_id == exc.episode_id
    return exc.session_id == session_id


def _apply(result: CheckResult, excs: Sequence[CheckException], session_id: str, station_id: str) -> CheckResult:
    if result.status != "fail":
        return result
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
