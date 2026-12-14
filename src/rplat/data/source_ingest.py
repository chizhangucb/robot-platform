"""Writing a data source's episodes into raw sessions, the one way they enter the platform.

Whatever a ``DataSource`` yields (a LeRobot dataset, an autonomous rollout, a watched run), it lands as raw MCAP
sessions written by ``SessionWriter``, hashed and indexed like captured data, and then goes through the integrity gate
and the dataset checks exactly as captured data does. There is no other path in and no bypass.

- The raw session is the unit of separation: by default every episode gets its own session, so a split can put any
  two episodes on opposite sides. ``group="dataset"`` puts them all in one session instead, which keeps them on one
  side of a split (use it when episodes of one recording are correlated).
- Fail closed. A frame with a non-finite value, a wrong width, a joint order that differs between episodes, a time
  that does not rise or an unknown word is refused before anything is written (``SinkRefused``). A failed write
  leaves no session file behind.
- Rights and provenance travel with the session as a ``source_import`` event in the raw file (where the data came
  from, the revision, the licence, the import time, the hash of every source file). The index reads it back into
  ``Episode.rights``. A licence that is missing or unclear is recorded as unknown, and the index never allows an
  export of such an episode.
- Times. Source times are relative (a dataset counts from zero), so each session is placed on the station clock so
  that its last sample falls at the import time. The writer's clock is replayed to each sample's own time, which
  makes write time equal capture time: the file carries no real delay to measure, so ``frame_age`` is not evidence
  about the source. Everything else the gate checks (rates, gaps, repeats, order, fields) reads the data as it is.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.data.index import IMPORT_EVENT
from rplat.data.session import SessionMeta, SessionWriter
from rplat.schema import new_id
from rplat.schema.vocab import CONTROL_SOURCES, EPISODE_SOURCES, SESSION_MODES
from rplat.slots import SourceEpisode

EPISODE_GAP_NS = 1_000_000_000  # between two episodes of one session


class SinkRefused(ValueError):
    """The source's data cannot be written honestly. Nothing from the refused session is kept."""


class ReplayClock:
    """The writer's clock, moved by hand to the time of the sample being written."""

    def __init__(self, t: int = 0):
        self.t = t

    def __call__(self) -> int:
        return self.t

    def at(self, t: int) -> None:
        self.t = max(self.t, t)  # never backwards


@dataclass(frozen=True)
class Target:
    """Where the sessions go and whose they are."""

    workspace_id: str
    station_id: str
    snapshot_id: str
    snapshot_digest: str
    raw_dir: Path
    mode: str | None = None  # None: ``sim`` for sim episodes, else ``teleop``


@dataclass(frozen=True)
class Written:
    session_id: str
    path: Path
    episode_ids: tuple[str, ...]
    frames: int
    data_seconds: float  # how long the data runs, the number the import rate divides


@dataclass
class _Shape:
    role: str
    joints: tuple[str, ...]
    times: np.ndarray  # int64 ns, relative to the dataset
    state: np.ndarray  # (frames, joints)
    action: np.ndarray
    sources: tuple[str, ...]  # control source of each frame


def _joint_key(ep: SourceEpisode) -> str:
    keys = sorted({k for f in ep.frames for k in f.observations if k.endswith("/joint_states")})
    if len(keys) != 1:
        raise SinkRefused(f"expected one '<role>/joint_states' observation, found {keys or 'none'}")
    return keys[0]


def check_episode(ep: SourceEpisode) -> _Shape:
    """Everything a session needs from one episode, or ``SinkRefused`` saying what is wrong with it."""
    if ep.source not in EPISODE_SOURCES:
        raise SinkRefused(f"unknown episode source {ep.source!r}, expected one of {sorted(EPISODE_SOURCES)}")
    if len(ep.frames) < 2:
        raise SinkRefused(f"{len(ep.frames)} frame(s): an episode needs at least two to have a rate")
    key = _joint_key(ep)
    role = key.removesuffix("/joint_states")
    if not role or "/" in role or any(c.isspace() for c in role):
        raise SinkRefused(f"bad arm role {role!r}")
    if not ep.action_names:
        raise SinkRefused("no action names: commanded action is required")
    if len(set(ep.action_names)) != len(ep.action_names):
        raise SinkRefused("repeated action names")
    prefix = f"{role}/"
    if not all(n.startswith(prefix) and len(n) > len(prefix) and "/" not in n[len(prefix):] for n in ep.action_names):
        raise SinkRefused(f"action names must all be '{role}/<joint>', got {list(ep.action_names)}")
    joints = tuple(n[len(prefix):] for n in ep.action_names)
    n = len(joints)
    times = np.empty(len(ep.frames), dtype=np.int64)
    state = np.empty((len(ep.frames), n), dtype=np.float64)
    action = np.empty((len(ep.frames), n), dtype=np.float64)
    for i, f in enumerate(ep.frames):
        if f.control_source not in CONTROL_SOURCES:
            raise SinkRefused(f"frame {i}: unknown control source {f.control_source!r}")
        obs = f.observations.get(key)
        if obs is None:
            raise SinkRefused(f"frame {i}: no {key}")
        v = np.asarray(obs, dtype=np.float64)
        if v.shape != (n,):
            raise SinkRefused(f"frame {i}: {key} has shape {v.shape}, expected ({n},)")
        if f.action is None:
            raise SinkRefused(f"frame {i}: no action")
        a = np.asarray(f.action, dtype=np.float64)
        if a.shape != (n,):
            raise SinkRefused(f"frame {i}: action has shape {a.shape}, expected ({n},)")
        if not (np.isfinite(v).all() and np.isfinite(a).all()):
            raise SinkRefused(f"frame {i}: non-finite value in the state or the action")
        if isinstance(f.time_ns, bool) or not isinstance(f.time_ns, (int, np.integer)) or f.time_ns < 0:
            raise SinkRefused(f"frame {i}: bad time {f.time_ns!r}")
        if i and f.time_ns <= times[i - 1]:
            raise SinkRefused(f"frame {i}: time {f.time_ns} does not rise after {int(times[i - 1])}")
        times[i], state[i], action[i] = f.time_ns, v, a
    return _Shape(role, joints, times, state, action, tuple(f.control_source for f in ep.frames))


def _station_clock_ns() -> int:
    return time.time_ns()


def write_sessions(episodes: Iterable[SourceEpisode], target: Target, provenance: Mapping[str, Any], *,
                   nominal_hz: float, group: str = "episode", now_ns: Callable[[], int] = _station_clock_ns,
                   on_session: Callable[[Written], None] | None = None) -> list[Written]:
    """Write ``episodes`` as raw sessions under ``target.raw_dir``. ``provenance`` is recorded in every session's
    ``source_import`` event; it needs ``provenance`` (a name such as ``hf:org/name@rev``) and ``license`` (None or
    a string), and may carry anything else that is JSON. Returns what was written, in order."""
    if group not in ("episode", "dataset"):
        raise ValueError("group is 'episode' or 'dataset'")
    if not (isinstance(nominal_hz, (int, float)) and math.isfinite(nominal_hz) and nominal_hz > 0):
        raise SinkRefused(f"nominal rate {nominal_hz!r} is not a positive number")
    if not provenance.get("provenance"):
        raise SinkRefused("provenance needs a 'provenance' name: where the data came from")
    if target.mode is not None and target.mode not in SESSION_MODES:
        raise SinkRefused(f"unknown session mode {target.mode!r}")
    target.raw_dir.mkdir(parents=True, exist_ok=True)
    out: list[Written] = []
    batch: list[tuple[SourceEpisode, _Shape]] = []
    first: _Shape | None = None
    for ep in episodes:
        shape = check_episode(ep)
        if first is None:
            first = shape
        elif (shape.role, shape.joints) != (first.role, first.joints):
            raise SinkRefused(f"episode joint order differs: {first.role}/{list(first.joints)} then "
                              f"{shape.role}/{list(shape.joints)}")
        batch.append((ep, shape))
        if group == "episode":
            out.append(_write(batch, target, provenance, nominal_hz, now_ns))
            batch = []
            if on_session:
                on_session(out[-1])
    if batch:
        out.append(_write(batch, target, provenance, nominal_hz, now_ns))
        if on_session:
            on_session(out[-1])
    return out


def _write(batch: Sequence[tuple[SourceEpisode, _Shape]], target: Target, provenance: Mapping[str, Any],
           nominal_hz: float, now_ns: Callable[[], int]) -> Written:
    imported_at = now_ns()
    shapes = [s for _, s in batch]
    offsets, cursor = [], 0  # where each episode's first sample sits, from the session start
    for s in shapes:
        offsets.append(cursor)
        cursor += int(s.times[-1] - s.times[0]) + EPISODE_GAP_NS
    total = cursor - EPISODE_GAP_NS  # the last sample falls at the import time
    base = max(imported_at - total, 1)
    first = shapes[0]
    ses = new_id("ses")
    path = target.raw_dir / f"{ses}.mcap"
    mode = target.mode or ("sim" if batch[0][0].source == "sim" else "teleop")
    meta = SessionMeta(session_id=ses, workspace_id=target.workspace_id, station_id=target.station_id,
                       snapshot_id=target.snapshot_id, snapshot_digest=target.snapshot_digest, mode=mode,
                       started_at_ns=base)
    clock = ReplayClock(base)
    ep_ids = tuple(new_id("ep") for _ in batch)
    w = SessionWriter(path, meta, clock_ns=clock, commit_wait_s=0.0)
    ok = False
    try:
        w.add_arm(first.role, first.joints, nominal_hz)
        data = {**provenance, "imported_at_ns": imported_at, "group_size": len(batch),
                "episodes": [{"episode_id": i, "task": ep.task, "rights": dict(ep.rights)}
                             for i, (ep, _) in zip(ep_ids, batch)]}
        w.event(IMPORT_EVENT, data, t_ns=base)
        step = 0
        for k, ((ep, s), ep_id) in enumerate(zip(batch, ep_ids)):
            t0 = base + offsets[k]
            rel = s.times - s.times[0]
            clock.at(t0)
            w.begin_episode(ep_id, source=ep.source, t_ns=t0)
            for i in range(len(rel)):
                t = t0 + int(rel[i])
                clock.at(t)
                w.joint_states(s.role, t, s.state[i])
                w.action_commanded(s.role, t, s.action[i])
                w.control_step(s.role, t, step, control_source=s.sources[i], takeover_phase="autonomous")
                step += 1
            w.end_episode("finished", t_ns=t0 + int(rel[-1]))
        w.close()
        ok = True
    finally:
        if not ok:
            w.abandon()
            path.unlink(missing_ok=True)
    return Written(ses, path, ep_ids, step, sum(int(s.times[-1] - s.times[0]) for s in shapes) / 1e9)


@dataclass
class IndexedSession:
    written: Written
    gate_passed: bool
    failed_checks: tuple[str, ...]
    flagged: tuple[str, ...]  # episode ids marked invalid in the index
    gate_report: Any = field(repr=False, default=None)


def index_and_gate(written: Written, index: Any, *, meta: Any = None) -> IndexedSession:
    """Index one written session, then run the integrity gate on it. An episode a failed check names is flagged
    ``invalid`` in the index, so it never trains or scores; the data is not hidden or altered."""
    from rplat.data.gate import gate_session

    index.ingest(written.path, meta=meta)
    report = gate_session(written.path)
    flagged = []
    for ep in index.episodes(report.session_id):
        if report.failed_for(ep.id) and "invalid" not in ep.validity_flags:
            index.add_label(ep.id, "validity_flag", "invalid")
            flagged.append(ep.id)
    return IndexedSession(written, report.passed, tuple(c.name for c in report.failed), tuple(flagged), report)
