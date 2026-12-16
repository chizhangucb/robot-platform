"""Writing a data source's episodes into raw sessions, the one way they enter the platform.

Whatever a ``DataSource`` yields (a LeRobot dataset, an autonomous rollout, a watched run), it lands as raw MCAP
sessions written by ``SessionWriter``, hashed and indexed like captured data, and then goes through the integrity gate
and the dataset checks exactly as captured data does. There is no other path in and no bypass.

- The raw session is the unit of separation: by default every episode gets its own session, so a split can put any
  two episodes on opposite sides. ``group="dataset"`` puts them all in one session instead, which keeps them on one
  side of a split (use it when episodes of one recording are correlated).
- Fail closed and all or nothing, at every instruction. Every episode is checked before anything is written: a
  frame with a non-finite value, a wrong width, a joint order that differs between episodes, a time that does not
  rise or an unknown word refuses the whole batch (``SinkRefused``). The import then takes its lock, writes its
  sessions into a hidden staging folder, records them in its raw journal (``pending``) and moves them into the raw
  folder. They are not part of anything yet: an import is committed only by the index switch that publishes all its
  sessions with their invalid labels (``index_and_gate_all``), after which its journal says ``committed``. A
  rebuild indexes committed imports only. An import that stops before its switch, however it stops (an exception,
  Ctrl-C, a kill), is removed: by itself when it can, else by the next import or rebuild, which sweep every import
  that is neither running nor committed (``rplat.data.import_journal``).
- Rights and provenance travel with the session as a ``source_import`` event in the raw file (where the data came
  from, the revision, the licence claimed, the import time, the hash of every source file). That event is the
  immutable record of what the importer claimed (ADR 0016). The index starts ``Episode.rights`` from it, most
  restrictive claim first, and a person's licence label decides from there. Unknown means no export.
- Lineage. A policy step needs its ``policy_call_id`` and ``chunk_offset``; a source passes them in the frame's
  observations under ``LINEAGE_CALL`` and ``LINEAGE_OFFSET`` (the slot's ``SourceFrame`` is frozen) and the sink
  writes them into the control step, so a copied rollout reads back as frames with its lineage intact.
- Times. Source times are relative (a dataset counts from zero), so each session is placed on the station clock so
  that its last sample falls at the import time. The writer's clock is replayed to each sample's own time, which
  makes write time equal capture time: the file carries no real delay to measure, so ``frame_age`` is not evidence
  about the source. Everything else the gate checks (rates, gaps, repeats, order, fields) reads the data as it is.
"""
from __future__ import annotations

import math
import os
import shutil
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.data.import_journal import (
    COMMITTED,
    PENDING,
    STAGING,
    Identity,
    ImportLock,
    Journal,
    _drop_journal,
    ctrl_c_held as ctrl_c_held,  # here too: the import's cleanup is what it was written for (CHI-994)
    file_identity,
    held_files,
    remove_own,
    sweep,
    now_ns as journal_now_ns,
    write_journal,
)
from rplat.data.index import IMPORT_EVENT
from rplat.data.session import SessionError, SessionMeta, SessionWriter, file_state
from rplat.schema import new_id
from rplat.schema.vocab import CONTROL_SOURCES, EPISODE_SOURCES, SESSION_MODES
from rplat.slots import SourceEpisode

EPISODE_GAP_NS = 1_000_000_000  # between two episodes of one session
LINEAGE_CALL = "lineage/policy_call_id"  # observation key: the policy call a step came from (a ``pc_`` id)
LINEAGE_OFFSET = "lineage/chunk_offset"  # observation key: the step's place in that call's chunk (an int >= 0)
__all__ = ["STAGING", "SinkRefused", "Target", "Written", "IndexedSession", "write_sessions", "index_and_gate_all",
           "index_and_gate", "import_sessions", "abandon", "validate_episodes", "check_episode"]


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
    import_id: str = ""  # the import this session belongs to; it is committed with the others or not at all


#: imports this process wrote and has not committed or abandoned yet: import id -> its lock, its raw folder, its
#: sessions (session id -> file name) and the identity of each file it moved into the raw folder (file name -> it)
_OPEN: dict[str, tuple[ImportLock, Path, dict[str, str], dict[str, Identity]]] = {}


@dataclass
class _Shape:
    role: str
    joints: tuple[str, ...]
    times: np.ndarray  # int64 ns, relative to the dataset
    state: np.ndarray  # (frames, joints)
    action: np.ndarray
    sources: tuple[str, ...]  # control source of each frame
    calls: tuple[str, ...]  # policy call id of each frame, "" for none
    offsets: tuple[int | None, ...]  # chunk offset of each frame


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
    calls: list[str] = []
    offsets: list[int | None] = []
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
        call, off = f.observations.get(LINEAGE_CALL), f.observations.get(LINEAGE_OFFSET)
        if (call is None) != (off is None):
            raise SinkRefused(f"frame {i}: policy_call_id and chunk_offset come together")
        if call is not None:
            if not (isinstance(call, str) and call.startswith("pc_") and len(call) > 3):
                raise SinkRefused(f"frame {i}: bad policy call id {call!r}")
            if isinstance(off, bool) or not isinstance(off, (int, np.integer)) or off < 0:
                raise SinkRefused(f"frame {i}: bad chunk offset {off!r}")
        if f.control_source == "policy" and call is None:
            raise SinkRefused(f"frame {i}: a policy step needs its policy call id and chunk offset "
                              f"(observations {LINEAGE_CALL!r} and {LINEAGE_OFFSET!r})")
        calls.append(call or "")
        offsets.append(None if off is None else int(off))
        times[i], state[i], action[i] = f.time_ns, v, a
    return _Shape(role, joints, times, state, action, tuple(f.control_source for f in ep.frames), tuple(calls),
                  tuple(offsets))


def _station_clock_ns() -> int:
    return time.time_ns()


def validate_episodes(episodes: Iterable[SourceEpisode]) -> list[tuple[SourceEpisode, _Shape]]:
    """Check every episode and that they share one arm and one joint order. Nothing is written. Raises
    ``SinkRefused`` for the first problem, naming the episode."""
    out: list[tuple[SourceEpisode, _Shape]] = []
    first: _Shape | None = None
    for k, ep in enumerate(episodes):
        try:
            shape = check_episode(ep)
        except SinkRefused as e:
            raise SinkRefused(f"episode {k}: {e}") from None
        if first is None:
            first = shape
        elif (shape.role, shape.joints) != (first.role, first.joints):
            raise SinkRefused(f"episode {k}: joint order differs: {first.role}/{list(first.joints)} then "
                              f"{shape.role}/{list(shape.joints)}")
        out.append((ep, shape))
    return out


def write_sessions(episodes: Iterable[SourceEpisode], target: Target, provenance: Mapping[str, Any], *,
                   nominal_hz: float, group: str = "episode", now_ns: Callable[[], int] = _station_clock_ns,
                   on_session: Callable[[Written], None] | None = None,
                   episode_hz: Sequence[float] | None = None) -> list[Written]:
    """Write ``episodes`` as raw sessions under ``target.raw_dir``, as one import that is not committed yet.
    ``provenance`` is recorded in every session's ``source_import`` event; it needs ``provenance`` (a name such as
    ``hf:org/name@rev``) and may carry a ``license`` claim for the whole batch, ``restrictions`` and anything else
    that is JSON; each episode's own ``rights`` are recorded beside it. Nothing here decides a licence: the index does.

    Returns what was written, in order. The import stays open (its lock held by this process) until
    ``index_and_gate_all`` commits it or ``abandon`` drops it. On any failure here, an interrupt included, this
    import's files are removed; if this process dies first, the next import or rebuild sweeps them.

    ``nominal_hz`` is the rate every session states, unless ``episode_hz`` gives one per episode (in order): then
    each session states its episodes' rate, and a session of several (``group="dataset"``) needs them to be one
    rate (an rplat export re-imported with each episode's recorded rate, CHI-1025)."""
    if group not in ("episode", "dataset"):
        raise ValueError("group is 'episode' or 'dataset'")
    if not (isinstance(nominal_hz, (int, float)) and math.isfinite(nominal_hz) and nominal_hz > 0):
        raise SinkRefused(f"nominal rate {nominal_hz!r} is not a positive number")
    if not provenance.get("provenance"):
        raise SinkRefused("provenance needs a 'provenance' name: where the data came from")
    if target.mode is not None and target.mode not in SESSION_MODES:
        raise SinkRefused(f"unknown session mode {target.mode!r}")
    checked = validate_episodes(episodes)  # all of it, before one byte is written
    hz = [float(nominal_hz)] * len(checked) if episode_hz is None else [float(x) for x in episode_hz]
    if len(hz) != len(checked):
        raise SinkRefused(f"{len(hz)} episode rates for {len(checked)} episodes")
    odd = [x for x in hz if not (math.isfinite(x) and x > 0)]
    if odd:
        raise SinkRefused(f"episode rate {odd[0]!r} is not a positive number")
    if group == "dataset" and len(set(hz)) > 1:
        raise SinkRefused(f"the episodes state the rates {sorted(set(hz))} Hz, and one session states one rate: "
                          "import them a session per episode (group 'episode')")
    batches = ([[(c, r)] for c, r in zip(checked, hz)] if group == "episode"
               else ([list(zip(checked, hz))] if checked else []))
    import_id = uuid.uuid4().hex
    raw = target.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    lock = ImportLock.acquire(raw, import_id)  # before anything of this import exists: it is in flight from here
    files: dict[str, str] = {}
    moved: dict[str, Identity] = {}  # what this import put in the raw folder: only these are ever removed by it
    ok = False
    try:
        stage = raw / f"{STAGING}{import_id}"
        stage.mkdir()
        staged = [_write([c for c, _ in b], target, stage, {**provenance, "import_id": import_id,
                                                             "import_sessions": len(batches)}, b[0][1], now_ns)
                  for b in batches]
        files = {w.session_id: w.path.name for w in staged}
        write_journal(raw, Journal(import_id, PENDING, files, pending_ns=journal_now_ns()))  # names every file
        # before the first one moves; an index born after this time cannot vouch that it never saw the import
        out = []
        for w in staged:  # same folder tree, so each move is one atomic rename
            final = raw / w.path.name
            staged_as = file_identity(w.path)  # read before the move: a rename keeps it, and nothing that takes
            os.replace(w.path, final)  # the name after the move can be mistaken for this file
            moved[final.name] = staged_as
            out.append(Written(w.session_id, final, w.episode_ids, w.frames, w.data_seconds, import_id))
        os.rmdir(stage)
        _OPEN[import_id] = (lock, raw, files, moved)
        ok = True
    finally:
        if not ok:
            _drop(raw, import_id, lock, files, moved)
    for w in out:
        if on_session:
            on_session(w)
    return out


def _drop(raw: Path, import_id: str, lock: ImportLock, files: Mapping[str, str],
          moved: Mapping[str, Identity], report: list[str] | None = None) -> None:
    """Remove an import this process holds and has not committed: its files, staging folder, journal and lock.
    Never a file a published index row references (it is not published: nothing of it is switched in yet), and never
    a file this import did not write that sits at one of its names (CHI-1013): a file it moved into the raw folder is
    known by its identity, one whose move a stop cut short by its own content (``remove_own``). A file it kept is
    named in ``report``; while anything it touched is not decided (unreadable, left aside), its journal stays and
    the next sweep decides it."""
    with ctrl_c_held():
        _drop_held(raw, import_id, lock, files, moved, report if report is not None else [])


def _drop_held(raw: Path, import_id: str, lock: ImportLock, files: Mapping[str, str],
               moved: Mapping[str, Identity], report: list[str]) -> None:
    _OPEN.pop(import_id, None)
    try:
        doubt = False
        kept = []
        for sid, name in files.items():
            _, why, unresolved = remove_own(raw, import_id, name, moved.get(name), sid)
            doubt = doubt or unresolved
            if why:
                kept.append(f"kept {name}: {why}")
        doubt = doubt or bool(held_files(raw, import_id))
        shutil.rmtree(raw / f"{STAGING}{import_id}", ignore_errors=True)
        if not doubt:
            _drop_journal(raw, import_id)
        if kept:
            report.append(f"dropped import {import_id}: " + "; ".join(kept)
                          + ("; its journal is kept for the next sweep" if doubt else ""))
    finally:
        lock.release(remove=True)
        _tidy(raw)


def _tidy(raw: Path) -> None:
    """Remove the journal folder when nothing is left in it."""
    try:
        (raw / ".imports").rmdir()
    except OSError:
        pass  # not empty, or gone


def abandon(written: Sequence[Written], report: list[str] | None = None) -> None:
    """Drop an open import without committing it: its raw files, journal and lock go. A file it kept is named in
    ``report``."""
    for iid in {w.import_id for w in written}:
        held = _OPEN.get(iid)
        if held is not None:
            _drop(held[1], iid, held[0], held[2], held[3], report)


def _write(batch: Sequence[tuple[SourceEpisode, _Shape]], target: Target, folder: Path,
           provenance: Mapping[str, Any], nominal_hz: float, now_ns: Callable[[], int]) -> Written:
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
    path = folder / f"{ses}.mcap"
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
                w.control_step(s.role, t, step, control_source=s.sources[i], takeover_phase="autonomous",
                               policy_call_id=s.calls[i], chunk_offset=s.offsets[i])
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
    """``index_and_gate_all`` for an import of one session. An import of several commits them together."""
    return index_and_gate_all([written], index, meta=meta)[0]


def index_and_gate_all(written: Sequence[Written], index: Any, *, meta: Any = None,
                       report: list[str] | None = None, exclusive: Callable[[], None] | None = None,
                       outcome: dict[str, Any] | None = None) -> list[IndexedSession]:
    """Commit an open import: gate every session, then publish all its rows with the failing episodes flagged
    ``invalid`` in one index switch, the commit point. Then its journal says committed and its lock goes.

    ``written`` must be every session of one import this process wrote. Before committing, every other import in the
    raw folder that is neither running nor committed is swept (a named line for each goes in ``report``). All or
    nothing: if anything fails or is interrupted before the switch, the index is unchanged and this import's files are
    removed; if the switch landed, the import is in, whatever happens after it.

    ``exclusive`` runs under the index lock right before the switch (so nothing lands between it and the switch);
    an exception from it refuses the import, as above. The command uses it to refuse a second import of the same
    revision that raced the first past its early check.

    ``outcome`` is filled whatever happens, even when this raises: ``committed`` is True (the switch landed), False
    (it did not) or None (the index cannot be read to tell), and ``sessions`` lists this import's sessions when it
    landed. A caller tells its user from this, never from other imports of the same data."""
    from rplat.data.gate import gate_session

    ids = {w.import_id for w in written}
    if len(ids) != 1 or "" in ids or next(iter(ids)) not in _OPEN:
        raise ValueError("index_and_gate_all commits one open import written by this process: "
                         f"got import ids {sorted(ids)}")
    (import_id,) = ids
    lock, raw, files, moved = _OPEN[import_id]
    if {w.session_id for w in written} != set(files) or len(written) != len(files):
        raise ValueError(f"import {import_id} has {len(files)} sessions; all of them are committed together, "
                         f"got {len(written)}")
    from rplat.data.session import sha256_file

    state: bool | None = False  # published by the switch: True, not: False, cannot tell: None
    err: Exception | None = None
    after: list[str] = []  # what failed once the switch had landed
    sha: dict[str, str] = {}
    try:
        with index._locked():  # each line goes in the report as soon as it is done, even if a later step raises
            sweep(raw, index, skip=frozenset({import_id}), lines=report if report is not None else [])
        gated = [file_state(w.path) for w in written]  # the file gated must be the very file hashed and parsed
        reports = [gate_session(w.path) for w in written]
        invalid = [e for w, r in zip(written, reports) for e in w.episode_ids if r.failed_for(e)]
        builts = [index._prepare(w.path) for w in written]
        for w, st, b in zip(written, gated, builts):
            if b.read_as != st:
                raise SessionError(f"{w.path.name} changed while it was read (another file took its name, or it was "
                                   "written) between its gate and its index read: not imported")
        sha = {b.session.id: b.session.raw_sha256 for b in builts}

        def still_mine() -> None:  # what is switched in is what was gated, byte for byte
            for sid, digest in sha.items():
                if sha256_file(raw / files[sid]) != digest:
                    raise RuntimeError(f"{files[sid]} changed while it was imported")
            if exclusive is not None:
                exclusive()

        index.publish(builts, invalid=invalid, check=still_mine)  # the commit point
        state = True
    except Exception as e:  # noqa: BLE001 - re-raised below unless the switch had landed
        err = e
    finally:
        with ctrl_c_held():  # a second Ctrl-C waits for the cleanup, then is raised (CHI-994)
            if state is not True:  # did the switch land before whatever stopped us? the index says, not a flag
                state = _published(index, files)
            _OPEN.pop(import_id, None)
            if outcome is not None:
                outcome.update(committed=state, sessions=sorted(files) if state else [])
            if state is False:
                _drop(raw, import_id, lock, files, moved, report)
            elif state is None:
                lock.release()  # cannot tell: keep everything; the next sweep decides with the index readable
            else:
                try:
                    if set(sha) == set(files):
                        write_journal(raw, Journal(import_id, COMMITTED, files, sha))
                except Exception as e:  # noqa: BLE001 - the journal only lags the index; a pending one is rolled
                    after.append(f"marking its journal committed failed ({type(e).__name__}: {e}); the next import "
                                 "or rebuild does it")
                finally:
                    lock.release(remove=True)
    if state is True and err is not None:  # the import is in: what failed after the switch is said, not raised
        after.insert(0, f"{type(err).__name__}: {err}")
    elif err is not None:
        raise err
    if after and report is not None:
        report.append(f"import {import_id} is committed; after its index switch: {'; '.join(after)}")
    bad = set(invalid)
    return [IndexedSession(w, r.passed, tuple(c.name for c in r.failed),
                           tuple(e for e in w.episode_ids if e in bad), r) for w, r in zip(written, reports)]


def _published(index: Any, files: Mapping[str, str]) -> bool | None:
    try:
        return bool(set(files) & {r["session_id"] for r in index.rows("session")})
    except Exception:  # noqa: BLE001 - cannot tell
        return None


def import_sessions(episodes: Iterable[SourceEpisode], target: Target, provenance: Mapping[str, Any], index: Any, *,
                    nominal_hz: float, group: str = "episode", meta: Any = None, report: list[str] | None = None,
                    exclusive: Callable[[], None] | None = None, outcome: dict[str, Any] | None = None,
                    episode_hz: Sequence[float] | None = None) -> list[IndexedSession]:
    """Write, gate and commit one import: ``write_sessions`` then ``index_and_gate_all``, all or nothing."""
    if outcome is not None:
        outcome.update(committed=False, sessions=[])
    written = write_sessions(episodes, target, provenance, nominal_hz=nominal_hz, group=group, episode_hz=episode_hz)
    try:
        return index_and_gate_all(written, index, meta=meta, report=report, exclusive=exclusive, outcome=outcome)
    finally:
        abandon(written, report)  # a no-op once committed; drops it if the commit never started
