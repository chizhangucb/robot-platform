"""The Parquet index over raw sessions (ADR 0007).

Five tables under one directory: ``session``, ``episode``, ``stream``, ``event`` and ``label``. The first four are
rebuilt from the raw files alone and carry only what the file records, so ``rebuild`` can drop and recreate them
and give the same rows (event and stream ids are derived, ADR 0009). What people decide or correct after capture
(outcome, failure label, labels, validity flags, allowed exports) is never in raw: it lives in ``label`` rows, which
a rebuild leaves alone, and ``episodes()`` lays them over the rebuilt rows.

Each table row keeps a few columns to query by and ``record_json``, the whole schema record, so reading back is
lossless. A table is replaced as a whole file (write, fsync, rename), and a lock file keeps two writers apart: a
label's checks and its write are one locked step, and a rebuild reads and replaces under the lock. A label whose
episode a rebuild no longer finds is moved to a sixth table, ``label_dropped``, never deleted or left orphaned.
"""
from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from rplat.data.session import (
    COMMITS,
    WRITE_TIMES,
    Recovery,
    SessionError,
    SessionReader,
    control_topic,
    episode_spans,
    recover_unsealed,
    recovered_path,
    sha256_file,
    episode_of,
)
from rplat.schema import (
    ActionSpec,
    Episode,
    Event,
    InitialCondition,
    PolicyLoad,
    Session,
    Stream,
)
from rplat.schema.vocab import OUTCOMES, VALIDITY_FLAGS

TABLES = ("session", "episode", "stream", "event", "label")
RAW_TABLES = ("session", "episode", "stream", "event")  # rebuilt from the raw files
SINGLE_LABELS = ("outcome", "failure_label", "judge_id", "license")  # the latest one wins; license is Rights.license
MULTI_LABELS = ("label", "validity_flag", "allowed_export")  # each one adds

_S, _I = pa.string(), pa.int64()
_SCHEMAS: dict[str, pa.Schema] = {
    "session": pa.schema([("session_id", _S), ("workspace_id", _S), ("station_id", _S), ("mode", _S),
                          ("started_at_ns", _I), ("ended_at_ns", _I), ("sealed", pa.bool_()), ("raw_log_key", _S),
                          ("num_episodes", _I), ("num_streams", _I), ("record_json", _S),
                          ("recovered_sha256", _S)]),  # the recovered copy's own bytes; null when not recovered
    "episode": pa.schema([("episode_id", _S), ("session_id", _S), ("workspace_id", _S), ("index", _I),
                          ("task_id", _S), ("trial_plan_id", _S), ("trial_index", _I), ("checkpoint_id", _S),
                          ("planner_config_id", _S), ("source", _S), ("start_time_ns", _I), ("end_time_ns", _I),
                          ("end_reason", _S), ("num_frames", _I), ("complete", pa.bool_()),
                          ("validity_flags", pa.list_(_S)), ("record_json", _S)]),
    "stream": pa.schema([("stream_id", _S), ("session_id", _S), ("workspace_id", _S), ("topic", _S),
                         ("schema_name", _S), ("kind", _S), ("role", _S), ("nominal_hz", pa.float64()),
                         ("message_count", _I), ("first_log_time_ns", _I), ("last_log_time_ns", _I),
                         ("record_json", _S)]),
    "event": pa.schema([("event_id", _S), ("session_id", _S), ("workspace_id", _S), ("episode_id", _S),
                        ("topic", _S), ("sequence", _I), ("type", _S), ("log_time_ns", _I), ("record_json", _S)]),
    "label": pa.schema([("workspace_id", _S), ("session_id", _S), ("episode_id", _S), ("key", _S), ("value", _S),
                        ("member_id", _S), ("time_ns", _I)]),
    # labels a rebuild took out because their episode is no longer in the raw files: kept here, never deleted
    "label_dropped": pa.schema([("workspace_id", _S), ("session_id", _S), ("episode_id", _S), ("key", _S),
                                ("value", _S), ("member_id", _S), ("time_ns", _I), ("dropped_ns", _I),
                                ("reason", _S)]),
}


def _dt(ns: int) -> datetime:
    """A time derived from the file, never from the clock, so a rebuild gives the same record."""
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)


class LabelRefused(ValueError):
    """A label that cannot be attached: the recording is unsealed, failed, or the episode is not committed."""


class RebuildError(SessionError):
    """A rebuild found raw files it could not read. The index was left as it was. ``bad`` maps file to reason."""

    def __init__(self, bad: dict[str, str]):
        self.bad = bad
        super().__init__("rebuild refused, the index is unchanged; unreadable raw files: "
                         + "; ".join(f"{k} ({v})" for k, v in bad.items()))


@dataclass
class Built:
    """What one raw file gives: the schema records of its session."""

    session: Session
    episodes: list[Episode]
    streams: list[Stream]
    events: list[Event]
    recovery: Recovery | None = None


def build_records(reader: SessionReader, *, raw_log_key: str | None = None, raw_sha256: str | None = None,
                  original: SessionReader | None = None, recovery: Recovery | None = None,
                  recovered_log_key: str | None = None) -> Built:
    """Session, episode, stream and event records from a raw file alone. ``reader`` reads the sealed file that is
    indexed; for a recovered file ``original`` is the unsealed one and ``recovery`` how it was recovered."""
    meta = reader.meta
    ws, ses = meta.workspace_id, meta.session_id
    infos = reader.streams()
    events = reader.events()
    spans = episode_spans(events)
    starts = sorted((v["start"], k) for k, v in spans.items())

    streams = [Stream(workspace_id=ws, session_id=ses, topic=i.topic, schema_name=i.schema_name,
                      kind=i.kind or "unknown", role=i.role, names=i.names, nominal_hz=i.nominal_hz,
                      message_count=i.message_count, first_log_time_ns=i.first_log_time_ns,
                      last_log_time_ns=i.last_log_time_ns, created_at=_dt(meta.started_at_ns)) for i in infos]
    ev_records = [Event(workspace_id=ws, type=e["type"], station_id=meta.station_id, session_id=ses,
                        episode_id=e["episode_id"], topic=e["topic"], sequence=e["sequence"],
                        log_time_ns=e["log_time_ns"], data=e["data"], severity="warn" if e["type"] ==
                        "late_sample_dropped" else "info", created_at=_dt(e["log_time_ns"])) for e in events]

    frames: dict[tuple[str, str], int] = {}
    roles = [i.role for i in infos if i.kind == "control_step"]
    for role in roles:
        topic = control_topic(role)
        for m in reader.messages([topic], decode=False):
            ep = episode_of(spans, starts, m.log_time_ns, m.sequence, topic)
            if ep is not None:
                frames[(ep, role)] = frames.get((ep, role), 0) + 1

    recovered = recovery is not None
    episodes = []
    for index, (ep_id, sp) in enumerate(sorted(spans.items(), key=lambda kv: kv[1]["start"])):
        sd = sp["start_data"]
        commit = sp["commit"]
        flags = []
        if commit is None:
            flags.append("incomplete")
        if recovered:
            flags.append("recovered")
        if sp["late"]:  # strict (schema vocab): a sample from inside the episode really arrived after its commit
            flags.append("late_sample_dropped")
        arms = tuple(r for r in roles if frames.get((ep_id, r)))
        episodes.append(Episode(
            workspace_id=ws, id=ep_id, session_id=ses, station_id=meta.station_id, index=index,
            task_id=sd.get("task_id"), task_version=sd.get("task_version"), trial_plan_id=sd.get("trial_plan_id"),
            trial_index=sd.get("trial_index"), checkpoint_id=sd.get("checkpoint_id"),
            planner_config_id=sd.get("planner_config_id"), source=sd.get("source", "real"),
            initial_condition=InitialCondition.model_validate(sd.get("initial_condition") or {}),
            start_time_ns=sp["start"], end_time_ns=sp["end"], end_reason=sp["reason"], arms=arms,
            num_frames=max((frames.get((ep_id, r), 0) for r in roles), default=0), validity_flags=tuple(flags),
            created_at=_dt(sp["start"])))

    loads = []
    for e in events:
        if e["type"] == "policy_load":
            d = e["data"]
            loads.append(PolicyLoad(
                checkpoint_id=d["checkpoint_id"], norm_stats_id=d.get("norm_stats_id"),
                inference_config=d.get("inference_config") or {},
                action_spec=ActionSpec.model_validate_json(d["action_spec"]),
                action_spec_sha256=d["action_spec_sha256"], log_time_ns=e["log_time_ns"]))
    offsets = [e["data"]["offset_ns"] for e in events if e["type"] == "clock_sync" and "offset_ns" in e["data"]]
    last = max((i.last_log_time_ns for i in infos if i.topic != WRITE_TIMES and i.last_log_time_ns), default=None)
    ended = reader.ended_at_ns if reader.ended_at_ns is not None else last
    src = original or reader
    session = Session(
        workspace_id=ws, id=ses, station_id=meta.station_id, snapshot_id=meta.snapshot_id,
        snapshot_digest=meta.snapshot_digest, mode=meta.mode, operator_id=meta.operator_id,
        format_version=meta.format_version, rplat_version=meta.rplat_version,
        planner_adapter=meta.planner_adapter, planner_version=meta.planner_version,
        tool_server_version=meta.tool_server_version, policy_loads=tuple(loads), started_at_ns=meta.started_at_ns,
        ended_at_ns=ended, clock_correction_ns=(offsets[-1] - offsets[0]) if len(offsets) > 1 else 0,
        raw_log_key=raw_log_key, raw_sha256=raw_sha256, sealed=src.sealed,
        recovered_log_key=recovered_log_key, recovery_derivation_id=recovery.derivation.id if recovery else None,
        created_at=_dt(meta.started_at_ns))
    return Built(session, episodes, streams, ev_records, recovery)


def _label_key(r: Mapping[str, Any]) -> tuple:
    """A label row's identity, so one archived twice is kept once."""
    return tuple(r.get(k) for k in ("workspace_id", "session_id", "episode_id", "key", "value", "member_id", "time_ns"))


def _none(v: Any) -> Any:
    return None if v == "" else v


class Index:
    """The Parquet tables of one directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dropped_labels: list[dict[str, Any]] = []  # labels the last rebuild moved to ``label_dropped``

    # ---------------------------------------------------------------- tables

    def _path(self, table: str) -> Path:
        return self.root / f"{table}.parquet"

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with open(self.root / ".lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def locked(self) -> Any:
        """The index lock, for a check and a write outside the index that must not interleave with another run's
        (a station or task made on first use). Not re-entrant: nothing inside may take it again."""
        return self._locked()

    def rows(self, table: str) -> list[dict[str, Any]]:
        p = self._path(table)
        return pq.read_table(p, schema=_SCHEMAS[table]).to_pylist() if p.exists() else []

    def _stage(self, table: str, rows: Sequence[dict[str, Any]]) -> Path:
        tmp = self._path(table).with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(list(rows), schema=_SCHEMAS[table]), tmp, compression="zstd")
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        return tmp

    def _write(self, table: str, rows: Sequence[dict[str, Any]]) -> None:
        os.replace(self._stage(table, rows), self._path(table))

    def table(self, name: str) -> pa.Table:
        """One table as a pyarrow table, for queries."""
        p = self._path(name)
        return pq.read_table(p) if p.exists() else _SCHEMAS[name].empty_table()

    # ---------------------------------------------------------------- ingest

    def ingest(self, raw_path: str | Path, *, raw_log_key: str | None = None, meta: Any = None) -> Built:
        """Index one raw file. A file a crash left unsealed is recovered first (the original stays untouched),
        and the index lists the recovered copy, flagged. ``meta`` is an optional meta store that gets the
        recovery's derivation record."""
        built = self._prepare(Path(raw_path), raw_log_key)
        if built.recovery is not None and meta is not None:
            meta.put(built.recovery.derivation)
        self._replace([built])
        return built

    def _prepare(self, raw_path: Path, raw_log_key: str | None = None) -> Built:
        """Read one raw file into records. Writes the recovered copy of an unsealed file, never the index."""
        key = raw_log_key or f"sessions/{raw_path.name}"
        digest = sha256_file(raw_path)
        reader = SessionReader(raw_path)
        if reader.sealed:
            return build_records(reader, raw_log_key=key, raw_sha256=digest)
        recovery = recover_unsealed(raw_path)
        return build_records(SessionReader(recovery.path), raw_log_key=key, raw_sha256=digest, original=reader,
                             recovery=recovery, recovered_log_key=f"sessions/{recovered_path(raw_path).name}")

    @staticmethod
    def _rows(built: Built) -> dict[str, list[dict[str, Any]]]:
        ses = built.session
        rec = lambda r: r.model_dump_json()  # noqa: E731
        return {
            "session": [{"session_id": ses.id, "workspace_id": ses.workspace_id, "station_id": ses.station_id,
                         "mode": ses.mode, "started_at_ns": ses.started_at_ns, "ended_at_ns": ses.ended_at_ns,
                         "sealed": ses.sealed, "raw_log_key": ses.raw_log_key, "num_episodes": len(built.episodes),
                         "num_streams": len(built.streams), "record_json": rec(ses),
                         "recovered_sha256": built.recovery.derivation.params.get("recovered_sha256")
                         if built.recovery else None}],
            "episode": [{"episode_id": e.id, "session_id": ses.id, "workspace_id": ses.workspace_id,
                         "index": e.index, "task_id": e.task_id, "trial_plan_id": e.trial_plan_id,
                         "trial_index": e.trial_index, "checkpoint_id": e.checkpoint_id,
                         "planner_config_id": e.planner_config_id, "source": e.source,
                         "start_time_ns": e.start_time_ns, "end_time_ns": e.end_time_ns, "end_reason": e.end_reason,
                         "num_frames": e.num_frames, "complete": "incomplete" not in e.validity_flags,
                         "validity_flags": list(e.validity_flags), "record_json": rec(e)} for e in built.episodes],
            "stream": [{"stream_id": s.id, "session_id": ses.id, "workspace_id": ses.workspace_id, "topic": s.topic,
                        "schema_name": s.schema_name, "kind": s.kind, "role": s.role, "nominal_hz": s.nominal_hz,
                        "message_count": s.message_count, "first_log_time_ns": s.first_log_time_ns,
                        "last_log_time_ns": s.last_log_time_ns, "record_json": rec(s)} for s in built.streams],
            "event": [{"event_id": e.id, "session_id": ses.id, "workspace_id": ses.workspace_id,
                       "episode_id": e.episode_id, "topic": e.topic, "sequence": e.sequence, "type": e.type,
                       "log_time_ns": e.log_time_ns, "record_json": rec(e)} for e in built.events],
        }

    def _replace(self, builts: Sequence[Built], *, everything: bool = False) -> None:
        """Put the rows of ``builts`` in the four tables, replacing those sessions (or, with ``everything``, all
        rows). Every new table file is written and fsynced before any is renamed into place."""
        with self._locked():
            self._replace_locked(builts, everything=everything)

    def _replace_locked(self, builts: Sequence[Built], *, everything: bool = False,
                        before: Mapping[str, Sequence[dict[str, Any]]] | None = None,
                        after: Mapping[str, Sequence[dict[str, Any]]] | None = None) -> None:
        """``_replace`` for a caller that holds the lock. Every table is staged first; then ``before`` tables are
        renamed into place, then the four raw tables, then ``after`` tables. A rename that fails stops there, so a
        rebuild puts its archive of dropped labels in place before the raw tables and shrinks ``label`` last: a
        failure at any step loses no label row (at worst one is both archived and still live, and the next
        rebuild archives it again without a second copy)."""
        ids = {b.session.id for b in builts}
        new = [self._rows(b) for b in builts]
        staged: dict[str, Path] = {}
        for table, rows in (before or {}).items():
            staged[table] = self._stage(table, rows)
        for table in RAW_TABLES:
            keep = [] if everything else [r for r in self.rows(table) if r["session_id"] not in ids]
            staged[table] = self._stage(table, [*keep, *(r for n in new for r in n[table])])
        for table, rows in (after or {}).items():
            staged[table] = self._stage(table, rows)
        try:
            for table, tmp in staged.items():
                os.replace(tmp, self._path(table))
        finally:
            for tmp in staged.values():
                tmp.unlink(missing_ok=True)  # a staged file a failed rename left behind

    def rebuild(self, raw_dir: str | Path, *, meta: Any = None) -> list[str]:
        """Replace the four rebuilt tables with what every raw file in ``raw_dir`` gives. Labels are kept. Returns
        the session ids. A recovered copy (``*.recovered.mcap``) is never indexed on its own: its original is.

        All or nothing: every file is read first, and one that cannot be read fails the whole rebuild with
        ``RebuildError`` naming each bad file, leaving the old index exactly as it was.

        The whole rebuild, the reads included, holds the index lock: an ingest or a label that comes while it runs
        waits and lands after it, so nothing ingested in between is dropped. A label whose episode is not in the
        rebuilt tables is moved to the ``label_dropped`` table (with the reason), never left pointing at nothing;
        ``dropped_labels`` lists the ones this rebuild moved."""
        with self._locked():
            files = sorted(p for p in Path(raw_dir).glob("*.mcap") if not p.name.endswith(".recovered.mcap"))
            builts, bad = [], {}
            for p in files:
                try:
                    builts.append(self._prepare(p))
                except Exception as e:  # noqa: BLE001 - report every bad file, whatever is wrong with it
                    bad[p.name] = f"{type(e).__name__}: {e}"
            seen: dict[str, tuple[str, Built]] = {}
            unique = []
            for p, b in zip((f for f in files if f.name not in bad), builts):
                sid = b.session.id
                if sid in seen:
                    other, first = seen[sid]
                    if first.session.raw_sha256 != b.session.raw_sha256:
                        bad[p.name] = f"session {sid} is also in {other} with different bytes"
                        bad.setdefault(other, f"session {sid} is also in {p.name} with different bytes")
                    continue  # the same file twice: one session, as ingest would leave it
                seen[sid] = (p.name, b)
                unique.append(b)
            builts = unique
            if bad:
                raise RebuildError(bad)
            if meta is not None:
                for b in builts:
                    if b.recovery is not None:
                        meta.put(b.recovery.derivation)
            kept_eps = {e.id for b in builts for e in b.episodes}
            labels = self.rows("label")
            gone = [r for r in labels if r["episode_id"] not in kept_eps]
            before: dict[str, list[dict[str, Any]]] = {}
            after: dict[str, list[dict[str, Any]]] = {}
            if gone:
                now = time.time_ns()
                archived = self.rows("label_dropped")
                have = {_label_key(r) for r in archived}
                before["label_dropped"] = [*archived, *(
                    {**r, "dropped_ns": now, "reason": "rebuild: the episode is not in any raw file"}
                    for r in gone if _label_key(r) not in have)]
                after["label"] = [r for r in labels if r["episode_id"] in kept_eps]
            self._replace_locked(builts, everything=True, before=before, after=after)
            self.dropped_labels = gone
        return [b.session.id for b in builts]

    # ---------------------------------------------------------------- read

    def session(self, session_id: str) -> Session:
        for r in self.rows("session"):
            if r["session_id"] == session_id:
                return Session.model_validate_json(r["record_json"])
        raise KeyError(f"no session {session_id} in the index")

    def recovered_sha256(self, session_id: str) -> str | None:
        """The sha256 of a recovered session's recovered copy, the file its episodes were read from (the
        ``Session`` record holds only the original's hash). None for a session that was not recovered, or one
        indexed before this column existed."""
        for r in self.rows("session"):
            if r["session_id"] == session_id:
                return r.get("recovered_sha256")
        raise KeyError(f"no session {session_id} in the index")

    def sessions(self) -> list[Session]:
        return [Session.model_validate_json(r["record_json"]) for r in self.rows("session")]

    def streams(self, session_id: str) -> list[Stream]:
        return [Stream.model_validate_json(r["record_json"]) for r in self.rows("stream")
                if r["session_id"] == session_id]

    def events(self, session_id: str, *, episode_id: str | None = None, type: str | None = None) -> list[Event]:
        out = [Event.model_validate_json(r["record_json"]) for r in self.rows("event")
               if r["session_id"] == session_id and (episode_id is None or r["episode_id"] == episode_id)
               and (type is None or r["type"] == type)]
        return sorted(out, key=lambda e: (e.log_time_ns, e.topic == COMMITS, e.sequence))

    def episodes(self, session_id: str | None = None) -> list[Episode]:
        """Episodes with what people decided laid over what the file recorded."""
        labels = self.rows("label")
        out = [_decided(Episode.model_validate_json(r["record_json"]), labels) for r in self.rows("episode")
               if session_id is None or r["session_id"] == session_id]
        return sorted(out, key=lambda e: (e.session_id, e.index))

    def episode(self, episode_id: str) -> Episode:
        """One episode, read fresh, with what people decided laid over it."""
        for r in self.rows("episode"):
            if r["episode_id"] == episode_id:
                return _decided(Episode.model_validate_json(r["record_json"]), self.rows("label"))
        raise KeyError(f"no episode {episode_id} in the index")

    # ---------------------------------------------------------------- what people decide

    def add_label(self, episode_id: str, key: str, value: str, *, member_id: str | None = None,
                  time_ns: int | None = None, committed_only: bool = False) -> None:
        """Record a decision about an episode. Keys: outcome, failure_label, judge_id (the latest wins) and
        label, validity_flag, allowed_export (each adds). The raw file is never touched."""
        if key not in (*SINGLE_LABELS, *MULTI_LABELS):
            raise ValueError(f"unknown label key {key!r}, expected one of {[*SINGLE_LABELS, *MULTI_LABELS]}")
        if key == "outcome" and value not in OUTCOMES:
            raise ValueError(f"unknown outcome {value!r}, expected one of {sorted(OUTCOMES)}")
        if key == "validity_flag" and value not in VALIDITY_FLAGS:
            raise ValueError(f"unknown validity flag {value!r}, expected one of {sorted(VALIDITY_FLAGS)}")
        with self._locked():  # the episode is read under the lock that the write holds: a rebuild cannot slip between
            row = next((r for r in self.rows("episode") if r["episode_id"] == episode_id), None)
            if row is None:
                raise KeyError(f"no episode {episode_id} in the index")
            if committed_only:
                self._check_committed(row)
            new = {"workspace_id": row["workspace_id"], "session_id": row["session_id"], "episode_id": episode_id,
                   "key": key, "value": value, "member_id": member_id,
                   "time_ns": time.time_ns() if time_ns is None else time_ns}
            self._write("label", [*self.rows("label"), new])

    def _check_committed(self, row: Mapping[str, Any]) -> None:
        """Under the lock: the episode's recording is sealed and did not fail, and the episode has its commit."""
        ep, sid = row["episode_id"], row["session_id"]
        ses = next((r for r in self.rows("session") if r["session_id"] == sid), None)
        if ses is None or ses["sealed"] is not True:
            raise LabelRefused(f"episode {ep}: its recording is not sealed, so it is not labelled")
        events = [r for r in self.rows("event") if r["session_id"] == sid]
        if any(r["type"] == "record_failed" for r in events):
            raise LabelRefused(f"episode {ep}: its recording failed, so it is not labelled")
        if "incomplete" in (row["validity_flags"] or ()) or not any(
                r["type"] == "episode_commit" and r["episode_id"] == ep for r in events):
            raise LabelRefused(f"episode {ep}: it has no commit, so it is not labelled")

    def label_committed(self, episode_id: str, key: str, value: str, *, member_id: str | None = None) -> None:
        """``add_label`` for an episode that must be committed in a sealed, unfailed recording, checked and written
        in one locked step (``LabelRefused`` otherwise; ``KeyError`` for an unknown episode)."""
        self.add_label(episode_id, key, value, member_id=member_id, committed_only=True)

    def set_outcome(self, episode_id: str, outcome: str, *, member_id: str | None = None,
                    judge_id: str | None = None) -> None:
        self.add_label(episode_id, "outcome", outcome, member_id=member_id)
        if judge_id:
            self.add_label(episode_id, "judge_id", judge_id, member_id=member_id)


# ---------------------------------------------------------------- what `rplat session show` prints


def _decided(ep: Episode, labels: Sequence[dict[str, Any]]) -> Episode:
    """``ep`` with its label rows laid over it: the latest of each single label, every multi label added."""
    mine = sorted((x for x in labels if x["episode_id"] == ep.id), key=lambda x: x["time_ns"])
    update: dict[str, Any] = {}
    for key in SINGLE_LABELS:
        vals = [x["value"] for x in mine if x["key"] == key]
        if vals and key == "license":
            update["rights"] = ep.rights.model_copy(update={"license": vals[-1]})
        elif vals:
            update[key] = vals[-1]
    for key, field_ in (("label", "labels"), ("validity_flag", "validity_flags"), ("allowed_export", "allowed_exports")):
        vals = [x["value"] for x in mine if x["key"] == key]
        if vals:
            update[field_] = tuple(dict.fromkeys([*getattr(ep, field_), *vals]))
    return ep.model_copy(update=update) if update else ep


def describe(session: Session, streams: Iterable[Stream], episodes: Iterable[Episode]) -> dict[str, Any]:
    """The session, its streams with measured rates, and its episodes, as plain data."""
    streams, episodes = list(streams), list(episodes)

    def rate(s: Stream) -> float | None:
        if s.message_count > 1 and s.first_log_time_ns is not None and s.last_log_time_ns > s.first_log_time_ns:
            return (s.message_count - 1) / ((s.last_log_time_ns - s.first_log_time_ns) / 1e9)
        return None

    dur = (session.ended_at_ns - session.started_at_ns) / 1e9 if None not in (session.started_at_ns,
                                                                           session.ended_at_ns) else None
    return {
        "session_id": session.id, "workspace_id": session.workspace_id, "station_id": session.station_id,
        "mode": session.mode, "sealed": session.sealed, "started_at_ns": session.started_at_ns,
        "ended_at_ns": session.ended_at_ns, "duration_s": dur, "raw_log_key": session.raw_log_key,
        "recovered_log_key": session.recovered_log_key, "snapshot_id": session.snapshot_id,
        "format_version": session.format_version,
        "streams": [{"topic": s.topic, "schema": s.schema_name, "kind": s.kind, "messages": s.message_count,
                     "rate_hz": rate(s), "nominal_hz": s.nominal_hz} for s in streams],
        "episodes": [{"episode_id": e.id, "index": e.index, "outcome": e.outcome, "frames": e.num_frames,
                      "duration_s": (e.end_time_ns - e.start_time_ns) / 1e9 if e.end_time_ns else None,
                      "end_reason": e.end_reason, "arms": list(e.arms), "flags": list(e.validity_flags),
                      "labels": list(e.labels)} for e in episodes],
    }
