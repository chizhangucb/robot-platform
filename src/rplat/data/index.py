"""The Parquet index over raw sessions (ADR 0007).

Five tables under one directory: ``session``, ``episode``, ``stream``, ``event`` and ``label``. The first four are
rebuilt from the raw files alone and carry only what the file records, so ``rebuild`` can drop and recreate them
and give the same rows (event and stream ids are derived, ADR 0009). What people decide or correct after capture
(outcome, failure label, labels, validity flags, allowed exports) is never in raw: it lives in ``label`` rows, which
a rebuild leaves alone, and ``episodes()`` lays them over the rebuilt rows.

Each table row keeps a few columns to query by and ``record_json``, the whole schema record, so reading back is
lossless. A table is replaced as a whole file (write, fsync, rename), and a lock file keeps two writers apart.
"""
from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Iterable, Iterator, Sequence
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
    Rights,
    Session,
    Stream,
)
from rplat.schema.vocab import OUTCOMES, VALIDITY_FLAGS

TABLES = ("session", "episode", "stream", "event", "label")
RAW_TABLES = ("session", "episode", "stream", "event")  # rebuilt from the raw files
SINGLE_LABELS = ("outcome", "failure_label", "judge_id")  # the latest one wins
MULTI_LABELS = ("label", "validity_flag", "allowed_export")  # each one adds
RIGHTS_LABELS = ("license",)  # a person's decision about the licence (ADR 0015): the latest wins, a member is required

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
}


IMPORT_EVENT = "source_import"  # written by ``rplat.data.source_ingest``: where an imported session came from
LICENSE_UNKNOWN = "license_unknown"  # in ``Rights.restrictions``: no clear licence, so no export is ever allowed


UNCLEAR_LICENSES = frozenset({"", "unknown", "other", "none", "unlicensed", "n/a", "na", "null"})


def clean_license(value: object) -> str | None:
    """The licence as stated, or None when it is missing or not a licence (``other``, ``unknown``)."""
    if isinstance(value, str) and value.strip().lower() not in UNCLEAR_LICENSES:
        return value.strip()
    return None


LICENSE_CONFLICT = "license_conflict"  # in ``Rights.restrictions``: the sources named different licences
BASIS_CAPTURE = "station_capture"  # a carried claim whose origin was captured here: no licence is needed to carry it


def _csv(v: object) -> tuple[str, ...]:
    if isinstance(v, str):
        return tuple(x for x in v.split(",") if x)
    if isinstance(v, (list, tuple)):
        return tuple(x for x in v if isinstance(x, str) and x)
    return ()


def rights_claim(r: Rights, origin: str = "", revision: str = "") -> dict[str, str]:
    """``r`` as the claim a derived episode carries into the sessions that copy it (``SourceEpisode.rights``):
    the same licence, owner and restrictions, never a new licence. Data captured here (no licence, no restriction)
    is marked as such, so carrying it on does not read as an unknown licence."""
    captured = r.license is None and not r.restrictions and r.provenance == Rights().provenance
    out = {"license": r.license or (BASIS_CAPTURE if captured else "unknown"), "restrictions": ",".join(r.restrictions)}
    if r.owner:
        out["owner"] = r.owner
    if captured:
        out["basis"] = BASIS_CAPTURE  # the one case where "no licence" is not "unknown licence"
    if origin:
        out["origin"] = origin
    if revision:
        out["revision"] = revision
    return out


def claimed_rights(data: dict[str, Any], episode_id: str | None = None) -> Rights:
    """The rights a ``source_import`` event claims for the episodes of its session. The event is the immutable record of what the
    importer said (it stays in the raw file); this is what the index starts from, and a person's licence label
    (``Index.add_label(..., "license", ...)``) is laid over it later.

    The most restrictive claim wins, across the batch claim and every episode in the session (a session is the unit
    of separation, so its episodes share one answer; ``episode_id`` is kept for callers and does not change it).
    Every licence named must be clear, or the
    licence is unknown; two different clear licences are a conflict, which is unknown too (both stay in the raw
    record). A claim that names no licence at all is unknown. Only a claim carried from data captured here
    (``basis`` station_capture) may have no licence."""
    prov, owner = data.get("provenance"), data.get("owner")
    entries = [e.get("rights") if isinstance(e.get("rights"), dict) else {} for e in data.get("episodes", [])
               if isinstance(e, dict)]
    claims = [clean_license(data["license"])] if "license" in data else []
    captured = bool(entries)
    restrictions = list(_csv(data.get("restrictions")))
    for entry in entries:  # the session is the unit: every episode in it counts, the most restrictive claim wins
        restrictions += _csv(entry.get("restrictions"))
        if entry.get("basis") == BASIS_CAPTURE:
            continue
        captured = False
        claims.append(clean_license(entry.get("license")) if "license" in entry else None)
        owner = owner or (entry.get("owner") if isinstance(entry.get("owner"), str) else None)
    clear = {c for c in claims if c is not None}
    lic = next(iter(clear)) if claims and None not in claims and len(clear) == 1 else None
    if len(clear) > 1 and None not in claims:
        restrictions.append(LICENSE_CONFLICT)
    if lic is None and not (captured and not claims):
        restrictions.append(LICENSE_UNKNOWN)
    return Rights(provenance=prov if isinstance(prov, str) and prov else "import_unrecorded",
                  owner=owner if isinstance(owner, str) and owner else None, license=lic,
                  restrictions=tuple(dict.fromkeys(restrictions)))


def session_rights(events: Sequence[dict[str, Any]], episode_id: str | None = None) -> Rights:
    """The rights an episode starts with, from its session's raw ``source_import`` event. A session with no such
    event was captured here: the default. An import event that is unreadable or claims no clear licence gives unknown
    rights, which block every export until a person decides otherwise."""
    ev = next((e for e in events if e["type"] == IMPORT_EVENT), None)
    if ev is None:
        return Rights()
    return claimed_rights(ev["data"] if isinstance(ev.get("data"), dict) else {}, episode_id)


def exports_blocked(ep: Episode) -> bool:
    """True when the episode's licence is unknown or in conflict: no export is allowed until a person decides."""
    return LICENSE_UNKNOWN in ep.rights.restrictions


def _dt(ns: int) -> datetime:
    """A time derived from the file, never from the clock, so a rebuild gives the same record."""
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)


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
            rights=session_rights(events, ep_id), created_at=_dt(sp["start"])))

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


def _none(v: Any) -> Any:
    return None if v == "" else v


class Index:
    """The Parquet tables of one directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.incomplete_imports: dict[str, str] = {}  # session id -> why the last rebuild left it out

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

    def ingest_many(self, raw_paths: Sequence[str | Path], *, invalid: Iterable[str] = (), meta: Any = None) -> list[Built]:
        """Index several raw files in one step: every file is read first, then all rows (and the ``invalid``
        validity labels for the named episodes) are put in place together, so a failure or an interrupt leaves the
        index as it was. This is how an import is committed."""
        builts = [self._prepare(Path(p)) for p in raw_paths]
        bad = set(invalid) - {e.id for b in builts for e in b.episodes}
        if bad:
            raise KeyError(f"no such episodes among the files: {sorted(bad)}")
        if meta is not None:
            for b in builts:
                if b.recovery is not None:
                    meta.put(b.recovery.derivation)
        ids = {b.session.id for b in builts}
        new = [self._rows(b) for b in builts]
        flags = [{"workspace_id": e.workspace_id, "session_id": e.session_id, "episode_id": e.id,
                  "key": "validity_flag", "value": "invalid", "member_id": None, "time_ns": time.time_ns()}
                 for b in builts for e in b.episodes if e.id in set(invalid)]
        with self._locked():
            staged = {}
            for table in RAW_TABLES:
                keep = [r for r in self.rows(table) if r["session_id"] not in ids]
                staged[table] = self._stage(table, [*keep, *(r for n in new for r in n[table])])
            if flags:
                staged["label"] = self._stage("label", [*self.rows("label"), *flags])
            for table, tmp in staged.items():
                os.replace(tmp, self._path(table))
        return builts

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
        ids = {b.session.id for b in builts}
        new = [self._rows(b) for b in builts]
        with self._locked():
            staged = {}
            for table in RAW_TABLES:
                keep = [] if everything else [r for r in self.rows(table) if r["session_id"] not in ids]
                staged[table] = self._stage(table, [*keep, *(r for n in new for r in n[table])])
            for table, tmp in staged.items():
                os.replace(tmp, self._path(table))

    def rebuild(self, raw_dir: str | Path, *, meta: Any = None) -> list[str]:
        """Replace the four rebuilt tables with what every raw file in ``raw_dir`` gives. Labels are kept. Returns
        the session ids. A recovered copy (``*.recovered.mcap``) is never indexed on its own: its original is.

        All or nothing: every file is read first, and one that cannot be read fails the whole rebuild with
        ``RebuildError`` naming each bad file, leaving the old index exactly as it was."""
        files = sorted(p for p in Path(raw_dir).glob("*.mcap") if not p.name.endswith(".recovered.mcap"))
        builts, bad = [], {}
        for p in files:
            try:
                builts.append(self._prepare(p))
            except Exception as e:  # noqa: BLE001 - report every bad file, whatever is wrong with it
                bad[p.name] = f"{type(e).__name__}: {e}"
        seen: dict[str, tuple[str, Built]] = {}
        unique = []
        paths: dict[str, Path] = {}
        for p, b in zip((f for f in files if f.name not in bad), builts):
            sid = b.session.id
            if sid in seen:
                other, first = seen[sid]
                if first.session.raw_sha256 != b.session.raw_sha256:
                    bad[p.name] = f"session {sid} is also in {other} with different bytes"
                    bad.setdefault(other, f"session {sid} is also in {p.name} with different bytes")
                continue  # the same file twice: one session, as ingest would leave it
            seen[sid] = (p.name, b)
            paths[sid] = p
            unique.append(b)
        builts = unique
        if bad:
            raise RebuildError(bad)
        builts, self.incomplete_imports = _complete_imports(builts)
        flags = self._gate_imports(builts, paths)
        if meta is not None:
            for b in builts:
                if b.recovery is not None:
                    meta.put(b.recovery.derivation)
        self._replace(builts, everything=True)
        if flags:
            with self._locked():
                self._write("label", [*self.rows("label"), *flags])
        return [b.session.id for b in builts]

    def _gate_imports(self, builts: Sequence[Built], paths: dict[str, Path]) -> list[dict[str, Any]]:
        """Validity labels for the episodes of imported sessions that fail the integrity gate and are not yet
        flagged. An import flags them when it commits; this makes a rebuild give the same answer even when the
        import was killed before it could."""
        from rplat.data.gate import gate_session

        have = {(x["episode_id"], x["value"]) for x in self.rows("label") if x["key"] == "validity_flag"}
        out = []
        for b in builts:
            if not any(e.type == IMPORT_EVENT for e in b.events):
                continue
            report = gate_session(paths[b.session.id])
            out += [{"workspace_id": e.workspace_id, "session_id": e.session_id, "episode_id": e.id,
                     "key": "validity_flag", "value": "invalid", "member_id": None, "time_ns": time.time_ns()}
                    for e in b.episodes if report.failed_for(e.id) and (e.id, "invalid") not in have]
        return out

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
                  time_ns: int | None = None) -> None:
        """Record a decision about an episode. Keys: outcome, failure_label, judge_id (the latest wins) and
        label, validity_flag, allowed_export (each adds). ``license`` is a person's decision about the rights of an
        episode with no clear licence (needs ``member_id``; the latest one wins and clears ``license_unknown``): the
        raw file keeps what the import claimed, the index holds what was decided, who decided it and when
        (ADR 0015). The raw file is never touched."""
        if key not in (*SINGLE_LABELS, *MULTI_LABELS, *RIGHTS_LABELS):
            raise ValueError(f"unknown label key {key!r}, expected one of "
                             f"{[*SINGLE_LABELS, *MULTI_LABELS, *RIGHTS_LABELS]}")
        if key == "license":
            if clean_license(value) is None:
                raise ValueError(f"{value!r} is not a clear licence: a rights decision names one (not 'other' or "
                                 "'unknown')")
            if not member_id:
                raise ValueError("a rights decision records who made it: member_id is required")
        if key == "outcome" and value not in OUTCOMES:
            raise ValueError(f"unknown outcome {value!r}, expected one of {sorted(OUTCOMES)}")
        if key == "validity_flag" and value not in VALIDITY_FLAGS:
            raise ValueError(f"unknown validity flag {value!r}, expected one of {sorted(VALIDITY_FLAGS)}")
        row = next((r for r in self.rows("episode") if r["episode_id"] == episode_id), None)
        if row is None:
            raise KeyError(f"no episode {episode_id} in the index")
        if key == "allowed_export" and exports_blocked(_decided(Episode.model_validate_json(row["record_json"]),
                                                                self.rows("label"))):
            raise ValueError(f"episode {episode_id} has no clear licence (rights unknown): no export is allowed")
        new = {"workspace_id": row["workspace_id"], "session_id": row["session_id"], "episode_id": episode_id,
               "key": key, "value": value, "member_id": member_id,
               "time_ns": time.time_ns() if time_ns is None else time_ns}
        with self._locked():
            self._write("label", [*self.rows("label"), new])

    def set_outcome(self, episode_id: str, outcome: str, *, member_id: str | None = None,
                    judge_id: str | None = None) -> None:
        self.add_label(episode_id, "outcome", outcome, member_id=member_id)
        if judge_id:
            self.add_label(episode_id, "judge_id", judge_id, member_id=member_id)


def _complete_imports(builts: Sequence[Built]) -> tuple[list[Built], dict[str, str]]:
    """Drop the sessions of an import that did not finish. An import writes ``import_id`` and ``import_sessions``
    (how many sessions the whole import has) into each session's ``source_import`` event; fewer files than that
    means a crash or an interrupt left it half done, and none of its sessions is indexed. Returns the sessions
    kept and, for each one dropped, why."""
    marks: dict[str, tuple[int, list[Built]]] = {}
    for b in builts:
        ev = next((e for e in b.events if e.type == IMPORT_EVENT), None)
        d = dict(ev.data) if ev is not None else {}
        if isinstance(d.get("import_id"), str) and isinstance(d.get("import_sessions"), int):
            marks.setdefault(d["import_id"], (d["import_sessions"], []))[1].append(b)
    drop: dict[str, str] = {}
    for iid, (want, have) in marks.items():
        if len(have) != want:
            for b in have:
                drop[b.session.id] = f"import {iid} is incomplete: {len(have)} of {want} sessions found"
    return [b for b in builts if b.session.id not in drop], drop


# ---------------------------------------------------------------- what `rplat session show` prints


def _decided(ep: Episode, labels: Sequence[dict[str, Any]]) -> Episode:
    """``ep`` with its label rows laid over it: the latest of each single label, every multi label added."""
    mine = sorted((x for x in labels if x["episode_id"] == ep.id), key=lambda x: x["time_ns"])
    update: dict[str, Any] = {}
    for key in SINGLE_LABELS:
        vals = [x["value"] for x in mine if x["key"] == key]
        if vals:
            update[key] = vals[-1]
    for key, field_ in (("label", "labels"), ("validity_flag", "validity_flags"), ("allowed_export", "allowed_exports")):
        vals = [x["value"] for x in mine if x["key"] == key]
        if vals:
            update[field_] = tuple(dict.fromkeys([*getattr(ep, field_), *vals]))
    decided = [x["value"] for x in mine if x["key"] == "license" and clean_license(x["value"]) is not None
               and x.get("member_id")]
    if decided:  # a person named the licence: it replaces the claimed one, and its unknown/conflict marks go
        update["rights"] = ep.rights.model_copy(update={
            "license": decided[-1].strip(),
            "restrictions": tuple(r for r in ep.rights.restrictions if r not in (LICENSE_UNKNOWN, LICENSE_CONFLICT))})
    if exports_blocked(ep.model_copy(update=update) if update else ep):
        update["allowed_exports"] = ()  # whatever a label row says: unknown rights export nowhere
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
