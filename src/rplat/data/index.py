"""The Parquet index over raw sessions (ADR 0007).

Five tables under one directory: ``session``, ``episode``, ``stream``, ``event`` and ``label``. The first four are
rebuilt from the raw files alone and carry only what the file records, so ``rebuild`` can drop and recreate them
and give the same rows (event and stream ids are derived, ADR 0009). What people decide or correct after capture
(outcome, failure label, labels, validity flags, allowed exports) is never in raw: it lives in ``label`` rows, which
a rebuild leaves alone, and ``episodes()`` lays them over the rebuilt rows.

Each table row keeps a few columns to query by and ``record_json``, the whole schema record, so reading back is
lossless. The tables are published as generations: ``manifest.json`` names the file of each table, a change writes
new files under new names and switches the manifest with one rename, so a reader sees one generation or the next,
never a mix, and a crash at any point leaves the last one whole (rows and their labels go in together). A lock file
keeps two writers apart: a label's checks and its write are one locked step, and a rebuild reads and switches under
the lock. A label whose episode a rebuild no longer finds is moved to a sixth table, ``label_dropped``, in the same
generation, never deleted or left orphaned.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from rplat.data.import_journal import fsync_dir
from rplat.data.rights import UNCLEAR_LICENSES as UNCLEAR_LICENSES  # CHI-1030: one definition, in rights
from rplat.data.rights import has_restriction, is_restriction, normal_restriction, unknown_word
from rplat.data.rights import clean_license as clean_license
from rplat.data.session import (
    COMMITS,
    WRITE_TIMES,
    Recovery,
    SessionError,
    SessionReader,
    control_topic,
    episode_spans,
    gap_overlaps,
    recover_unsealed,
    recovered_path,
    FileState,
    check_unchanged,
    sha256_and_state,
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
SINGLE_LABELS = ("outcome", "failure_label", "judge_id", "license")  # the latest one wins; license is Rights.license
MULTI_LABELS = ("label", "validity_flag", "allowed_export")  # each one adds
LABEL_DROPPED = "label_dropped"  # labels a rebuild took out because their episode is gone: kept, never deleted
_ALL_TABLES = (*TABLES, LABEL_DROPPED)
#: A recorded withdrawal of export permission for one format (its value): never a delete, the grant row stays. Per
#: format the latest of ``allowed_export`` and this wins; at the same time the withdrawal wins (CHI-1017).
EXPORT_WITHDRAWN = "allowed_export_withdrawn"
MANIFEST = "manifest.json"  # names the file of each table in the current generation
#: the manifest's ``format``. A manifest naming any other is refused by name, never read (CHI-993): a build that
#: cannot read an index must say so, as builds before generations could not (ADR 0016, "The index format is one-way").
MANIFEST_FORMAT = 1
_TABLE_FILE = re.compile(r"^(session|episode|stream|event|label|label_dropped)(-[0-9a-f]+)?\.parquet$")
_READ_TRIES = 50  # a read that keeps meeting a switch starts again, this many times at most
RIGHTS_LABELS = ("license",)  # a person's decision about the licence (ADR 0016): the latest wins, a member is required
# The folder ``rplat twin generate`` writes its drafts in (next to the publish folder, never inside it). An index row
# never names a file in it. Which files are generated is read from the file itself (``generate_journal.MARKER``).
STAGING_DIR_NAME = "twin-generate-staging"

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
    LABEL_DROPPED: pa.schema([("workspace_id", _S), ("session_id", _S), ("episode_id", _S), ("key", _S),
                              ("value", _S), ("member_id", _S), ("time_ns", _I), ("dropped_ns", _I),
                              ("reason", _S)]),
}


IMPORT_EVENT = "source_import"  # written by ``rplat.data.source_ingest``: where an imported session came from
LICENSE_UNKNOWN = "license_unknown"  # in ``Rights.restrictions``: no clear licence, so no export is ever allowed


# ``UNCLEAR_LICENSES`` and ``clean_license`` live in ``rplat.data.rights`` (CHI-1030: one definition of an unclear
# licence); they are imported above and stay readable from here for the callers that import them from the index.


LICENSE_CONFLICT = "license_conflict"  # in ``Rights.restrictions``: the sources named different licences
BASIS_CAPTURE = "station_capture"  # a carried claim whose origin was captured here: no licence is needed to carry it


def _csv(v: object) -> tuple[tuple[str, ...], bool]:
    """(the restrictions a claim names, in the form rplat writes them (``normal_restriction``), whether any part of
    it is not a restriction name). Nothing unreadable is dropped: it is kept as text and makes the licence unknown.
    An empty part is left out, as before; one of spaces or invisible characters only is kept as stated.

    A list is read as that list. So is a string holding a JSON list of strings, the form ``rights_claim`` carries a
    list in (a claim's values are strings): each restriction comes back whole, ``no_export:lerobot,rlds`` one
    restriction. Any other string is a comma list, split on every comma; a piece that names a format with no
    ``no_export`` in it (``rlds`` from ``no_export:lerobot,rlds``) is unreadable, and the export reads it as
    forbidding every format (``rights._forbids_export``)."""
    if v is None:
        return (), False
    if isinstance(v, str):
        listed = _json_list(v)
        if listed is not None:
            return _csv(listed)
        return tuple(normal_restriction(x) or x for x in v.split(",") if x), False
    if isinstance(v, (list, tuple)):
        return (tuple((normal_restriction(x) or x) if isinstance(x, str) else repr(x) for x in v if x != ""),
                any(not isinstance(x, str) for x in v))
    return (repr(v),), True


def _json_list(v: str) -> list[str] | None:
    """The list of strings ``v`` holds as JSON (``["no_export:lerobot,rlds"]``), or None when it holds no such list."""
    if not v.lstrip().startswith("["):
        return None
    try:
        got = json.loads(v)
    except ValueError:
        return None
    return got if isinstance(got, list) and all(isinstance(x, str) for x in got) else None


def rights_claim(r: Rights, origin: str = "", revision: str = "") -> dict[str, str]:
    """``r`` as the claim a derived episode carries into the sessions that copy it (``SourceEpisode.rights``):
    the same licence, owner and restrictions, never a new licence. Data captured here (no licence, no restriction)
    is marked as such, so carrying it on does not read as an unknown licence. The restrictions go as a JSON list of
    strings (a claim's values are strings, ``SourceEpisode``), each one whole, so ``claimed_rights`` reads back
    exactly the restrictions ``r`` has, a comma inside one included; none is ``""``."""
    captured = r.license is None and not r.restrictions and r.provenance == Rights().provenance
    out = {"license": r.license or (BASIS_CAPTURE if captured else "unknown"),
           "restrictions": json.dumps(list(r.restrictions), ensure_ascii=False) if r.restrictions else ""}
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
    listed = data.get("episodes", [])
    odd = not isinstance(listed, list) or any(not isinstance(e, dict) for e in listed)  # unreadable: unknown
    entries = [e.get("rights") if isinstance(e.get("rights"), dict) else {} for e in
               (listed if isinstance(listed, list) else []) if isinstance(e, dict)]
    claims = [clean_license(data["license"])] if "license" in data else []
    captured = bool(entries) and not odd
    batch, bad = _csv(data.get("restrictions"))
    restrictions, odd = list(batch), odd or bad
    for entry in entries:  # the session is the unit: every episode in it counts, the most restrictive claim wins
        more, bad = _csv(entry.get("restrictions"))
        restrictions, odd = restrictions + list(more), odd or bad
        if entry.get("basis") == BASIS_CAPTURE:
            continue
        captured = False
        claims.append(clean_license(entry.get("license")) if "license" in entry else None)
        owner = owner or (entry.get("owner") if isinstance(entry.get("owner"), str) else None)
    clear = {c for c in claims if c is not None}
    lic = next(iter(clear)) if claims and None not in claims and len(clear) == 1 else None
    if len(clear) > 1 and None not in claims:
        restrictions.append(LICENSE_CONFLICT)
    if odd:
        lic = None
    if lic is None and (odd or not (captured and not claims)):  # captured data may name no licence, never an unreadable part
        restrictions.append(LICENSE_UNKNOWN)
    return Rights(provenance=prov if isinstance(prov, str) and prov else "import_unrecorded",
                  owner=owner if isinstance(owner, str) and owner else None, license=lic,
                  restrictions=tuple(dict.fromkeys(restrictions)))


def session_rights(events: Sequence[dict[str, Any]], episode_id: str | None = None) -> Rights:
    """The rights an episode starts with, from its session's raw ``source_import`` event. A session with no such
    event was captured here: the default. An import event that is unreadable or claims no clear licence gives unknown
    rights, which block every export until a person decides otherwise."""
    ev = next((e for e in events if e["type"] == IMPORT_EVENT), None)
    generated = [e.get("episode_id") for e in events if e["type"] == "episode_start"
                 and isinstance(e.get("data"), dict) and e["data"].get("source") == "generated"]
    if generated:  # never the capture default, never an import claim: each generated episode states its own
        raise SessionError(f"session holds generated episodes {generated}: their rights are each episode's own "
                           "sim:twin record, never the station_capture default or an import claim")
    if ev is None:
        return Rights()
    return claimed_rights(ev["data"] if isinstance(ev.get("data"), dict) else {}, episode_id)


def exports_blocked(ep: Episode) -> bool:
    """True when the episode's licence is unknown or in conflict: no export is allowed until a person decides."""
    return has_restriction(ep, LICENSE_UNKNOWN)


def _dt(ns: int) -> datetime:
    """A time derived from the file, never from the clock, so a rebuild gives the same record."""
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)


class LabelRefused(ValueError):
    """A label that cannot be attached: the recording is unsealed, failed, or the episode is not committed."""


class IndexCorrupt(SessionError):
    """The index manifest cannot be read. Nothing is guessed: fix or rebuild the index."""


class IndexBusy(TimeoutError):
    """The index lock was not free within the wait asked for (``Index.locked(timeout_s=...)``): another process or
    thread holds it. Nothing was done under it."""


#: the longest pause between two tries of a lock wait with a deadline: a stop signal's handler runs on the main
#: thread between tries (the stop signals are blocked there while a scope is open), so a stopped run leaves the
#: wait within about this
LOCK_POLL_MAX_S = 0.002


def _refuse_staging_pointer(key: str) -> None:
    """An index row names the published file. It never names the generator's staging directory."""
    if STAGING_DIR_NAME in Path(key).parts:
        raise SessionError(f"raw_log_key {key} points into the staging folder; an index row never does")


_RIGHTS = ("provenance", "license", "owner", "consent")


def _stated_text(value: Any, what: str, episode_id: str) -> str:
    """A rights value a raw file states: text that is not blank and not a word of ``rights.UNKNOWN`` in any spelling
    (``unknown_word``: ``UNKNOWN``, ``Un specified``, a wide or look-alike ``unknown``), the same key the export reads
    with. Whether a licence is clear is the export's (``rights``)."""
    if not isinstance(value, str) or not value.strip() or unknown_word(value):
        raise SessionError(f"episode {episode_id}: {what} must be non-blank text that is not unknown, unspecified "
                           f"or undecided in any spelling, got {value!r}")
    return value.strip()


def _episode_source(sd: Mapping[str, Any], episode_id: str) -> str:
    """The episode's source. A missing key stays ``real`` (files written before sources were recorded). A blank
    or unknown word is refused, never read as real."""
    from rplat.schema.vocab import EPISODE_SOURCES

    if "source" not in sd or sd.get("source") is None:
        return "real"
    source = sd.get("source")
    if not isinstance(source, str) or not source.strip() or source.strip() not in EPISODE_SOURCES:
        raise SessionError(f"episode {episode_id}: source must be one of {sorted(EPISODE_SOURCES)}, got {source!r}")
    return source.strip()


def _restrictions(sd: Mapping[str, Any], episode_id: str) -> tuple[str, ...]:
    restr = sd.get("restrictions")
    if not isinstance(restr, (list, tuple)) or not all(isinstance(x, str) and x.strip() for x in restr):
        raise SessionError(f"episode {episode_id}: restrictions must be a list of non-blank strings, got {restr!r}")
    # the form rplat writes (CHI-1030); one made only of invisible characters is kept as stated, never dropped
    return tuple(dict.fromkeys(normal_restriction(x) or x for x in restr))


def _episode_rights(sd: Mapping[str, Any], source: str, mode: str, episode_id: str,
                    events: Sequence[dict[str, Any]] = ()) -> Rights:
    """Rights of one episode. Generated episodes must be a sim session and must name a sim provenance (the twin, the
    scene and the generator) in their ``episode_start`` record. An episode that states no rights keys takes its
    session's (``session_rights``: the import claim, or the station_capture default). A rights key that is present and
    blank is refused, and so is an episode that states rights in a session that also carries an import claim (two
    answers, none chosen)."""
    stated = [k for k in (*_RIGHTS, "restrictions") if k in sd]
    imported = any(e["type"] == IMPORT_EVENT for e in events)
    if stated and imported:
        raise SessionError(f"episode {episode_id} states its own rights in an imported session: refusing to pick "
                           "between the episode and the import claim")
    if source == "generated":
        if mode != "sim":
            raise SessionError(f"episode {episode_id}: generated episodes are sim data, session mode is {mode!r}")
        missing = [k for k in _RIGHTS if k not in sd]
        if missing:
            raise SessionError(f"episode {episode_id}: generated data is missing {missing}; provenance must name "
                               "the sim twin, the scene and the generator")
        prov = _stated_text(sd.get("provenance"), "provenance", episode_id)
        if not prov.startswith("sim:twin:") or ":scene:" not in prov or ":generator:" not in prov:
            raise SessionError(f"episode {episode_id}: generated provenance must name the sim twin, the scene and "
                               f"the generator, got {prov!r}")
        return Rights(provenance=prov, license=_stated_text(sd.get("license"), "license", episode_id),
                      owner=_stated_text(sd.get("owner"), "owner", episode_id),
                      consent=_stated_text(sd.get("consent"), "consent", episode_id),
                      restrictions=_restrictions(sd, episode_id) if "restrictions" in sd else ())
    if not stated:
        return session_rights(events, episode_id)
    kw: dict[str, Any] = {key: _stated_text(sd.get(key), key, episode_id) for key in _RIGHTS if key in sd}
    if "restrictions" in sd:
        kw["restrictions"] = _restrictions(sd, episode_id)
    return Rights(**kw)


class RebuildError(SessionError):
    """A rebuild found raw files it could not index, or (``check_listed``) it would unlist indexed sessions. The index
    was left as it was. ``bad`` maps file to reason, ``missing`` maps an indexed session it would unlist to why."""

    def __init__(self, bad: dict[str, str], missing: dict[str, str] | None = None):
        self.bad = bad
        self.missing = dict(missing or {})
        parts = []
        if bad:
            parts.append("raw files it cannot index: " + "; ".join(f"{k} ({v})" for k, v in bad.items()))
        if self.missing:
            parts.append("indexed sessions it would unlist: " + "; ".join(f"{k} ({v})"
                                                                         for k, v in self.missing.items()))
        super().__init__("rebuild refused, the index is unchanged; " + "; ".join(parts))


@dataclass
class Built:
    """What one raw file gives: the schema records of its session."""

    session: Session
    episodes: list[Episode]
    streams: list[Stream]
    events: list[Event]
    recovery: Recovery | None = None
    generate_run: str | None = None  # the run id a ``twin generate`` marker inside the file names
    read_as: FileState | None = None  # the state of the file whose bytes were hashed and parsed (``_prepare``)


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
    copied = recovery is None and reader.recovery_record is not None  # the file says it is a recovered copy
    gaps = reader.recovery_gaps  # log times its recovery left out (messages with no channel record)
    episodes = []
    for index, (ep_id, sp) in enumerate(sorted(spans.items(), key=lambda kv: kv[1]["start"])):
        sd = sp["start_data"]
        commit = sp["commit"]
        flags = []
        if commit is None or gap_overlaps(sp, gaps):  # or a recovery left out part of it
            flags.append("incomplete")
        if recovered:
            flags.append("recovered")
        if sp["late"]:  # strict (schema vocab): a sample from inside the episode really arrived after its commit
            flags.append("late_sample_dropped")
        if copied and "recovered" not in flags:  # a recovered copy read on its own (its original is not here)
            flags.append("recovered")
        arms = tuple(r for r in roles if frames.get((ep_id, r)))
        source = _episode_source(sd, ep_id)
        episodes.append(Episode(
            workspace_id=ws, id=ep_id, session_id=ses, station_id=meta.station_id, index=index,
            task_id=sd.get("task_id"), task_version=sd.get("task_version"), trial_plan_id=sd.get("trial_plan_id"),
            trial_index=sd.get("trial_index"), checkpoint_id=sd.get("checkpoint_id"),
            planner_config_id=sd.get("planner_config_id"), source=source,
            initial_condition=InitialCondition.model_validate(sd.get("initial_condition") or {}),
            start_time_ns=sp["start"], end_time_ns=sp["end"], end_reason=sp["reason"], arms=arms,
            num_frames=max((frames.get((ep_id, r), 0) for r in roles), default=0), validity_flags=tuple(flags),
            rights=_episode_rights(sd, source, meta.mode, ep_id, events), created_at=_dt(sp["start"])))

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


def _label_key(r: dict[str, Any]) -> tuple:
    """A label row's identity, so one archived twice is kept once."""
    return tuple(r.get(k) for k in ("workspace_id", "session_id", "episode_id", "key", "value", "member_id", "time_ns"))


def _none(v: Any) -> Any:
    return None if v == "" else v


def _lock_wait(timeout_s: Any) -> float | None:
    """A lock wait as given: None, or a positive number of seconds. Anything else is refused by name."""
    if timeout_s is not None and (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                                  or not 0 < timeout_s < 1e6):
        raise ValueError(f"timeout_s must be a positive number of seconds, got {timeout_s!r}")
    return timeout_s


def _flock_within(f: Any, timeout_s: float, path: Path) -> None:
    """Take ``flock(LOCK_EX)`` on ``f`` within ``timeout_s``, else raise ``IndexBusy``. Tries without blocking and
    sleeps between tries (at most ``LOCK_POLL_MAX_S``): a blocking ``flock`` is one C call that a stop signal does
    not cut short on a main thread with the stop signals blocked (``rplat.stop_signals``), so a stopped run would
    wait for whoever holds the lock."""
    deadline = time.monotonic() + timeout_s
    pause = 0.0002
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pass
        left = deadline - time.monotonic()
        if left <= 0:
            raise IndexBusy(f"{path}: the index lock was not free within {timeout_s:g} s (another process or thread "
                            "holds it)")
        time.sleep(min(pause, left))
        pause = min(pause * 2, LOCK_POLL_MAX_S)


class Index:
    """The Parquet tables of one directory."""

    def __init__(self, root: str | Path, *, lock_timeout_s: float | None = None):
        self.root = Path(root)
        #: the most every lock this object takes waits (``IndexBusy`` past it), opening included; None: no limit
        self.lock_timeout_s = _lock_wait(lock_timeout_s)
        self.root.mkdir(parents=True, exist_ok=True)
        self.incomplete_imports: dict[str, str] = {}  # session id -> why the last rebuild left it out
        self.swept: list[str] = []  # what the last rebuild swept or rolled forward, one line per import
        self.dropped_labels: list[dict[str, Any]] = []  # labels the last rebuild moved to ``label_dropped``
        self.left_unsealed: dict[str, str] = {}  # file name -> why the last rebuild left it out (``recover_unsealed``)
        self.switched = False  # whether the last rebuild switched a new generation in (False: nothing changed)
        self.reread: dict[str, str] = {}  # listed file -> why the last rebuild read it again (``check_listed``)
        self.unlisted_why: dict[str, str] = {}  # listed session -> why its file is not the one indexed (``check_listed``)
        self._held = threading.local()  # (pid, depth): how deep this thread holds the writer lock through this object
        self.finished: list[str] = []  # what opening this index finished of generate runs that stopped
        self.finish_generates()

    def finish_generates(self, meta: Any = None) -> list[str]:
        """Finish every ``twin generate`` run that stopped before it was done (``generate_journal``). With no meta
        store its files go and its journal stays for the derivation, which the next open with one removes."""
        from rplat.data.generate_journal import finish_all, run_ids

        if not run_ids(self.root):
            return []
        with self._locked():
            return finish_all(self, meta, lines=self.finished)

    # ---------------------------------------------------------------- tables

    def _manifest(self) -> dict[str, str]:
        """Table -> file name of the current generation. An index written before generations has no manifest:
        its ``<table>.parquet`` files are the current generation."""
        try:
            doc = json.loads((self.root / MANIFEST).read_bytes())
        except FileNotFoundError:
            return {t: f"{t}.parquet" for t in _ALL_TABLES if (self.root / f"{t}.parquet").exists()}
        except (OSError, ValueError) as e:
            raise IndexCorrupt(f"{self.root / MANIFEST} cannot be read ({type(e).__name__})") from None
        fmt = doc.get("format") if isinstance(doc, dict) else None
        if type(fmt) is not int or fmt != MANIFEST_FORMAT:
            raise IndexCorrupt(f"{self.root / MANIFEST} is index format {fmt!r}, and this build reads only format "
                               f"{MANIFEST_FORMAT}: an index written by another build is never read as empty or "
                               "partial; use the build that wrote it, or restore a backup (ADR 0016, CHI-993)")
        tables = doc.get("tables") if isinstance(doc, dict) else None
        if not (isinstance(tables, dict) and set(tables) <= set(_ALL_TABLES)
                and all(isinstance(v, str) and _TABLE_FILE.match(v) for v in tables.values())):
            raise IndexCorrupt(f"{self.root / MANIFEST} is not an index manifest")
        return dict(tables)

    def generation(self) -> bytes:
        """What changes whenever any table changes, cheap to read: the manifest as written (every commit names a new
        generation in it). An index written before generations has none: each table file's name, size and change
        time. A reader that kept rows compares it to tell whether they are still the current ones (``RightsRead``)."""
        try:
            return (self.root / MANIFEST).read_bytes()
        except FileNotFoundError:
            pass
        parts = []
        for t in _ALL_TABLES:
            try:
                st = (self.root / f"{t}.parquet").stat()
            except FileNotFoundError:
                continue
            parts.append((t, st.st_size, st.st_mtime_ns, st.st_ino))
        return repr(parts).encode()

    def born_ns(self) -> int | None:
        """When this index's first generation was written (carried by every later one, and restarted by a rebuild
        that unlists published sessions), None while it has none or was written before it was recorded. An import
        whose journal went pending after this time was published, if ever, by a switch this index still lists
        (ADR 0016)."""
        try:
            doc = json.loads((self.root / MANIFEST).read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            raise IndexCorrupt(f"{self.root / MANIFEST} cannot be read ({type(e).__name__})") from None
        born = doc.get("born_ns") if isinstance(doc, dict) else None
        return born if type(born) is int and born > 0 else None

    def table_path(self, table: str) -> Path | None:
        """The file that holds ``table`` in the current generation, None while it has no rows yet."""
        name = self._manifest().get(table)
        return self.root / name if name else None

    def _path(self, table: str) -> Path:
        """The current file of ``table`` (where it would go, while it has none)."""
        return self.table_path(table) or self.root / f"{table}.parquet"

    def _depth(self) -> int:
        """How deep this thread of this process holds the writer lock. A depth a forked child inherited belongs to
        its parent's process, so it reads 0 there: the child takes the lock itself."""
        owner = getattr(self._held, "owner", None)
        return owner[1] if owner is not None and owner[0] == os.getpid() else 0

    @contextmanager
    def _locked(self, timeout_s: float | None = None) -> Iterator[None]:
        """The writer lock. Reentrant within this object, so a step that already holds it can call one that takes it.
        ``timeout_s``: wait at most this long for it, else raise ``IndexBusy`` (None: this object's
        ``lock_timeout_s``, None by default: wait as long as it takes)."""
        timeout_s = self.lock_timeout_s if timeout_s is None else timeout_s
        depth = self._depth()
        if depth:
            self._held.owner = (os.getpid(), depth + 1)
            try:
                yield
            finally:
                self._held.owner = (os.getpid(), depth)
            return
        with open(self.root / ".lock", "a") as f:
            if timeout_s is None:
                fcntl.flock(f, fcntl.LOCK_EX)
            else:
                _flock_within(f, timeout_s, self.root / ".lock")
            self._held.owner = (os.getpid(), 1)
            try:
                yield
            finally:
                self._held.owner = None
                fcntl.flock(f, fcntl.LOCK_UN)

    def locked(self, timeout_s: float | None = None) -> Any:
        """The index lock, for a check and a write outside the index that must not interleave with another run's
        (a station or task made on first use). ``timeout_s``: wait at most this long, else ``IndexBusy``; the wait
        polls (never one blocking call), so a stop signal ends it within ``LOCK_POLL_MAX_S``."""
        return self._locked(_lock_wait(timeout_s))

    def snapshot(self, tables: Sequence[str] = TABLES) -> dict[str, list[dict[str, Any]]]:
        """The rows of ``tables``, all from one generation: never one table from before a switch and one after."""
        for _ in range(_READ_TRIES):
            man = self._manifest()
            try:
                return {t: (pq.read_table(self.root / man[t], schema=_SCHEMAS[t]).to_pylist() if t in man else [])
                        for t in tables}
            except FileNotFoundError:
                continue  # a writer switched and removed the old files meanwhile: read the new generation
        raise IndexCorrupt(f"{self.root}: the index kept changing while it was read; try again")

    def rows(self, table: str) -> list[dict[str, Any]]:
        return self.snapshot((table,))[table]

    def table(self, name: str) -> pa.Table:
        """One table as a pyarrow table, for queries."""
        for _ in range(_READ_TRIES):
            path = self.table_path(name)
            if path is None:
                return _SCHEMAS[name].empty_table()
            try:
                return pq.read_table(path)
            except FileNotFoundError:
                continue
        raise IndexCorrupt(f"{self.root}: the index kept changing while it was read; try again")

    def _commit(self, changes: dict[str, Sequence[dict[str, Any]]], *, reborn: bool = False) -> None:
        """Publish a new generation: the tables in ``changes`` replaced, the rest as they are. Each new table goes in
        a file of its own name and is fsynced; then one rename of the manifest switches every table at once (the
        commit point). Files no generation names any more are removed after. The caller holds the lock. ``reborn``
        restarts the index's birth (``born_ns``): the new generation unlists sessions an earlier one published."""
        if not self._depth():
            raise RuntimeError("an index commit needs the writer lock")
        man = self._manifest()
        born = (None if reborn else self.born_ns()) or time.time_ns()  # no birth yet (new, older format): born now
        gen = f"{time.time_ns():x}{secrets.token_hex(4)}"
        for table, rows in changes.items():
            name = f"{table}-{gen}.parquet"
            path = self.root / name
            pq.write_table(pa.Table.from_pylist(list(rows), schema=_SCHEMAS[table]), path, compression="zstd")
            with open(path, "rb") as f:
                os.fsync(f.fileno())
            man[table] = name
        tmp = self.root / f"{MANIFEST}.tmp"
        with open(tmp, "wb") as f:
            f.write(json.dumps({"format": MANIFEST_FORMAT, "generation": gen, "tables": man, "born_ns": born},
                               sort_keys=True).encode())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.root / MANIFEST)  # the commit point: readers see the old generation or this one
        fsync_dir(self.root)
        self._collect(man)

    def _collect(self, man: dict[str, str]) -> None:
        """Remove files no generation names. Runs after the switch, so it never fails the commit: a file it cannot
        remove now is removed by a later commit."""
        keep = set(man.values())
        for p in self.root.iterdir():
            if (_TABLE_FILE.match(p.name) and p.name not in keep) or p.name.endswith(".parquet.tmp"):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    continue

    def _write(self, table: str, rows: Sequence[dict[str, Any]]) -> None:
        with self._locked():
            self._commit({table: rows})

    # ---------------------------------------------------------------- ingest

    def ingest(self, raw_path: str | Path, *, raw_log_key: str | None = None, meta: Any = None) -> Built:
        """Index one raw file. A file a crash left unsealed is recovered first (the original stays untouched),
        and the index lists the recovered copy, flagged. ``meta`` is an optional meta store that gets the
        recovery's derivation record. ``raw_log_key`` is the published path: a key inside the staging directory
        is refused."""
        if raw_log_key is not None:
            _refuse_staging_pointer(raw_log_key)
        built = self._prepare(Path(raw_path), raw_log_key)
        if built.recovery is not None and meta is not None:
            meta.put(built.recovery.derivation)
        self.publish([built])
        return built

    def ingest_many(self, raw_paths: Sequence[str | Path], *, invalid: Iterable[str] = (), meta: Any = None) -> list[Built]:
        """Index several raw files in one generation: every file is read first, then all rows and the ``invalid``
        validity labels for the named episodes are switched in together, so a failure or an interrupt at any point
        leaves the index as it was."""
        builts = [self._prepare(Path(p)) for p in raw_paths]
        if meta is not None:
            for b in builts:
                if b.recovery is not None:
                    meta.put(b.recovery.derivation)
        self.publish(builts, invalid=invalid)
        return builts

    def publish(self, builts: Sequence[Built], *, invalid: Iterable[str] = (),
                check: Any = None, own_run: str | None = None) -> None:
        """Put the rows of ``builts`` (replacing those sessions) and an ``invalid`` validity label for each episode
        named in ``invalid`` in one new generation. ``check`` runs under the lock right before the switch; an
        exception from it switches nothing. A session written by a ``twin generate`` run that has not finished is
        published only by that run (``own_run``)."""
        from rplat.data.generate_journal import has_journal

        invalid = set(invalid)
        bad = invalid - {e.id for b in builts for e in b.episodes}
        if bad:
            raise KeyError(f"no such episodes among the files: {sorted(bad)}")
        for b in builts:
            if b.session.raw_log_key:
                _refuse_staging_pointer(b.session.raw_log_key)
        ids = {b.session.id for b in builts}
        new = [self._rows(b) for b in builts]
        with self._locked():
            for b in builts:
                if b.generate_run and b.generate_run != own_run and has_journal(self.root, b.generate_run):
                    raise SessionError(f"session {b.session.id} was written by generate run {b.generate_run}, which "
                                       "has not finished: only that run publishes it")
            if check is not None:
                check()
            cur = self.snapshot()
            changes: dict[str, list[dict[str, Any]]] = {
                t: [*(r for r in cur[t] if r["session_id"] not in ids), *(r for n in new for r in n[t])]
                for t in RAW_TABLES}
            have = {(x["episode_id"], x["value"]) for x in cur["label"] if x["key"] == "validity_flag"}
            flags = [_invalid_row(e) for b in builts for e in b.episodes
                     if e.id in invalid and (e.id, "invalid") not in have]
            if flags:
                changes["label"] = [*cur["label"], *flags]
            self._commit(changes)

    def _prepare(self, raw_path: Path, raw_log_key: str | None = None) -> Built:
        """Read one raw file into records. Writes the recovered copy of an unsealed file, never the index."""
        from rplat.data.generate_journal import MARKER

        key = raw_log_key or f"sessions/{raw_path.name}"
        digest, state = sha256_and_state(raw_path)  # one handle; the parse below is checked to be of these bytes
        reader = SessionReader(raw_path)
        mark = reader.metadata_record(MARKER)
        run = mark.get("run_id") if mark else None
        if mark is not None and (not run or mark.get("session_id") != reader.meta.session_id):
            raise SessionError(f"{raw_path.name}: its generate marker does not name this session's run")
        if reader.sealed:
            built = build_records(reader, raw_log_key=key, raw_sha256=digest)
        else:
            recovery = recover_unsealed(raw_path)
            built = build_records(SessionReader(recovery.path), raw_log_key=key, raw_sha256=digest, original=reader,
                                  recovery=recovery, recovered_log_key=f"sessions/{recovered_path(raw_path).name}")
        built.generate_run = run
        check_unchanged(raw_path, state)
        built.read_as = state
        return built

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

    def rebuild(self, raw_dir: str | Path, *, meta: Any = None, recover_unsealed: bool = True,
                check_listed: bool = False, unlist_missing: bool = False) -> list[str]:
        """Replace the four rebuilt tables with what every raw file in ``raw_dir`` gives. Labels are kept. Returns
        the session ids. No file is chosen or skipped by its name (``_read_raw``): a recovered copy is known by the
        recovery record inside it and is reached through its original when that is here. A ``twin generate`` run
        that stopped is finished first (``generate_journal``); the sessions of one still running are left to it.

        All or nothing: every file is read first, and one that cannot be read fails the whole rebuild with
        ``RebuildError`` naming each bad file, leaving the old index exactly as it was.

        The whole rebuild, the reads included, holds the index lock: an ingest or a label that comes while it runs
        waits and lands after it. A label whose episode is not in the rebuilt tables is moved to ``label_dropped``
        (with the reason) in the same generation, never left pointing at nothing; ``dropped_labels`` lists the ones
        this rebuild moved.

        Imports (ADR 0016). Only a committed import is indexed: its index switch landed (its sessions are in the
        current index) or its raw journal says committed, and every session it names is there with the bytes it
        committed. Its failing episodes get their ``invalid`` labels in the same generation as the episodes. An
        import that is not committed is never indexed; once nothing runs it any more, it is swept after the switch
        (``swept`` has a line for each). Why each session was left out is in ``incomplete_imports``.

        Unsealed files (CHI-988). A run that is still recording has an unsealed file that no index lists, exactly like
        one a crash left, and nothing on disk tells them apart. With ``recover_unsealed=False`` (``rplat index
        rebuild``, which may run next to a collect) such a file is left as it is: not read, not recovered, not
        indexed, named in ``left_unsealed``; so is one that cannot be read and that no index lists (a run that has
        just created it). An unsealed file the index already lists was recovered before, and is read as ever.

        Listed files (``check_listed``, what ``rplat index rebuild`` uses). A file name says where a session was,
        not what is there now, so every file the index lists is checked against its row by identity before anything
        is read, recovered, swept or switched (``_check_listed``): the session id inside it and its sha256. A listed
        session whose file is gone or now holds another session would be unlisted, so the rebuild is refused naming
        it unless ``unlist_missing`` (then the file at its name is an unlisted file like any other). A listed file that
        cannot be read refuses. One whose bytes changed, or that is unsealed and was never recovered, refuses unless
        ``recover_unsealed`` (then it is read again, named in ``reread``). Whatever else would leave a listed session
        out refuses too, before the sweep. A refusal raises ``RebuildError`` and changes nothing.

        A rebuild that would switch in exactly the rows the index holds switches nothing (``switched`` is False), so
        a second rebuild in a row changes nothing."""
        from rplat.data.import_journal import sweep

        raw = Path(raw_dir)
        with self._locked():  # an import publishing meanwhile waits: what is published cannot move under the decision
            self.finish_generates(meta)  # a generate run that stopped is finished before anything is read
            self.incomplete_imports = {}
            self.left_unsealed = {}
            self.reread = {}
            self.unlisted_why = {}
            self.switched = False
            expect: dict[str, tuple[str, str]] = {}
            if check_listed:  # before any read that writes (a recovered copy): a refusal changes nothing
                ok, expect = self._check_listed(raw, recover_unsealed=recover_unsealed, unlist_missing=unlist_missing)
                listed = None if recover_unsealed else ok
            else:
                listed = None if recover_unsealed else {Path(r["raw_log_key"] or "").name for r in self.rows("session")}
            pairs, bad = self._read_raw(raw, listed, expect)
            seen: dict[str, tuple[str, Built]] = {}
            unique = []
            paths: dict[str, Path] = {}
            for p, b in pairs:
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
            if bad:
                raise RebuildError(bad)
            published = {r["session_id"] for r in self.rows("session")}
            unique, in_flight = self._settled_generates(unique, published)
            builts, self.incomplete_imports, leftovers = _committed_imports(unique, raw, published)
            self.incomplete_imports.update(in_flight)
            if check_listed and not unlist_missing:  # whatever the reason, a listed session is never dropped unasked
                lost = published - {b.session.id for b in builts}
                if lost:
                    raise RebuildError({}, missing={sid: self.incomplete_imports.get(sid)
                                                    or "no raw file in the folder gives it" for sid in sorted(lost)})
            flags = self._gate_imports(builts, paths)  # gated before the sweep, so a refusal below changes nothing
            moved: dict[str, str] = {}
            for b in builts:  # what is switched in and gated was parsed from the very bytes hashed: still there
                try:
                    check_unchanged(paths[b.session.id], b.read_as)
                except SessionError as e:
                    moved[paths[b.session.id].name] = str(e)
            if moved:
                raise RebuildError(moved)
            # before the switch, against the index as it is: a published import whose journal lags is rolled forward
            # while this generation still lists it, and only what is proven never published is deleted. A Ctrl-C
            # waits for the sweep (``ctrl_c_held`` inside it), then is raised.
            self.swept = []
            sweep(raw, self, extra_files=leftovers, lines=self.swept)
            if meta is not None:
                for b in builts:
                    if b.recovery is not None:
                        meta.put(b.recovery.derivation)
            changes: dict[str, list[dict[str, Any]]] = {t: [] for t in RAW_TABLES}
            for b in builts:
                for t, rows in self._rows(b).items():
                    changes[t] += rows
            labels = [*self.rows("label"), *flags]
            kept_eps = {e.id for b in builts for e in b.episodes}
            gone = [r for r in labels if r["episode_id"] not in kept_eps]
            if gone:  # never left pointing at nothing, never deleted: archived in the same generation
                now = time.time_ns()
                archived = self.rows(LABEL_DROPPED)
                have = {_label_key(r) for r in archived}
                changes[LABEL_DROPPED] = [*archived, *(
                    {**r, "dropped_ns": now, "reason": "rebuild: the episode is not in any raw file"}
                    for r in gone if _label_key(r) not in have)]
                labels = [r for r in labels if r["episode_id"] in kept_eps]
            if flags or gone:
                changes["label"] = labels
            # a generation that unlists published sessions (another folder, a lost file) ends what this index can
            # vouch for: an import whose journal went pending before now may have been one of them
            unlisted = published - {b.session.id for b in builts}
            # no birth yet (a new index): the first generation is written, so the index vouches from now on
            if unlisted or self.born_ns() is None or any(rows != self.rows(t) for t, rows in changes.items()):
                self._commit(changes, reborn=bool(unlisted))  # episodes and their invalid labels switch in together
                self.switched = True
            self.dropped_labels = gone
        return [b.session.id for b in builts]

    def _check_listed(self, raw: Path, *, recover_unsealed: bool, unlist_missing: bool
                      ) -> tuple[set[str], dict[str, tuple[str, str]]]:
        """Check every file the index lists against its row, by identity, reading only (no recovered copy). Returns
        the names that hold their listed session (to be read as listed) and, for each one whose bytes are the ones
        indexed, (session id, sha256) for ``_read_raw`` to check again on the bytes it parses. Raises
        ``RebuildError`` naming each file and session it refuses (see ``rebuild``)."""
        bad: dict[str, str] = {}
        missing: dict[str, str] = {}
        ok: set[str] = set()
        expect: dict[str, tuple[str, str]] = {}
        for r in self.rows("session"):
            sid, key = r["session_id"], r["raw_log_key"] or ""
            p = _in_folder(raw, key)
            if p is None:
                missing[sid] = f"its raw file {key or '(none recorded)'} is not in {raw}"
                continue
            try:
                want = json.loads(r["record_json"]).get("raw_sha256")
                digest, st = sha256_and_state(p)
                reader = SessionReader(p)
                got, sealed = reader.meta.session_id, reader.sealed
                check_unchanged(p, st)
            except Exception as e:  # noqa: BLE001 - whatever is wrong with it, it is not the file indexed
                bad[p.name] = f"session {sid} is indexed from it, and it cannot be read ({type(e).__name__}: {e})"
                continue
            if got != sid:
                missing[sid] = (f"its raw file {key} now holds session {got}, not {sid}: another file took its name, "
                                "so it is not the file indexed")
                continue
            if digest != want:
                why = f"its bytes changed since it was indexed (sha256 {digest[:12]}, indexed {str(want)[:12]})"
            elif not sealed and r.get("recovered_sha256") is None:
                why = "it is unsealed and was never recovered"
            else:
                ok.add(p.name)
                expect[p.name] = (sid, digest)
                continue
            if recover_unsealed:
                ok.add(p.name)
                self.reread[p.name] = f"session {sid}: {why}; read again (--recover-unsealed)"
            else:
                bad[p.name] = (f"session {sid} is indexed from it, and {why}: not recovered or indexed again "
                               "(--recover-unsealed reads it again once nothing writes it)")
        if bad or (missing and not unlist_missing):
            raise RebuildError(bad, missing={} if unlist_missing else missing)
        self.unlisted_why = missing
        return ok, expect

    def _read_raw(self, raw: Path, listed: set[str] | None = None, expect: Mapping[str, tuple[str, str]] | None = None
                  ) -> tuple[list[tuple[Path, Built]], dict[str, str]]:
        """Every ``*.mcap`` file of ``raw`` read into records, and each file that cannot be read with why. What a file
        is comes from its own content, never its name: a recovered copy (it records ``rplat.recovery``) is reached
        through its original when the original is here with the bytes the copy names, and is indexed on its own,
        flagged ``recovered``, when it is not. Every other sealed session is indexed whatever it is called.

        ``listed`` (the file names the current index lists) leaves out each unsealed or unreadable file it does not
        name, and the recovered copies of those sessions, into ``left_unsealed``; None reads them all. ``expect``
        (``_check_listed``) maps a listed file to the session and sha256 it was checked to hold: a file whose parsed
        bytes are not those any more is refused."""
        files = sorted(p for p in raw.glob("*.mcap") if p.is_file())
        copies: list[tuple[Path, dict[str, str]]] = []
        pairs: list[tuple[Path, Built]] = []
        bad: dict[str, str] = {}
        left: set[str] = set()  # sessions of unsealed files left out: their copies are left out too
        expect = expect or {}

        def checked(p: Path, b: Built) -> Built:
            want = expect.get(p.name)
            if want is not None and (b.session.id, b.session.raw_sha256) != want:
                raise SessionError(f"it changed while the rebuild read it: it holds session {b.session.id}, sha256 "
                                   f"{str(b.session.raw_sha256)[:12]}, not the listed session {want[0]}")
            return b

        for p in files:
            try:
                reader = SessionReader(p)
                rec = reader.recovery_record
                if rec is not None:
                    copies.append((p, rec))
                    continue
                if listed is not None and p.name not in listed and not reader.sealed:
                    left.add(reader.meta.session_id)
                    self.left_unsealed[p.name] = ("unsealed and no index lists it: a run may still be writing it, or a "
                                                  "crash left it; left as it is (an index rebuild with "
                                                  "--recover-unsealed recovers it once no run is writing)")
                    continue
                pairs.append((p, checked(p, self._prepare(p))))
            except Exception as e:  # noqa: BLE001 - report every bad file, whatever is wrong with it
                if listed is not None and p.name not in listed:
                    self.left_unsealed[p.name] = (f"cannot be read ({type(e).__name__}: {e}) and no index lists it: "
                                                  "a run may have just created it; left as it is")
                    continue
                bad[p.name] = f"{type(e).__name__}: {e}"
        originals = {(b.session.id, b.session.raw_sha256) for _, b in pairs}
        for p, rec in copies:
            if (rec.get("session_id"), rec.get("source_sha256")) in originals:
                continue  # its original is here: the original's row lists this copy
            if rec.get("session_id") in left:
                self.left_unsealed[p.name] = "the recovered copy of an unsealed file left out above: left as it is"
                continue
            try:
                pairs.append((p, checked(p, self._prepare(p))))
            except Exception as e:  # noqa: BLE001
                bad[p.name] = f"{type(e).__name__}: {e}"
        return sorted(pairs, key=lambda x: x[0].name), bad

    def _settled_generates(self, builts: list[Built], published: set[str]) -> tuple[list[Built], dict[str, str]]:
        """Leave out the sessions of a ``twin generate`` run that is still running and has not switched yet (its
        own switch publishes them). A run that stopped was finished before the scan; one whose journal is still here
        (unreadable, or waiting for the meta store) cannot be decided, so the rebuild is refused naming it."""
        from rplat.data.generate_journal import has_journal, in_flight

        keep, left = [], {}
        bad: dict[str, str] = {}
        for b in builts:
            run = b.generate_run
            if run is None or not has_journal(self.root, run) or b.session.id in published:
                keep.append(b)
            elif in_flight(self.root, run):
                left[b.session.id] = f"generate run {run} is still running and has not published this session"
            else:
                bad[Path(b.session.raw_log_key or b.session.id).name] = (
                    f"generate run {run} stopped and is not finished (see Index.finished): not indexed")
        if bad:
            raise RebuildError(bad)
        return keep, left

    def _gate_imports(self, builts: Sequence[Built], paths: dict[str, Path]) -> list[dict[str, Any]]:
        """Validity labels for the episodes of imported sessions that fail the integrity gate and are not yet
        flagged. An import flags them in its commit; this gives a rebuild of a lost index the same answer."""
        from rplat.data.gate import gate_session

        have = {(x["episode_id"], x["value"]) for x in self.rows("label") if x["key"] == "validity_flag"}
        out = []
        for b in builts:
            if not any(e.type == IMPORT_EVENT for e in b.events):
                continue
            report = gate_session(paths[b.session.id])
            out += [_invalid_row(e) for e in b.episodes if report.failed_for(e.id) and (e.id, "invalid") not in have]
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
        snap = self.snapshot(("episode", "label"))  # one generation: an episode never without its labels
        out = [_decided(Episode.model_validate_json(r["record_json"]), snap["label"]) for r in snap["episode"]
               if session_id is None or r["session_id"] == session_id]
        return sorted(out, key=lambda e: (e.session_id, e.index))

    def episode(self, episode_id: str) -> Episode:
        """One episode, read fresh, with what people decided laid over it."""
        snap = self.snapshot(("episode", "label"))
        for r in snap["episode"]:
            if r["episode_id"] == episode_id:
                return _decided(Episode.model_validate_json(r["record_json"]), snap["label"])
        raise KeyError(f"no episode {episode_id} in the index")

    # ---------------------------------------------------------------- what people decide

    def add_label(self, episode_id: str, key: str, value: str, *, member_id: str | None = None,
                  time_ns: int | None = None, meta: Any = None, committed_only: bool = False) -> None:
        """Record a decision about an episode. Keys: outcome, failure_label, judge_id (the latest wins) and
        label, validity_flag, allowed_export (each adds). ``license`` is a person's decision about the rights of an
        episode with no clear licence: the latest one wins and clears ``license_unknown``. It needs ``member_id``, a
        live person member of the episode's workspace whose roles grant ``rights:decide``, checked in ``meta`` (the
        workspace member and role store, A13). With no ``member_id`` the system picks the decider: the local owner
        of a plain local home, for an episode in its local workspace only, with no login state at all
        (``rplat.api.local_owner``); anything else is refused by name. A ``member_id`` naming a local owner is
        refused: only the system picks it (``rights_decider``). The raw file keeps what the import claimed,
        the index holds what was decided, who decided it and when (ADR 0016). The raw file is never touched.
        ``allowed_export`` is an export grant, so it is ``decide_export``'s, with every check of it (R2, CHI-1122):
        the decider picked and checked as for a licence (``meta`` the store, ``value`` a format of
        ``rplat.data.export.FORMATS``), the export's own rights checks, its ``export_decided`` record. It never
        writes a row of its own.
        ``committed_only`` refuses (``LabelRefused``) an episode that is not committed in a sealed, unfailed
        recording, checked under the same lock as the write."""
        if key not in (*SINGLE_LABELS, *MULTI_LABELS, *RIGHTS_LABELS):  # a withdrawal goes through decide_export
            raise ValueError(f"unknown label key {key!r}, expected one of "
                             f"{[*SINGLE_LABELS, *MULTI_LABELS, *RIGHTS_LABELS]}")
        if key == "allowed_export":  # a grant: the checked path, never a row past it (R2, CHI-1122, CHI-1028)
            with self._locked():
                if committed_only:
                    row = next((r for r in self.rows("episode") if r["episode_id"] == episode_id), None)
                    if row is None:
                        raise KeyError(f"no episode {episode_id} in the index")
                    self._check_committed(row)
                self.decide_export([episode_id], value, allow=True, member_id=member_id, meta=meta, time_ns=time_ns)
            return
        if key == "license" and clean_license(value) is None:
            raise RightsRefused(f"{value!r} is not a clear licence: a rights decision names one (not 'other' or "
                                "'unknown')")
        if key == "outcome" and value not in OUTCOMES:
            raise ValueError(f"unknown outcome {value!r}, expected one of {sorted(OUTCOMES)}")
        if key == "validity_flag" and value not in VALIDITY_FLAGS:
            raise ValueError(f"unknown validity flag {value!r}, expected one of {sorted(VALIDITY_FLAGS)}")
        with self._locked():  # check and write in one step: no switch lands between them
            snap = self.snapshot(("episode", "label"))
            row = next((r for r in snap["episode"] if r["episode_id"] == episode_id), None)
            if row is None:
                raise KeyError(f"no episode {episode_id} in the index")
            if committed_only:
                self._check_committed(row)
            t = time.time_ns() if time_ns is None else time_ns
            if key == "license":
                member_id, meta = rights_decider(self.root, row["workspace_id"], member_id, meta)
                # the decision is recorded in the member store too, before the row: a reader trusts a licence row
                # only with this record behind it (a row written past this check has none)
                meta.put(license_decision_event(row["workspace_id"], episode_id, value, member_id, t))
            new = {"workspace_id": row["workspace_id"], "session_id": row["session_id"], "episode_id": episode_id,
                   "key": key, "value": value, "member_id": member_id, "time_ns": t}
            self._commit({"label": [*snap["label"], new]})

    def _check_committed(self, row: dict[str, Any]) -> None:
        """Under the lock: the episode's recording is sealed and did not fail, and the episode has its commit."""
        if not self._depth():
            raise RuntimeError("the commit check needs the writer lock")
        ep, sid = row["episode_id"], row["session_id"]
        snap = self.snapshot(("session", "event"))
        ses = next((r for r in snap["session"] if r["session_id"] == sid), None)
        if ses is None or ses["sealed"] is not True:
            raise LabelRefused(f"episode {ep}: its recording is not sealed, so it is not labelled")
        events = [r for r in snap["event"] if r["session_id"] == sid]
        if any(r["type"] == "record_failed" for r in events):
            raise LabelRefused(f"episode {ep}: its recording failed, so it is not labelled")
        if "incomplete" in (row["validity_flags"] or ()) or not any(
                r["type"] == "episode_commit" and r["episode_id"] == ep for r in events):
            raise LabelRefused(f"episode {ep}: it has no commit, so it is not labelled")

    def label_committed(self, episode_id: str, key: str, value: str, *, member_id: str | None = None) -> None:
        """``add_label`` for an episode that must be committed in a sealed, unfailed recording, checked and written
        in one locked step (``LabelRefused`` otherwise; ``KeyError`` for an unknown episode)."""
        self.add_label(episode_id, key, value, member_id=member_id, committed_only=True)

    def license_row(self, episode_id: str) -> dict[str, Any] | None:
        """The ``license`` label row that decides an episode's licence (``latest_license_row``), None when none."""
        return latest_license_row(self.rows("label"), episode_id)

    def decide_export(self, episode_ids: Sequence[str], fmt: str, *, allow: bool, member_id: str | None = None,
                      meta: Any = None, time_ns: int | None = None,
                      session_ids: Sequence[str] = ()) -> tuple[str, list[str]]:
        """Grant (``allow`` True) or withdraw (False) permission to export ``fmt`` for every episode in
        ``episode_ids`` and every episode of ``session_ids``, all or nothing, and return ``(deciding member id,
        episode ids decided)``. Sessions are expanded under the index writer lock, with every other check, so an
        episode that joins a session meanwhile is never left out. The decider is picked and checked as for a
        licence (``rights_decider``, ADR 0016): a named member must be a live person holding ``rights:decide`` in each episode's
        workspace; with none named the system picks the local owner of a plain local home, in its local workspace
        only. A grant is refused when the export would refuse the episode's rights: the export's own checks on the
        same copies, ``rplat.data.rights.export_problem`` (every copy of the episode and of each source an export reads:
        the index copy, and the meta store copy a revision holds; a missing or unknown licence, a licence with no recorded decision behind it, a
        ``license_unknown`` mark, a ``no_export`` or ``no_export:<fmt>`` restriction), or when an
        ``export_decided`` record of it does not check out.

        The decision is the latest for each episode and format: with no ``time_ns`` its time is the clock, or one
        past the latest export row of those episodes (for a grant, also past the latest withdrawal record in the
        meta store) when the clock is behind it; an explicit ``time_ns`` that is not later is refused. Each
        decision is recorded in the meta store (an ``export_decided`` event, written once: the same decision run
        again finds it and goes on) before its label row, and the rows land in one commit. A grant record with no
        row allows nothing. A withdrawal record refuses the export even with no row, whatever index the export
        reads (``recorded_export_decisions``). A withdrawal is a row of its own (``EXPORT_WITHDRAWN``): the grant
        stays as history and nothing is deleted. ``rplat data allow-export`` is this call."""
        from rplat.data.export import FORMATS
        from rplat.schema import Event

        if not isinstance(allow, bool):
            raise TypeError(f"allow must be True or False, not {allow!r}")
        if fmt not in FORMATS:
            raise ValueError(f"unknown export format {fmt!r}, expected one of {list(FORMATS)}")
        named = [*episode_ids, *session_ids]
        if not named or not all(isinstance(i, str) and i for i in named):
            raise ValueError(f"episode ids {list(episode_ids)!r}, session ids {list(session_ids)!r}: name at least "
                             "one, none blank")
        with self._locked():  # check and write in one step: no switch lands between them
            snap = self.snapshot(("episode", "label"))
            rows = {r["episode_id"]: r for r in snap["episode"]}
            missing = [i for i in episode_ids if i not in rows]
            missing += [s for s in session_ids if not any(r["session_id"] == s for r in snap["episode"])]
            if missing:
                raise KeyError(f"no episode or session {', '.join(missing)} in the index: nothing was recorded")
            want = set(session_ids)
            ids = list(dict.fromkeys([*episode_ids, *(r["episode_id"] for r in snap["episode"]
                                                      if r["session_id"] in want)]))
            who: dict[str, str] = {}
            for ws in sorted({rows[i]["workspace_id"] for i in ids}):
                who[ws], meta = rights_decider(self.root, ws, member_id, meta)
            if allow:  # the export's own rights checks on the copies it reads (index and meta store), read now
                from rplat.data.revision import Datasets
                from rplat.data.rights import RightsRead, export_problem, revision_copies

                ds = Datasets(meta=meta, index=self)
                read = RightsRead(ds)  # one read of the stores for every episode of this grant (CHI-1008)
                held = revision_copies(ds, read)  # a meta copy no revision holds (a capture's) no export reads
                # the export of a revision walks up from the episode it holds: from a derived copy (trim_idle, a
                # split piece) to the captured one. So the grant checks every held copy derived from a granted
                # episode too, up the same chain, not only the granted episode and its sources (CHI-1067)
                below = {i: sorted(h for h in held if h != i and _root_or_none(read, h) == i) for i in ids}
                blocked = [why for i in ids for e in (i, *below[i]) if (why := export_problem(ds, e, fmt, held, read))]
                if blocked:
                    from rplat.data.rights import REVISE_FIX

                    how = ("; a workspace admin decides a licence with rplat data license"  # not after a revise fix
                           if any("licen" in why and REVISE_FIX not in why for why in blocked) else "")
                    raise RightsRefused(f"no {fmt} export can be allowed: " + "; ".join(blocked)
                                        + f"{how}; nothing was recorded")
            recorded = {i: recorded_export_decisions(meta, i) for i in ids}
            if allow:
                bad = [b for i in ids for b in recorded[i][1]]
                if bad:
                    raise RightsRefused(f"export decision record {', '.join(bad)} in the meta store does not check "
                                        "out: the export refuses its episode, so no grant would stand; "
                                        f"{bad_record_fix(bad)}; nothing was recorded")
            # a withdrawal record counts even with no row: a grant must come after it to stand
            withdrawals = {i: [r for r in recorded[i][0] if r["key"] == EXPORT_WITHDRAWN] if allow else []
                           for i in ids}
            latest = max([*(r["time_ns"] for r in snap["label"] if r["episode_id"] in set(ids)
                            and r["key"] in ("allowed_export", EXPORT_WITHDRAWN)),
                          *(r["time_ns"] for i in ids for r in withdrawals[i])], default=None)
            if time_ns is None:
                t = time.time_ns() if latest is None else max(time.time_ns(), latest + 1)
            elif latest is not None and time_ns <= latest:
                raise ValueError(f"time {time_ns} is not later than the latest export decision of these episodes "
                                 f"({latest}): it would not be the one that stands; nothing was recorded")
            else:
                t = time_ns
            key = "allowed_export" if allow else EXPORT_WITHDRAWN
            new = [{"workspace_id": rows[i]["workspace_id"], "session_id": rows[i]["session_id"], "episode_id": i,
                    "key": key, "value": fmt, "member_id": who[rows[i]["workspace_id"]], "time_ns": t} for i in ids]
            labels = [*snap["label"], *new]
            wrong = [i for i in ids if (fmt in _decided(Episode.model_validate_json(rows[i]["record_json"]),
                                                        labels).allowed_exports
                                        and fmt not in _withdrawn_formats(sorted(
                                            [*(r for r in labels if r["episode_id"] == i), *withdrawals[i]],
                                            key=lambda r: r["time_ns"]))) != allow]
            if wrong:  # pragma: no cover - the checks above leave none; never report a decision that did not stand
                raise RuntimeError(f"episode {', '.join(wrong)}: the {fmt} decision would not stand; nothing recorded")
            # every record is checked before any is written: a clash on a later episode must not leave the earlier
            # ones recorded, since a withdrawal record refuses the export with no row behind it (R2)
            evs = [export_decision_event(r["workspace_id"], r["episode_id"], fmt, allow, r["member_id"], t)
                   for r in new]
            haves = [meta.try_get(Event, ev.id) for ev in evs]
            for ev, have in zip(evs, haves, strict=True):
                if have is not None and (have.type, have.workspace_id, dict(have.data)) != (
                        ev.type, ev.workspace_id, dict(ev.data)):
                    raise ValueError(f"event {ev.id} already holds another decision: nothing was recorded")
            for ev, have in zip(evs, haves, strict=True):
                if have is None:
                    meta.put(ev)
            self._commit({"label": labels})
        return who[rows[ids[-1]]["workspace_id"]], ids

    def withdrawn_formats(self, episode_id: str) -> set[str]:
        """The formats whose latest export row for ``episode_id`` is a withdrawal, read from the label table alone,
        so it holds even when the episode's own row is gone (a rebuild keeps labels)."""
        return _withdrawn_formats(sorted((r for r in self.rows("label") if r["episode_id"] == episode_id),
                                         key=lambda r: r["time_ns"]))

    def export_history(self, episode_ids: Iterable[str]) -> list[dict[str, Any]]:
        """Every export grant and withdrawal recorded for ``episode_ids``, oldest first: episode, format, action
        (allowed or withdrawn), member (None for a row written with no member) and time."""
        want = set(episode_ids)
        rows = sorted((r for r in self.rows("label") if r["episode_id"] in want
                       and r["key"] in ("allowed_export", EXPORT_WITHDRAWN)), key=lambda r: r["time_ns"])
        return [{"episode_id": r["episode_id"], "format": r["value"],
                 "action": "allowed" if r["key"] == "allowed_export" else "withdrawn", "member_id": r["member_id"],
                 "time_ns": r["time_ns"]} for r in rows]

    def set_outcome(self, episode_id: str, outcome: str, *, member_id: str | None = None,
                    judge_id: str | None = None) -> None:
        self.add_label(episode_id, "outcome", outcome, member_id=member_id)
        if judge_id:
            self.add_label(episode_id, "judge_id", judge_id, member_id=member_id)


def _root_or_none(read: Any, episode_id: str) -> str | None:
    """The captured episode ``episode_id`` traces back to through ``read`` (``RightsRead.root_of``), or None when it
    cannot be traced (the grant's own check of that copy names why)."""
    try:
        return read.root_of(episode_id)
    except (KeyError, ValueError):
        return None


LICENSE_DECIDED = "license_decided"  # meta store event: a licence decision add_label checked (ADR 0016)


def license_decision_event(workspace_id: str, episode_id: str, value: str, member_id: str, time_ns: int) -> Any:
    """The meta store's record of one licence decision. Its id is derived from what it records, so a reader finds it
    from the label row alone, and a row with no such record (written past ``add_label``) is no decision."""
    from rplat.schema import Event
    from rplat.schema.ids import derived_id

    return Event(id=derived_id("ev", LICENSE_DECIDED, episode_id, value, member_id, str(time_ns)),
                 workspace_id=workspace_id, type=LICENSE_DECIDED, episode_id=episode_id,
                 data={"episode_id": episode_id, "license": value, "member_id": member_id, "time_ns": time_ns})


def license_row_recorded(meta: Any, workspace_id: str, row: dict[str, Any]) -> bool:
    """Whether the meta store holds the decision ``row`` (a ``license`` label row) says was made."""
    if meta is None or not row.get("member_id") or not isinstance(row.get("value"), str):
        return False
    want = license_decision_event(workspace_id, row["episode_id"], row["value"], row["member_id"], row["time_ns"])
    from rplat.schema import Event

    got = meta.try_get(Event, want.id)
    return got is not None and got.type == LICENSE_DECIDED and dict(got.data) == dict(want.data)


EXPORT_DECIDED = "export_decided"  # meta store event: an export grant or withdrawal decide_export checked (CHI-1017)


def export_decision_event(workspace_id: str, episode_id: str, fmt: str, allow: bool, member_id: str,
                          time_ns: int) -> Any:
    """The meta store's record of one export grant or withdrawal, its id derived from what it records."""
    from rplat.schema import Event
    from rplat.schema.ids import derived_id

    action = "allowed" if allow else "withdrawn"
    return Event(id=derived_id("ev", EXPORT_DECIDED, episode_id, fmt, action, member_id, str(time_ns)),
                 workspace_id=workspace_id, type=EXPORT_DECIDED, episode_id=episode_id,
                 data={"episode_id": episode_id, "format": fmt, "action": action, "member_id": member_id,
                       "time_ns": time_ns})


def recorded_export_decisions(meta: Any, episode_id: str) -> tuple[list[dict[str, Any]], list[str]]:
    """``(decisions, bad ids)``: every ``export_decided`` record in the meta store for ``episode_id`` whose id is the
    one its own content derives (``export_decision_event``), as rows shaped like its label row (``key``, ``value``,
    ``member_id``, ``time_ns``), oldest first; and the ids of records for it that do not check out (not written by
    ``decide_export``). The meta store is the durable record of every decision, whatever index is read."""
    from rplat.schema import Event

    good: list[dict[str, Any]] = []
    bad: list[str] = []
    for ev in meta.find(Event, type=EXPORT_DECIDED, episode_id=episode_id):
        d = dict(ev.data) if isinstance(ev.data, Mapping) else {}
        fmt, action, member, t = d.get("format"), d.get("action"), d.get("member_id"), d.get("time_ns")
        ok = (d.get("episode_id") == episode_id and isinstance(fmt, str) and action in ("allowed", "withdrawn")
              and isinstance(member, str) and type(t) is int)
        if ok:
            want = export_decision_event(ev.workspace_id, episode_id, fmt, action == "allowed", member, t)
            ok = want.id == ev.id and dict(want.data) == d
        if not ok:
            bad.append(ev.id)
            continue
        good.append({"episode_id": episode_id, "key": "allowed_export" if action == "allowed" else EXPORT_WITHDRAWN,
                     "value": fmt, "member_id": member, "time_ns": t})
    return sorted(good, key=lambda r: r["time_ns"]), sorted(bad)


def bad_record_fix(bad: Sequence[str]) -> str:
    """How to recover from export decision records that do not check out (CHI-1031). They refuse every format of
    their episode (fail closed), and no rplat command removes a record: rplat never deletes what was decided, and a
    record it cannot read may be a withdrawal. So a person with access to the store does, by its id."""
    return (f"no rplat command removes a record: a person with access to the meta store restores it from a backup "
            f"taken before the record was written, or deletes event {', '.join(bad)} from it by hand (kind event in its "
            "records table), then decides again with rplat data allow-export (a grant, or --withdraw)")


def export_withdrawal_problem(index: Any, meta: Any, episode_id: str, fmt: str, read: Any = None) -> str | None:
    """Why a withdrawal refuses exporting ``episode_id`` as ``fmt``, or None. Read from the index's label rows
    (with no ``index``, none) and from the meta store's ``export_decided`` records, which the export reads whatever
    index it was pointed at: per format the latest of every grant row and every withdrawal, row or record, wins,
    and the same time reads as withdrawn. A record for the episode that does not check out refuses every format.
    With ``read`` (the export's ``RightsRead``) the label rows are the ones it read, one read of the table for the
    whole decision rather than one per episode of the chain (CHI-1031); its allow is checked against the index
    generation it read (``rights.settled``). The meta store's records are read fresh each time."""
    if read is not None:
        rows = list(read.labels(episode_id))
    else:
        rows = [r for r in index.rows("label") if r["episode_id"] == episode_id] if index is not None else []
    rows.sort(key=lambda r: r["time_ns"])
    recs, bad = recorded_export_decisions(meta, episode_id)
    if bad:
        return (f"export decision record {', '.join(bad)} in the meta store does not check out (not one rplat data "
                f"allow-export wrote): which export decision stands is unclear; {bad_record_fix(bad)}")
    if fmt in _withdrawn_formats(rows):
        return f"its {fmt} export was withdrawn in the index (rplat data allow-export --withdraw)"
    gone = [r for r in recs if r["key"] == EXPORT_WITHDRAWN]
    if not any(r["key"] in ("allowed_export", EXPORT_WITHDRAWN) for r in rows):
        # no export row in the index read (it does not hold the episode, or no decision reached it): the records
        # alone decide, so a grant recorded after a withdrawal stands, as ``copy_grant_problem`` reads (CHI-1135)
        gone = recs
    if fmt in _withdrawn_formats(sorted([*rows, *gone], key=lambda r: r["time_ns"])):
        return (f"its {fmt} export was withdrawn, as the meta store records (rplat data allow-export --withdraw), "
                "whatever the index read says")
    return None


def export_row_problem(index: Any, meta: Any, episode_id: str, fmt: str, read: Any = None) -> str | None:
    """Why the index's grant rows for ``episode_id`` do not allow ``fmt`` (``unbacked_grant_problem``), or None. The
    export asks it after the copies' own rights checks, so a copy refused for its rights is named for them first; the
    rows and records are read as ``export_withdrawal_problem`` reads them (R2 round 1)."""
    if read is not None:
        rows = list(read.labels(episode_id))
    else:
        rows = [r for r in index.rows("label") if r["episode_id"] == episode_id] if index is not None else []
    recs, bad = recorded_export_decisions(meta, episode_id)
    return None if bad else unbacked_grant_problem(rows, recs, fmt)  # a bad record refuses by its own check


def copy_grant_problem(meta: Any, episode_id: str, fmt: str) -> str | None:
    """Why a copy of captured episode ``episode_id`` outside the index may not allow ``fmt`` on its own, or None
    (CHI-1135). The export asks it when the index it reads does not hold the episode, so only the meta store's copy
    speaks for it: that copy lists the formats allowed when the latest revise holding the episode ran, and a revise
    before R2 copied grant rows with no record behind them (a pre-R2 ``add_label``, a hand edit). So the copy allows
    ``fmt`` only when the latest ``export_decided`` record for the episode and format in this meta store is a grant.
    None recorded, or a withdrawal last, refuses. A record that does not check out refuses by its own check
    (``export_withdrawal_problem``)."""
    recs, bad = recorded_export_decisions(meta, episode_id)
    if bad:
        return None
    mine = sorted((r for r in recs if r["value"] == fmt), key=lambda r: (r["time_ns"], r["key"] == EXPORT_WITHDRAWN))
    if mine and mine[-1]["key"] == "allowed_export":
        return None
    head = (f"its latest recorded {fmt} decision is a withdrawal" if mine
            else f"no export_decided record in this meta store allows its {fmt} export")
    return (f"the index read does not hold it, and {head}: a copy outside the index allows a format only on a "
            "recorded grant (a copy written before R2 can list a grant nobody recorded); a workspace admin decides "
            "again with rplat data allow-export against the home's own index, or export with --index pointing at it")


def counted_export_rows(rows: Sequence[Mapping[str, Any]], recs: Sequence[Mapping[str, Any]],
                        fmt: str) -> list[Mapping[str, Any]]:
    """The export rows for ``fmt`` the export counts (R2 round 1): a row naming a member only when the meta store
    holds its ``export_decided`` record (the same action, member and time); a row naming no member (a pre-R2 grant)
    only while the store records no decision for the episode and format, so any recorded decision outranks it."""
    mine = [r for r in recs if r["value"] == fmt]
    backed = {(r["key"], r["member_id"], r["time_ns"]) for r in mine}
    return [r for r in rows if r["value"] == fmt and r["key"] in ("allowed_export", EXPORT_WITHDRAWN) and (
        (r.get("member_id") and (r["key"], r["member_id"], r["time_ns"]) in backed)
        or (not r.get("member_id") and not mine))]


def unbacked_grant_problem(rows: Sequence[Mapping[str, Any]], recs: Sequence[Mapping[str, Any]],
                           fmt: str) -> str | None:
    """Why the index's grant rows for ``fmt`` do not allow it, or None: the latest decision the export counts
    (``counted_export_rows`` and the store's records) must be a grant. A grant row written past ``add_label`` (no
    record behind it, a caller's own store holding it, or a pre-R2 row under a recorded decision) never makes the
    export allowed, and never outranks a recorded withdrawal. With no grant row the rows decide nothing here."""
    grants = [r for r in rows if r["key"] == "allowed_export" and r["value"] == fmt]
    if not grants:
        return None
    counted = sorted([*counted_export_rows(rows, recs, fmt), *(r for r in recs if r["value"] == fmt)],
                     key=lambda r: (r["time_ns"], r["key"] == EXPORT_WITHDRAWN))
    if counted and counted[-1]["key"] == "allowed_export":
        return None
    loose = sorted({r.get("member_id") or "no member" for r in grants
                    if not any(c is r for c in counted)})
    head = (f"its {fmt} export was withdrawn by {counted[-1]['member_id']}, as the meta store records"
            if counted else f"no recorded decision allows its {fmt} export")
    return (f"{head}: the index's {fmt} grant row(s) by {', '.join(loose)} have no export_decided record in this meta "
            "store behind them (written past rplat data allow-export, or recorded in another store), so they do not "
            "count; a workspace admin grants with rplat data allow-export")


class RightsRefused(ValueError):
    """A licence decision that cannot be recorded: not a clear licence, or not made by a member who may decide."""


def rights_roles() -> list[str]:
    """The roles whose holder may decide what an episode's licence is: those granting ``RIGHTS_DECIDE`` in
    ``ROLE_PERMISSIONS`` (ADR 0012, ADR 0016), read now. Admin by default: a rights decision is a call about the
    workspace's legal position, so it sits with the role that governs the workspace, not with data work."""
    from rplat.api.auth import RIGHTS_DECIDE, roles_with

    return roles_with(RIGHTS_DECIDE)


def rights_decider(index_root: Path, workspace_id: str, member_id: str | None, meta: Any) -> tuple[str, Any]:
    """``(member id, meta store)`` of who decides a licence in ``workspace_id``: the one place that picks the decider.
    The system decides who is deciding, the caller never does:

    - ``member_id`` None: the system picks the local owner, when every condition holds for the home that holds the
      data (``rplat.api.local_owner.current_decider``), and checks it holds ``rights:decide`` there (its Admin role);
    - a named member: a live person member whose roles grant ``rights:decide`` (``check_rights_decider``), and never
      a local owner;
    - a blank or non-string ``member_id``: refused, never read as None.

    Anything else is ``RightsRefused``, by name. The caller holds the index writer lock."""
    if member_id is None:
        from rplat.api.local_owner import LocalOwnerRefused, current_decider

        try:
            member_id, meta = current_decider(index_root, workspace_id, meta)
        except LocalOwnerRefused as e:
            raise RightsRefused(f"a rights decision records who made it and no member was named: {e}") from None
        member, roles = _rights_member(meta, workspace_id, member_id)
        if not _is_local_owner(member):  # pragma: no cover - current_decider returns the local owner only
            raise RightsRefused(f"member {member_id} picked as the local owner is not one: nothing was recorded")
        _needs_rights_role(member, roles)
        return member_id, meta
    if not isinstance(member_id, str) or not member_id.strip():
        raise RightsRefused(f"member id {member_id!r} is blank: name a member, or none for the local owner of a plain "
                            "local home")
    why = home_store_problem(index_root, meta)
    if why:
        raise RightsRefused(f"member {member_id} cannot decide for index {index_root} here: {why}; nothing was "
                            "recorded")
    check_rights_decider(meta, workspace_id, member_id)
    return member_id, meta


def home_store_problem(index_root: Path, meta: Any) -> str | None:
    """Why ``meta`` is not the member store of the home that holds ``index_root``, or None (R2 round 1). A named
    member's rights decision is checked against, and recorded in, the store of the home whose index gets the row,
    bound as the local owner's is (``current_decider``): a caller's own store, seeded with copies of the real
    records, never decides for another home's index. The home is the one that really holds the index (links
    followed). Its store is its SQLite ``<home>/meta.db``, or the store its config names when the config is for this
    home (a hosted Postgres one: the same URL and schema). Anything else, or what cannot be checked, is a problem."""
    if meta is None:
        return None  # no store: the member check refuses by name
    try:
        home = Path(index_root).resolve(strict=True).parent
    except (OSError, RuntimeError) as e:
        return f"index {index_root} cannot be resolved to a real path ({type(e).__name__})"
    path = getattr(meta, "path", None)
    if isinstance(path, str) and path != ":memory:":
        try:
            if Path(path).resolve(strict=True) == (home / "meta.db").resolve(strict=True):
                return None
        except (OSError, RuntimeError):
            pass
    from rplat.config import Config, ConfigError

    try:
        cfg = Config.load(create_home=False)
    except ConfigError:
        cfg = None
    if cfg is not None and cfg.meta is not None and Path(cfg.home).resolve() == home:
        conf = cfg.resolve(cfg.meta, "meta").config
        if cfg.meta.adapter == "sqlite" and isinstance(path, str) and path != ":memory:":
            want = Path(str(conf.get("path", ""))).expanduser()
            if want.is_absolute() and Path(path).resolve() == want.resolve():
                return None
        if cfg.meta.adapter == "postgres" and type(meta).__name__ == "PostgresStore":
            url = conf.get("url") or os.environ.get("RPLAT_PG_URL")
            if url and getattr(meta, "url", None) == url and getattr(meta, "schema", None) == conf.get("schema"):
                return None
    where = path if isinstance(path, str) else type(meta).__name__
    return (f"the member store given ({where}) is not the own store of home {home}, which holds this index "
            f"({home / 'meta.db'}, or the store its config names): a rights decision is checked against and recorded "
            "in the store of the home whose index it changes")


def check_rights_decider(meta: Any, workspace_id: str, member_id: str | None) -> None:
    """Refuse (``RightsRefused``) unless ``member_id``, named by a caller, is a live person member of ``workspace_id``
    whose person's roles grant ``rights:decide`` (``ROLE_PERMISSIONS``), read through A13's public member check
    (``Access.member_access``) at one settled version of the workspace's membership. No store, no such workspace, an
    unknown, removed or agent member, a member without the permission, or
    a local owner (only the system picks it, ``rights_decider``): refused."""
    member, roles = _rights_member(meta, workspace_id, member_id)
    if _is_local_owner(member):
        raise RightsRefused(f"member {member_id} is the local owner: the system chooses the local owner (a plain local "
                            "home, its local workspace, nobody signed in), a caller never names it; name no member")
    _needs_rights_role(member, roles)


def _rights_member(meta: Any, workspace_id: str, member_id: str | None) -> tuple[Any, set[str]]:
    """``(principal, role names)`` of a live person member of ``workspace_id``, read through A13's public member
    check (``Access.member_access``: past every cache, at one settled version of the workspace's membership), or
    ``RightsRefused``."""
    if meta is None:
        raise RightsRefused(f"no workspace member store to check {member_id!r} against: a rights decision needs one")
    from rplat.api.auth import Access, NotFound, WorkspaceNotFound

    try:
        p = Access(meta, None, cache_s=0).member_access(workspace_id, member_id)
    except WorkspaceNotFound:
        raise RightsRefused(f"workspace {workspace_id} has no member store record: nobody there can decide rights") \
            from None
    except NotFound:
        raise RightsRefused(f"member {member_id!r} is not a member of workspace {workspace_id}") from None
    if p.kind != "person":
        raise RightsRefused(f"member {member_id} is an agent: a person decides rights")
    return p, set(p.roles)


def _needs_rights_role(member: Any, roles: set[str]) -> None:
    """Refuse unless ``member`` (a ``Principal``) holds ``RIGHTS_DECIDE`` through its roles."""
    from rplat.api.auth import RIGHTS_DECIDE

    if not member.can(RIGHTS_DECIDE):
        raise RightsRefused(f"member {member.member_id} holds {sorted(roles) or 'no role'}; deciding rights needs "
                            f"{' or '.join(rights_roles()) or 'a role that no role table grants'} (the "
                            f"{RIGHTS_DECIDE} permission)")


def _is_local_owner(member: Any) -> bool:
    """Whether ``member`` (a ``Principal``) is a local owner, by its login subject."""
    from rplat.api.local_owner import is_local_subject

    return is_local_subject(member.subject)


def _invalid_row(e: Episode) -> dict[str, Any]:
    return {"workspace_id": e.workspace_id, "session_id": e.session_id, "episode_id": e.id, "key": "validity_flag",
            "value": "invalid", "member_id": None, "time_ns": time.time_ns()}


def import_of(built: Built) -> tuple[bool, str | None, int | None]:
    """(is an import, its import id, how many sessions it said it has) from the session's ``source_import`` event."""
    ev = next((e for e in built.events if e.type == IMPORT_EVENT), None)
    if ev is None:
        return False, None, None
    d = dict(ev.data)
    iid = d.get("import_id") if isinstance(d.get("import_id"), str) and d.get("import_id") else None
    n = d.get("import_sessions")
    return True, iid, n if isinstance(n, int) and not isinstance(n, bool) else None


def _in_folder(raw: Path, key: str) -> Path | None:
    """The file in ``raw`` an index row's raw_log_key points at, when it points into ``raw`` and the file is there."""
    if not key:
        return None
    p = Path(key)
    if p.is_absolute() and p.parent.resolve() != raw.resolve():
        return None
    p = raw / p.name
    return p if p.is_file() else None


def _committed_imports(builts: Sequence[Built], raw: Path, published: set[str]
                       ) -> tuple[list[Built], dict[str, str], dict[str, list[str]]]:
    """Keep captured sessions and the sessions of committed, complete imports. Returns what is kept, why each
    other session was left out, and the raw file names of each import that is not committed (to be swept)."""
    from rplat.data.import_journal import COMMITTED, JournalError, read_journal

    by_import: dict[str, list[Built]] = {}
    keep: list[Built] = []
    drop: dict[str, str] = {}
    for b in builts:
        is_import, iid, _ = import_of(b)
        if not is_import:
            keep.append(b)
        elif iid is None:  # written before imports had ids: only what an index already listed
            if b.session.id in published:
                keep.append(b)
            else:
                drop[b.session.id] = "an import with no import id that no index listed: not indexed, left in place"
        else:
            by_import.setdefault(iid, []).append(b)
    leftovers: dict[str, list[str]] = {}
    for iid, have in sorted(by_import.items()):
        try:
            j = read_journal(raw, iid)
        except JournalError as e:
            j, unreadable = None, str(e)
        else:
            unreadable = None
        committed = (j is not None and j.state == COMMITTED) or any(b.session.id in published for b in have)
        if not committed:
            why = unreadable or f"import {iid} is not committed (in flight, or stopped before its index switch)"
            for b in have:
                drop[b.session.id] = why
            if unreadable is None:
                leftovers[iid] = [Path(b.session.raw_log_key or "").name for b in have]
            continue
        found = {b.session.id: b for b in have}
        problem = None
        if j is not None:
            want = set(j.files)
            if not want >= set(found):
                problem = f"import {iid}: {', '.join(sorted(set(found) - want))} not named by its journal"
            elif want != set(found):
                gone = ", ".join(sorted(j.files[s] for s in want - set(found)))
                problem = (f"import {iid} is incomplete: {len(found)} of {len(want)} sessions found, {gone} missing; "
                           "its other files are kept")
            elif j.state == COMMITTED:
                changed = sorted(s for s, b in found.items() if j.sha256.get(s) != b.session.raw_sha256)
                if changed:
                    problem = f"import {iid}: {', '.join(changed)} no longer hold the bytes the import committed"
        else:  # published, journal lost: the count each session carries
            n = import_of(have[0])[2]
            if n is None or n != len(found):
                problem = f"import {iid} is incomplete: {len(found)} of {n if n is not None else '?'} sessions found"
        if problem:
            for b in have:
                drop[b.session.id] = problem
            continue
        keep += have
    order = {id(b): i for i, b in enumerate(builts)}
    return sorted(keep, key=lambda b: order[id(b)]), drop, leftovers


# ---------------------------------------------------------------- what `rplat session show` prints


def latest_license_row(labels: Sequence[dict[str, Any]], episode_id: str) -> dict[str, Any] | None:
    """The one ``license`` row that decides an episode's licence: the latest by time, and among rows at the same
    time the last in the table. Every reader (``_decided``, the export check) takes it from here."""
    rows = sorted((x for x in labels if x["episode_id"] == episode_id and x["key"] == "license"),
                  key=lambda x: x["time_ns"])  # stable: table order breaks a tie
    return rows[-1] if rows else None


def _withdrawn_formats(mine: Sequence[dict[str, Any]]) -> set[str]:
    """The formats whose latest export row (of ``allowed_export`` and ``EXPORT_WITHDRAWN``, one episode's rows) is a
    withdrawal. A grant and a withdrawal at the same latest time cannot be ordered: withdrawn (fail closed)."""
    latest: dict[str, tuple[int, bool]] = {}  # format -> (time, a withdrawal at that time)
    for x in mine:
        if x["key"] not in ("allowed_export", EXPORT_WITHDRAWN):
            continue
        t, gone = x["time_ns"], x["key"] == EXPORT_WITHDRAWN
        have = latest.get(x["value"])
        if have is None or t > have[0]:
            latest[x["value"]] = (t, gone)
        elif t == have[0]:
            latest[x["value"]] = (t, have[1] or gone)
    return {f for f, (_, gone) in latest.items() if gone}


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
    withdrawn = _withdrawn_formats(mine)
    if withdrawn:
        update["allowed_exports"] = tuple(f for f in update.get("allowed_exports", ep.allowed_exports)
                                          if f not in withdrawn)
    last = latest_license_row(labels, ep.id)
    if last is not None and clean_license(last["value"]) is not None and last.get("member_id"):
        # a person named the licence (the export checks add_label recorded it): it replaces the claim, marks go
        update["rights"] = ep.rights.model_copy(update={
            "license": last["value"].strip(),
            "restrictions": tuple(r for r in ep.rights.restrictions
                                  if not (is_restriction(r, LICENSE_UNKNOWN) or is_restriction(r, LICENSE_CONFLICT)))})
    elif last is not None:  # the latest licence row is not a person's clear decision (written past add_label): unknown
        update["rights"] = ep.rights.model_copy(update={
            "license": None, "restrictions": tuple(dict.fromkeys([*ep.rights.restrictions, LICENSE_UNKNOWN]))})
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
