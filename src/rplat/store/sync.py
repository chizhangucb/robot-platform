"""Outbound sync from a station to the shared server (B07, ADR 0003).

A station writes locally first and never waits on the server. ``Syncer`` sends what the station holds and the server
does not, through the station's outbox (``rplat.station.buffer``), into the server's meta store and blob store as a
``Platform`` builds them, so the server's storage cap (``rplat.store.quota``) holds for every byte sent.

What goes. Only what a station makes: its station record, snapshots, skipped-check records, tasks and checkpoints it
ran, sessions with their episodes, streams, recovery derivations, takeovers and policy calls, and the events a run
writes (``SYNC_EVENT_TYPES``). Files: everything in the station's blob store, and each session's raw file (its
``sessions/`` key under the station home). Anything else (people and access, promotions, rounds, spend approvals,
retention markers, platform alerts) stays on the station; ``scan`` counts it by kind, so nothing is left out
silently. Unknown means it stays.

One writer per server key. A file goes only under a key no other station can hold with other bytes
(``key_problem``): a session file named for its session (``<session id>.*``, session ids are random, ADR 0009),
a key under ``stations/<id>/`` of a station this store holds, or a key that names the sha256 of its own bytes
(checkpoint and mirror artifacts). Any other key stays on the station, counted as ``file:<top folder>``; a
session whose file is not named for it is refused. Keys are never rewritten: the server's records name them.
Nothing on the server writes these keys either (it runs no process of its own; promotions write records, not
files), and one sync per station runs at a time, so the only other writer of a key is this station with the same
bytes. Every upload is still read back and compared: a surprise is refused by name, never marked synced.

Order and holds, so the server never shows what it cannot back:

- Files go before records, in one pass; a pass stops at the first failure that is not a refusal (the server cannot
  be reached), and everything not sent stays pending.
- A session goes only once each file it names (``raw_log_key``, ``recovered_log_key``) is on the server, and a
  session file whose bytes do not hash to the session's ``raw_sha256`` is refused, never sent. Any other record
  that names a file this station holds waits for that file too.
- A session's own records (episodes, streams, policy calls, events naming it) wait until the session is on the
  server, so a session that is never sent leaves nothing of itself there. Any other record waits while a record it
  names was refused and the server does not hold it.
- A file or record gone from the station waits (it goes if it is put back); nothing is refused for being missing.
- A session the server's retention is deleting or has deleted (ADR 0015) is never sent back, nor its files or its
  records: refused, by name. The fence is asked before and after each write of the session's files and records; a
  file uploaded as the fence landed is deleted again, and nothing written as it landed is ever marked synced
  (retention's own recheck on the server removes what landed before the fence).

Idempotent. Records keep their ids (ADR 0009). A write-once record is put: the server takes an equal one as a no-op
and refuses a different one (kept on the station, by name). A mutable record goes by compare-and-set: inserted only
if absent, replaced only while the server still holds what this station last sent (``get_versioned`` then
``put_expecting``), so a change made on the server is never overwritten. A file already on the server with the same
bytes is not written again; other bytes under its key are refused. So a sync replayed after a crash between a send
and its mark makes no duplicate record, file or storage charge.

Synced means the server holds the same bytes now. Every ``drain`` (``rplat agent sync``, the worker's last drain)
first reads back and hashes each item marked synced on the server (``recheck``) and compares it with the sha256 this
station sent. One the server no longer holds, or holds with other bytes (a truncated or altered file, another
record), is pending again, named in the drain's report. A file whose bytes this station still has (it hashes to
what this station sent) is written again in place of the bad copy; the adapter's put writes a temporary object and
renames it over the key, and the upload is read back like any other. That is still one writer per key: the key is
this station's, its session's or its content's (``key_problem``), and what is written is exactly what this station
wrote there before. A record the server holds with other content is not overwritten: the push refuses it, by name.
A file lost or damaged there and gone from the station too waits, named: the server's records that name it point at
nothing until it is put back. ``verify`` does the same check from bytes and records it has just read on both sides,
un-marks what it finds wrong, and says the same only when both sides match.

A check that does not finish confirms nothing. The outbox marks the server unconfirmed before a check starts and
confirmed only when it ends (``Outbox.unconfirm``, ``Outbox.confirm``); a check that cannot reach the server, or
fails part way, leaves it unconfirmed: the drain exits 3 and says the server could not be checked, and retention
treats every item for that server as not synced.

File references. Every record's file references (``FILE_REF_FIELDS``, at any depth) are resolved when it is sent,
at each recheck and at ``verify``. A record naming a file that neither this station nor the server holds waits,
named, and ``verify`` names it as a difference: never the same.

Retention on the station (``rplat.data.retention``) keeps every session whose record or files are not synced to
every server the outbox lists, or whose server is unconfirmed (``sync_holds``): a station file is never deleted
before the server is known to hold the same bytes.

Errors. A ``ValueError`` from the server's store (write-once clash, fence, foreign workspace, version chain) and
every check here refuse the item, with the reason. The storage cap (``QuotaExceeded``) leaves the file pending, with
the reason. Anything else means the item could not be sent now (the server cannot be reached): it stays pending,
the pass stops, and the next pass connects again.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import timezone
from pathlib import Path, PurePosixPath
from typing import Any, get_args
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel

from rplat import yamlfile
from rplat.config import CHOOSABLE, Config, ConfigError
from rplat.schema import ALL_RECORDS, Event, Record, Session, Station, WriteOnce
from rplat.slots import check_key
from rplat.station.buffer import BLOB, PENDING, REC, REFUSED, SYNCED, Item, Outbox, Row, outbox_path
from rplat.store.integrity import FENCE_EVENTS, StaleVersion, kind_of_id, refs_of
from rplat.store.quota import SYSTEM_WORKSPACE_ID, QuotaExceeded

#: record kinds a station makes and sends; every other kind stays on the station
SYNC_KINDS = frozenset({"station", "station_snapshot", "exception", "task", "checkpoint", "session", "episode",
                        "stream", "derivation", "takeover", "policy_call", "event"})
#: event types a station run writes and sends (``rplat.station.loop``, ``rplat.rescue.takeover``); every other type
#: (retention markers and leases, spend approvals, licence and export decisions, membership) stays on the station
SYNC_EVENT_TYPES = frozenset({"policy_selected"})
#: session files live under the station home with these keys (``rplat.station.loop.index_pending``)
SESSION_PREFIX = "sessions/"
#: env vars that choose the station's own stores: a server config is read without them
STATION_ENV = ("RPLAT_HOME", "RPLAT_QUOTA_BYTES", *(f"RPLAT_{s.upper()}" for s in CHOOSABLE))
#: what a server meta store needs so a sync never overwrites a change made on the server
CAS_METHODS = ("get_versioned", "put_expecting", "put_if_unmoved")
#: files under ``stations/<id>/`` belong to that station (``rplat.station.snapshot``)
STATION_PREFIX = "stations/"
#: the why of an item queued again because the server no longer holds it (``Syncer.recheck``)
LOST = "lost on the server"
#: the why of an item queued again because the server holds other bytes (or another record) under it
DAMAGED = "different on the server"
#: record fields, at any depth, that hold a blob key: what ``file_refs`` resolves
FILE_REF_FIELDS = frozenset({"raw_log_key", "recovered_log_key", "reference_image", "scene_key", "data_key",
                             "artifact_key"})
#: at most this many passes in a ``drain(0)`` (one whole pass, plus the passes that send what waited in it)
ONE_PASS_MAX = 8

_CLASSES: dict[str, type[Record]] = {c.record_kind(): c for c in ALL_RECORDS}


class SyncRefused(RuntimeError):
    """The sync cannot run as configured (the station's own store named as the server, a store with no
    compare-and-set)."""


class _Refuse(Exception):
    """This item is refused: the server will not take it, and sending it again would not change that."""


class _Wait(Exception):
    """This item cannot go yet (a file it names is not on the server); it is tried again next pass."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record_digest(rec: Record) -> str:
    return sha256(rec.model_dump_json().encode("utf-8"))


def session_keys(s: Session) -> list[str]:
    return list(dict.fromkeys(k for k in (s.raw_log_key, s.recovered_log_key) if k))


def local_only(rec: Record) -> str | None:
    """Why ``rec`` stays on the station, or None when it is sent."""
    kind = rec.record_kind()
    if kind not in SYNC_KINDS:
        return f"kind {kind} is not one a station sends"
    if rec.workspace_id == SYSTEM_WORKSPACE_ID:
        return "a platform alert about the station's own storage"
    if kind == "event" and getattr(rec, "type", None) not in SYNC_EVENT_TYPES:
        return f"event type {getattr(rec, 'type', None)} is not one a station sends"
    return None


def named_for(session: Session, key: str) -> bool:
    """Whether ``key``'s file name is the session's own (``<session id>.``), so no other session's file has it."""
    return PurePosixPath(key).name.startswith(session.id + ".")


def key_problem(key: str, digest: str, owner: Mapping[str, Session], stations: set[str]) -> str | None:
    """Why the file ``key`` (bytes hashing to ``digest``) cannot go to a shared server, or None. A key goes only
    when no other station can hold it with other bytes: named for the session it belongs to, under
    ``stations/<id>/`` of a station this store holds, or naming the sha256 of its own bytes."""
    ses = owner.get(key)
    if ses is not None:
        if named_for(ses, key):
            return None
        return (f"file {key} is session {ses.id}'s but is not named for it ({ses.id}.*): another station could "
                "hold the same key, so it stays on this station")
    parts = key.split("/")
    if len(parts) > 2 and key.startswith(STATION_PREFIX) and parts[1] in stations:
        return None
    if digest in {p.split(".", 1)[0] for p in parts}:
        return None
    return (f"file {key} is not named for this station (stations/<id>/), one of its sessions or its content "
            "(its sha256): another station could hold the same key, so it stays on this station")


def _artifact(key: str) -> bool:
    """Whether ``key`` is a checkpoint artifact (under ``checkpoints/``, any case), which the checkpoint cleanup
    deletes once it is old and no record names it."""
    return key.split("/", 1)[0].lower() == "checkpoints"


def _refresh_artifact(srv: Any, key: str, data: bytes | None = None) -> bool:
    """Put the checkpoint artifact ``key`` on the server again (``data``, else the bytes it holds now), so a record
    about to name it finds it there: the blob put holds the artifact lock the cleanup holds from its first list to
    its last delete, and leaves a fresh age the cleanup keeps. False when the server holds no such file. Lock order,
    the same everywhere: the cleanup takes the blob directory's users list, then the artifact lock, then the meta
    store's writers; this takes only the artifact lock, inside the put (the storage cap's ledger write is done before
    it and after it, never while it is held), so the two never wait on each other in a cycle."""
    if data is None:
        try:
            data = srv.blob.get(key)
        except KeyError:
            return False
    srv.blob.put(key, data)  # the same bytes: no new storage charge
    return True


def _top(key: str) -> str:
    """How ``scan`` counts a file that stays on the station: by its top folder (``file:.`` at the top)."""
    return "file:" + (key.split("/", 1)[0] if "/" in key else ".")


def _err(e: BaseException) -> str:
    return " ".join(f"{type(e).__name__}: {e}".split())[:400]


def _strings(v: Any) -> Iterator[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, Mapping):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)


def file_refs(rec: Record) -> list[str]:
    """The blob keys ``rec`` names (``FILE_REF_FIELDS`` at any depth: a snapshot's reference images, a session's
    files, a checkpoint's artifact), in order, each once."""
    out: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, Mapping):
            for k, x in v.items():
                if k in FILE_REF_FIELDS and isinstance(x, str) and x:
                    out.append(x)
                else:
                    walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(rec.model_dump(mode="json"))
    return list(dict.fromkeys(out))


def _annotations(a: Any) -> Iterator[Any]:
    yield a
    for x in get_args(a):
        yield from _annotations(x)


def has_file_fields(model: type[BaseModel], seen: frozenset[type] = frozenset()) -> bool:
    """Whether ``model`` has a ``FILE_REF_FIELDS`` field, itself or in a model it holds."""
    for name, f in model.model_fields.items():
        if name in FILE_REF_FIELDS:
            return True
        for t in _annotations(f.annotation):
            if (isinstance(t, type) and issubclass(t, BaseModel) and t not in seen
                    and has_file_fields(t, seen | {model})):
                return True
    return False


#: record classes a station sends that can name a file
FILE_REF_CLASSES = tuple(c for c in ALL_RECORDS if c.record_kind() in SYNC_KINDS and has_file_fields(c))


# ---------------------------------------------------------------- the server


def _no_password(v: Any) -> Any:
    """``v`` with the password taken out of every URL in it, so a server's name never carries a secret."""
    if isinstance(v, str) and "://" in v:
        try:
            u = urlsplit(v)
            port = u.port
        except ValueError:
            return "<unparsable url>"
        if u.password is not None:
            netloc = f"{u.username or ''}@{u.hostname or ''}" + (f":{port}" if port else "")
            return urlunsplit((u.scheme, netloc, u.path, u.query, u.fragment))
        return v
    if isinstance(v, Mapping):
        return {str(k): _no_password(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_no_password(x) for x in v]
    return v


@contextlib.contextmanager
def _without_station_env() -> Iterator[None]:
    """The station's own store choices (``STATION_ENV``) out of the environment for the block."""
    saved = {k: os.environ.pop(k) for k in STATION_ENV if k in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _desc(choice: Any) -> dict[str, Any]:
    conf = dict(choice.config)
    if choice.adapter == "postgres" and not conf.get("url"):
        conf["url"] = os.environ.get("RPLAT_PG_URL", "")
    for k in ("path", "root"):
        if isinstance(conf.get(k), str) and conf[k] != ":memory:":
            conf[k] = os.path.realpath(os.path.expanduser(conf[k]))
    return {"adapter": choice.adapter, "config": _no_password(conf)}


class _DropSpentWarning:
    def filter(self, record: Any) -> bool:
        return "already kept in another store" not in record.getMessage()


@dataclass(frozen=True)
class ServerSpec:
    """A server to sync into, read from its own config file (``rplat.yaml`` form). The station's ``RPLAT_*`` store
    choices never apply to it; the file names both stores explicitly, with every path given (nothing defaults to a
    home), and its meta store must do compare-and-set. Reading it connects to nothing."""

    path: Path
    config: Config
    identity: str  # names the server: a hash of its two stores' settings, passwords left out
    label: str

    @classmethod
    def load(cls, path: str | Path) -> ServerSpec:
        p = Path(path)
        with _without_station_env():
            cfg = Config.load(p, create_home=False)  # refuses a bad file, an unknown key or adapter, a fake
        if not p.is_file():
            raise ConfigError(f"{p}: no such server config")
        raw = yamlfile.load(p.read_text(encoding="utf-8")) or {}
        missing = [s for s in ("meta", "blob") if not isinstance(raw.get(s), dict)]
        if missing:
            raise ConfigError(f"{p}: a server config names its own {' and '.join(missing)} store "
                              "({adapter: ..., config: {...}}); none is taken from defaults")
        for slot in ("meta", "blob"):
            choice = getattr(cfg, slot)
            filled = {k: v for k, v in cfg.resolve(choice, slot).config.items() if k not in choice.config}
            if filled:
                raise ConfigError(f"{p}: {slot} {choice.adapter} must give {', '.join(sorted(filled))} itself; a "
                                  "server's store never defaults to a path under a home")
        meta_cls = cfg.check("meta")
        cfg.check("blob")
        lacking = [m for m in CAS_METHODS if not callable(getattr(meta_cls, m, None))]
        if lacking:
            raise ConfigError(f"{p}: meta adapter {cfg.meta.adapter} has no {', '.join(lacking)}: a sync needs "
                              "compare-and-set so it never overwrites a change made on the server (use sqlite or "
                              "postgres)")
        desc = {"meta": _desc(cfg.meta), "blob": _desc(cfg.blob)}
        ident = "srv_" + sha256(json.dumps(desc, sort_keys=True, default=str).encode())[:16]
        return cls(p, cfg, ident, f"{cfg.meta.adapter}+{cfg.blob.adapter} ({ident})")

    def problem_with(self, station: Any) -> str | None:
        """Why this server cannot be ``station``'s sync target, judged from the config alone (no connection): its
        meta file or blob folder is the station's own, or overlaps the station home. ``server_problem`` checks the
        built stores again when the sync connects."""
        meta, blob = _desc(self.config.meta)["config"], _desc(self.config.blob)["config"]
        home = Path(os.path.realpath(station.home))
        mine = _local_root(station.blob)
        if self.config.meta.adapter == "sqlite" and isinstance(meta.get("path"), str):
            if _meta_name(station.meta) == "sqlite:" + meta["path"]:
                return "the server's meta store is this station's own"
        if self.config.blob.adapter == "local" and isinstance(blob.get("root"), str):
            root = Path(blob["root"])
            if _overlap(root, home):
                return f"the server's blob folder {root} overlaps this station's home {home}"
            if mine is not None and _overlap(root, mine):
                return f"the server's blob folder {root} overlaps this station's blob folder {mine}"
        return None

    def connect(self) -> Any:
        """The server's ``Platform`` (its blobs behind its storage cap). Connects, so it can fail while the server
        cannot be reached."""
        import logging

        from rplat.platform import Platform

        # the station's Platform, built first, holds this process's spent start tokens; the server's leaving them
        # there is the point, so its "already kept in another store" warning is not shown
        quiet = logging.getLogger("rplat.store.spent")
        drop = _DropSpentWarning()
        quiet.addFilter(drop)
        try:
            with _without_station_env():
                return Platform(self.config)
        finally:
            quiet.removeFilter(drop)


def _meta_name(meta: Any) -> str:
    eng = getattr(meta, "engine", None)
    if eng is None:
        return f"object:{id(meta)}"
    u = eng.url
    if u.drivername.startswith("sqlite"):
        return "sqlite:" + (os.path.realpath(u.database) if u.database and u.database != ":memory:" else str(id(eng)))
    return f"{u.drivername.split('+')[0]}://{u.host}:{u.port or ''}/{u.database}#{getattr(meta, 'schema', None)}"


def _local_root(blob: Any) -> Path | None:
    sid = blob.store_id()
    return Path(os.path.realpath(sid[len("local:"):])) if sid.startswith("local:") else None


def _overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def server_problem(station: Any, server: Any) -> str | None:
    """Why ``server`` cannot be this station's sync target, or None."""
    if _meta_name(station.meta) == _meta_name(server.meta):
        return "the server's meta store is this station's own"
    if station.blob.store_id() == server.blob.store_id():
        return "the server's blob store is this station's own"
    root = _local_root(server.blob)
    home = Path(os.path.realpath(station.home))
    if root is not None and _overlap(root, home):
        return f"the server's blob folder {root} overlaps this station's home {home}"
    mine = _local_root(station.blob)
    if root is not None and mine is not None and _overlap(root, mine):
        return f"the server's blob folder {root} overlaps this station's blob folder {mine}"
    lacking = [m for m in CAS_METHODS if not callable(getattr(server.meta, m, None))]
    if lacking:
        return f"the server's meta store has no {', '.join(lacking)} (no compare-and-set)"
    return None


# ---------------------------------------------------------------- what retention on the station keeps


def sync_holds(home: str | Path | None, sessions: Mapping[str, Session]) -> dict[str, list[str]]:
    """For retention on a station (``rplat.data.retention.dependents``): each session in ``sessions`` whose session
    record or session file is not synced to every server the station's outbox lists, with why per item. A session
    with no row yet counts as not synced, and so does every session while a server is unconfirmed (its last check
    did not finish: nothing marked synced there is known to be held). No outbox (or one with no server) means the
    station does not sync: no hold. Raises ``LookupError`` when the outbox exists but cannot be read, so retention
    keeps everything."""
    if home is None:
        return {}
    path = outbox_path(home)
    if not path.exists():
        return {}
    try:
        ob = Outbox(path)
        try:
            servers = ob.servers()
            rows = {srv: {r.item.key: r for r in ob.rows(srv)} for srv in servers}
            unconfirmed = {srv: ob.unconfirmed(srv) for srv in servers}
        finally:
            ob.close()
    except (sqlite3.Error, OSError) as e:
        raise LookupError(f"the station's sync outbox {path} cannot be read ({type(e).__name__}: {e}): which "
                          "sessions reached the server is unknown") from None
    out: dict[str, list[str]] = {}
    for sid, s in sessions.items():
        if local_only(s) is not None:
            continue  # never sent by design
        for srv in servers:
            if unconfirmed[srv]:
                out.setdefault(sid, []).append(f"server {srv} is not confirmed: {unconfirmed[srv]}"[:300])
            for key in (f"{REC}:session:{sid}", *(f"{BLOB}:{k}" for k in session_keys(s))):
                r = rows[srv].get(key)
                if r is None or r.state != SYNCED:
                    state = "not queued yet" if r is None else r.state + (f": {r.why}" if r.why else "")
                    out.setdefault(sid, []).append(f"{key} not on server {srv} ({state})"[:300])
    return out


# ---------------------------------------------------------------- reports


@dataclass
class ScanReport:
    items: int = 0
    new: int = 0
    changed: int = 0
    local_only: dict[str, int] = field(default_factory=dict)  # kind (or event:<type>) -> records kept on the station
    seconds: float = 0.0


@dataclass
class PassReport:
    records: int = 0
    blobs: int = 0
    bytes: int = 0  # bytes uploaded (a file the server already held costs none)
    refused: int = 0
    waiting: int = 0
    repaired: list[str] = field(default_factory=list)  # files written again in place of a bad server copy
    stopped: str | None = None  # why the pass ended before its last item
    seconds: float = 0.0


@dataclass
class DrainReport:
    server: str
    passes: int = 0
    records: int = 0
    blobs: int = 0
    bytes: int = 0
    refused: int = 0
    seconds: float = 0.0  # wall time of the drain, waits included
    sending_s: float = 0.0  # time spent in passes
    stopped: str | None = None  # why the last pass stopped, if it did
    repaired: list[str] = field(default_factory=list)
    unconfirmed: str | None = None  # why the server could not be checked (nothing marked synced is confirmed)
    found: list[dict[str, Any]] = field(default_factory=list)  # what the check found wrong, and where it stands now
    counts: dict[str, int] = field(default_factory=dict)
    pending: list[dict[str, Any]] = field(default_factory=list)
    refusals: list[dict[str, Any]] = field(default_factory=list)
    local_only: dict[str, int] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        """0 everything is on the server, 3 something is still buffered or the server could not be checked, 4 the
        server refused something."""
        if self.counts.get(PENDING) or self.unconfirmed:
            return 3
        return 4 if self.counts.get(REFUSED) else 0

    def to_dict(self) -> dict[str, Any]:
        s = self.sending_s
        return {"server": self.server, "passes": self.passes, "records": self.records, "blobs": self.blobs,
                "bytes": self.bytes, "refused_now": self.refused, "repaired": self.repaired,
                "seconds": round(self.seconds, 3), "sending_s": round(s, 3),
                "bytes_per_s": round(self.bytes / s, 1) if s > 0 else None,
                "records_per_s": round(self.records / s, 1) if s > 0 else None, "stopped": self.stopped,
                "unconfirmed": self.unconfirmed, "found": self.found, "counts": self.counts,
                "pending": self.pending, "refused": self.refusals, "local_only": self.local_only,
                "exit_code": self.exit_code}


def _brief(rows: list[Row], limit: int = 20) -> list[dict[str, Any]]:
    return [{"item": r.item.key, "why": r.why, "attempts": r.attempts} for r in rows[:limit]]


# ---------------------------------------------------------------- the syncer


class Syncer:
    """Sends a station's records and files to one server, through the station's outbox.

    ``connect`` builds the server's ``Platform``; it is called again after a pass that could not reach the server
    fails to connect, so a station started offline syncs once the server comes up. ``server_id`` names the server in
    the outbox (``ServerSpec.identity``). Callers hold ``outbox.lock()`` while they scan or push."""

    def __init__(self, station: Any, outbox: Outbox, server_id: str, connect: Callable[[], Any]):
        self.station, self.outbox, self.server_id = station, outbox, server_id
        self._connect, self._srv = connect, None
        self.home = Path(station.home)
        self._here_only: set[str] = set()

    @classmethod
    def for_spec(cls, station: Any, outbox: Outbox, spec: ServerSpec) -> Syncer:
        return cls(station, outbox, spec.identity, spec.connect)

    # ---- the server ----
    def server(self) -> Any:
        if self._srv is None:
            srv = self._connect()
            if (why := server_problem(self.station, srv)) is not None:
                raise SyncRefused(f"not a sync target: {why}")
            self._srv = srv
        return self._srv

    def _drop_connections(self) -> None:
        """After a failure: the pooled connections may be dead (a server that restarted); the next call opens new."""
        eng = getattr(getattr(self._srv, "meta", None), "engine", None)
        if eng is not None:
            with contextlib.suppress(Exception):
                eng.dispose()

    # ---- what the station holds ----
    def _session_file(self, key: str) -> Path | None:
        """The station's own file for a session key (``sessions/...`` under the home), if it is there."""
        try:
            check_key(key)
        except ValueError:
            return None
        if not key.startswith(SESSION_PREFIX):
            return None
        p = self.home / key
        return p if p.is_file() else None

    def _file_item(self, key: str, path: Path) -> Item:
        st = path.stat()
        # ctime too: a file rewritten with its size and mtime put back still has a new ctime, so it is hashed again
        stat = f"{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_ino}"
        digest = self.outbox.cached_digest(self.server_id, key, stat) or file_sha256(path)
        return Item(BLOB, key, digest, st.st_size, "", stat)

    def _store_item(self, key: str) -> Item:
        blob = self.station.blob
        try:
            path = Path(blob.path(key))
        except NotImplementedError:
            data = blob.get(key)
            return Item(BLOB, key, sha256(data), len(data))
        return self._file_item(key, path)

    def scan(self) -> ScanReport:
        """Put every record and file this station sends into the outbox, pending where the server does not hold its
        current content. Reads the station's own stores only."""
        t0 = time.monotonic()
        rep = ScanReport()
        items: list[Item] = []
        sessions: list[Session] = []
        stations: set[str] = set()
        for cls in ALL_RECORDS:
            for rec in self.station.meta.find(cls):
                if local_only(rec) is not None:
                    k = rec.record_kind() if rec.record_kind() != "event" else f"event:{getattr(rec, 'type', '')}"
                    rep.local_only[k] = rep.local_only.get(k, 0) + 1
                    continue
                body = rec.model_dump_json().encode("utf-8")
                made = f"{rec.created_at.astimezone(timezone.utc):%Y-%m-%dT%H:%M:%S.%f}"  # sorts as text
                items.append(Item(rec.record_kind(), rec.id, sha256(body), len(body), made))
                if isinstance(rec, Session):
                    sessions.append(rec)
                elif isinstance(rec, Station):
                    stations.add(rec.id)
        owner = {k: s for s in sessions for k in session_keys(s)}
        files: list[Item] = []
        keys = set(self.station.blob.list())
        files += [self._store_item(k) for k in sorted(keys)]
        for s in sessions:
            for k in session_keys(s):
                if k not in keys and (p := self._session_file(k)) is not None:
                    keys.add(k)
                    files.append(self._file_item(k, p))
        for it in files:  # a key another station could hold stays here (see the module doc)
            if key_problem(it.ref, it.digest, owner, stations) is None:
                items.append(it)
            else:
                rep.local_only[_top(it.ref)] = rep.local_only.get(_top(it.ref), 0) + 1
        got = self.outbox.offer(self.server_id, items)
        rep.items, rep.new, rep.changed = len(items), got["new"], got["changed"]
        rep.seconds = time.monotonic() - t0
        return rep

    def _local_bytes(self, key: str) -> bytes | None:
        """The station's bytes for ``key`` as they are now (its blob store, else its session file), or None."""
        blob = self.station.blob
        with contextlib.suppress(KeyError, FileNotFoundError, ValueError):
            if blob.exists(key):
                return blob.get(key)
        p = self._session_file(key)
        if p is not None:
            with contextlib.suppress(FileNotFoundError):
                return p.read_bytes()
        return None

    def _read_local(self, key: str) -> bytes:
        data = self._local_bytes(key)
        if data is None:
            # waits, not refused: a file put back (restored from a backup) goes with the next pass
            raise _Wait(f"file {key} is gone from this station; it goes if it comes back")
        return data

    def _stations(self) -> set[str]:
        return {s.id for s in self.station.meta.find(Station) if local_only(s) is None}

    # ---- sending ----
    def _fenced(self, srv: Any, session_id: str, cache: dict[str, bool]) -> bool:
        """Whether retention on the server fences ``session_id`` (ADR 0015). Only "fenced" is kept for the pass:
        "not fenced" is asked again before and after every write, since a fence can commit at any time."""
        if cache.get(session_id):
            return True
        fenced = any(e.type in FENCE_EVENTS for e in srv.meta.find(Event, session_id=session_id))
        if fenced:
            cache[session_id] = True
        return fenced

    @staticmethod
    def _fence_message(session_id: str) -> str:
        return (f"session {session_id} is deleted or being deleted on the server (retention, ADR 0015): not sent "
                "back")

    def _push_blob(self, srv: Any, row: Row, owner: dict[str, Session], stations: set[str],
                   fences: dict[str, bool]) -> tuple[int, str, bool]:
        """Send one file. Returns (bytes uploaded, the sha256 the server now holds, whether a bad server copy was
        replaced)."""
        it = row.item
        key = it.ref
        data = self._read_local(key)  # read once: these exact bytes are hashed, checked and sent
        digest = sha256(data)
        if (why := key_problem(key, digest, owner, stations)) is not None:
            raise _Refuse(why)  # queued before this rule, or bytes that no longer match the content they name
        ses = owner.get(key)
        if ses is not None:
            if key == ses.raw_log_key:
                if not ses.raw_sha256:
                    raise _Refuse(f"session {ses.id} records no raw_sha256 to check its file {key} against")
                if digest != ses.raw_sha256:
                    raise _Refuse(f"file {key} does not hash to session {ses.id}'s raw_sha256: it changed after it "
                                  "was indexed; not sent")
            if self._fenced(srv, ses.id, fences):
                raise _Refuse(self._fence_message(ses.id))
        repair = False
        if srv.blob.exists(key):
            there = sha256(srv.blob.get(key))
            if there == digest:
                if _artifact(key):
                    # a checkpoint artifact already there may be an old unreferenced file the checkpoint cleanup is
                    # about to delete: put again, so the record that names it next finds it there
                    _refresh_artifact(srv, key, data)
                return 0, digest, False  # already there (a replay): no new bytes, no new storage charge
            if row.pushed != digest:
                raise _Refuse(f"the server holds other bytes under {key}; not overwritten")
            # this station wrote exactly these bytes under this key before (``pushed``), and the server's copy has
            # changed since (truncated, altered): written again in its place. One writer per key still holds: the
            # key is this station's, its session's or its content's (key_problem, checked above on these bytes),
            # so the copy replaced is a damaged copy of this station's own write, never another writer's file.
            repair = True
        srv.blob.put(key, data)  # behind the server's storage cap; the adapter writes a temp object and renames it
        # read back: a short write, or a writer that lands under the same key after this upload, ends refused,
        # never synced. The blob slot has no conditional put, so the exists() above and this put are two steps; the
        # key is this station's, its session's or its content's alone (key_problem), so the only writer that can
        # land between them is this station (one sync at a time, Outbox.lock) with these same bytes.
        if sha256(srv.blob.get(key)) != digest:
            raise _Refuse(f"the server holds other bytes under {key} right after the upload (another writer, or a "
                          "short write); not marked synced")
        if ses is not None and self._fenced(srv, ses.id, fences):
            # retention fenced the session while this file went up. A fence committed after this check sees the
            # file in retention's own recheck; one committed before it is seen here, and the upload is taken back.
            srv.blob.delete(key)
            raise _Refuse(self._fence_message(ses.id) + " (fenced during the upload; the upload was taken back)")
        return len(data), digest, repair

    def _holds(self, srv: Any, rec: Record, state: dict[str, Row]) -> None:
        if isinstance(rec, Session):
            for k in session_keys(rec):
                if not named_for(rec, k):
                    raise _Refuse(f"its file {k} is not named for it ({rec.id}.*), so the file stays on this station "
                                  "(another station could hold the same key) and the session cannot follow it")
                r = state.get(f"{BLOB}:{k}")
                if r is None:
                    raise _Wait(f"its file {k} is not on this station")
                if r.state != SYNCED:
                    raise _Wait(f"waits for its file {k} ({r.state}" + (f": {r.why})" if r.why else ")"))
        else:
            for v in set(_strings(rec.model_dump(mode="json"))):
                r = state.get(f"{BLOB}:{v}")
                if r is not None and r.state != SYNCED:
                    raise _Wait(f"waits for file {v} ({r.state})")
                if r is None and v in self._here_only:
                    raise _Wait(f"names file {v}, which is not queued for the server (a key another station could "
                                "hold stays on this station): the record waits rather than point at nothing there")
            for ref in file_refs(rec):  # every file it names resolves: here (queued, above) or on the server
                queued = f"{BLOB}:{ref}" in state
                if _artifact(ref):
                    # a checkpoint artifact is put again right before the record (``_refresh_artifact``): the
                    # cleanup cannot delete it between this check and the record landing. One the server no longer
                    # holds (the cleanup deleted it since it was synced) holds the record, queued here or not: its
                    # file row goes back to pending, so the next pass sends the bytes again before the record
                    if not _refresh_artifact(srv, ref):
                        why = (f"names file {ref}, which the server no longer holds (deleted there since it was "
                               "synced): the record waits; the file goes again first")
                        if queued:
                            self.outbox.requeue(self.server_id, state[f"{BLOB}:{ref}"].item, why)
                        raise _Wait(why if queued else f"names file {ref}, which neither this station nor the server "
                                    "holds: the record waits rather than point at nothing there; it goes once the "
                                    "file is put back")
                    continue
                if not queued and not srv.blob.exists(ref):
                    raise _Wait(f"names file {ref}, which neither this station nor the server holds: the record "
                                "waits rather than point at nothing there; it goes once the file is put back")
        for ref in refs_of(rec):
            kind = kind_of_id(ref)
            r = state.get(f"{REC}:{kind}:{ref}") if kind else None
            if kind == "session" and not isinstance(rec, Session) and (r is None or r.state != SYNCED):
                # a session's own records (episodes, streams, calls, events) never reach the server before the
                # session and its file do: a session that never gets there leaves nothing of itself behind
                if srv.meta.try_get(Session, ref) is None:
                    where = "not recorded on this station yet" if r is None else r.state + (f": {r.why}" if r.why
                                                                                              else "")
                    raise _Wait(f"names session {ref}, which is not on the server yet ({where})")
            elif r is not None and r.state == REFUSED and srv.meta.try_get(_CLASSES[kind], ref) is None:
                raise _Wait(f"names {kind} {ref}, which the server refused and does not hold ({r.why})")

    def _push_record(self, srv: Any, it: Item, state: dict[str, Row], fences: dict[str, bool]) -> str:
        rec, digest = self._write_record(srv, it, state, fences)
        sessions = {rec.id} if isinstance(rec, Session) else {r for r in refs_of(rec) if kind_of_id(r) == "session"}
        for sid in sorted(sessions):
            if self._fenced(srv, sid, fences):
                # a fence that committed while this record went up: the server may hold it now, and retention's
                # recheck there is what removes it. Never reported as synced.
                raise _Refuse(self._fence_message(sid) + " (fenced while this record was written; retention's "
                              "recheck on the server removes what landed)")
        return digest

    def _write_record(self, srv: Any, it: Item, state: dict[str, Row], fences: dict[str, bool]
                      ) -> tuple[Record, str]:
        cls = _CLASSES.get(it.kind)
        if cls is None:
            raise _Refuse(f"unknown record kind {it.kind}")
        try:
            rec = self.station.meta.get(cls, it.ref)
        except KeyError:
            raise _Wait(f"{it.kind} {it.ref} is gone from this station's store; it goes if it comes back") from None
        if (why := local_only(rec)) is not None:
            raise _Refuse(f"stays on the station: {why}")
        sessions = {rec.id} if isinstance(rec, Session) else {r for r in refs_of(rec) if kind_of_id(r) == "session"}
        for sid in sorted(sessions):
            if self._fenced(srv, sid, fences):
                raise _Refuse(self._fence_message(sid))
        self._holds(srv, rec, state)
        digest = record_digest(rec)
        meta = srv.meta
        if isinstance(rec, WriteOnce):
            try:
                meta.put(rec)  # an equal one is a no-op; a different one is refused by the store
            except ValueError as e:
                raise _Refuse(f"the server refused it: {_err(e)}") from None
            return rec, digest
        pushed = state[it.key].pushed
        try:
            cur, version = meta.get_versioned(cls, rec.id)
        except KeyError:
            cur, version = None, None
        try:
            if cur is None:
                if pushed is not None:
                    raise _Refuse("it was on the server and is gone from there now (deleted on the server); not "
                                  "sent again")
                try:
                    meta.put_if_unmoved(rec, {(it.kind, rec.id): None})  # insert only if still absent
                except StaleVersion:
                    if meta.try_get(cls, rec.id) == rec:
                        return rec, digest
                    raise _Refuse("it was written on the server while this station sent it; the server's copy is "
                                  "kept") from None
                return rec, digest
            if cur == rec:
                return rec, digest  # already there (a replay)
            if pushed is not None and record_digest(cur) == pushed:
                try:
                    meta.put_expecting(rec, version)  # only while the server holds what this station last sent
                except StaleVersion:
                    raise _Refuse("it changed on the server while this station sent it; the server's copy is "
                                  "kept") from None
                return rec, digest
        except ValueError as e:
            raise _Refuse(f"the server refused it: {_err(e)}") from None
        raise _Refuse("the server's copy differs from what this station last sent (changed on the server); not "
                      "overwritten")

    def push(self, deadline: float | None = None) -> PassReport:
        """One pass over the pending items: files first, then records in the order they were made. Ends at the first
        item that could not be sent (the server is unreachable), or at ``deadline`` (``time.monotonic``) after at
        least one item."""
        rep = PassReport()
        rows = self.outbox.rows(self.server_id, PENDING)
        if not rows:
            return rep
        t0, started = time.monotonic(), time.time_ns()
        try:
            srv = self.server()
        except SyncRefused:
            raise
        except Exception as e:  # noqa: BLE001 - cannot connect: everything stays pending
            rep.stopped = f"server unreachable: {_err(e)}"
            rep.seconds = time.monotonic() - t0
            return rep
        state = {r.item.key: r for r in self.outbox.rows(self.server_id)}
        try:
            owner = {k: s for s in self.station.meta.find(Session) if local_only(s) is None for k in session_keys(s)}
            stations = self._stations()
            # files in the station's store that are not queued (their keys stay here): no record naming one goes
            self._here_only = {k for k in self.station.blob.list() if f"{BLOB}:{k}" not in state}
        except Exception as e:  # noqa: BLE001
            rep.stopped = f"the station's own store could not be read: {_err(e)}"
            return rep
        fences: dict[str, bool] = {}
        for i, row in enumerate(rows):
            if deadline is not None and i and time.monotonic() >= deadline:
                rep.stopped = "out of time"
                break
            it = row.item
            try:
                if it.is_blob:
                    n, digest, repaired = self._push_blob(srv, row, owner, stations, fences)
                    rep.blobs, rep.bytes = rep.blobs + 1, rep.bytes + n
                    if repaired:
                        rep.repaired.append(it.key)
                else:
                    digest = self._push_record(srv, it, state, fences)
                    rep.records += 1
            except _Refuse as e:
                self.outbox.refuse(self.server_id, it, str(e))
                state[it.key] = replace(row, state=REFUSED, why=str(e))
                rep.refused += 1
                continue
            except _Wait as e:
                w = str(e)
                for was in (LOST, DAMAGED):
                    if (row.why or "").startswith(was) and "gone from this station" in w:
                        w = (f"{was} and gone from this station too: nobody holds {it.key} as it was sent now, and the "
                             f"server's records that name it point at nothing good until it is put back here ({w})")
                self.outbox.wait(self.server_id, it, w, attempted=False)
                state[it.key] = replace(row, why=w)
                rep.waiting += 1
                continue
            except QuotaExceeded as e:
                why = f"server storage cap: {e}"
                self.outbox.wait(self.server_id, it, why)
                state[it.key] = replace(row, why=why)
                rep.waiting += 1
                continue
            except Exception as e:  # noqa: BLE001 - not sent now; it stays pending and the pass ends
                rep.stopped = f"not sent ({it.key}): {_err(e)}"
                self.outbox.wait(self.server_id, it, rep.stopped)
                self._drop_connections()
                break
            self.outbox.synced(self.server_id, it, digest)
            state[it.key] = replace(row, state=SYNCED if digest == it.digest else PENDING, pushed=digest)
        rep.seconds = time.monotonic() - t0
        if rep.records or rep.blobs or rep.refused:  # a pass that sent nothing (offline) leaves no row
            self.outbox.record_run(self.server_id, started, time.time_ns(), rep.records, rep.blobs, rep.bytes,
                                   rep.stopped)
        return rep

    def drain(self, wait_s: float = 0.0, *, interval_s: float = 1.0, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic, should_stop: Callable[[], bool] = lambda: False,
              on_pass: Callable[[PassReport], None] = lambda p: None) -> DrainReport:
        """Scan and push until nothing is pending, or ``wait_s`` has passed, sleeping ``interval_s`` between passes.
        ``wait_s`` 0 is one whole pass; otherwise a pass also ends at the deadline (after at least one item).
        ``on_pass`` sees each pass's report."""
        rep = DrainReport(self.server_id)
        t0 = clock()
        end = t0 + max(0.0, wait_s)
        rechecked = False
        while True:
            sc = self.scan()
            if not rechecked:  # once per drain, as soon as the server can be reached
                rechecked, rep.unconfirmed, found = self._try_recheck()
                rep.found += found
            p = self.push(deadline=end if wait_s > 0 else None)
            on_pass(p)
            rep.passes += 1
            rep.records, rep.blobs, rep.bytes = rep.records + p.records, rep.blobs + p.blobs, rep.bytes + p.bytes
            rep.refused += p.refused
            rep.repaired += p.repaired
            rep.sending_s += p.seconds
            rep.stopped, rep.local_only = p.stopped, sc.local_only
            if (rechecked and not self.outbox.counts(self.server_id)[PENDING]) or should_stop():
                break
            if clock() >= end:
                # one whole pass (wait_s 0) goes on while a pass both sent something and left something waiting: an
                # item that waited for one sent later in the same pass (an episode made before its session) goes in
                # the next. Bounded, so files that keep changing cannot keep it going.
                if not (wait_s <= 0 and (p.records or p.blobs) and p.waiting and p.stopped is None
                        and rep.passes < ONE_PASS_MAX):
                    break
                continue
            sleep(max(0.0, min(interval_s, end - clock())))
        rep.seconds = clock() - t0
        rep.counts = self.outbox.counts(self.server_id)
        rep.pending = _brief(self.outbox.rows(self.server_id, PENDING))
        rep.refusals = _brief(self.outbox.rows(self.server_id, REFUSED))
        for f in rep.found:
            r = self.outbox.get(self.server_id, f["item"])
            f["now"] = ("synced again: the server holds what this station sent" if r is not None and r.state == SYNCED
                        else "gone from this station" if r is None else r.state + (f": {r.why}" if r.why else ""))
        return rep

    # ---- synced means the server holds the same bytes now ----
    def _unmark(self, it: Item, why: str) -> None:
        self.outbox.requeue(self.server_id, it, why)

    @staticmethod
    def _may_change_there(it: Item) -> bool:
        """A mutable record: the server may change it (compare-and-set, see the module doc), so other content there
        is the server's change, not damage. Files and write-once records are what this station sent, or wrong."""
        cls = _CLASSES.get(it.kind)
        return cls is not None and not issubclass(cls, WriteOnce)

    @staticmethod
    def _found_why(it: Item, sent: str, there: str | None) -> str:
        if there is None:
            return f"{LOST}: it was synced and the server no longer holds it; sent again"
        if it.is_blob:
            return (f"{DAMAGED}: the server holds other bytes (sha256 {there[:16]}) than this station sent (sha256 "
                    f"{sent[:16]}); this station's copy is written again if it still has those bytes")
        return (f"{DAMAGED}: the server holds another record (sha256 {there[:16]}) than this station sent (sha256 "
                f"{sent[:16]}); not overwritten")

    def _file_ref_records(self, keys: set[str]) -> Iterator[tuple[str, Record]]:
        """The station's records among item ``keys`` that can name a file."""
        for cls in FILE_REF_CLASSES:
            for rec in self.station.meta.find(cls):
                k = f"{REC}:{rec.record_kind()}:{rec.id}"
                if k in keys:
                    yield k, rec

    def recheck(self, srv: Any, found: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Read back and hash, on the server, every item marked synced, and compare it with the sha256 this station
        sent. Each one the server no longer holds, or holds with other bytes or another record, is pending again;
        so is a record naming a file the server does not hold. Returns what was found, with why. Raises when the
        server cannot be read: then nothing is confirmed (``_try_recheck``), and ``found`` (when given) still holds
        what was un-marked before the failure. Writes nothing to the server."""
        found = [] if found is None else found
        rows = self.outbox.rows(self.server_id, SYNCED)
        bad: set[str] = set()
        for r in rows:
            sent = r.pushed or r.item.digest
            there = self._server_digest(srv, r.item)
            if there == sent or (there is not None and self._may_change_there(r.item)):
                continue
            why = self._found_why(r.item, sent, there)
            self._unmark(r.item, why)
            bad.add(r.item.key)
            found.append({"item": r.item.key, "why": why})
        # a file this station queues is checked through its own row (above, or it is pending and named); a file it
        # does not queue (gone from here before its first scan) is looked up on the server
        tracked = {r.item.ref for r in self.outbox.rows(self.server_id) if r.item.is_blob}
        recs = {r.item.key for r in rows if not r.item.is_blob and r.item.key not in bad}
        for key, rec in self._file_ref_records(recs):
            for ref in file_refs(rec):
                if ref not in tracked and not srv.blob.exists(ref):
                    why = (f"it names file {ref}, which the server does not hold: it waits for that file (sent "
                           "again once the file is there)")
                    self.outbox.requeue(self.server_id, Item(rec.record_kind(), rec.id, "", 0), why)
                    found.append({"item": key, "why": why})
                    break
        return found

    def _try_recheck(self) -> tuple[bool, str | None, list[dict[str, Any]]]:
        """``recheck``, bracketed by the outbox's confirmation: the server is unconfirmed while the check runs, and
        stays so (with why) when it cannot be reached or the check fails part way. Returns (finished, why not,
        what it found)."""
        self.outbox.unconfirm(self.server_id, "a check of the server started and has not finished")
        found: list[dict[str, Any]] = []
        try:
            self.recheck(self.server(), found)
        except SyncRefused:
            raise
        except Exception as e:  # noqa: BLE001 - cannot reach or read the server: nothing marked synced is confirmed
            self._drop_connections()
            why = (f"the server could not be checked ({_err(e)}): nothing marked synced is confirmed until a check "
                   "finishes")
            self.outbox.unconfirm(self.server_id, why)
            return False, why, found
        self.outbox.confirm(self.server_id)
        return True, None, found

    def _local_digest(self, it: Item) -> str | None:
        """The sha256 of the station's copy as it is now (read and hashed fresh), or None when it has none."""
        if it.is_blob:
            try:
                path = Path(self.station.blob.path(it.ref))
            except (NotImplementedError, KeyError, ValueError):
                path = None
            if path is None or not path.is_file():
                path = self._session_file(it.ref)
            if path is not None:
                with contextlib.suppress(FileNotFoundError):
                    return file_sha256(path)
            data = self._local_bytes(it.ref)
            return sha256(data) if data is not None else None
        cls = _CLASSES.get(it.kind)
        rec = self.station.meta.try_get(cls, it.ref) if cls is not None else None
        return record_digest(rec) if rec is not None else None

    @staticmethod
    def _server_digest(srv: Any, it: Item) -> str | None:
        if it.is_blob:
            try:
                return sha256(srv.blob.get(it.ref))
            except (KeyError, FileNotFoundError):
                return None
        cls = _CLASSES.get(it.kind)
        rec = srv.meta.try_get(cls, it.ref) if cls is not None else None
        return record_digest(rec) if rec is not None else None

    def verify(self) -> dict[str, Any]:
        """Check every item against the server from what both sides hold now: each side's bytes (or record) are
        read and hashed fresh, never taken from the outbox. A synced item is the same only when both sides have
        it and the digests match, and (a record) every file it names is on the server; missing on either side,
        different, or naming a file the server does not hold is a difference with why. Each difference the server
        side is wrong about is un-marked (pending again, as ``recheck`` does). Anything not synced is listed with
        why. The server is unconfirmed while verify runs and confirmed when it finishes. Reads the server, writes
        nothing to it."""
        self.outbox.unconfirm(self.server_id, "a verify of the server started and has not finished")
        self.scan()
        srv = self.server()
        ok = {"records": 0, "files": 0}
        differs: list[dict[str, Any]] = []
        missing: list[dict[str, Any]] = []
        on_server: dict[str, bool] = {}

        def bad_ref(it: Item) -> str | None:
            cls = _CLASSES.get(it.kind)
            if it.is_blob or cls not in FILE_REF_CLASSES:
                return None
            rec = self.station.meta.try_get(cls, it.ref)
            for ref in file_refs(rec) if rec is not None else ():
                if ref not in on_server:
                    on_server[ref] = bool(srv.blob.exists(ref))
                if not on_server[ref]:
                    return (f"names file {ref}, which the server does not hold" +
                            ("" if self._local_bytes(ref) is not None else "; nor does this station"))
            return None

        for r in self.outbox.rows(self.server_id):
            it = r.item
            if r.state != SYNCED:
                missing.append({"item": it.key, "state": r.state, "why": r.why})
                continue
            sent = r.pushed or it.digest
            here, there = self._local_digest(it), self._server_digest(srv, it)
            if here is not None and here == there:
                if (why := bad_ref(it)) is None:
                    ok["files" if it.is_blob else "records"] += 1
                    continue
                self._unmark(it, f"{why}: it waits for that file (sent again once the file is there)")
            elif there is None:
                why = "missing on the server (queued again)" + ("; missing on this station too" if here is None
                                                                  else "")
                self._unmark(it, self._found_why(it, sent, None))
            elif here is None:
                why = "missing on this station"
                if there != sent and not self._may_change_there(it):
                    why += "; and the server's copy is not what this station sent"
                    self._unmark(it, self._found_why(it, sent, there))
            else:
                why = "different on the server and on this station"
                if there == sent:
                    self._unmark(it, "changed on this station since it was sent (found by verify)")
                elif not self._may_change_there(it):
                    self._unmark(it, self._found_why(it, sent, there))
                else:
                    why += " (changed on the server: kept as the server has it)"
            differs.append({"item": it.key, "server_sha256": there, "station_sha256": here, "why": why})
        self.outbox.confirm(self.server_id)
        return {"server": self.server_id, "ok": ok, "differs": differs, "missing": missing,
                "same": not differs and not missing}
