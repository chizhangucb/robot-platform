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
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from rplat import yamlfile
from rplat.config import CHOOSABLE, Config, ConfigError
from rplat.schema import ALL_RECORDS, Event, Record, Session, WriteOnce
from rplat.slots import check_key
from rplat.station.buffer import BLOB, PENDING, REC, REFUSED, SYNCED, Item, Outbox, Row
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
    counts: dict[str, int] = field(default_factory=dict)
    pending: list[dict[str, Any]] = field(default_factory=list)
    refusals: list[dict[str, Any]] = field(default_factory=list)
    local_only: dict[str, int] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        """0 everything is on the server, 3 something is still buffered, 4 the server refused something."""
        if self.counts.get(PENDING):
            return 3
        return 4 if self.counts.get(REFUSED) else 0

    def to_dict(self) -> dict[str, Any]:
        s = self.sending_s
        return {"server": self.server, "passes": self.passes, "records": self.records, "blobs": self.blobs,
                "bytes": self.bytes, "refused_now": self.refused, "seconds": round(self.seconds, 3),
                "sending_s": round(s, 3), "bytes_per_s": round(self.bytes / s, 1) if s > 0 else None,
                "records_per_s": round(self.records / s, 1) if s > 0 else None, "stopped": self.stopped,
                "counts": self.counts, "pending": self.pending, "refused": self.refusals,
                "local_only": self.local_only, "exit_code": self.exit_code}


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
        stat = f"{st.st_size}:{st.st_mtime_ns}:{st.st_ino}"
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
        keys = set(self.station.blob.list())
        items += [self._store_item(k) for k in sorted(keys)]
        for s in sessions:
            for k in session_keys(s):
                if k not in keys and (p := self._session_file(k)) is not None:
                    keys.add(k)
                    items.append(self._file_item(k, p))
        got = self.outbox.offer(self.server_id, items)
        rep.items, rep.new, rep.changed = len(items), got["new"], got["changed"]
        rep.seconds = time.monotonic() - t0
        return rep

    def _read_local(self, key: str) -> bytes:
        blob = self.station.blob
        with contextlib.suppress(KeyError):
            if blob.exists(key):
                return blob.get(key)
        p = self._session_file(key)
        try:
            if p is not None:
                return p.read_bytes()
        except FileNotFoundError:
            pass
        # waits, not refused: a file put back (restored from a backup) goes with the next pass
        raise _Wait(f"file {key} is gone from this station; it goes if it comes back")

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

    def _push_blob(self, srv: Any, it: Item, owner: dict[str, Session], fences: dict[str, bool]) -> tuple[int, str]:
        key = it.ref
        data = self._read_local(key)  # read once: these exact bytes are hashed, checked and sent
        digest = sha256(data)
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
        if srv.blob.exists(key):
            if sha256(srv.blob.get(key)) == digest:
                return 0, digest  # already there (a replay): no write, no storage charge
            raise _Refuse(f"the server holds other bytes under {key}; not overwritten")
        srv.blob.put(key, data)  # behind the server's storage cap
        # read back: a short write, or a writer that lands under the same key after this upload, ends refused,
        # never synced. A writer between the exists() above and this put is not caught: the blob slot has no
        # conditional put. Keys name unique ids (station, snapshot, session, checkpoint), so another writer of the
        # same key holds the same bytes, and one sync per station runs at a time (Outbox.lock).
        if sha256(srv.blob.get(key)) != digest:
            raise _Refuse(f"the server holds other bytes under {key} right after the upload (another writer, or a "
                          "short write); not marked synced")
        if ses is not None and self._fenced(srv, ses.id, fences):
            # retention fenced the session while this file went up. A fence committed after this check sees the
            # file in retention's own recheck; one committed before it is seen here, and the upload is taken back.
            srv.blob.delete(key)
            raise _Refuse(self._fence_message(ses.id) + " (fenced during the upload; the upload was taken back)")
        return len(data), digest

    def _holds(self, srv: Any, rec: Record, state: dict[str, Row]) -> None:
        if isinstance(rec, Session):
            for k in session_keys(rec):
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
                    n, digest = self._push_blob(srv, it, owner, fences)
                    rep.blobs, rep.bytes = rep.blobs + 1, rep.bytes + n
                else:
                    digest = self._push_record(srv, it, state, fences)
                    rep.records += 1
            except _Refuse as e:
                self.outbox.refuse(self.server_id, it, str(e))
                state[it.key] = replace(row, state=REFUSED, why=str(e))
                rep.refused += 1
                continue
            except _Wait as e:
                self.outbox.wait(self.server_id, it, str(e), attempted=False)
                state[it.key] = replace(row, why=str(e))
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
        while True:
            sc = self.scan()
            p = self.push(deadline=end if wait_s > 0 else None)
            on_pass(p)
            rep.passes += 1
            rep.records, rep.blobs, rep.bytes = rep.records + p.records, rep.blobs + p.blobs, rep.bytes + p.bytes
            rep.refused += p.refused
            rep.sending_s += p.seconds
            rep.stopped, rep.local_only = p.stopped, sc.local_only
            if not self.outbox.counts(self.server_id)[PENDING] or clock() >= end or should_stop():
                break
            sleep(max(0.0, min(interval_s, end - clock())))
        rep.seconds = clock() - t0
        rep.counts = self.outbox.counts(self.server_id)
        rep.pending = _brief(self.outbox.rows(self.server_id, PENDING))
        rep.refusals = _brief(self.outbox.rows(self.server_id, REFUSED))
        return rep

    def verify(self) -> dict[str, Any]:
        """Check every item against the server: a synced item must be there with exactly the content sent and the
        station still holds; anything not synced is listed with why. Reads the server, writes nothing to it."""
        self.scan()
        srv = self.server()
        ok = {"records": 0, "files": 0}
        differs: list[dict[str, Any]] = []
        missing: list[dict[str, Any]] = []
        for r in self.outbox.rows(self.server_id):
            it = r.item
            if r.state != SYNCED:
                missing.append({"item": it.key, "state": r.state, "why": r.why})
                continue
            if it.is_blob:
                try:
                    got = sha256(srv.blob.get(it.ref))
                except KeyError:
                    got = None
                if got != r.pushed or got != it.digest:
                    differs.append({"item": it.key, "server_sha256": got, "station_sha256": it.digest})
                    continue
                ok["files"] += 1
            else:
                cur = srv.meta.try_get(_CLASSES[it.kind], it.ref)
                got = record_digest(cur) if cur is not None else None
                if got != r.pushed or got != it.digest:
                    differs.append({"item": it.key, "server_sha256": got, "station_sha256": it.digest})
                    continue
                ok["records"] += 1
        return {"server": self.server_id, "ok": ok, "differs": differs, "missing": missing,
                "same": not differs and not missing}
