"""The SQLAlchemy record store behind the ``sqlite`` and ``postgres`` meta adapters. Imported only when one
of them is built, so discovery never pulls in SQLAlchemy.

Records are stored as JSON in a single ``records`` table keyed by (kind, id), with the common filter fields
promoted to indexed columns. ``find`` filters on any field.

- Every row has a ``version``, and every change to it is a compare-and-set (``UPDATE ... WHERE version = <the
  one read>``). ``update`` reads again and re-applies its own fields when it loses, so two simultaneous updates
  both land. A plain ``put`` writes the whole record it is given: it checks identity and frozen fields against
  what is stored, but it is last writer wins, so it can overwrite another process's change to a field. Change
  fields with ``update``; to replace a whole record you read, use ``get_versioned`` then ``put_expecting``, which
  refuses (``StaleVersion``) when the row moved since that read.
- A record cannot name a record of another workspace (checked on every put and update).
- ``links`` holds every id a record names, written in the same transaction as the record, for the lineage and
  impact queries (``rplat.store.lineage``).
- ``fences`` holds every id a fence event names (``rplat.store.integrity``: retention's ``raw_session_deleting``
  and ``raw_session_deleted``). A record that depends on a fenced id is refused inside its own write transaction,
  after the write took the database's write lock (SQLite) or a SHARE lock on ``fences`` (Postgres; a fence write
  takes ROW EXCLUSIVE, so the two never pass each other). A record that lands before the fence is seen by
  retention's recheck, which runs after the fence is committed.
- ``chain`` is a task or recipe's ``key#version``. A unique index on it makes one v1 per key and one record per
  version a database rule, not a check that two writers can both pass.
"""
from __future__ import annotations

import contextlib
import os
import threading
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Column,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    create_engine,
    delete,
    inspect,
    insert,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import declarative_base, sessionmaker

from rplat.schema import Event, Record, WriteOnce
from rplat.schema.base import to_utc
from rplat.store.integrity import (
    FENCE_EVENTS,
    StaleVersion,
    chain_key,
    chain_problem,
    Fenced,
    dependent_refs,
    duplicate_message,
    fence_ids,
    fence_owner,
    fenced_hits,
    foreign_message,
    frozen_changes,
    frozen_message,
    refs_by_kind,
    refs_of,
    touches_fences,
)
from rplat.stop_signals import whole

Base = declarative_base()


class UtcDateTime(TypeDecorator):
    """One canonical UTC form in the column, so equal instants compare equal on every backend.

    SQLite keeps a fixed-width UTC text with no offset; Postgres a ``timestamptz``. Naive values are refused.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        utc = to_utc(value)
        return utc.replace(tzinfo=None) if dialect.name == "sqlite" else utc

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


_PROMOTED = ("workspace_id", "station_id", "task_id", "session_id", "plan_id", "site_id")


class Row(Base):
    __tablename__ = "records"
    kind = Column(String(40), primary_key=True)
    id = Column(String(40), primary_key=True)
    created_at = Column(UtcDateTime, index=True)
    workspace_id = Column(String(40), index=True)
    station_id = Column(String(40), index=True)
    task_id = Column(String(40), index=True)
    session_id = Column(String(40), index=True)
    plan_id = Column(String(40), index=True)
    site_id = Column(String(40), index=True)
    body = Column(Text, nullable=False)
    version = Column(Integer, nullable=False, default=1, server_default="1")
    chain = Column(String(120), nullable=True)


Index("ix_kind_station", Row.kind, Row.station_id)
Index("uq_records_chain", Row.kind, Row.workspace_id, Row.chain, unique=True)


class Link(Base):
    """``src_id`` names ``dst_id`` in the field ``path``. ``dst_id`` need not be stored (a dangling reference)."""

    __tablename__ = "links"
    src_id = Column(String(40), primary_key=True)
    dst_id = Column(String(40), primary_key=True)
    src_kind = Column(String(40), nullable=False)
    workspace_id = Column(String(40), nullable=False)
    path = Column(String(200), nullable=False)


# covers the impact query: dst_id first, then everything it returns
Index("ix_links_dst", Link.dst_id, Link.workspace_id, Link.src_kind, Link.src_id, Link.path)
Index("ix_links_workspace_id", Link.workspace_id)


class Fence(Base):
    """``src_id``, a fence event (``rplat.store.integrity.FENCE_EVENTS``), fences ``dst_id``: no record that depends
    on ``dst_id`` may be written while the row is here."""

    __tablename__ = "fences"
    dst_id = Column(String(1100), primary_key=True)  # an id, or ``key:<blob key>``
    src_id = Column(String(40), primary_key=True)
    owner = Column(String(40), nullable=True)  # the session the fence event deletes


class Upgrade(Base):
    """A one-time upgrade step that has run on this database (``name``), so an open does not run it again."""

    __tablename__ = "store_upgrades"
    name = Column(String(80), primary_key=True)
    done_at = Column(UtcDateTime, nullable=False)


#: The fence backfill's row in ``store_upgrades`` (the Postgres migrations write it too).
FENCE_BACKFILL = "fences_backfill"
#: The Postgres advisory lock every table creation takes, so two first opens never race (CHI-1027).
_DDL_LOCK = 0x72706C6174  # "rplat"


def create_tables(engine: Any, metadata: Any) -> None:
    """``metadata.create_all`` that two processes can run at once on a new database (CHI-1027). A plain
    ``create_all`` checks then creates, so of two first opens one failed with "table records already exists". Here
    the check and the create run in one transaction that first takes the database's write lock (SQLite ``BEGIN
    IMMEDIATE``) or an advisory lock (Postgres, where DDL is transactional): the second opener waits, then finds the
    tables and creates nothing."""
    with engine.connect() as c:
        if c.dialect.name == "sqlite":
            c.exec_driver_sql("BEGIN IMMEDIATE")
        else:
            c.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _DDL_LOCK})
        metadata.create_all(c)
        c.commit()


_ATTEMPTS = 60  # a compare-and-set that loses retries from a fresh read; this many losses in a row is a bug


class SQLRecords:
    """Records in one SQL table. The meta adapters delegate every call here."""

    def __init__(self, url: str, connect_args: dict[str, Any] | None = None):
        kw: dict[str, Any] = {"connect_args": dict(connect_args or {})}
        self._sqlite = url.startswith("sqlite")
        if self._sqlite:
            kw["connect_args"]["check_same_thread"] = False
            kw["connect_args"].setdefault("timeout", 30)  # wait for another process's write instead of failing
        self.engine = create_engine(url, future=True, **kw)
        create_tables(self.engine, Base.metadata)
        have = {c["name"] for c in inspect(self.engine).get_columns("records")}
        if not {"version", "chain"} <= have:
            raise RuntimeError("this database has a records table from an older rplat (no version column): "
                               "use a fresh SQLite file or a fresh Postgres schema (supabase/migrations)")
        self.Session = sessionmaker(self.engine, future=True)
        # names the database this store writes to: a SQLite file by its real absolute path (the same file from
        # two working directories is one key), Postgres by host, port, database and schema, memory by itself
        u = self.engine.url
        if self._sqlite:
            self.key = "sqlite:" + (os.path.realpath(u.database) if u.database and u.database != ":memory:"
                                    else f"memory:{id(self.engine)}")
        else:
            self.key = f"{u.drivername.split('+')[0]}:{u.host}:{u.port or ''}/{u.database}|{(connect_args or {}).get('options', '')}"
        # one SQLite connection per process is shared by threads; a server database needs no such lock
        self._lock: Any = threading.RLock() if self._sqlite else contextlib.nullcontext()
        self._backfill_fences()

    @whole
    def _backfill_fences(self) -> None:
        """Fence rows for every fence event already stored (ADR 0015): a database from before the ``fences`` table
        gets them on its first open, so a session deleted or mid-delete before the upgrade stays fenced. It runs
        once per database: the transaction that writes the rows also writes ``store_upgrades`` row
        ``fences_backfill``, and an open that finds that row reads no event (CHI-999: the scan read every event
        body, about 165 ms per open at 200k events). Every fence event written since has its rows written in its
        own transaction, so nothing is left for a later open to find. Safe from two processes at once (a row that
        exists is skipped). The scan, the rows and the mark are one transaction that first takes the database's
        write lock (SQLite ``BEGIN IMMEDIATE``; Postgres ``SHARE`` on ``records`` then ``SHARE ROW EXCLUSIVE`` on
        ``fences``), so no event can land or change between the scan and the mark (Grok, D1 self-check: one
        written in that gap by a build from before the fences table was never fenced). The Postgres migration
        ``20261216000000_fences.sql`` does the same in SQL, and ``20261217000000_store_upgrades.sql`` runs that scan
        again under the same locks and writes the mark in its transaction (D1 round 2, G2: a deletion stored by an
        older rplat between the two files is covered by the mark's own scan)."""
        if self._upgraded(FENCE_BACKFILL):
            return
        if self._sqlite:
            from sqlalchemy.dialects.sqlite import insert as upsert
        else:
            from sqlalchemy.dialects.postgresql import insert as upsert
        with self._lock, self.Session.begin() as s:
            if self._sqlite:
                s.execute(text("BEGIN IMMEDIATE"))
            else:  # records first, then fences: the order every writer takes them in, so no deadlock
                s.execute(text("LOCK TABLE records IN SHARE MODE"))
                s.execute(text("LOCK TABLE fences IN SHARE ROW EXCLUSIVE MODE"))
            if s.get(Upgrade, FENCE_BACKFILL) is not None:
                return  # another process ran it while this one waited for the lock
            events = [x for x in (Event.model_validate_json(b) for b in self._fence_bodies(s)) if fence_ids(x)]
            rows = [{"dst_id": d, "src_id": e.id, "owner": fence_owner(e)}
                    for e in events for d in fence_ids(e) or ()]
            for i in range(0, len(rows), 500):
                s.execute(upsert(Fence).values(rows[i:i + 500]).on_conflict_do_nothing())
            s.execute(upsert(Upgrade).values(name=FENCE_BACKFILL, done_at=datetime.now(timezone.utc))
                      .on_conflict_do_nothing())

    def _upgraded(self, name: str) -> bool:
        """Whether the one-time upgrade step ``name`` has run on this database (one primary key read)."""
        with self.Session() as s:
            return s.get(Upgrade, name) is not None

    @staticmethod
    def _fence_bodies(s: Any) -> list[str]:
        """Every stored event body of a fence type, read in the session ``s`` (under the backfill's lock)."""
        like = [Row.body.like(f'%"type":"{t}"%') for t in sorted(FENCE_EVENTS)]
        return list(s.scalars(select(Row.body).where(Row.kind == "event", or_(*like))))

    def _row(self, r: Record) -> dict[str, Any]:
        d = {"kind": r.record_kind(), "id": r.id, "created_at": r.created_at,
             "workspace_id": r.workspace_id, "body": r.model_dump_json()}
        for f in _PROMOTED:
            if f != "workspace_id":
                d[f] = getattr(r, f, None)
        return d

    def _set_links(self, s: Any, record: Record) -> None:
        s.execute(delete(Link).where(Link.src_id == record.id))
        links = [{"src_id": record.id, "dst_id": dst, "src_kind": record.record_kind(),
                  "workspace_id": record.workspace_id, "path": path[:200]}
                 for dst, path in refs_of(record).items()]
        if links:
            s.execute(insert(Link), links)
        if touches_fences(record):
            s.execute(delete(Fence).where(Fence.src_id == record.id))
            fenced = [{"dst_id": d, "src_id": record.id, "owner": fence_owner(record)}
                      for d in fence_ids(record) or ()]
            if fenced:
                s.execute(insert(Fence), fenced)

    def _check_fence(self, s: Any, record: Record) -> None:
        """Refuse ``record`` if it depends on a fenced id. Runs inside the write transaction, after the record's
        own write: SQLite holds its write lock by then, so no fence can commit between this read and the commit;
        Postgres takes a SHARE lock on ``fences`` first, which a fence write (ROW EXCLUSIVE) waits for."""
        refs = dependent_refs(record)
        if not refs:
            return
        if not self._sqlite:
            s.execute(text("LOCK TABLE fences IN SHARE MODE"))
        owners: dict[str, set[str | None]] = {}
        for i in range(0, len(refs), 500):
            for dst, owner in s.execute(select(Fence.dst_id, Fence.owner).where(Fence.dst_id.in_(refs[i:i + 500]))):
                owners.setdefault(dst, set()).add(owner)
        hits = fenced_hits(record, owners)
        if hits:
            raise Fenced(record, hits)

    def _check_refs(self, record: Record) -> None:
        """Refuse a record that names a record stored in another workspace."""
        with self.Session() as s:
            for kind, ids in refs_by_kind(record).items():
                for dst, ws in s.execute(select(Row.id, Row.workspace_id).where(Row.kind == kind, Row.id.in_(ids))):
                    if ws != record.workspace_id:
                        raise ValueError(foreign_message(record, dst))

    @whole
    def put(self, record: Record) -> Record:
        self._check_refs(record)
        row = self._row(record)
        if isinstance(record, WriteOnce):
            return self._put_write_once(record, row)
        return self._put_mutable(record, row)

    @whole
    def get_versioned(self, cls: type[Record], id: str) -> tuple[Record, int]:
        """The record and the row version it was read at, for ``put_expecting``."""
        with self.Session() as s:
            row = s.get(Row, (cls.record_kind(), id))
            if row is None:
                raise KeyError(f"{cls.record_kind()} {id} not found")
            return cls.model_validate_json(row.body), int(row.version)

    @whole
    def put_expecting(self, record: Record, version: int) -> Record:
        """Replace a stored mutable record only if its row is still at ``version``. ``StaleVersion`` if not."""
        if isinstance(record, WriteOnce):
            raise TypeError(f"{record.record_kind()} is write-once: it has no versions to expect")
        self._check_refs(record)
        return self._put_mutable(record, self._row(record), expect=version)

    def _put_mutable(self, record: Record, row: dict[str, Any], expect: int | None = None) -> Record:
        """Read the stored row, check identity and frozen fields, then write it back only if its version is still
        the one read (compare-and-set). A different writer winning in between sends this one round again; a new
        row is a plain INSERT where the primary key decides."""
        cls = type(record)
        changes = {k: v for k, v in row.items() if k not in ("kind", "id", "workspace_id", "created_at")}
        for _ in range(_ATTEMPTS):
            try:
                with self._lock, self.Session.begin() as s:
                    cur = s.execute(select(Row.body, Row.version).where(
                        Row.kind == row["kind"], Row.id == row["id"])).first()
                    if cur is None:
                        if expect is not None:
                            raise KeyError(f"{row['kind']} {row['id']} not found")
                        s.add(Row(**row, version=1))
                        s.flush()
                        self._check_fence(s, record)
                        self._set_links(s, record)
                        return record
                    stored = cls.model_validate_json(cur.body)
                    if stored.workspace_id != record.workspace_id or stored.created_at != record.created_at:
                        raise ValueError(f"{row['kind']} {row['id']}: a put cannot change workspace_id or created_at")
                    if bad := frozen_changes(stored, record):
                        raise ValueError(frozen_message(record, bad))
                    if expect is not None and cur.version != expect:
                        raise StaleVersion(f"{row['kind']} {row['id']} changed since it was read "
                                           f"(version {cur.version}, expected {expect})")
                    if self._cas(s, row["kind"], row["id"], cur.version, changes):
                        self._check_fence(s, record)
                        self._set_links(s, record)
                        return record
                    if expect is not None:
                        raise StaleVersion(f"{row['kind']} {row['id']} changed since it was read")
            except IntegrityError:
                continue  # another writer inserted first: read what it wrote
        raise RuntimeError(f"{row['kind']} {row['id']}: could not write after {_ATTEMPTS} tries")

    @staticmethod
    def _cas(s: Any, kind: str, id: str, version: int, changes: dict[str, Any]) -> bool:
        return s.execute(update(Row).where(Row.kind == kind, Row.id == id, Row.version == version)
                         .values(**changes, version=version + 1)).rowcount == 1

    def _put_write_once(self, record: Record, row: dict[str, Any]) -> Record:
        """Plain INSERT, never merge: the primary key decides which writer was first, across store instances."""
        if problem := chain_problem(record, self.try_get):
            raise ValueError(problem)
        try:
            with self._lock, self.Session.begin() as s:
                s.add(Row(**row, version=1, chain=chain_key(record)))
                s.flush()
                self._check_fence(s, record)
                self._set_links(s, record)
        except IntegrityError:
            with self.Session() as s:
                old = s.get(Row, (row["kind"], row["id"]))
            if old is None:
                if chain_key(record) is not None:
                    raise ValueError(duplicate_message(record)) from None
                raise
            if type(record).model_validate_json(old.body) == record:
                return record  # an equal record again (a retried or concurrent sync): nothing changes
            raise ValueError(f"{row['kind']} {row['id']} is write-once and already stored") from None
        return record

    @whole
    def put_if_unmoved(self, record: Record | None, expect: dict[tuple[str, str], int | None]) -> Record | None:
        """Insert ``record`` as a new row (``None``: insert nothing; never a merge: an existing row must be equal)
        only if every ``(kind, id)`` row in ``expect`` is still at the version given (``None``: not stored). One
        transaction that takes the database's write lock before it reads (SQLite ``BEGIN IMMEDIATE``, Postgres
        ``SHARE ROW EXCLUSIVE`` on ``records``), so no write to those rows lands between the check and the insert.
        ``StaleVersion`` names every row that moved, and nothing is written. Hold it briefly: every other writer of
        this database waits for it."""
        once = isinstance(record, WriteOnce)
        if record is not None:
            self._check_refs(record)
            if once and (problem := chain_problem(record, self.try_get)):
                raise ValueError(problem)
        try:
            with self._lock, self.Session.begin() as s:
                s.execute(text("BEGIN IMMEDIATE") if self._sqlite
                          else text("LOCK TABLE records IN SHARE ROW EXCLUSIVE MODE"))
                by_kind: dict[str, list[str]] = {}
                for kind, id_ in expect:
                    by_kind.setdefault(kind, []).append(id_)
                now: dict[tuple[str, str], int | None] = {}
                for kind, ids in by_kind.items():
                    for i in range(0, len(ids), 500):
                        for id_, v in s.execute(select(Row.id, Row.version).where(Row.kind == kind,
                                                                                    Row.id.in_(ids[i:i + 500]))):
                            now[(kind, id_)] = int(v)
                moved = sorted(k for k, v in expect.items() if now.get(k) != v)
                if moved:
                    raise StaleVersion("written since they were read: " + ", ".join(
                        f"{k} {i} (version {now.get((k, i))}, expected {expect[(k, i)]})" for k, i in moved))
                if record is not None:
                    s.add(Row(**self._row(record), version=1, chain=chain_key(record) if once else None))
                    s.flush()
                    self._check_fence(s, record)
                    self._set_links(s, record)
        except IntegrityError:
            with self.Session() as s:
                old = s.get(Row, (record.record_kind(), record.id))
            if old is not None and type(record).model_validate_json(old.body) == record:
                return record
            raise ValueError(f"{record.record_kind()} {record.id} is already stored, with other fields") from None
        return record

    @contextlib.contextmanager
    def hold_writes(self, timeout_s: float) -> Any:
        """Hold every writer of the database off, from any process, and yield a function that lists every stored
        row as ``(kind, id, body)``, read under the hold. SQLite: one ``BEGIN EXCLUSIVE`` transaction, taken within
        ``timeout_s`` or ``WritesBusy`` (never a wait for ever); a write by anyone else waits until the block ends.
        Nothing is written; the transaction is rolled back. Postgres: ``HoldUnsupported``."""
        from sqlalchemy.exc import OperationalError

        from rplat.store.integrity import HoldUnsupported, WritesBusy

        if not self._sqlite:
            raise HoldUnsupported(f"{self.engine.dialect.name} meta store: holding every writer off is not built "
                                  "for it (other hosts write to it)")
        with self.engine.connect() as c:
            before = c.exec_driver_sql("PRAGMA busy_timeout").scalar()
            c.exec_driver_sql(f"PRAGMA busy_timeout = {max(0, int(timeout_s * 1000))}")
            try:
                try:
                    c.exec_driver_sql("BEGIN EXCLUSIVE")
                except OperationalError as e:
                    raise WritesBusy(f"the meta store's write lock was not free within {timeout_s:g} s "
                                     f"({e.orig})") from None
                try:
                    yield lambda: iter(c.exec_driver_sql("SELECT kind, id, body FROM records").all())
                finally:
                    c.rollback()
            finally:
                c.exec_driver_sql(f"PRAGMA busy_timeout = {int(before)}")

    @whole
    def get(self, cls: type[Record], id: str) -> Record:
        with self.Session() as s:
            row = s.get(Row, (cls.record_kind(), id))
            if row is None:
                raise KeyError(f"{cls.record_kind()} {id} not found")
            return cls.model_validate_json(row.body)

    @whole
    def try_get(self, cls: type[Record], id: str | None) -> Record | None:
        if not id:
            return None
        try:
            return self.get(cls, id)
        except KeyError:
            return None

    @whole
    def find(self, cls: type[Record], **where: Any) -> list[Record]:
        q = select(Row).where(Row.kind == cls.record_kind())
        rest = {}
        for k, v in where.items():
            if k in _PROMOTED:
                q = q.where(getattr(Row, k) == v)
            else:
                rest[k] = v
        q = q.order_by(Row.created_at)
        with self.Session() as s:
            out = [cls.model_validate_json(r.body) for r in s.scalars(q)]
        if rest:
            out = [r for r in out if all(_get(r, k) == v for k, v in rest.items())]
        return out

    def all(self, cls: type[Record]) -> list[Record]:
        return self.find(cls)

    @whole
    def update(self, cls: type[Record], id: str, **fields: Any) -> Record:
        """Change ``fields`` of the stored record as it is now. Two updates at once, from any number of
        processes, both land: the one that finds the row changed under it reads again and applies its fields."""
        for _ in range(_ATTEMPTS):
            with self._lock, self.Session.begin() as s:
                cur = s.execute(select(Row.body, Row.version).where(
                    Row.kind == cls.record_kind(), Row.id == id)).first()
                if cur is None:
                    raise KeyError(f"{cls.record_kind()} {id} not found")
                new = cls.model_validate_json(cur.body).model_copy(update=fields)
                new = cls.model_validate(new.model_dump())  # re-validate
                self._check_refs(new)
                changes = {k: v for k, v in self._row(new).items()
                           if k not in ("kind", "id", "workspace_id", "created_at")}
                if self._cas(s, cls.record_kind(), id, cur.version, changes):
                    self._check_fence(s, new)
                    self._set_links(s, new)
                    return new
        raise RuntimeError(f"{cls.record_kind()} {id}: could not update after {_ATTEMPTS} tries")

    # ---- references, for lineage and impact ----

    @whole
    def referrers(self, dst_id: str, workspace_id: str | None = None) -> list[tuple[str, str, str]]:
        """``(kind, id, field path)`` of every stored record that names ``dst_id``, oldest first."""
        q = select(Link.src_kind, Link.src_id, Link.path).where(Link.dst_id == dst_id)
        if workspace_id is not None:
            q = q.where(Link.workspace_id == workspace_id)
        with self.Session() as s:
            rows = [(k, i, p) for k, i, p in s.execute(q)]
        return sorted(rows, key=lambda r: (r[0], r[1]))

    @whole
    def referrers_many(self, dst_ids: list[str], workspace_id: str | None = None) -> list[tuple[str, str, str, str]]:
        """``(dst id, kind, id, field path)`` for every record naming any of ``dst_ids``: one query per 500 ids,
        answered from the covering index ``ix_links_dst`` without reading the table."""
        out: list[tuple[str, str, str, str]] = []
        with self.Session() as s:
            for i in range(0, len(dst_ids), 500):
                q = select(Link.dst_id, Link.src_kind, Link.src_id, Link.path).where(
                    Link.dst_id.in_(dst_ids[i:i + 500]))
                if workspace_id is not None:
                    q = q.where(Link.workspace_id == workspace_id)
                out += [tuple(r) for r in s.execute(q)]
        return sorted(out)

    def spent_tokens(self) -> Any:
        from rplat.adapters.meta._spent import SQLSpentTokens

        return SQLSpentTokens(self.engine, self.key)


def _get(obj: Any, dotted: str) -> Any:
    for part in dotted.split("__"):
        obj = getattr(obj, part) if not isinstance(obj, dict) else obj.get(part)
    return obj
