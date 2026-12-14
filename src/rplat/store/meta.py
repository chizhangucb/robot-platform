"""Metadata store adapters. One SQLAlchemy implementation serves SQLite (default,
offline) and Postgres (Supabase or self-hosted) by URL.

Records are stored as JSON in a single ``records`` table keyed by (kind, id), with
the common filter fields promoted to indexed columns. ``find`` filters on any field.
"""
from __future__ import annotations

import threading
from typing import Any

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Index, String, Text, TypeDecorator, create_engine, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import declarative_base, sessionmaker

from rplat.schema import Record, WriteOnce
from rplat.schema.base import to_utc
from rplat.slots import MetaStore, register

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
_PROMOTED = ("station_id", "task_id", "session_id", "plan_id", "site_id")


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


Index("ix_kind_station", Row.kind, Row.station_id)


class _SQLStore(MetaStore):
    def __init__(self, url: str):
        kw: dict[str, Any] = {}
        if url.startswith("sqlite"):
            kw["connect_args"] = {"check_same_thread": False}
        self.engine = create_engine(url, future=True, **kw)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, future=True)
        self._lock = threading.RLock()

    def _row(self, r: Record) -> dict[str, Any]:
        d = {"kind": r.record_kind(), "id": r.id, "created_at": r.created_at,
             "workspace_id": r.workspace_id, "body": r.model_dump_json()}
        for f in _PROMOTED:
            d[f] = getattr(r, f, None)
        return d

    def put(self, record: Record) -> Record:
        row = self._row(record)
        if isinstance(record, WriteOnce):
            return self._put_write_once(record, row)
        return self._put_mutable(record, row)

    def _put_mutable(self, record: Record, row: dict[str, Any]) -> Record:
        """Identity check and write in one statement, so no other store can slip in between.

        An UPDATE that matches only a row with the same workspace_id and created_at; when it matches nothing, a
        plain INSERT where the primary key decides. If that INSERT loses to another writer, the stored row is
        checked: a different identity is refused, the same identity goes round once more to update it.
        """
        changes = {k: v for k, v in row.items() if k not in ("kind", "id", "workspace_id", "created_at")}
        for _ in range(2):
            try:
                with self._lock, self.Session.begin() as s:
                    done = s.execute(
                        update(Row)
                        .where(Row.kind == row["kind"], Row.id == row["id"],
                               Row.workspace_id == row["workspace_id"], Row.created_at == row["created_at"])
                        .values(**changes)
                    ).rowcount
                    if done == 1:
                        return record
                    s.add(Row(**row))
                return record
            except IntegrityError:
                with self.Session() as s:
                    old = s.get(Row, (row["kind"], row["id"]))
                if old is None:
                    raise
                stored = type(record).model_validate_json(old.body)
                if stored.workspace_id != record.workspace_id or stored.created_at != record.created_at:
                    raise ValueError(
                        f"{row['kind']} {row['id']}: a put cannot change workspace_id or created_at") from None
        raise RuntimeError(f"{row['kind']} {row['id']}: stored row has the same identity but could not be updated")

    def _put_write_once(self, record: Record, row: dict[str, Any]) -> Record:
        """Plain INSERT, never merge: the primary key decides which writer was first, across store instances."""
        try:
            with self._lock, self.Session.begin() as s:
                s.add(Row(**row))
        except IntegrityError:
            with self.Session() as s:
                old = s.get(Row, (row["kind"], row["id"]))
            if old is None:
                raise
            if type(record).model_validate_json(old.body) == record:
                return record  # an equal record again (a retried or concurrent sync): nothing changes
            raise ValueError(f"{row['kind']} {row['id']} is write-once and already stored") from None
        return record

    def get(self, cls: type[Record], id: str) -> Record:
        with self.Session() as s:
            row = s.get(Row, (cls.record_kind(), id))
            if row is None:
                raise KeyError(f"{cls.record_kind()} {id} not found")
            return cls.model_validate_json(row.body)

    def try_get(self, cls: type[Record], id: str | None) -> Record | None:
        if not id:
            return None
        try:
            return self.get(cls, id)
        except KeyError:
            return None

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

    def update(self, cls: type[Record], id: str, **fields: Any) -> Record:
        with self._lock:
            cur = self.get(cls, id)
            new = cur.model_copy(update=fields)
            new = cls.model_validate(new.model_dump())  # re-validate
            self.put(new)
            return new


def _get(obj: Any, dotted: str) -> Any:
    for part in dotted.split("__"):
        obj = getattr(obj, part) if not isinstance(obj, dict) else obj.get(part)
    return obj


@register("meta", "sqlite")
class SQLiteStore(_SQLStore):
    def __init__(self, path: str = ":memory:"):
        super().__init__("sqlite://" if path == ":memory:" else f"sqlite:///{path}")


@register("meta", "postgres")
class PostgresStore(_SQLStore):
    """Postgres, including Supabase (use its connection string)."""
    REQUIRES = ["env:RPLAT_PG_URL", "pkg:psycopg"]

    def __init__(self, url: str | None = None):
        import os
        url = url or os.environ["RPLAT_PG_URL"]
        if url.startswith("postgres://"):
            url = "postgresql+psycopg://" + url[len("postgres://"):]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://"):]
        super().__init__(url)
