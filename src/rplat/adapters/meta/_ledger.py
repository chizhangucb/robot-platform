"""The storage quota's usage tables, kept in the same database as the meta records.

Usage is kept per blob store (``store`` is the adapter plus bucket plus prefix, or root path): one row holds a
store's total, one row per (store, key) holds its stored size, the bytes the total counts for it, and how many
uploads are in flight. Every change is one transaction that first takes the store's write lock (an UPDATE of its
total row: a database write lock on SQLite, a row lock on Postgres) and only then reads, so concurrent
writers on one store are serialised and never act on a stale size. The row rules live in ``rplat.store.quota``.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import BigInteger, Column, Integer, MetaData, String, Table, delete, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from rplat.store.quota import (
    QuotaExceeded,
    QuotaUnavailable,
    Reservation,
    Row,
    UsageLedger,
    prefix_of,
    row_commit,
    row_keep,
    row_release,
    row_reserve,
    row_rollback,
)

_md = MetaData()
_stores = Table("blob_ledger_stores", _md, Column("store", String(1200), primary_key=True),
                Column("used", BigInteger, nullable=False))
_objects = Table("blob_ledger_objects", _md, Column("store", String(1200), primary_key=True),
                 Column("key", String(1024), primary_key=True), Column("prefix", String(255), nullable=False),
                 Column("size", BigInteger, nullable=True), Column("held", BigInteger, nullable=False),
                 Column("inflight", Integer, nullable=False))


class SQLLedger(UsageLedger):
    """The ledger of one blob store."""

    def __init__(self, engine: Any, store: str):
        self.engine, self.store = engine, store
        _md.create_all(engine)
        try:
            with engine.begin() as c:
                c.execute(insert(_stores).values(store=store, used=0))
        except IntegrityError:
            pass  # already there

    # ---- helpers, all inside one transaction ----
    def _lock(self, c: Any) -> int:
        """Take this store's write lock and return its total."""
        if c.execute(update(_stores).where(_stores.c.store == self.store).values(used=_stores.c.used)).rowcount != 1:
            raise QuotaUnavailable("this store's usage total is missing from the meta store")
        return int(c.execute(select(_stores.c.used).where(_stores.c.store == self.store)).scalar())

    def _row(self, c: Any, key: str) -> Row | None:
        r = c.execute(select(_objects.c.size, _objects.c.held, _objects.c.inflight)
                      .where(_objects.c.store == self.store, _objects.c.key == key)).first()
        return None if r is None else Row(None if r[0] is None else int(r[0]), int(r[1]), int(r[2]))

    def _write(self, c: Any, key: str, old: Row | None, new: Row | None, used: int) -> int:
        """Store ``new`` for ``key`` and move the total by the change in held bytes. Returns the new total."""
        where = (_objects.c.store == self.store, _objects.c.key == key)
        if new is None:
            if old is not None:
                c.execute(delete(_objects).where(*where))
        elif old is None:
            c.execute(insert(_objects).values(store=self.store, key=key, prefix=prefix_of(key), size=new.size,
                                              held=new.held, inflight=new.inflight))
        else:
            c.execute(update(_objects).where(*where).values(size=new.size, held=new.held, inflight=new.inflight))
        used = max(0, used + (new.held if new else 0) - (old.held if old else 0))
        c.execute(update(_stores).where(_stores.c.store == self.store).values(used=used))
        return used

    def _change(self, key: str, fn: Any, *args: Any) -> int:
        with self.engine.begin() as c:
            used = self._lock(c)
            old = self._row(c, key)
            if old is None:
                return 0
            self._write(c, key, old, fn(old, *args), used)
            return old.size or 0

    # ---- the ledger ----
    def reserve(self, key: str, size: int, cap: int | None) -> Reservation:
        with self.engine.begin() as c:
            used = self._lock(c)
            old = self._row(c, key)
            new = row_reserve(old, size)
            delta = new.held - (old.held if old else 0)
            if cap is not None and delta > 0 and used + delta > cap:
                raise QuotaExceeded(key, size, used, cap)
            after = self._write(c, key, old, new, used)
        return Reservation(key, size, old.size if old else None, delta, used, after)

    def commit(self, r: Reservation) -> None:
        self._change(r.key, row_commit, r.size)

    def rollback(self, r: Reservation) -> None:
        self._change(r.key, row_rollback)

    def keep(self, r: Reservation) -> None:
        self._change(r.key, row_keep, r.size)

    def release(self, key: str) -> int:
        return self._change(key, row_release)

    def used(self) -> int:
        with self.engine.connect() as c:
            v = c.execute(select(_stores.c.used).where(_stores.c.store == self.store)).scalar()
        if v is None:
            raise QuotaUnavailable("this store's usage total is missing from the meta store")
        return int(v)

    def by_prefix(self) -> dict[str, int]:
        with self.engine.connect() as c:
            rows = c.execute(select(_objects.c.prefix, func.sum(_objects.c.held))
                             .where(_objects.c.store == self.store).group_by(_objects.c.prefix)).all()
        return {p: int(n) for p, n in rows}

    def sizes(self) -> dict[str, int]:
        with self.engine.connect() as c:
            return {k: int(n) for k, n in c.execute(
                select(_objects.c.key, _objects.c.size).where(_objects.c.store == self.store,
                                                              _objects.c.size.is_not(None)))}

    def replace(self, sizes: dict[str, int]) -> None:
        with self.engine.begin() as c:
            self._lock(c)
            c.execute(delete(_objects).where(_objects.c.store == self.store))
            rows = [{"store": self.store, "key": k, "prefix": prefix_of(k), "size": n, "held": n, "inflight": 0}
                    for k, n in sizes.items()]
            for i in range(0, len(rows), 500):
                c.execute(insert(_objects), rows[i:i + 500])
            c.execute(update(_stores).where(_stores.c.store == self.store).values(used=sum(sizes.values())))
