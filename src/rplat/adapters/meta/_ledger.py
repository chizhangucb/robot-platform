"""The storage quota's usage tables, kept in the same database as the meta records.

Imported only when a SQL meta adapter is asked for its ledger, so discovery never pulls in SQLAlchemy.
One row holds the total; one row per blob key holds its size. A reservation is one transaction: the total
is raised only if it stays under the cap (``UPDATE ... WHERE used + delta <= cap``), which the database
serialises, so concurrent writers cannot both pass the cap.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import BigInteger, Column, MetaData, String, Table, case, delete, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from rplat.store.quota import QuotaExceeded, QuotaUnavailable, Reservation, UsageLedger, prefix_of

_md = MetaData()
_total = Table("blob_usage", _md, Column("name", String(20), primary_key=True), Column("used", BigInteger, nullable=False))
_objects = Table("blob_objects", _md, Column("key", String(1024), primary_key=True),
                 Column("prefix", String(255), nullable=False, index=True), Column("size", BigInteger, nullable=False))
_TOTAL = "total"


class SQLLedger(UsageLedger):
    def __init__(self, engine: Any):
        self.engine = engine
        _md.create_all(engine)
        try:
            with engine.begin() as c:
                c.execute(insert(_total).values(name=_TOTAL, used=0))
        except IntegrityError:
            pass  # already there

    def _used(self, c: Any) -> int:
        v = c.execute(select(_total.c.used).where(_total.c.name == _TOTAL)).scalar()
        if v is None:
            raise QuotaUnavailable("storage usage total is missing from the meta store")
        return int(v)

    def reserve(self, key: str, size: int, cap: int) -> Reservation:
        for attempt in range(3):
            try:
                with self.engine.begin() as c:
                    old = c.execute(select(_objects.c.size).where(_objects.c.key == key)).scalar()
                    delta = size - (int(old) if old is not None else 0)
                    t = _total.c.used
                    if delta > 0:
                        hit = c.execute(update(_total).where(_total.c.name == _TOTAL, t + delta <= cap)
                                        .values(used=t + delta)).rowcount
                        if hit == 0:
                            raise QuotaExceeded(key, size, self._used(c), cap)  # also raises if total is missing
                    else:
                        if c.execute(update(_total).where(_total.c.name == _TOTAL)
                                     .values(used=case((t + delta < 0, 0), else_=t + delta))).rowcount == 0:
                            raise QuotaUnavailable("storage usage total is missing from the meta store")
                    if old is None:
                        c.execute(insert(_objects).values(key=key, prefix=prefix_of(key), size=size))
                    else:
                        c.execute(update(_objects).where(_objects.c.key == key).values(size=size))
                    after = self._used(c)
                return Reservation(key, size, None if old is None else int(old), delta, after - delta, after)
            except IntegrityError:
                if attempt == 2:  # another writer inserted the same new key first: look again
                    raise
        raise AssertionError("unreachable")

    def revert(self, r: Reservation) -> None:
        with self.engine.begin() as c:
            cur = c.execute(select(_objects.c.size).where(_objects.c.key == r.key)).scalar()
            if cur is None or int(cur) != r.size:
                return  # someone else wrote the key since: leave the count high, `rplat storage check` fixes it
            if r.old is None:
                c.execute(delete(_objects).where(_objects.c.key == r.key))
            else:
                c.execute(update(_objects).where(_objects.c.key == r.key).values(size=r.old))
            t = _total.c.used
            c.execute(update(_total).where(_total.c.name == _TOTAL)
                      .values(used=case((t - r.delta < 0, 0), else_=t - r.delta)))

    def release(self, key: str) -> int:
        with self.engine.begin() as c:
            n = c.execute(select(_objects.c.size).where(_objects.c.key == key)).scalar()
            if n is None:
                return 0
            c.execute(delete(_objects).where(_objects.c.key == key))
            t = _total.c.used
            c.execute(update(_total).where(_total.c.name == _TOTAL)
                      .values(used=case((t - int(n) < 0, 0), else_=t - int(n))))
            return int(n)

    def used(self) -> int:
        with self.engine.connect() as c:
            return self._used(c)

    def by_prefix(self) -> dict[str, int]:
        with self.engine.connect() as c:
            rows = c.execute(select(_objects.c.prefix, func.sum(_objects.c.size)).group_by(_objects.c.prefix)).all()
        return {p: int(n) for p, n in rows}

    def sizes(self) -> dict[str, int]:
        with self.engine.connect() as c:
            return {k: int(n) for k, n in c.execute(select(_objects.c.key, _objects.c.size))}

    def replace(self, sizes: dict[str, int]) -> None:
        with self.engine.begin() as c:
            c.execute(delete(_objects))
            rows = [{"key": k, "prefix": prefix_of(k), "size": n} for k, n in sizes.items()]
            for i in range(0, len(rows), 500):
                c.execute(insert(_objects), rows[i:i + 500])
            c.execute(update(_total).where(_total.c.name == _TOTAL).values(used=sum(sizes.values())))
