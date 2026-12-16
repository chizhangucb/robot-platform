"""Spent start tokens, kept in the meta database so a restart cannot replay a token before it expires.

``SQLSpentTokens`` is what ``rplat.safety.tokens.SPENT`` writes through once bound (``rplat.store.spent``).
A token's id is the primary key, so spending is one INSERT: of two processes spending the same token at once,
exactly one succeeds.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import BigInteger, Column, MetaData, String, Table, delete, func, insert, select
from sqlalchemy.exc import IntegrityError
from rplat.stop_signals import whole

#: a token lives at most 120 s; rows are tiny, so keep them an hour past expiry
PRUNE_MARGIN_NS = 3600 * 1_000_000_000

_md = MetaData()
_spent = Table("spent_tokens", _md, Column("token_id", String(40), primary_key=True),
               Column("expires_at_ns", BigInteger, nullable=False, index=True),
               Column("spent_at_ns", BigInteger, nullable=False))


class SQLSpentTokens:
    def __init__(self, engine: Any, key: str = ""):
        self.engine = engine
        self.key = key or str(id(engine))  # names the database: two stores on one database share it
        from rplat.adapters.meta._sql import create_tables

        create_tables(engine, _md)  # safe when two first opens race (CHI-1027)

    @staticmethod
    def _db_now_ns(c: Any) -> Any:
        """The database server's clock in ns as an SQL expression (Postgres ``now()``; SQLite's clock is the
        file's host, the same machine)."""
        if c.dialect.name == "sqlite":
            return func.cast(func.strftime("%s", "now"), BigInteger) * 1_000_000_000
        return func.cast(func.extract("epoch", func.now()) * 1_000_000_000, BigInteger)

    @whole
    def is_spent(self, token_id: str) -> bool:
        with self.engine.connect() as c:
            return c.execute(select(_spent.c.token_id).where(_spent.c.token_id == token_id)).first() is not None

    @whole
    def spend(self, token_id: str, expires_at_ns: int, now_ns: int) -> bool:
        """Record the token as spent. False when it already was (in any process)."""
        with self.engine.begin() as c:
            # Past expiry is refused anyway, so old rows can go. Only rows whose recorded expiry is over
            # PRUNE_MARGIN_NS past the DATABASE's own clock: the caller's clock is never used for a delete, so a
            # station whose clock runs ahead cannot prune another station's live tokens.
            c.execute(delete(_spent).where(_spent.c.expires_at_ns <= self._db_now_ns(c) - PRUNE_MARGIN_NS))
        try:
            with self.engine.begin() as c:
                c.execute(insert(_spent).values(token_id=token_id, expires_at_ns=expires_at_ns, spent_at_ns=now_ns))
        except IntegrityError:
            return False
        return True
