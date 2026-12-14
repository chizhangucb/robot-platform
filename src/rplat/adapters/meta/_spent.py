"""Spent start tokens, kept in the meta database so a restart cannot replay a token before it expires.

``SQLSpentTokens`` is what ``rplat.safety.tokens.SPENT`` writes through once bound (``rplat.store.spent``).
A token's id is the primary key, so spending is one INSERT: of two processes spending the same token at once,
exactly one succeeds.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import BigInteger, Column, MetaData, String, Table, delete, insert, select
from sqlalchemy.exc import IntegrityError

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
        _md.create_all(engine)

    def is_spent(self, token_id: str) -> bool:
        with self.engine.connect() as c:
            return c.execute(select(_spent.c.token_id).where(_spent.c.token_id == token_id)).first() is not None

    def spend(self, token_id: str, expires_at_ns: int, now_ns: int) -> bool:
        """Record the token as spent. False when it already was (in any process)."""
        with self.engine.begin() as c:
            # Past expiry is refused anyway, so old rows can go. Only rows expired for PRUNE_MARGIN_NS by this
            # caller's clock: a station whose clock runs ahead must not prune another station's live tokens.
            c.execute(delete(_spent).where(_spent.c.expires_at_ns <= now_ns - PRUNE_MARGIN_NS))
        try:
            with self.engine.begin() as c:
                c.execute(insert(_spent).values(token_id=token_id, expires_at_ns=expires_at_ns, spent_at_ns=now_ns))
        except IntegrityError:
            return False
        return True
