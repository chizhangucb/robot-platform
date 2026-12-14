"""Spent start tokens, kept in the meta database so a restart cannot replay a token before it expires.

``SQLSpentTokens`` is what ``rplat.safety.tokens.SPENT`` writes through once bound (``rplat.store.spent``).
A token's id is the primary key, so spending is one INSERT: of two processes spending the same token at once,
exactly one succeeds.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import BigInteger, Column, MetaData, String, Table, delete, insert, select
from sqlalchemy.exc import IntegrityError

_md = MetaData()
_spent = Table("spent_tokens", _md, Column("token_id", String(40), primary_key=True),
               Column("expires_at_ns", BigInteger, nullable=False, index=True),
               Column("spent_at_ns", BigInteger, nullable=False))


class SQLSpentTokens:
    def __init__(self, engine: Any):
        self.engine = engine
        _md.create_all(engine)

    def is_spent(self, token_id: str) -> bool:
        with self.engine.connect() as c:
            return c.execute(select(_spent.c.token_id).where(_spent.c.token_id == token_id)).first() is not None

    def spend(self, token_id: str, expires_at_ns: int, now_ns: int) -> bool:
        """Record the token as spent. False when it already was (in any process)."""
        with self.engine.begin() as c:
            c.execute(delete(_spent).where(_spent.c.expires_at_ns <= now_ns))  # past expiry: refused anyway
        try:
            with self.engine.begin() as c:
                c.execute(insert(_spent).values(token_id=token_id, expires_at_ns=expires_at_ns, spent_at_ns=now_ns))
        except IntegrityError:
            return False
        return True
