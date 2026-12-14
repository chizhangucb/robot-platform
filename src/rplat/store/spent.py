"""Persist spent start tokens through the meta store (ADR 0005: a token starts motion once).

``rplat.safety.tokens.SPENT`` keeps spent tokens in memory, so a restart forgot them and a token could start
motion again before it expired. ``bind_spent_tokens(meta)`` makes ``SPENT`` also write each spent token to the
meta database and read it back, so every process and every restart sees the same set. The safety API is
unchanged: ``TokenLedger`` gains ``bind``/``unbind`` and nothing else in ``rplat.safety`` moves.

A database that cannot be reached when a token is spent raises, so the start does not happen (it fails closed).
"""
from __future__ import annotations

from typing import Any

from rplat.safety.tokens import SPENT, TokenLedger


def bind_spent_tokens(meta: Any, ledger: TokenLedger = SPENT) -> bool:
    """Back ``ledger`` (the process-wide ``SPENT`` by default) with ``meta``'s table of spent tokens.

    Returns False and binds nothing for a meta store without one, or an in-memory fake (a fake's tokens would
    leak from one test into the next; a test that wants them passes the fake's own ``spent_tokens()`` to
    ``ledger.bind``).
    """
    make = getattr(meta, "spent_tokens", None)
    if make is None or getattr(type(meta), "FAKE", False):
        return False
    ledger.bind(make())
    return True
