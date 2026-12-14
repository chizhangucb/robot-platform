"""Persist spent start tokens through the meta store (ADR 0005: a token starts motion once).

``rplat.safety.tokens.SPENT`` keeps spent tokens in memory, so a restart forgot them and a token could start
motion again before it expired. ``bind_spent_tokens(meta)`` makes ``SPENT`` also write each spent token to the
meta database and read it back, so every process and every restart sees the same set. The safety API is
unchanged: ``TokenLedger`` gains ``bind``/``unbind`` and nothing else in ``rplat.safety`` moves.

A database that cannot be reached when a token is spent raises, so the start does not happen (it fails closed).
"""
from __future__ import annotations

import logging
from typing import Any

from rplat.safety.tokens import SPENT, TokenLedger

log = logging.getLogger(__name__)


def bind_spent_tokens(meta: Any, ledger: TokenLedger = SPENT) -> bool:
    """Back ``ledger`` (the process-wide ``SPENT`` by default) with ``meta``'s table of spent tokens.

    One store per process: the first ``Platform`` to bind wins, and a later one on a different database leaves the
    binding alone (a warning is logged), so a System 0 already running keeps recording spent tokens where it
    started. Returns True when ``ledger`` is bound to ``meta``'s database afterwards. False, binding nothing, for
    a meta store without a table of spent tokens, or an in-memory fake (a fake's tokens would leak from one test
    into the next; a test that wants them passes the fake's own ``spent_tokens()`` to ``ledger.bind``).
    """
    make = getattr(meta, "spent_tokens", None)
    if make is None or getattr(type(meta), "FAKE", False):
        return False
    try:
        ledger.bind(make())
    except RuntimeError as e:
        log.warning("%s", e)
        return False
    return True
