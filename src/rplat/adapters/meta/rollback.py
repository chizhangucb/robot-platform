"""Roll back one derivation row a generate stored and then failed to finish.

Write-once rows are not edited through the meta slot. This removes the row, its links and its fences, and only
that row. A missing row is left missing. The caller is the generate cleanup, after it has decided the publish
did not finish.
"""
from __future__ import annotations

from typing import Any

from rplat.stop_signals import whole


@whole
def forget_derivation(meta: Any, derivation_id: str) -> None:
    store = meta
    while hasattr(store, "store"):
        store = store.store
    kind = "derivation"
    db = getattr(store, "_db", None)
    if db is not None and hasattr(db, "rows"):
        with db.lock:
            db.rows.pop((kind, derivation_id), None)
            db.versions.pop((kind, derivation_id), None)
            for srcs in db.links.values():
                srcs.pop(derivation_id, None)
            for srcs in getattr(db, "fences", {}).values():
                srcs.pop(derivation_id, None)
        return
    sql = db if db is not None and hasattr(db, "Session") else store
    if not hasattr(sql, "Session"):
        raise ValueError(f"cannot roll back derivation {derivation_id}: the meta store has no row table")
    from sqlalchemy import delete

    from rplat.adapters.meta._sql import Fence, Link, Row

    with sql._lock, sql.Session.begin() as s:
        s.execute(delete(Link).where(Link.src_id == derivation_id))
        s.execute(delete(Fence).where(Fence.src_id == derivation_id))
        s.execute(delete(Row).where(Row.kind == kind, Row.id == derivation_id))
