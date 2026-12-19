"""CHI-999: opening a SQL meta store with 200k events stored no longer reads every event body to rebuild fences
(about 165 ms per open on origin/main 2a11c1e; the backfill now runs once per database). A timing test: CI runs it
serially."""

import os
import statistics
import time

import pytest
from sqlalchemy import delete

from rplat.adapters.meta import _sql
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.schema import Event, new_id

pytestmark = pytest.mark.timing


def _opens(path: str, n: int = 7, *, unmark: bool = False) -> list[float]:
    out = []
    for _ in range(n):
        if unmark:  # as a store from before the mark: the open runs the backfill scan (origin/main did every time)
            with SQLiteStore(path).engine.begin() as c:
                c.execute(delete(_sql.Upgrade))
        t = time.perf_counter()
        s = SQLiteStore(path)
        out.append((time.perf_counter() - t) * 1000)
        s.engine.dispose()
    return out


def test_store_open_at_200k_events_reads_no_event_body(tmp_path):
    path = str(tmp_path / "m.sqlite")
    ws = new_id("ws")
    rows = []
    for i in range(200_000):
        e = Event(workspace_id=ws, type="joint_limit", data={"i": i})
        rows.append(
            {
                "kind": "event",
                "id": e.id,
                "created_at": e.created_at,
                "workspace_id": ws,
                "body": e.model_dump_json(),
                "version": 1,
            }
        )
    s = SQLiteStore(path)
    with s.engine.begin() as c:
        c.execute(_sql.Row.__table__.insert(), rows)
    s.engine.dispose()
    marked = statistics.median(_opens(path))
    scanned = statistics.median(_opens(path, 3, unmark=True))
    load = os.getloadavg()[0]
    print(f"open at 200k events: {marked:.2f} ms (median of 7); with the scan: {scanned:.1f} ms; load {load:.2f}")
    assert marked < 20, f"open took {marked:.1f} ms at load {load:.2f}"
    assert marked * 5 < scanned, (marked, scanned)
