"""Metrics in a SQLite file: the offline default."""
from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterator

from rplat.slots import Metrics, register


@register("metrics", "sqlite")
class SQLiteMetrics(Metrics):
    """Points in a SQLite file (or in memory): name, time, value and tags. Written through, so another process
    reading the same file sees them."""

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        with self._lock, self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS points (name TEXT NOT NULL, t REAL NOT NULL, "
                             "value REAL NOT NULL, tags TEXT NOT NULL)")
            self._db.execute("CREATE INDEX IF NOT EXISTS ix_points_name_t ON points (name, t)")

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["SQLiteMetrics"]:
        m = cls(str(workdir / "metrics.sqlite"))
        try:
            yield m
        finally:
            m.close()

    def close(self) -> None:
        self._db.close()

    def write(self, name: str, value: float, tags: dict[str, str], t: float | None = None) -> None:
        v = float(value)
        t = time.time() if t is None else float(t)
        if not (math.isfinite(v) and math.isfinite(t)):
            raise ValueError("metric value and time must be finite")
        body = json.dumps({str(k): str(x) for k, x in tags.items()}, sort_keys=True)
        with self._lock, self._db:
            self._db.execute("INSERT INTO points (name, t, value, tags) VALUES (?, ?, ?, ?)", (name, t, v, body))

    def query(self, name: str, tags: dict[str, str] | None = None,
              since: float | None = None) -> list[tuple[float, float, dict[str, str]]]:
        want = {str(k): str(x) for k, x in (tags or {}).items()}
        sql, args = "SELECT t, value, tags FROM points WHERE name = ?", [name]
        if since is not None:
            sql += " AND t >= ?"
            args.append(float(since))
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY t, rowid", args).fetchall()
        out = [(t, v, json.loads(tg)) for t, v, tg in rows]
        return [p for p in out if all(p[2].get(k) == x for k, x in want.items())]
