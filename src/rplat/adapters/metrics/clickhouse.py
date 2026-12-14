"""Metrics in ClickHouse: the analytics store for many stations."""
from __future__ import annotations

import contextlib
import math
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from rplat.slots import Metrics, register

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
DEFAULT_TABLE = "rplat_metrics"


def _point(name: str, value: float, tags: dict[str, str], t: float | None) -> tuple[str, float, float, dict[str, str]]:
    v = float(value)
    t = time.time() if t is None else float(t)
    if not (math.isfinite(v) and math.isfinite(t)):
        raise ValueError("metric value and time must be finite")
    return (name, t, v, {str(k): str(x) for k, x in tags.items()})


@register("metrics", "clickhouse")
class ClickHouseMetrics(Metrics):
    """Points in a ClickHouse table (name, time, value, tags map). ``url`` is
    ``http://user:password@host:8123/database``; local use only until Chi turns on a hosted one."""

    REQUIRES = ("pkg:clickhouse_connect", "env:RPLAT_CLICKHOUSE_URL")
    BLOCKS = "fleet-wide metrics queries"

    def __init__(self, url: str | None = None, table: str = DEFAULT_TABLE, client: Any = None):
        if not _IDENT.match(table):
            raise ValueError(f"bad table name {table!r}")
        self.table = table
        if client is None:
            import clickhouse_connect

            client = clickhouse_connect.get_client(dsn=url or os.environ["RPLAT_CLICKHOUSE_URL"])
        self.ch = client
        self.ch.command(
            f"CREATE TABLE IF NOT EXISTS {self.table} (name String, t Float64, value Float64, "
            "tags Map(String, String), seen DateTime64(9) DEFAULT now64(9)) "
            "ENGINE = MergeTree ORDER BY (name, t, seen)")

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["ClickHouseMetrics"]:
        """A throwaway table ``rplat_conformance_<random>``, dropped afterwards."""
        m = cls(table=f"rplat_conformance_{secrets.token_hex(4)}")
        try:
            yield m
        finally:
            m.drop()
            m.close()

    def close(self) -> None:
        self.ch.close()

    def drop(self) -> None:
        self.ch.command(f"DROP TABLE IF EXISTS {self.table}")

    def write(self, name: str, value: float, tags: dict[str, str], t: float | None = None) -> None:
        self.write_many([(name, value, tags, t)])

    def write_many(self, points: Iterable[tuple[str, float, dict[str, str], float | None]]) -> int:
        """Insert many ``(name, value, tags, t)`` points in one request. All are checked before any is sent."""
        rows = [_point(*p) for p in points]
        if rows:
            self.ch.insert(self.table, rows, column_names=["name", "t", "value", "tags"])
        return len(rows)

    def query(self, name: str, tags: dict[str, str] | None = None,
              since: float | None = None) -> list[tuple[float, float, dict[str, str]]]:
        params: dict[str, Any] = {"name": name}
        where = ["name = {name:String}"]
        if since is not None:
            where.append("t >= {since:Float64}")
            params["since"] = float(since)
        for i, (k, x) in enumerate((tags or {}).items()):
            where.append(f"mapContains(tags, {{k{i}:String}}) AND tags[{{k{i}:String}}] = {{v{i}:String}}")
            params[f"k{i}"], params[f"v{i}"] = str(k), str(x)
        res = self.ch.query(f"SELECT t, value, tags FROM {self.table} WHERE {' AND '.join(where)} "
                            "ORDER BY t, seen", parameters=params)
        return [(float(t), float(v), {str(k): str(x) for k, x in tg.items()}) for t, v, tg in res.result_rows]
