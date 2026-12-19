"""ClickHouse metrics: logic checked against a stand-in client (always), the live run and perf probe against a
local ClickHouse (only with RPLAT_CLICKHOUSE_URL and --force-enable-socket; skipped cleanly otherwise)."""

import math
import os
import time

import pytest

from rplat.adapters.metrics.clickhouse import ClickHouseMetrics
from rplat.slots import adapters


class StubClient:
    def __init__(self):
        self.commands, self.inserts, self.queries = [], [], []

    def command(self, sql):
        self.commands.append(sql)

    def insert(self, table, rows, column_names):
        self.inserts.append((table, rows, column_names))

    def query(self, sql, parameters):
        self.queries.append((sql, parameters))

        class R:
            result_rows = [(1.0, 2.0, {"a": "b"})]

        return R()

    def close(self):
        pass


def make(**kw):
    c = StubClient()
    return ClickHouseMetrics(client=c, **kw), c


def test_registered_and_unavailable_without_config(monkeypatch):
    monkeypatch.delenv("RPLAT_CLICKHOUSE_URL", raising=False)
    cls = adapters("metrics")["clickhouse"]
    assert cls is ClickHouseMetrics
    ok, why = cls.available()
    assert not ok and "RPLAT_CLICKHOUSE_URL" in why or "clickhouse_connect" in why
    assert cls.manifest().blocks


def test_creates_table_once_and_writes_one_batch():
    m, c = make()
    assert "CREATE TABLE IF NOT EXISTS rplat_metrics" in c.commands[0]
    assert m.write_many([("n", i, {"k": "v"}, float(i)) for i in range(5)]) == 5
    assert len(c.inserts) == 1 and len(c.inserts[0][1]) == 5


def test_non_finite_refused_before_anything_is_sent():
    m, c = make()
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            m.write("x", bad, {})
        with pytest.raises(ValueError):
            m.write("x", 1.0, {}, t=bad)
    with pytest.raises(ValueError):
        m.write_many([("x", 1.0, {}, 1.0), ("x", math.nan, {}, 2.0)])
    assert c.inserts == []


@pytest.mark.parametrize("bad", ["a b", "x;DROP TABLE y", "1abc", "", "a" * 65, "a.b"])
def test_bad_table_name_refused(bad):
    with pytest.raises(ValueError):
        ClickHouseMetrics(client=StubClient(), table=bad)


def test_query_binds_values_never_inlines_them():
    m, c = make()
    out = m.query("n'; DROP", {"k": "v'x"}, since=3.0)
    sql, params = c.queries[0]
    assert "DROP" not in sql and "v'x" not in sql
    assert params["name"] == "n'; DROP" and params["v0"] == "v'x" and params["since"] == 3.0
    assert out == [(1.0, 2.0, {"a": "b"})]


LIVE = os.environ.get("RPLAT_CLICKHOUSE_URL")


@pytest.fixture
def live(request):
    if not LIVE:
        pytest.skip("no local ClickHouse: set RPLAT_CLICKHOUSE_URL")
    if not request.config.getoption("--force-enable-socket"):
        pytest.skip("talks to a real service; run with --force-enable-socket")
    import secrets

    m = ClickHouseMetrics(table=f"rplat_perf_{secrets.token_hex(4)}")
    try:
        yield m
    finally:
        m.drop()
        m.close()


def test_live_tags_survive_and_empty_value_is_not_absent(live):
    live.write("m", 1.0, {"a": ""}, t=1.0)
    live.write("m", 2.0, {}, t=2.0)
    assert [v for _, v, _ in live.query("m", {"a": ""})] == [1.0]
    assert [v for _, v, _ in live.query("m")] == [1.0, 2.0]


def test_live_equal_times_keep_write_order(live):
    for i in range(5):
        live.write("m", float(i), {}, t=1.0)
    assert [v for _, v, _ in live.query("m")] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_perf_insert_100k_points_under_5s(live):
    pts = [("lat_ms", float(i), {"station": f"s{i % 10}"}, 1000.0 + i) for i in range(100_000)]
    t0 = time.perf_counter()
    assert live.write_many(pts) == 100_000
    took = time.perf_counter() - t0
    print(f"insert 100000 points: {took:.2f}s")
    assert took < 5.0
    assert len(live.query("lat_ms", {"station": "s3"})) == 10_000
