"""The storage cap: refuse past it before upload, fail closed, reconcile drift, hold under concurrency."""
import logging
import statistics
import threading
import time

import boto3
import pytest
from moto import mock_aws

from rplat.adapters.blob.fake import FakeBlobStore
from rplat.adapters.blob.local import LocalBlobStore
from rplat.adapters.blob.s3 import EXPIRE_DAYS, S3BlobStore
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.config import Config, ConfigError
from rplat.platform import Platform
from rplat.schema import Event
from rplat.store.quota import (
    DEFAULT_CAP_BYTES,
    R2_FREE_TIER_BYTES,
    QuotaBlobStore,
    QuotaExceeded,
    QuotaUnavailable,
    wrap,
)


@pytest.fixture
def s3():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="t", aws_secret_access_key="t")
        client.create_bucket(Bucket="rplat-test-bucket")
        yield S3BlobStore(bucket="rplat-test-bucket", client=client)


@pytest.fixture
def events():
    return []


def store(inner, tmp_path, cap, events=None, meta=None):
    meta = meta or SQLiteStore(str(tmp_path / "m.sqlite"))
    emit = (lambda t, sev, d: events.append((t, sev, d))) if events is not None else None
    return wrap(inner, meta, cap=cap, emit=emit)


def test_default_cap_is_under_the_free_tier():
    assert DEFAULT_CAP_BYTES == 8 * 10**9 < R2_FREE_TIER_BYTES == 10 * 10**9
    assert Config().cap_bytes == DEFAULT_CAP_BYTES


def test_write_past_cap_is_refused_before_upload_and_logged(s3, tmp_path, events, caplog):
    q = store(s3, tmp_path, cap=100, events=events)
    q.put("a/one", b"x" * 60)
    with caplog.at_level(logging.WARNING, logger="rplat.quota"):
        with pytest.raises(QuotaExceeded):
            q.put("a/two", b"x" * 60)
    assert "would pass the cap" in caplog.text
    assert s3.list() == ["a/one"]  # nothing of the refused write reached the bucket
    assert q.status()["used_bytes"] == 60
    assert [e[0] for e in events] == ["storage_write_refused"]
    q.put("a/two", b"x" * 40)  # exactly at the cap is allowed
    assert q.status()["used_bytes"] == 100


def test_refusal_never_calls_the_inner_put(tmp_path):
    inner = FakeBlobStore()
    calls = []
    inner.put = lambda k, d: calls.append(k)
    q = store(inner, tmp_path, cap=10)
    with pytest.raises(QuotaExceeded):
        q.put("k", b"x" * 11)
    assert calls == []


def test_overwrite_counts_only_the_delta_and_delete_releases(tmp_path):
    q = store(FakeBlobStore(), tmp_path, cap=100)
    q.put("k", b"x" * 90)
    q.put("k", b"y" * 95)  # +5, not +95
    assert q.status()["used_bytes"] == 95
    q.put("k", b"y" * 10)  # shrink gives bytes back
    assert q.status()["used_bytes"] == 10
    q.delete("k")
    assert q.status()["used_bytes"] == 0
    q.delete("k")  # missing key: still fine
    assert q.status()["used_bytes"] == 0


def test_failed_upload_gives_the_reservation_back(tmp_path):
    inner = FakeBlobStore()
    q = store(inner, tmp_path, cap=100)
    q.put("k", b"a" * 20)

    def boom(k, d):
        raise OSError("network down")

    inner.put = boom
    with pytest.raises(OSError):
        q.put("k", b"b" * 80)
    with pytest.raises(OSError):
        q.put("new", b"b" * 50)
    assert q.status()["used_bytes"] == 20
    assert q.ledger.sizes() == {"k": 20}


def test_unreadable_usage_blocks_writes(tmp_path, events, caplog):
    meta = SQLiteStore(str(tmp_path / "m.sqlite"))
    inner = FakeBlobStore()
    q = store(inner, tmp_path, cap=100, events=events, meta=meta)
    q.put("k", b"x")
    meta.engine.dispose()
    with meta.engine.begin() as c:
        c.exec_driver_sql("DROP TABLE blob_usage")
    with pytest.raises(QuotaUnavailable):
        q.put("k2", b"x")
    assert inner.list() == ["k"]
    assert events[-1][0] == "storage_usage_unreadable"


def test_meta_that_cannot_keep_usage_is_refused(tmp_path):
    class Bare:
        pass

    with pytest.raises(ValueError, match="cannot keep storage usage"):
        wrap(FakeBlobStore(), Bare(), cap=10)


def test_warning_event_once_at_80_percent(tmp_path, events):
    q = store(FakeBlobStore(), tmp_path, cap=100, events=events)
    q.put("a", b"x" * 79)
    assert events == []
    q.put("b", b"x" * 1)  # 80
    q.put("c", b"x" * 5)  # still above, no second warning
    assert [e[0] for e in events] == ["storage_quota_warning"]
    assert events[0][2]["used"] == 80 and events[0][2]["percent"] == 80.0


def test_reconcile_corrects_drift(s3, tmp_path):
    q = store(s3, tmp_path, cap=10**6)
    q.put("a/1", b"x" * 100)
    q.put("a/2", b"x" * 50)
    s3.put("a/sneaky", b"x" * 300)  # written around the layer: the ledger does not know
    s3.delete("a/2")  # removed around the layer
    s3.put("a/1", b"x" * 120)  # resized around the layer
    dry = q.reconcile(apply=False)
    assert dry["ledger_bytes_before"] == 150 and dry["real_bytes"] == 420 and not dry["corrected"]
    assert q.status()["used_bytes"] == 150  # a dry run changes nothing
    r = q.reconcile()
    assert r["drift"] == {"missing_from_ledger": ["a/sneaky"], "not_in_bucket": ["a/2"], "size_differs": ["a/1"]}
    assert q.status()["used_bytes"] == 420
    assert q.reconcile()["drift_bytes"] == 0


def test_status_lists_largest_prefixes(tmp_path):
    q = store(FakeBlobStore(), tmp_path, cap=10**6)
    q.put("big/1", b"x" * 500)
    q.put("small/1", b"x" * 5)
    q.put("big/2", b"x" * 100)
    q.put("rootfile", b"x" * 50)
    s = q.status()
    assert [(p["prefix"], p["bytes"]) for p in s["largest_prefixes"]] == [("big/", 600), ("rootfile" and "(root)", 50), ("small/", 5)]
    assert s["percent"] == round(100 * 655 / 10**6, 2)


@pytest.mark.parametrize("meta_cls", ["sqlite", "fake"])
def test_concurrent_writers_cannot_both_pass_the_cap(tmp_path, meta_cls):
    meta = SQLiteStore(str(tmp_path / "m.sqlite")) if meta_cls == "sqlite" else FakeMetaStore()
    inner = FakeBlobStore()
    q = wrap(inner, meta, cap=1000)
    wins, refused, start = [], [], threading.Barrier(16)

    def go(i):
        start.wait()
        try:
            q.put(f"k/{i}", b"x" * 100)
            wins.append(i)
        except QuotaExceeded:
            refused.append(i)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(wins) == 10 and len(refused) == 6
    assert len(inner.list()) == 10 and q.status()["used_bytes"] == 1000


def test_usage_survives_a_second_store_on_the_same_meta(tmp_path):
    path = str(tmp_path / "m.sqlite")
    a = wrap(FakeBlobStore(), SQLiteStore(path), cap=100)
    a.put("k", b"x" * 70)
    b = wrap(FakeBlobStore(), SQLiteStore(path), cap=100)  # a second process
    with pytest.raises(QuotaExceeded):
        b.put("j", b"x" * 40)


def test_platform_wraps_every_blob_however_it_was_supplied(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    assert isinstance(p.blob, QuotaBlobStore) and isinstance(p.blob.inner, LocalBlobStore)
    p2 = Platform(Config(home=tmp_path / "h2", allow_fakes=True), meta=FakeMetaStore(), blob=FakeBlobStore())
    assert isinstance(p2.blob, QuotaBlobStore)
    assert p2.blob.has("local_path") is False and p.blob.has("local_path") is True
    assert wrap(p.blob, p.meta) is p.blob  # no double wrapping


def test_platform_events_are_stored_in_meta(tmp_path):
    cfg = Config(home=tmp_path / "home")
    cfg.home.mkdir()
    cfg.cap_bytes = 100
    p = Platform(cfg)
    p.blob.put("a", b"x" * 85)
    with pytest.raises(QuotaExceeded):
        p.blob.put("b", b"x" * 85)
    assert [e.type for e in p.meta.all(Event)] == ["storage_quota_warning", "storage_write_refused"]


def test_config_cap(tmp_path, monkeypatch):
    f = tmp_path / "rplat.yaml"
    f.write_text("home: %s\nquota:\n  cap_bytes: 5000\n  warn_fraction: 0.5\n" % (tmp_path / "h"))
    c = Config.load(f)
    assert (c.cap_bytes, c.warn_fraction) == (5000, 0.5)
    monkeypatch.setenv("RPLAT_QUOTA_BYTES", "777")
    assert Config.load(f).cap_bytes == 777
    for bad in ("quota: {cap_bytes: 0}", "quota: {cap_bytes: '8GB'}", "quota: {off: true}", "quota: {warn_fraction: 2}"):
        f.write_text(bad)
        monkeypatch.delenv("RPLAT_QUOTA_BYTES", raising=False)
        with pytest.raises(ConfigError):
            Config.load(f, create_home=False)


def test_lifecycle_rules_round_trip(s3):
    s3.s3.put_bucket_lifecycle_configuration(Bucket="rplat-test-bucket", LifecycleConfiguration={"Rules": [
        {"ID": "other", "Status": "Enabled", "Filter": {"Prefix": "old/"}, "Expiration": {"Days": 30}}]})
    rules = {r["ID"]: r for r in s3.apply_lifecycle()}
    assert set(rules) == {"other", "rplat-expire-tmp", "rplat-expire-conformance-test"}
    assert rules["rplat-expire-tmp"]["Expiration"]["Days"] == EXPIRE_DAYS == 1
    assert rules["rplat-expire-conformance-test"]["Filter"]["Prefix"] == "conformance-test/"
    assert [r["ID"] for r in s3.apply_lifecycle()].count("rplat-expire-tmp") == 1  # idempotent


def test_quota_check_is_fast_and_never_lists_the_bucket(tmp_path):
    inner = FakeBlobStore()
    inner.list = inner.sizes = lambda *a, **k: pytest.fail("the write path listed the bucket")
    q = wrap(inner, SQLiteStore(str(tmp_path / "m.sqlite")), cap=10**12)
    for i in range(50):  # warm up, and a ledger with some history
        q.put(f"w/{i}", b"x")
    times = []
    for i in range(200):
        t = time.perf_counter()
        q.ledger.reserve(f"p/{i}", 1000, q.cap)
        times.append((time.perf_counter() - t) * 1000)
    assert statistics.median(times) < 5, f"median {statistics.median(times):.2f} ms"
    assert max(sorted(times)[:190]) < 5  # p95


def test_cli_status_and_check(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from rplat.cli import build_app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    p = Platform(Config.load())
    p.blob.put("runs/a", b"x" * 2000)
    run = CliRunner()
    r = run.invoke(build_app(), ["storage", "status", "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["largest_prefixes"] == [{"prefix": "runs/", "bytes": 2000}]
    assert "used 2.00 KB of 8.00 GB" in run.invoke(build_app(), ["storage", "status"]).output
    p.blob.inner.put("runs/b", b"y" * 500)  # around the layer
    r = run.invoke(build_app(), ["storage", "check", "--json"])
    assert json.loads(r.output)["drift_bytes"] == 500
    assert run.invoke(build_app(), ["storage", "check", "--json"]).exit_code == 0
    assert json.loads(run.invoke(build_app(), ["storage", "status", "--json"]).output)["used_bytes"] == 2500
