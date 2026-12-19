"""The storage cap: refuse past it before upload, fail closed, reconcile drift, hold under concurrency."""

import gc
import logging
import os
import subprocess
import sys
import textwrap
import statistics
import threading
import time

import boto3
import pytest
from moto import mock_aws
from offline_env import offline_env

from rplat.adapters.blob.fake import FakeBlobStore
from rplat.adapters.blob.local import LocalBlobStore
from rplat.adapters.blob.s3 import EXPIRE_DAYS, S3BlobStore
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.config import Config, ConfigError
from rplat.platform import Platform
from rplat.schema import Event
from rplat.store.quota import (
    MAX_CAP_BYTES,
    DEFAULT_CAP_BYTES,
    R2_FREE_TIER_BYTES,
    QuotaBlobStore,
    QuotaExceeded,
    QuotaUnavailable,
    wrap,
)


@pytest.fixture
def s3():
    with offline_env(), mock_aws():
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
    assert Config().cap_bytes is None  # None: 8 GB for remote adapters, no cap for local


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
    assert q._ledger.sizes() == {"k": 20}


def test_unreadable_usage_blocks_writes(tmp_path, events, caplog):
    meta = SQLiteStore(str(tmp_path / "m.sqlite"))
    inner = FakeBlobStore()
    q = store(inner, tmp_path, cap=100, events=events, meta=meta)
    q.put("k", b"x")
    meta.engine.dispose()
    with meta.engine.begin() as c:
        c.exec_driver_sql("DROP TABLE blob_ledger_stores")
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
    assert [(p["prefix"], p["bytes"]) for p in s["largest_prefixes"]] == [
        ("big/", 600),
        ("rootfile" and "(root)", 50),
        ("small/", 5),
    ]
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
    a = wrap(LocalBlobStore(str(tmp_path / "blobs")), SQLiteStore(path), cap=100)
    a.put("k", b"x" * 70)
    b = wrap(LocalBlobStore(str(tmp_path / "blobs")), SQLiteStore(path), cap=100)  # a second process, same store
    with pytest.raises(QuotaExceeded):
        b.put("j", b"x" * 40)


def test_platform_wraps_every_blob_however_it_was_supplied(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    assert isinstance(p.blob, QuotaBlobStore) and isinstance(p.blob._inner, LocalBlobStore)
    p2 = Platform(Config(home=tmp_path / "h2", allow_fakes=True), meta=FakeMetaStore(), blob=FakeBlobStore())
    assert isinstance(p2.blob, QuotaBlobStore)
    assert p2.blob.has("local_path") is False and p.blob.has("local_path") is True
    again = wrap(p.blob, p.meta, cap=5)  # already wrapped: wrapped again with the new settings, never stacked
    assert again.cap == 5 and again._inner is p.blob._inner


def test_platform_events_are_stored_in_meta(tmp_path):
    cfg = Config(home=tmp_path / "home")
    cfg.home.mkdir()
    cfg.cap_bytes = 100  # a local store is uncapped unless a cap is configured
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
    for bad in (
        "quota: {cap_bytes: 0}",
        "quota: {cap_bytes: '8GB'}",
        "quota: {off: true}",
        "quota: {warn_fraction: 2}",
    ):
        f.write_text(bad)
        monkeypatch.delenv("RPLAT_QUOTA_BYTES", raising=False)
        with pytest.raises(ConfigError):
            Config.load(f, create_home=False)


def test_lifecycle_rules_round_trip(s3):
    s3.s3.put_bucket_lifecycle_configuration(
        Bucket="rplat-test-bucket",
        LifecycleConfiguration={
            "Rules": [{"ID": "other", "Status": "Enabled", "Filter": {"Prefix": "old/"}, "Expiration": {"Days": 30}}]
        },
    )
    rules = {r["ID"]: r for r in s3.apply_lifecycle()}
    assert set(rules) == {"other", "rplat-expire-tmp", "rplat-expire-conformance-test"}
    assert rules["rplat-expire-tmp"]["Expiration"]["Days"] == EXPIRE_DAYS == 1
    assert rules["rplat-expire-conformance-test"]["Filter"]["Prefix"] == "conformance-test/"
    assert [r["ID"] for r in s3.apply_lifecycle()].count("rplat-expire-tmp") == 1  # idempotent


def test_quota_check_is_fast_and_never_lists_the_bucket(tmp_path):
    inner = FakeBlobStore()
    inner.list = inner.sizes = lambda *a, **k: pytest.fail("the write path listed the bucket")
    q = wrap(inner, SQLiteStore(str(tmp_path / "m.sqlite")), cap=10**12)
    for i in range(300):  # warm up (sqlite, caches, allocator), and a ledger with some history
        q.put(f"w/{i}", b"x")
    slack = 2.0 if os.environ.get("CI") else 1.0  # shared CI runners were seen at 4x a laptop: 2x headroom there only
    gc.collect()
    gc.disable()  # a collection pause is noise, not a regression
    try:
        times = []
        for i in range(500):
            t = time.perf_counter()
            q.put(f"p/{i}", b"x" * 1000)  # reserve and settle, with the (fake) upload in between
            times.append((time.perf_counter() - t) * 1000)
        checks = []
        for i in range(300):  # the check alone: one reservation
            t = time.perf_counter()
            q._ledger.reserve(f"c/{i}", 1000, q.cap)
            checks.append((time.perf_counter() - t) * 1000)
    finally:
        gc.enable()
    times.sort()
    p95 = times[int(len(times) * 0.95) - 1]
    assert statistics.median(times) < 5 * slack, f"median {statistics.median(times):.2f} ms"
    assert p95 < 20 * slack, f"p95 {p95:.2f} ms"
    assert statistics.median(checks) < 5 * slack, f"median check {statistics.median(checks):.2f} ms"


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
    assert "used 2.00 KB no cap" in run.invoke(build_app(), ["storage", "status"]).output
    p.blob._inner.put("runs/b", b"y" * 500)  # around the layer
    r = run.invoke(build_app(), ["storage", "check", "--json"])
    assert json.loads(r.output)["drift_bytes"] == 500
    assert run.invoke(build_app(), ["storage", "check", "--json"]).exit_code == 0
    assert json.loads(run.invoke(build_app(), ["storage", "status", "--json"]).output)["used_bytes"] == 2500


# ---- round 1 review: each way past the cap that was proven, as a test ----


def test_two_stores_on_one_database_do_not_share_usage(tmp_path):
    meta = SQLiteStore(str(tmp_path / "m.sqlite"))
    a = wrap(LocalBlobStore(str(tmp_path / "a")), meta, cap=1000)
    b = wrap(LocalBlobStore(str(tmp_path / "b")), meta, cap=1000)
    a.put("k", b"x" * 600)
    b.put("k", b"x" * 600)  # same key, other store: no collision and no refusal
    assert (a.status()["used_bytes"], b.status()["used_bytes"]) == (600, 600)
    b.delete("k")  # frees b only
    assert (a.status()["used_bytes"], b.status()["used_bytes"]) == (600, 0)
    b.put("y", b"x" * 400)
    a.reconcile()  # replaces a's rows only
    assert (a.status()["used_bytes"], b.status()["used_bytes"]) == (600, 400)
    with pytest.raises(QuotaExceeded):
        b.put("z", b"x" * 700)


def test_local_and_remote_on_one_home_each_hold_their_own_cap(tmp_path, s3):
    meta = SQLiteStore(str(tmp_path / "m.sqlite"))
    local = wrap(LocalBlobStore(str(tmp_path / "blobs")), meta, cap=1_000_000)
    r2 = wrap(s3, meta, cap=1_000_000)
    local.put("episodes/e1.mcap", b"x" * 900_000)
    r2.put("episodes/e1.mcap", b"x" * 900_000)  # was refused when both shared one total
    local.delete("episodes/e1.mcap")
    with pytest.raises(QuotaExceeded):  # freeing local space does not free R2
        r2.put("episodes/e2.mcap", b"x" * 900_000)
    assert sum(s3.sizes().values()) == 900_000


def test_local_store_has_no_cap_by_default_but_accepts_one(tmp_path, s3):
    p = Platform.ephemeral(tmp_path / "home")
    assert p.blob.cap is None and p.blob.status()["percent"] is None
    p.blob.put("big", b"x" * 10_000)
    cfg = Config(home=tmp_path / "h2")
    cfg.home.mkdir()
    assert Platform(cfg, blob=s3).blob.cap == DEFAULT_CAP_BYTES  # remote: 8 GB by default
    cfg.cap_bytes = 50
    capped = Platform(cfg)  # local, cap configured
    assert capped.blob.cap == 50
    with pytest.raises(QuotaExceeded):
        capped.blob.put("k", b"x" * 51)


_WORKER = textwrap.dedent("""
    import sys
    from rplat.adapters.blob.fake import FakeBlobStore
    from rplat.adapters.meta.sqlite import SQLiteStore
    from rplat.store.quota import wrap, QuotaError
    db, i = sys.argv[1], int(sys.argv[2])
    meta = SQLiteStore(db)
    inner = FakeBlobStore()
    inner.store_id = lambda: "shared"  # every process is a writer on the same store
    s = wrap(inner, meta, cap=10**9)
    for j in range(25):
        try: s.put("same", b"1" * (10 if (i + j) % 2 else 400_000))
        except QuotaError: pass
""")


def test_eight_processes_overwriting_one_key_do_not_drift(tmp_path):
    db = str(tmp_path / "m.sqlite")
    wrap(FakeBlobStore(), SQLiteStore(db), cap=10**9)  # create the tables
    procs = [subprocess.Popen([sys.executable, "-c", _WORKER, db, str(i)]) for i in range(8)]
    assert [p.wait(120) for p in procs] == [0] * 8
    inner = FakeBlobStore()
    inner.store_id = lambda: "shared"
    ledger = SQLiteStore(db).usage_ledger("shared")
    assert ledger.audit()[0] == ledger.audit()[1], "total and the sum of rows drifted apart"
    assert ledger.used() == sum(ledger.sizes().values())
    assert ledger.used() in (10, 400_000)


def test_a_pending_shrink_does_not_free_space_until_it_lands(s3, tmp_path):
    meta = SQLiteStore(str(tmp_path / "m.sqlite"))
    q = wrap(s3, meta, cap=100)
    other = wrap(s3, SQLiteStore(str(tmp_path / "m.sqlite")), cap=100)
    q.put("k", b"x" * 90)
    ready, finish, errors = threading.Event(), threading.Event(), []

    def slow_failing_put(k, d):
        ready.set()
        assert finish.wait(10)
        raise OSError("shrink upload failed")

    s3.put = slow_failing_put

    def shrink():
        try:
            q.put("k", b"x" * 10)
        except OSError as e:
            errors.append(e)

    t = threading.Thread(target=shrink)
    t.start()
    assert ready.wait(10)
    with pytest.raises(QuotaExceeded):  # the 80 bytes the shrink would free are not free yet
        other.put("j", b"x" * 90)
    finish.set()
    t.join()
    assert errors and q.status()["used_bytes"] == 90 and sum(s3.sizes().values()) == 90


def test_large_upload_finishing_after_a_small_overwrite_is_still_counted(s3, tmp_path):
    q = wrap(s3, SQLiteStore(str(tmp_path / "m.sqlite")), cap=100)
    other = wrap(s3, SQLiteStore(str(tmp_path / "m.sqlite")), cap=100)
    reserved, finish, real_put = threading.Event(), threading.Event(), S3BlobStore.put

    def pause(k, d):
        reserved.set()
        assert finish.wait(10)
        real_put(s3, k, d)

    s3.put = pause
    t = threading.Thread(target=lambda: q.put("same", b"x" * 90))
    t.start()
    assert reserved.wait(10)
    s3.put = lambda k, d: real_put(s3, k, d)
    other.put("same", b"x" * 10)
    finish.set()
    t.join()
    with pytest.raises(QuotaExceeded):  # 90 is stored, so 90 more cannot fit
        other.put("filler", b"x" * 90)


def test_a_lost_response_after_the_upload_landed_is_still_counted(s3, tmp_path):
    q = wrap(s3, SQLiteStore(str(tmp_path / "m.sqlite")), cap=100)
    real_put = S3BlobStore.put

    def landed_then_failed(k, d):
        real_put(s3, k, d)
        raise OSError("response lost after upload")

    s3.put = landed_then_failed
    with pytest.raises(OSError):
        q.put("uncertain", b"x" * 90)
    s3.put = lambda k, d: real_put(s3, k, d)
    assert q.status()["used_bytes"] == 90
    with pytest.raises(QuotaExceeded):
        q.put("next", b"x" * 90)


def test_an_upload_that_failed_and_cannot_be_inspected_keeps_the_reservation(tmp_path, events):
    inner = FakeBlobStore()
    q = store(inner, tmp_path, cap=100, events=events)

    def boom(*a, **k):
        raise OSError("down")

    inner.put = boom
    inner.sizes = boom  # cannot look either
    with pytest.raises(OSError):
        q.put("k", b"x" * 60)
    assert q.status()["used_bytes"] == 60  # fail safe: counted until `rplat storage check`
    assert "storage_usage_uncertain" in [e[0] for e in events]
    inner.sizes = FakeBlobStore.sizes.__get__(inner)
    assert q.reconcile()["drift_bytes"] == -60 and q.status()["used_bytes"] == 0


def test_two_same_size_writers_one_fails_keeps_the_other_counted(tmp_path):
    inner = FakeBlobStore()
    q = store(inner, tmp_path, cap=1000)
    a = q._ledger.reserve("k", 100, 1000)
    b = q._ledger.reserve("k", 100, 1000)
    inner.put("k", b"x" * 100)
    q._ledger.rollback(b)  # B failed, nothing stored by it
    q._ledger.commit(a)  # A landed
    assert q.status()["used_bytes"] == 100 and q._ledger.sizes() == {"k": 100}


def test_platform_blob_has_no_public_way_around_the_cap(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    assert not hasattr(p.blob, "inner") and not hasattr(p.blob, "ledger")


def test_a_store_wrapped_elsewhere_gets_the_platform_cap_and_events(tmp_path):
    meta = SQLiteStore(str(tmp_path / "m.sqlite"))
    loose = wrap(FakeBlobStore(), meta, cap=10_000)
    cfg = Config(home=tmp_path, cap_bytes=100, allow_fakes=True)
    p = Platform(cfg, meta=meta, blob=loose)
    assert p.blob.cap == 100
    with pytest.raises(QuotaExceeded):
        p.blob.put("k", b"x" * 101)
    assert [e.type for e in meta.all(Event)] == ["storage_write_refused"]


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, MAX_CAP_BYTES + 1, 10**20])
def test_bad_caps_are_refused(bad, tmp_path):
    with pytest.raises(ValueError):
        wrap(FakeBlobStore(), SQLiteStore(), cap=bad)
    f = tmp_path / "rplat.yaml"
    f.write_text(f"quota: {{cap_bytes: {bad}}}\n")
    with pytest.raises(ConfigError):
        Config.load(f, create_home=False)


def test_a_cap_at_the_int64_limit_is_accepted(tmp_path):
    q = wrap(FakeBlobStore(), SQLiteStore(), cap=MAX_CAP_BYTES)
    q.put("k", b"x")
    assert q.status()["cap_bytes"] == MAX_CAP_BYTES


def test_crash_between_reserve_and_upload_is_fixed_by_reconcile(tmp_path):
    db = str(tmp_path / "m.sqlite")
    inner = LocalBlobStore(str(tmp_path / "blobs"))
    q = wrap(inner, SQLiteStore(db), cap=100)
    code = (
        "import os,sys;from rplat.adapters.meta.sqlite import SQLiteStore;"
        "SQLiteStore(sys.argv[1]).usage_ledger(sys.argv[2]).reserve('crashed',90,100);os._exit(9)"
    )
    assert subprocess.run([sys.executable, "-c", code, db, inner.store_id()]).returncode == 9
    with pytest.raises(QuotaExceeded):
        q.put("new", b"x" * 20)  # the leaked reservation blocks writes (the safe side) ...
    q.reconcile()
    assert q.status()["used_bytes"] == 90  # a plain check never lowers a reservation (it may be a live upload)
    assert q.reconcile(force=True)["real_bytes"] == 0 and q.status()["used_bytes"] == 0  # --force clears it
    q.put("new", b"x" * 20)


def test_reconcile_never_lowers_a_key_with_an_upload_in_flight(s3, tmp_path):
    q = wrap(s3, SQLiteStore(str(tmp_path / "m.sqlite")), cap=100)
    q._ledger.reserve("k", 90, 100)  # reserved, upload not finished
    r = q.reconcile()
    assert r["real_bytes"] == 0 and q.status()["used_bytes"] == 90
    s3.put("k", b"x" * 180)  # the upload lands (around the layer, bigger than reserved)
    q.reconcile()
    assert q.status()["used_bytes"] == 180  # raised to what is real, never lowered
    with pytest.raises(QuotaExceeded):
        q.put("other", b"x" * 1)
    assert q._ledger.audit()[0] == q._ledger.audit()[1]


@pytest.mark.parametrize("meta_cls", ["sqlite", "fake"])
def test_reconcile_with_a_stale_listing_does_not_undercount_a_newer_write(s3, tmp_path, meta_cls):
    meta = SQLiteStore(str(tmp_path / "m.sqlite")) if meta_cls == "sqlite" else FakeMetaStore()
    q = wrap(s3, meta, cap=100)
    writer = wrap(s3, meta, cap=100)  # another writer on the same store
    real_sizes = s3.sizes

    def stale_listing(prefix=""):
        listing = real_sizes(prefix)  # taken now ...
        writer.put("late", b"x" * 90)  # ... and a write lands before the correction is applied
        return listing

    s3.sizes = stale_listing
    q.reconcile()
    s3.sizes = real_sizes
    assert q.status()["used_bytes"] == 90 and q._ledger.sizes() == {"late": 90}
    with pytest.raises(QuotaExceeded):
        q.put("more", b"x" * 20)
    q.reconcile()  # a fresh listing now sees it
    assert q.status()["used_bytes"] == 90
    assert q._ledger.audit()[0] == q._ledger.audit()[1]


def test_reconcile_while_writers_are_active_keeps_total_equal_to_rows(tmp_path):
    inner = FakeBlobStore()
    q = wrap(inner, SQLiteStore(str(tmp_path / "m.sqlite")), cap=10**9)
    stop = threading.Event()

    def writer(i):
        n = 0
        while not stop.is_set():
            q.put(f"w{i}/{n % 5}", b"x" * (10 + n % 7))
            n += 1

    ts = [threading.Thread(target=writer, args=(i,), daemon=True) for i in range(4)]
    [t.start() for t in ts]
    try:
        for _ in range(15):
            q.reconcile()
    finally:
        stop.set()
        [t.join(30) for t in ts]
    q.reconcile()
    assert q._ledger.audit()[0] == q._ledger.audit()[1] == sum(inner.sizes().values())
