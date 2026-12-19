"""B07 review round 2 (PR 92): synced means the server holds the same bytes (J1), a check that does not finish
confirms nothing (J2), and every file a record names is resolved at sync and at verify (J3). Each test fails on
98b393e unless it says it is a guard."""

import json
import sqlite3
from pathlib import Path

import pytest
from sync_kit import SERVER, Rig, lose_station_copies, sha
from test_sync_round1 import FAR, blob_session, content_key, row, synced, verdict

from rplat.data import retention
from rplat.safety import reset_stations
from rplat.schema import ALL_RECORDS, Session, StationSnapshot, Task
from rplat.station.agent import sync_summary
from rplat.station.buffer import PENDING, REFUSED, SYNCED
from rplat.store import sync as sync_mod

# looked up, not imported, so each test runs (and fails on its own) against 98b393e's src
DAMAGED = getattr(sync_mod, "DAMAGED", "different on the server")


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def server_path(rig, key):
    p = Path(rig.server.blob.path(key))
    p.chmod(0o644)
    return p


def truncate_on_server(rig, key):
    p = server_path(rig, key)
    p.write_bytes(p.read_bytes()[: p.stat().st_size // 2])


def flip_on_server(rig, key):
    """Other bytes, same size."""
    p = server_path(rig, key)
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 1
    p.write_bytes(bytes(b))


def keeps(rig, ds, ses):
    v = verdict(retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR), ses.id)
    return v.keep and "unsynced" in v.dependents, v


# ---------------------------------------------------------------- J1: synced means the same bytes


def test_a_server_file_truncated_after_sync_is_found_and_written_again(tmp_path):
    rig = Rig(tmp_path, cap=10_000_000)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)
    truncate_on_server(rig, key)
    rep = rig.syncer.drain(0)
    assert sha(rig.server.blob.get(key)) == ses.raw_sha256  # the good copy is back on the server
    found = {f["item"]: f for f in rep.found}
    assert found[f"blob:{key}"]["why"].startswith(DAMAGED), rep.to_dict()
    assert rep.repaired == [f"blob:{key}"] and rep.exit_code == 0, rep.to_dict()
    assert row(rig, f"blob:{key}").state == SYNCED
    drift = rig.server.blob.reconcile(apply=False)  # the storage ledger counts the replaced size, not both
    assert drift["drift_bytes"] == 0, drift
    assert rig.syncer.verify()["same"]


def test_a_server_file_altered_to_the_same_size_is_found_and_written_again(tmp_path):
    rig = Rig(tmp_path)
    data = b"model weights " * 100
    key = content_key(data)
    rig.station.blob.put(key, data)
    assert rig.syncer.drain(0).exit_code == 0
    flip_on_server(rig, key)
    rep = rig.syncer.drain(0)
    assert rig.server.blob.get(key) == data
    assert rep.repaired == [f"blob:{key}"] and rep.exit_code == 0, rep.to_dict()


def test_a_damaged_server_copy_found_by_verify_is_unmarked_and_retention_keeps_the_station_copy(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)
    truncate_on_server(rig, key)
    v = rig.syncer.verify()
    assert not v["same"] and any(d["item"] == f"blob:{key}" for d in v["differs"]), v
    got = row(rig, f"blob:{key}")
    assert got.state == PENDING and got.why.startswith(DAMAGED), got
    s = sync_summary(rig.outbox, SERVER)
    assert s["counts"][PENDING] == 1 and any(x["item"] == f"blob:{key}" for x in s["pending"])  # status names it
    kept, v = keeps(rig, ds, ses)
    assert kept and any(f"blob:{key}" in w for w in v.dependents["unsynced"]), v.to_dict()
    assert p.exists()
    assert rig.syncer.drain(0).exit_code == 0 and sha(rig.server.blob.get(key)) == ses.raw_sha256


def test_a_damaged_server_copy_that_cannot_be_replaced_now_is_named_and_kept(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)
    truncate_on_server(rig, key)
    real_put = rig.server.blob.put

    def put_fails(k, data):
        raise ConnectionError("the server went away during the upload")

    rig.server.blob.put = put_fails  # the check runs, the repair cannot be written now
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and not rep.repaired, rep.to_dict()
    assert any(f["item"] == f"blob:{key}" and f["now"].startswith(PENDING) for f in rep.found), rep.found
    assert row(rig, f"blob:{key}").state == PENDING
    kept, v = keeps(rig, ds, ses)
    assert kept and p.exists(), v.to_dict()
    rig.server.blob.put = real_put
    assert rig.syncer.drain(0).exit_code == 0 and sha(rig.server.blob.get(key)) == ses.raw_sha256


def test_a_damaged_server_copy_whose_bytes_the_station_no_longer_has_is_named_on_both_sides(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    key = f"sessions/{r.session_id}.mcap"
    truncate_on_server(rig, key)
    lose_station_copies(rig, r.path, key)
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and not rep.repaired, rep.to_dict()
    got = row(rig, f"blob:{key}")
    assert got.state == PENDING and "gone from this station too" in got.why, got.why


def test_a_write_once_record_altered_on_the_server_is_found_and_never_overwritten(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    task = rig.station.meta.find(Task)[0]
    db = sqlite3.connect(rig.tmp / "server" / "meta.db")
    body = json.loads(db.execute("SELECT body FROM records WHERE id = ?", (task.id,)).fetchone()[0])
    body["instruction"] = "something else"
    db.execute("UPDATE records SET body = ? WHERE id = ?", (json.dumps(body), task.id))
    db.commit()
    db.close()
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 4 and row(rig, f"rec:task:{task.id}").state == REFUSED, rep.to_dict()
    assert any(f["item"] == f"rec:task:{task.id}" and f["why"].startswith(DAMAGED) for f in rep.found), rep.found
    assert rig.server.meta.get(Task, task.id).instruction == "something else"  # not overwritten


# ---------------------------------------------------------------- J2: a check that does not finish confirms nothing


def test_a_recheck_that_fails_part_way_confirms_nothing_and_retention_keeps_everything(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)
    real_get, calls = rig.server.blob.get, []

    def flaky_get(k):
        calls.append(k)
        if len(calls) == 1:
            raise ConnectionError("the server went away during the check")
        return real_get(k)

    rig.server.blob.get = flaky_get
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and "could not be checked" in rep.unconfirmed, rep.to_dict()
    assert rig.outbox.unconfirmed(SERVER) == rep.unconfirmed
    assert sync_summary(rig.outbox, SERVER)["unconfirmed"] == rep.unconfirmed  # status says so
    kept, v = keeps(rig, ds, ses)
    assert kept and any("not confirmed" in w for w in v.dependents["unsynced"]), v.to_dict()
    assert p.exists()
    rig.server.blob.get = real_get
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and rep.unconfirmed is None and rig.outbox.unconfirmed(SERVER) is None
    assert verdict(retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR), ses.id).reason == "deleted"


def test_a_check_that_dies_part_way_leaves_the_server_unconfirmed(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)

    def dies(*a, **kw):
        raise SystemExit(9)  # the process ends mid-check: nothing below the outbox's mark runs

    monkeypatch.setattr(rig.syncer, "recheck", dies)
    with pytest.raises(SystemExit):
        rig.syncer.drain(0)
    kept, v = keeps(rig, ds, ses)
    assert kept and p.exists(), v.to_dict()
    assert "has not finished" in rig.outbox.unconfirmed(SERVER)


def test_a_verify_that_cannot_reach_the_server_confirms_nothing(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)
    rig.net.up = False
    with pytest.raises(ConnectionError):
        rig.syncer.verify()
    kept, v = keeps(rig, ds, ses)
    assert kept and p.exists(), v.to_dict()
    assert rig.outbox.unconfirmed(SERVER)


# ---------------------------------------------------------------- J3: every file a record names is resolved


def _snapshot_and_image(rig):
    snapshot = rig.station.meta.find(StationSnapshot)[0]
    return snapshot, next(d.reference_image for d in snapshot.devices if d.reference_image)


def test_a_record_naming_a_file_neither_side_holds_waits_and_verify_names_it(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    snapshot, image = _snapshot_and_image(rig)
    data = rig.station.blob.get(image)
    rig.station.blob.delete(image)  # gone before the first scan: no outbox row ever names it
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3, rep.to_dict()
    got = row(rig, f"rec:station_snapshot:{snapshot.id}")
    assert got.state == PENDING and f"names file {image}, which neither" in got.why, got.why
    assert rig.server.meta.try_get(StationSnapshot, snapshot.id) is None
    v = rig.syncer.verify()
    assert not v["same"] and any(m["item"] == f"rec:station_snapshot:{snapshot.id}" for m in v["missing"]), v
    rig.station.blob.put(image, data)  # put back: everything goes
    assert rig.syncer.drain(0).exit_code == 0 and rig.syncer.verify()["same"]


def test_a_synced_record_whose_file_is_on_neither_side_is_found_by_recheck_and_verify(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    snapshot, image = _snapshot_and_image(rig)
    # as a 98b393e sync left it: the record on the server, its file on neither side and in no outbox row
    rig.station.blob.delete(image)
    rig.server.blob.delete(image)
    db = sqlite3.connect(rig.outbox.path)
    db.execute("DELETE FROM items WHERE item = ?", (f"blob:{image}",))
    db.commit()
    db.close()
    v = rig.syncer.verify()
    assert not v["same"], v
    d = {x["item"]: x for x in v["differs"]}[f"rec:station_snapshot:{snapshot.id}"]
    assert d["why"] == f"names file {image}, which the server does not hold; nor does this station", d
    assert row(rig, f"rec:station_snapshot:{snapshot.id}").state == PENDING  # verify un-marks it
    assert rig.syncer.drain(0).exit_code == 3
    # the recheck finds it too
    rig.outbox.synced(SERVER, row(rig, f"rec:station_snapshot:{snapshot.id}").item, sync_mod.record_digest(snapshot))
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and any(f["item"] == f"rec:station_snapshot:{snapshot.id}" for f in rep.found)


def test_every_schema_field_that_holds_a_blob_key_is_resolved():
    """Guard: a new ``*_key`` or ``*_image`` field is a file reference ``file_refs`` must know about."""
    from pydantic import BaseModel

    from rplat.store.sync import _annotations

    seen, names = set(), set()

    def walk(m):
        if m in seen:
            return
        seen.add(m)
        for n, f in m.model_fields.items():
            if n.endswith(("_key", "_image")):
                names.add(n)
            for t in _annotations(f.annotation):
                if isinstance(t, type) and issubclass(t, BaseModel):
                    walk(t)

    for c in ALL_RECORDS:
        walk(c)
    assert names <= sync_mod.FILE_REF_FIELDS, sorted(names - sync_mod.FILE_REF_FIELDS)


def test_file_refs_reads_nested_fields():
    """Guard."""
    from rplat.schema.examples import one_of_each

    examples = one_of_each()
    snap_ = next(r for r in examples if isinstance(r, StationSnapshot))
    assert sync_mod.file_refs(snap_) == [d.reference_image for d in snap_.devices if d.reference_image]
    ses = next(r for r in examples if isinstance(r, Session))
    assert sync_mod.file_refs(ses) == [ses.raw_log_key]
