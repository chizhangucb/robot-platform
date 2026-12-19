"""B07 review round 1 (PR 92): verify reads both sides fresh, synced means the server holds it now, station retention
keeps what has not reached the server, and a server key has one writer. Each test fails on e681324."""

import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest
from sync_kit import SERVER, Rig, assert_same, lose_station_copies, sha, station_copies

from rplat.data import retention
from rplat.data.index import Index
from rplat.data.revision import Datasets
from rplat.data.session import SessionReader
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import Episode, Event, Session
from rplat.station.buffer import PENDING, REFUSED, SYNCED, Outbox, outbox_path
from rplat.store.sync import Syncer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from dataset_helpers import EpSpec, record_session  # noqa: E402

FAR = 2_000_000_000_000_000_000  # a "now" every session is old enough at


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def row(rig, item):
    return rig.outbox.get(SERVER, item)


def content_key(data, folder="artifacts"):
    return f"{folder}/{sha(data)}.bin"


# ---------------------------------------------------------------- F1: verify reads both sides fresh


def _swap_same_size(path, data):
    st = path.stat()
    os.chmod(path, 0o644)
    path.write_bytes(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))  # size and mtime as they were


def test_verify_finds_a_station_file_swapped_for_other_bytes_of_the_same_size(tmp_path):
    rig = Rig(tmp_path)
    key = content_key(b"original")
    rig.station.blob.put(key, b"original")
    assert rig.syncer.drain(0).exit_code == 0
    _swap_same_size(Path(rig.station.blob.path(key)), b"corrupt!")
    v = rig.syncer.verify()
    assert not v["same"], v
    assert any(x["item"] == f"blob:{key}" for x in v["differs"] + v["missing"]), v


def test_verify_hashes_the_station_copy_itself_not_the_outbox(tmp_path):
    """Even when the scan misses a change (here: no scan at all), verify reads and hashes the bytes."""
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    for p in station_copies(rig, r.path, f"sessions/{r.session_id}.mcap"):
        _swap_same_size(p, b"x" * p.stat().st_size)
    rig.syncer.scan = lambda: None
    v = rig.syncer.verify()
    assert not v["same"], v
    d = {x["item"]: x for x in v["differs"]}[f"blob:sessions/{r.session_id}.mcap"]
    assert d["why"] == "different on the server and on this station" and d["station_sha256"] != d["server_sha256"]


@pytest.mark.parametrize("what", ["session file", "record"])
def test_verify_names_what_is_missing_on_the_station(tmp_path, what):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    if what == "session file":
        item = f"blob:sessions/{r.session_id}.mcap"
        lose_station_copies(rig, r.path, f"sessions/{r.session_id}.mcap")
    else:
        ep = r.episodes[0].episode_id
        item = f"rec:episode:{ep}"
        db = sqlite3.connect(rig.station.home / "meta.db")
        assert db.execute("DELETE FROM records WHERE id = ?", (ep,)).rowcount == 1
        db.commit()
        db.close()
    v = rig.syncer.verify()
    assert not v["same"], v
    d = {x["item"]: x for x in v["differs"]}[item]
    assert d["why"] == "missing on this station" and d["station_sha256"] is None and d["server_sha256"], d


# ---------------------------------------------------------------- F2: synced means the server holds it now


def test_a_session_file_the_server_lost_is_sent_again(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    ses = rig.station.meta.get(Session, r.session_id)
    rig.server.blob.delete(ses.raw_log_key)
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and rep.blobs == 1, rep.to_dict()
    assert sha(rig.server.blob.get(ses.raw_log_key)) == ses.raw_sha256
    assert row(rig, f"blob:{ses.raw_log_key}").state == SYNCED
    assert_same(rig.station, rig.server)
    assert rig.syncer.verify()["same"]


def test_a_record_the_server_lost_is_sent_again(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    db = sqlite3.connect(rig.tmp / "server" / "meta.db")  # meta stores have no delete: a lost row
    assert db.execute("DELETE FROM records WHERE id = ?", (r.session_id,)).rowcount == 1
    db.commit()
    db.close()
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and rep.records == 1, rep.to_dict()
    assert rig.server.meta.get(Session, r.session_id) == rig.station.meta.get(Session, r.session_id)
    assert_same(rig.station, rig.server)


def test_verify_queues_again_what_the_server_lost(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    key = f"sessions/{r.session_id}.mcap"
    rig.server.blob.delete(key)
    v = rig.syncer.verify()
    assert not v["same"]
    d = {x["item"]: x for x in v["differs"]}[f"blob:{key}"]
    assert d["why"].startswith("missing on the server") and d["server_sha256"] is None
    assert row(rig, f"blob:{key}").state == PENDING
    assert rig.syncer.drain(0).exit_code == 0 and rig.syncer.verify()["same"]


def test_a_file_lost_on_the_server_and_on_the_station_is_named(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    key = f"sessions/{r.session_id}.mcap"
    rig.server.blob.delete(key)
    lose_station_copies(rig, r.path, key)
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3, rep.to_dict()
    got = row(rig, f"blob:{key}")
    assert got.state == PENDING and "lost on the server and gone from this station too" in got.why, got.why
    assert "point at nothing" in got.why
    v = rig.syncer.verify()
    assert not v["same"] and any(m["item"] == f"blob:{key}" for m in v["missing"])


def test_one_sync_sends_a_session_whose_episodes_were_made_before_it(tmp_path):
    """Indexing a file (after a crash, or an import) makes the episodes before the session: one ``agent sync``
    (one whole pass) still sends them all, since a pass that sent something is followed by another."""
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and rig.server.meta.find(Episode, session_id=ses.id), rep.to_dict()


def test_a_server_that_cannot_be_reached_for_the_recheck_still_drains_later(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    rig.net.up = False
    rep = rig.syncer.drain(0)
    # round 2: a recheck that cannot run confirms nothing (exit 3, named), and changes no row
    assert rep.exit_code == 3 and rep.stopped is None and "could not be checked" in rep.unconfirmed
    assert rig.outbox.counts(SERVER)[SYNCED] > 0
    rig.net.up = True
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and rep.unconfirmed is None and rig.outbox.unconfirmed(SERVER) is None


# ---------------------------------------------------------------- F3: retention keeps what has not reached the server


def blob_session(rig, name=None):
    """A sealed session whose raw file is in the station's blob store (so retention may delete it), indexed."""
    tmp = rig.tmp / "rec.mcap"
    record_session(tmp, [EpSpec()])
    sid = SessionReader(tmp).meta.session_id
    key = f"sessions/{name or sid + '.mcap'}"
    p = Path(rig.station.blob.path(key))
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(tmp, p)
    idx = Index(rig.station.home / "index")
    built = idx.ingest(p, raw_log_key=key, meta=rig.station.meta)
    for rec in (built.session, *built.episodes):
        rig.station.meta.put(rec)
    return Datasets.from_platform(rig.station, index=idx), built.session, key, p


def synced(rig):
    """Everything on the server (two passes at most, so the setup does not lean on one pass sending it all)."""
    return rig.syncer.drain(0).exit_code == 0 or rig.syncer.drain(0).exit_code == 0


def requeue(rig, item):
    db = sqlite3.connect(outbox_path(rig.station.home))
    db.execute("UPDATE items SET state = 'pending', why = 'lost on the server' WHERE item = ?", (item,))
    db.commit()
    db.close()


def verdict(plan, sid):
    return {v.session_id: v for v in plan.verdicts}[sid]


def test_retention_never_deletes_a_session_still_waiting_to_sync(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    rig.net.up = False
    assert rig.syncer.drain(0).exit_code == 3  # queued, offline
    got = retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR)
    v = verdict(got, ses.id)
    assert v.keep and v.reason == "has_dependents" and "unsynced" in v.dependents, v.to_dict()
    assert any(f"blob:{key}" in w for w in v.dependents["unsynced"]), v.dependents
    assert p.exists()
    rig.net.up = True
    assert synced(rig)
    assert sha(rig.server.blob.get(key)) == ses.raw_sha256
    got = retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR)  # on the server now: it may go
    assert verdict(got, ses.id).reason == "deleted" and not p.exists()


def test_retention_keeps_a_session_no_sync_has_queued_yet(tmp_path):
    rig = Rig(tmp_path)
    rig.station.blob.put(content_key(b"x"), b"x")
    assert rig.syncer.drain(0).exit_code == 0  # the station syncs (its outbox names a server)
    ds, ses, key, p = blob_session(rig)  # recorded after the last scan
    v = verdict(retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR), ses.id)
    assert v.keep and any("not queued yet" in w for w in v.dependents["unsynced"]), v.to_dict()
    assert p.exists()


def test_retention_recovery_aborts_an_interrupted_delete_of_an_unsynced_session(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    rig.net.up = False
    rig.syncer.drain(0)
    # a run that died mid-delete left its marker (one naming no lease counts as over: recovery resolves it)
    rig.station.meta.put(
        Event(workspace_id=ses.workspace_id, type=retention.DELETING, session_id=ses.id, data={"keys": [key]})
    )
    out = retention.recover(ds)
    v = {x.session_id: x for x in out}[ses.id]
    assert v.keep and v.reason == "has_dependents" and "unsynced" in v.dependents, v.to_dict()
    assert p.exists()
    assert [e.type for e in rig.station.meta.find(Event, session_id=ses.id)] == [retention.ABORTED]


def test_a_session_queued_again_after_the_plan_is_kept_by_the_recheck_after_the_fence(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)
    real = retention._mark

    def mark_then_lost(ds_, s, *a, **kw):
        got = real(ds_, s, *a, **kw)
        # deterministic interleaving: right after the plan said "synced", the sync finds the server lost the file
        rig.server.blob.delete(key)
        requeue(rig, f"blob:{key}")  # as the sync's recheck does
        return got

    monkeypatch.setattr(retention, "_mark", mark_then_lost)
    v = verdict(retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR), ses.id)
    assert v.keep and "unsynced" in v.dependents, v.to_dict()
    assert p.exists()
    assert rig.syncer.drain(0).exit_code == 0 and sha(rig.server.blob.get(key)) == ses.raw_sha256


def test_an_outbox_that_cannot_be_read_keeps_every_session(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig)
    assert synced(rig)
    rig.outbox.close()
    for f in outbox_path(rig.station.home).parent.glob("outbox.db*"):
        f.unlink()
    outbox_path(rig.station.home).write_bytes(b"not a database" * 100)
    v = verdict(retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR), ses.id)
    assert v.keep and v.reason == retention.UNRESOLVED and "outbox" in v.detail, v.to_dict()
    assert p.exists()


def test_a_station_that_does_not_sync_deletes_as_before(tmp_path):
    rig = Rig(tmp_path)
    rig.outbox.close()
    for f in outbox_path(rig.station.home).parent.glob("outbox.db*"):
        f.unlink()
    ds, ses, key, p = blob_session(rig)
    assert verdict(retention.apply(ds, retention.Rule(older_than_days=0), now_ns=FAR), ses.id).reason == "deleted"
    assert not p.exists()


# ---------------------------------------------------------------- F4: one writer per server key


def second_station(rig, name):
    station = Platform.ephemeral(rig.tmp / name)
    outbox = Outbox(outbox_path(station.home))

    def connect():
        rig.net.check()
        return rig.server

    return station, outbox, Syncer(station, outbox, "srv_test", connect)


def test_two_stations_syncing_to_one_server_never_write_the_same_key(tmp_path):
    rig = Rig(tmp_path)
    a = rig.run(episodes=1)
    reset_stations()
    b_station, b_outbox, b_syncer = second_station(rig, "station_b")
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import run_sim_session
    from rplat.station import snapshot as snap

    b = run_sim_session(
        b_station,
        SimWiring(control_hz=50.0),
        episodes=1,
        episode_s=0.5,
        sim_time=True,
        threaded=False,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        policy_name="scripted",
    )
    shared = content_key(b"the same artifact")
    for st, notes in ((rig.station, b"station a notes"), (b_station, b"station b notes")):
        st.blob.put("shared/notes.bin", notes)  # a key both stations hold, with other bytes
        st.blob.put(shared, b"the same artifact")  # named for its content: the same bytes wherever it is
    ra, rb = rig.syncer.drain(0), b_syncer.drain(0)
    # every file of both stations is on the server (station b's own task record clashes with station a's task of
    # the same key and version in the shared local workspace: a record matter, outside what this test checks)
    for ob in (rig.outbox, b_outbox):
        files = [r for r in ob.rows(SERVER) if r.item.is_blob]
        assert files and all(r.state == SYNCED for r in files), [(r.item.key, r.state, r.why) for r in files]
    assert ra.exit_code == 0, (ra.pending, ra.refusals)
    assert ra.local_only.get("file:shared") == 1 and rb.local_only.get("file:shared") == 1
    assert not rig.server.blob.exists("shared/notes.bin")  # neither station's copy is the server's
    sent_a = {r.item.ref for r in rig.outbox.rows(SERVER, SYNCED) if r.item.is_blob}
    sent_b = {r.item.ref for r in b_outbox.rows(SERVER, SYNCED) if r.item.is_blob}
    assert sent_a & sent_b == {shared}, sorted(sent_a & sent_b)
    assert f"sessions/{a.session_id}.mcap" in sent_a and f"sessions/{b.session_id}.mcap" in sent_b
    assert any(k.startswith("stations/") for k in sent_a) and any(k.startswith("stations/") for k in sent_b)
    for st, sent in ((rig.station, sent_a), (b_station, sent_b)):
        for k in sent:
            local = st.blob.get(k) if st.blob.exists(k) else (Path(st.home) / k).read_bytes()
            assert rig.server.blob.get(k) == local, k


def test_a_session_whose_file_is_not_named_for_it_is_refused_and_its_file_stays(tmp_path):
    rig = Rig(tmp_path)
    ds, ses, key, p = blob_session(rig, name="run.mcap")  # sessions/run.mcap: another station could have one
    rep = rig.syncer.drain(0)
    assert rep.local_only.get("file:sessions") == 1, rep.to_dict()
    got = row(rig, f"rec:session:{ses.id}")
    assert got.state == REFUSED and "not named for it" in got.why, got.why
    assert not rig.server.blob.exists(key) and rig.server.meta.try_get(Session, ses.id) is None
    assert rig.server.meta.find(Episode, session_id=ses.id) == []


def test_bytes_that_no_longer_match_their_content_name_are_refused(tmp_path):
    rig = Rig(tmp_path)
    key = content_key(b"model weights")
    rig.station.blob.put(key, b"model weights")
    rig.syncer.scan()
    rig.station.blob.put(key, b"other weights")  # changed between the scan and the send
    rig.syncer.push()
    got = row(rig, f"blob:{key}")
    assert got.state == REFUSED and "not named for this station" in got.why, got.why
    assert not rig.server.blob.exists(key)


def test_a_record_naming_a_file_that_stays_on_the_station_waits(tmp_path):
    from rplat.schema import Task

    rig = Rig(tmp_path)
    rig.station.blob.put("notes/plan.txt", b"a key another station could hold")
    task = rig.station.meta.put(Task(workspace_id=snap_ws(), key="k", name="k", success_criteria="notes/plan.txt"))
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and rep.local_only.get("file:notes") == 1, rep.to_dict()
    got = row(rig, f"rec:task:{task.id}")
    assert got.state == PENDING and "names file notes/plan.txt" in got.why, got.why
    assert rig.server.meta.try_get(Task, task.id) is None


def snap_ws():
    from rplat.station import snapshot as snap

    return snap.LOCAL_WORKSPACE_ID
