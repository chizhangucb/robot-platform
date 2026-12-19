"""B07: a station syncs what it records to the shared server. Network cuts lose nothing, a replayed sync makes no
duplicates, and the server's storage cap holds for every byte sent."""

import os
import sqlite3

import pytest
from sync_kit import SERVER, Rig, assert_same, lose_station_copies, server_view, sha, station_copies

from rplat.safety import reset_stations
from rplat.schema import Episode, Event, Promotion, Session, Station, Task, Workspace
from rplat.station import snapshot as snap
from rplat.station.buffer import PENDING, REFUSED, SYNCED, BufferBusy, Outbox, outbox_path
from rplat.store.quota import SYSTEM_WORKSPACE_ID
from rplat.store.sync import SyncRefused, Syncer

WS = snap.LOCAL_WORKSPACE_ID


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def counts(rig):
    return rig.outbox.counts(SERVER)


def why(rig, item):
    row = rig.outbox.get(SERVER, item)
    return row.state, row.why


# ---------------------------------------------------------------- a network cut mid-session


def test_a_network_cut_mid_session_loses_nothing(tmp_path):
    rig = Rig(tmp_path)
    seen = []

    def between_episodes(res):
        seen.append(res.episode_id)
        if len(seen) == 1:  # the server is up: what exists so far goes now, but not the session's own records
            rep = rig.syncer.drain(0)
            assert rep.records >= 4 and rep.blobs >= 4 and rep.stopped is None, rep.to_dict()
            assert rig.server.meta.try_get(Episode, res.episode_id) is None
            rig.net.up = False  # the network drops mid-session
        elif len(seen) == 2:  # a pass while it is down: nothing is lost, nothing more is marked sent
            synced = counts(rig)[SYNCED]
            rig.syncer.drain(0)
            assert counts(rig)[SYNCED] == synced

    r = rig.run(episodes=3, on_episode=between_episodes)
    assert r.stopped is None and len(r.episodes) == 3 and r.file_state == "sealed and indexed"
    # the session ended while the server was down: it and its episodes are buffered, not on the server
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and counts(rig)[PENDING] >= 5, rep.to_dict()
    rig.net.up = True
    assert rig.server.meta.try_get(Session, r.session_id) is None
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and counts(rig) == {PENDING: 0, REFUSED: 0, SYNCED: counts(rig)[SYNCED]}, rep.to_dict()
    assert_same(rig.station, rig.server)
    ses = rig.server.meta.get(Session, r.session_id)
    assert sha(rig.server.blob.get(ses.raw_log_key)) == ses.raw_sha256
    assert sorted(e.id for e in rig.server.meta.find(Episode, session_id=r.session_id)) == sorted(seen)
    v = rig.syncer.verify()
    assert v["same"] and v["ok"]["files"] >= 1, v


def test_a_station_started_offline_syncs_once_the_server_is_up(tmp_path):
    rig = Rig(tmp_path)
    rig.net.up = False
    rig.run(episodes=1)
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and rep.stopped.startswith("server unreachable"), rep.to_dict()
    assert all(r.why is None or "unreachable" in r.why for r in rig.outbox.rows(SERVER, PENDING))
    rig.net.up = True
    assert rig.syncer.drain(0).exit_code == 0
    assert_same(rig.station, rig.server)


def test_a_cut_in_the_middle_of_a_pass_keeps_the_rest_pending_and_resumes(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=2)
    n = {"left": 3}
    real = rig.server.blob._inner.put

    def flaky(key, data):  # the third upload is where the network drops
        n["left"] -= 1
        if n["left"] == 0:
            rig.net.up = False
        return real(key, data)

    rig.server.blob._inner.put = flaky
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and rep.stopped and "unreachable" in rep.stopped
    sent = counts(rig)[SYNCED]
    assert 0 < sent < counts(rig)[SYNCED] + counts(rig)[PENDING]
    rig.net.up = True
    assert rig.server.meta.try_get(Session, rig.station.meta.find(Session)[0].id) is None  # records wait for files
    assert rig.syncer.drain(0).exit_code == 0
    assert_same(rig.station, rig.server)


# ---------------------------------------------------------------- replay makes no duplicates


def _server_state(rig):
    recs, files = server_view(rig.server)
    versions = {k: rig.server.meta.get_versioned(type(r), r.id)[1] for k, r in recs.items()}
    used = rig.server.blob.status()["used_bytes"]
    return sorted(recs), versions, files, used, rig.server.blob._ledger.audit()


def test_a_replayed_sync_makes_no_duplicates(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=2)
    assert rig.syncer.drain(0).exit_code == 0
    before = _server_state(rig)
    assert before[3] == sum(len(rig.server.blob.get(k)) for k in before[2])
    # 1. every item marked unsent, as after a crash between the sends and their marks
    db = sqlite3.connect(outbox_path(rig.station.home))
    db.execute("UPDATE items SET state = 'pending', pushed = NULL")
    db.commit()
    db.close()
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and rep.bytes == 0, rep.to_dict()
    assert _server_state(rig) == before  # no new row, no rewrite (row versions), no new file, no new charge
    # 2. the outbox lost altogether: a fresh one sends everything again, and nothing changes on the server
    rig.outbox.close()
    for p in outbox_path(rig.station.home).parent.glob("outbox.db*"):
        p.unlink()
    rig.outbox = Outbox(outbox_path(rig.station.home))
    rig.syncer = rig.make_syncer()
    assert rig.syncer.drain(0).exit_code == 0
    assert _server_state(rig) == before


def test_a_crash_between_a_send_and_its_mark_is_sent_once(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    real = rig.outbox.synced
    calls = {"n": 0}

    def crash_on_fifth(server, item, digest):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt  # the process dies right after the server took the item
        return real(server, item, digest)

    rig.outbox.synced = crash_on_fifth
    with pytest.raises(KeyboardInterrupt):
        rig.syncer.drain(0)
    rig.outbox.synced = real
    assert rig.syncer.drain(0).exit_code == 0
    state = _server_state(rig)
    assert state[3] == sum(len(rig.server.blob.get(k)) for k in state[2])  # each file charged once
    assert set(state[1].values()) == {1}  # every row written once
    assert_same(rig.station, rig.server)


# ---------------------------------------------------------------- the storage cap holds during sync


def test_the_server_storage_cap_holds_during_sync(tmp_path):
    probe = Rig(tmp_path / "probe")
    probe.run(episodes=1)
    total = sum(len(probe.station.blob.get(k)) for k in probe.station.blob.list() if not k.startswith("sessions/"))
    ses = probe.station.meta.find(Session)[0]
    raw = len((probe.station.home / ses.raw_log_key).read_bytes())

    rig = Rig(tmp_path / "real", cap=total + raw // 2)  # the snapshot files fit, the session file does not
    rig.run(episodes=1)
    ses = rig.station.meta.find(Session)[0]
    raw = len((rig.station.home / ses.raw_log_key).read_bytes())
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3, rep.to_dict()
    state, reason = why(rig, f"blob:{ses.raw_log_key}")
    assert state == PENDING and reason.startswith("server storage cap"), reason
    state, reason = why(rig, f"rec:session:{ses.id}")
    assert state == PENDING and "waits for its file" in reason, reason
    assert not rig.server.blob._inner.exists(ses.raw_log_key)
    assert rig.server.meta.try_get(Session, ses.id) is None
    st = rig.server.blob.status()
    assert st["used_bytes"] <= rig.cap and rig.server.blob._ledger.audit()[0] == rig.server.blob._ledger.audit()[1]
    # nothing past the cap, however often it is tried
    for _ in range(3):
        rig.syncer.drain(0)
    assert rig.server.blob.status()["used_bytes"] == st["used_bytes"]
    # the operator raises the cap: the rest goes, charged once
    rig.recap(total + raw + 10_000)
    assert rig.syncer.drain(0).exit_code == 0
    assert_same(rig.station, rig.server)
    used = rig.server.blob.status()["used_bytes"]
    assert used == sum(len(rig.server.blob.get(k)) for k in rig.server.blob.list()) <= rig.cap


def test_a_quota_ledger_that_cannot_be_read_blocks_the_upload_and_keeps_it(tmp_path):
    rig = Rig(tmp_path, cap=10**9)
    rig.run(episodes=1)
    rig.net.ledger_up = False
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and "QuotaUnavailable" in rep.stopped, rep.to_dict()
    assert rig.server.blob._inner.list() == []
    rig.net.ledger_up = True
    assert rig.syncer.drain(0).exit_code == 0
    assert_same(rig.station, rig.server)


# ---------------------------------------------------------------- what is refused, and why


def test_a_change_made_on_the_server_is_never_overwritten(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    st = rig.station.meta.find(Station)[0]
    rig.server.meta.update(Station, st.id, status="paused")  # someone changes it on the server
    assert rig.syncer.drain(0).exit_code == 0  # the station did not change it: nothing is sent
    assert rig.server.meta.get(Station, st.id).status == "paused"
    rig.station.meta.update(Station, st.id, status="operating")  # now the station changes its own copy
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 4, rep.to_dict()
    state, reason = why(rig, f"rec:station:{st.id}")
    assert state == REFUSED and "changed on the server" in reason
    assert rig.server.meta.get(Station, st.id).status == "paused"  # kept as the server has it


def test_a_station_change_goes_when_the_server_still_holds_what_was_sent(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    st = rig.station.meta.find(Station)[0]
    rig.station.meta.update(Station, st.id, status="operating")
    assert rig.syncer.drain(0).exit_code == 0
    assert rig.server.meta.get(Station, st.id).status == "operating"


def test_a_write_once_record_that_differs_on_the_server_is_refused(tmp_path):
    rig = Rig(tmp_path)
    task = rig.station.meta.put(Task(workspace_id=WS, key="k", name="k", success_criteria="local"))
    rig.server.meta.put(Task(id=task.id, workspace_id=WS, key="other", name="k", success_criteria="server"))
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 4
    state, reason = why(rig, f"rec:task:{task.id}")
    assert state == REFUSED and "write-once" in reason, reason
    assert rig.server.meta.get(Task, task.id).success_criteria == "server"


def test_a_session_retention_deleted_on_the_server_is_not_sent_back(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=2)
    rig.server.meta.put(
        Event(
            workspace_id=WS,
            type="raw_session_deleted",
            session_id=r.session_id,
            data={"keys": [f"sessions/{r.session_id}.mcap"]},
        )
    )
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 4
    for item in (
        f"blob:sessions/{r.session_id}.mcap",
        f"rec:session:{r.session_id}",
        *(f"rec:episode:{e.episode_id}" for e in r.episodes),
    ):
        state, reason = why(rig, item)
        assert state == REFUSED and "retention" in reason, (item, reason)
    assert rig.server.meta.try_get(Session, r.session_id) is None
    assert not rig.server.blob._inner.exists(f"sessions/{r.session_id}.mcap")
    assert rig.server.meta.find(Episode, session_id=r.session_id) == []


def test_a_session_file_changed_after_indexing_is_refused_and_its_session_waits(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    for p in station_copies(rig, r.path, f"sessions/{r.session_id}.mcap"):
        os.chmod(p, 0o644)  # a sealed file is read-only; something changed it anyway
        with open(p, "ab") as f:
            f.write(b"x")
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3
    state, reason = why(rig, f"blob:sessions/{r.session_id}.mcap")
    assert state == REFUSED and "does not hash" in reason
    state, reason = why(rig, f"rec:session:{r.session_id}")
    assert state == PENDING and "waits for its file" in reason
    assert rig.server.meta.try_get(Session, r.session_id) is None
    assert not rig.server.blob._inner.exists(f"sessions/{r.session_id}.mcap")


def test_a_session_file_still_being_written_is_not_sent(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    loose = rig.station.home / "sessions" / "ses_00000000000000zz.mcap"
    loose.write_bytes(b"half a file")  # no session record yet: a run is still writing it
    rig.syncer.drain(0)
    assert rig.outbox.get(SERVER, "blob:sessions/ses_00000000000000zz.mcap") is None
    assert "sessions/ses_00000000000000zz.mcap" not in rig.server.blob._inner.list()


def test_a_record_naming_a_refused_record_the_server_lacks_waits(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    ses = rig.station.meta.get(Session, r.session_id)
    ep = rig.station.meta.find(Episode, session_id=ses.id)[0]
    rig.syncer.scan()
    rig.outbox.refuse(SERVER, rig.outbox.get(SERVER, f"rec:session:{ses.id}").item, "refused for the test")
    rig.syncer.push()
    state, reason = why(rig, f"rec:episode:{ep.id}")
    assert state == PENDING and f"names session {ses.id}" in reason, reason
    assert rig.server.meta.try_get(Episode, ep.id) is None


def test_only_what_a_station_makes_is_sent(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    m = rig.station.meta
    ws = m.put(Workspace(workspace_id=WS, name="local")) if m.try_get(Workspace, WS) is None else None
    appr = m.put(Event(workspace_id=WS, type="spend_approved", data={"amount": 1}))
    fence = m.put(Event(workspace_id=WS, type="raw_session_deleting", session_id=r_id(m)))
    alert = m.put(Event(workspace_id=SYSTEM_WORKSPACE_ID, type="storage_quota_warning"))
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0
    for rec in (appr, fence, alert, *([ws] if ws else [])):
        assert rig.server.meta.try_get(type(rec), rec.id) is None, rec
    assert rep.local_only.get("event:spend_approved") == 1 and rep.local_only.get("event:raw_session_deleting") == 1
    assert_same(rig.station, rig.server)


def r_id(meta):
    return meta.find(Session)[0].id


def test_a_promotion_on_the_station_stays_local(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    from rplat.store.sync import SYNC_KINDS

    assert Promotion.record_kind() not in SYNC_KINDS and "role" not in SYNC_KINDS and "member" not in SYNC_KINDS


# ---------------------------------------------------------------- the outbox


def test_two_syncs_never_run_at_once(tmp_path):
    rig = Rig(tmp_path)
    with rig.outbox.lock():
        other = Outbox(outbox_path(rig.station.home))
        with pytest.raises(BufferBusy, match="another sync"):
            with other.lock():
                pass
    with other.lock():  # free again once the first is done
        pass


def test_new_content_makes_a_synced_item_pending_and_old_content_synced_again(tmp_path):
    rig = Rig(tmp_path)
    rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    st = rig.station.meta.find(Station)[0]
    item = f"rec:station:{st.id}"
    old = rig.station.meta.get(Station, st.id)
    rig.station.meta.update(Station, st.id, status="operating")
    rig.syncer.scan()
    assert rig.outbox.get(SERVER, item).state == PENDING
    rig.station.meta.put(old)  # back to what the server holds
    rig.syncer.scan()
    assert rig.outbox.get(SERVER, item).state == SYNCED


def test_retry_refused_tries_a_refused_item_again(tmp_path):
    rig = Rig(tmp_path)
    task = rig.station.meta.put(Task(workspace_id=WS, key="k", name="k", success_criteria="local"))
    other = rig.server.meta.put(Task(id=task.id, workspace_id=WS, key="other", name="k", success_criteria="x"))
    assert rig.syncer.drain(0).exit_code == 4
    assert rig.outbox.retry_refused(SERVER) == 1
    assert rig.outbox.get(SERVER, f"rec:task:{task.id}").state == PENDING
    assert other.id == task.id


# ---------------------------------------------------------------- the server config


def test_the_station_own_store_is_never_a_sync_target(tmp_path):
    rig = Rig(tmp_path)
    rig.station.meta.put(Task(workspace_id=WS, key="k", name="k", success_criteria="x"))
    s = Syncer(rig.station, rig.outbox, SERVER, lambda: rig.station)
    s.scan()
    with pytest.raises(SyncRefused, match="this station's own"):
        s.push()


def test_another_writer_between_the_check_and_the_upload_is_caught(tmp_path):
    rig = Rig(tmp_path)
    task_blob = f"artifacts/{sha(b'station bytes')}.bin"  # named for its content: a key that goes
    rig.station.blob.put(task_blob, b"station bytes")
    real = rig.server.blob._inner.put

    def put_then_someone_else(key, data):
        real(key, data)
        if key == task_blob:  # deterministic interleaving: another writer lands right after this upload
            real(key, b"other writer")

    rig.server.blob._inner.put = put_then_someone_else
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 4, rep.to_dict()
    state, reason = why(rig, f"blob:{task_blob}")
    assert state == REFUSED and "other bytes" in reason, reason


def test_a_key_the_server_holds_with_other_bytes_is_never_overwritten(tmp_path):
    rig = Rig(tmp_path)
    key = f"artifacts/{sha(b'station bytes')}.bin"
    rig.station.blob.put(key, b"station bytes")
    rig.server.blob.put(key, b"server bytes")
    assert rig.syncer.drain(0).exit_code == 4
    assert rig.server.blob.get(key) == b"server bytes"
    assert why(rig, f"blob:{key}")[0] == REFUSED


# ---------------------------------------------------------------- self-check findings (Grok pass)


def test_a_session_that_cannot_be_sent_leaves_none_of_its_records_on_the_server(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=2)
    for p in station_copies(rig, r.path, f"sessions/{r.session_id}.mcap"):
        os.chmod(p, 0o644)
        with open(p, "ab") as f:
            f.write(b"x")  # the file no longer hashes to the session: it and so the session are never sent
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3 and rep.refused == 1, rep.to_dict()  # the session's records stay buffered
    assert rig.server.meta.try_get(Session, r.session_id) is None
    from rplat.schema import PolicyCall, Stream

    for cls in (Episode, Stream, PolicyCall, Event):
        assert rig.server.meta.find(cls, session_id=r.session_id) == [], cls
    for e in r.episodes:
        state, reason = why(rig, f"rec:episode:{e.episode_id}")
        assert state == PENDING and f"names session {r.session_id}" in reason, reason


def test_a_file_put_back_after_it_went_missing_is_sent(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    key = f"sessions/{r.session_id}.mcap"
    rig.syncer.scan()
    data = open(r.path, "rb").read()
    lose_station_copies(rig, r.path, key)
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 3
    state, reason = why(rig, f"blob:{key}")
    assert state == PENDING and "gone from this station" in reason, reason
    with open(r.path, "wb") as f:  # restored from a backup
        f.write(data)
    assert rig.syncer.drain(0).exit_code == 0
    assert rig.server.blob.get(key) == data
    assert_same(rig.station, rig.server)


def _fence_lands_after_the_check(rig, session_id, method):
    """Deterministic interleaving: retention on the server fences the session right after the sync's fence check
    reads "not fenced" (inside the server call ``method``, which runs between that check and the write)."""
    real = getattr(rig.server.blob._inner, method)
    armed = {"on": True}

    def then_fence(key, *a):
        if armed["on"] and key == f"sessions/{session_id}.mcap":
            armed["on"] = False
            rig.server.meta.put(
                Event(workspace_id=WS, type="raw_session_deleted", session_id=session_id, data={"keys": [key]})
            )
        return real(key, *a)

    setattr(rig.server.blob._inner, method, then_fence)
    return armed


@pytest.mark.parametrize("method", ["exists", "put"])
def test_a_fence_that_lands_during_the_upload_takes_the_upload_back(tmp_path, method):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    key = f"sessions/{r.session_id}.mcap"
    armed = _fence_lands_after_the_check(rig, r.session_id, method)
    rep = rig.syncer.drain(0)
    assert not armed["on"]
    assert rep.exit_code == 4, rep.to_dict()
    state, reason = why(rig, f"blob:{key}")
    assert state == REFUSED and "retention" in reason, reason
    assert not rig.server.blob._inner.exists(key)
    assert rig.server.meta.try_get(Session, r.session_id) is None
    assert rig.server.meta.find(Episode, session_id=r.session_id) == []
    assert rig.server.blob.status()["used_bytes"] == sum(len(rig.server.blob.get(k)) for k in rig.server.blob.list())


def test_a_fence_that_lands_while_a_record_is_written_is_never_reported_synced(tmp_path):
    rig = Rig(tmp_path)
    r = rig.run(episodes=1)
    real = rig.server.meta.put_if_unmoved

    def then_fence(rec, expect):
        got = real(rec, expect)
        if isinstance(rec, Session):
            rig.server.meta.put(Event(workspace_id=WS, type="raw_session_deleting", session_id=rec.id))
        return got

    rig.server.meta.put_if_unmoved = then_fence
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 4, rep.to_dict()
    state, reason = why(rig, f"rec:session:{r.session_id}")
    assert state == REFUSED and "fenced while this record was written" in reason, reason
    for e in r.episodes:  # nothing of the session follows it
        assert rig.server.meta.try_get(Episode, e.episode_id) is None


# ---------------------------------------------------------------- J2 round 2: a replayed checkpoint artifact


def test_a_checkpoint_artifact_already_on_the_server_gets_a_fresh_age_from_a_replay(tmp_path):
    """J2 round 2: the server holds the same bytes under a checkpoint key as an old unreferenced file. The push that
    finds them puts them again (under the artifact lock, with a fresh age, no new charge), so the checkpoint cleanup
    keeps the file until the record that names it lands."""
    from rplat.improve.checkpoint import collect_artifacts

    rig = Rig(tmp_path)
    data = b"a checkpoint artifact"
    key = f"checkpoints/{WS}/{sha(data)}.bcmlp"
    rig.station.blob.put(key, data)
    rig.server.blob.put(key, data)
    old = os.stat(rig.server.blob.path(key)).st_mtime - 30 * 24 * 3600
    os.utime(rig.server.blob.path(key), (old, old))
    used = rig.server.blob.status()["used_bytes"]
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and rig.outbox.get(SERVER, f"blob:{key}").state == SYNCED, rep.to_dict()
    assert rig.server.blob.status()["used_bytes"] == used  # the same bytes again: no new charge
    gc = collect_artifacts(rig.server, apply=True)
    assert gc.refused is None, gc
    assert key not in gc.deleted and rig.server.blob.get(key) == data, gc


def test_a_record_naming_an_artifact_the_server_holds_finds_it_there_after_landing(tmp_path, monkeypatch):
    """J2 round 2: a record names a checkpoint artifact this station never queued, which the server holds as an old
    unreferenced file. The check that the server holds it puts it again (artifact lock, fresh age), so a cleanup
    that runs between that check and the record landing keeps it."""
    from rplat.improve.checkpoint import collect_artifacts
    from rplat.schema import Checkpoint
    from rplat.store.sync import Syncer

    rig = Rig(tmp_path)
    rig.run(episodes=1)
    assert rig.syncer.drain(0).exit_code == 0
    data = b"an artifact only the server holds"
    key = f"checkpoints/{WS}/{sha(data)}.bcmlp"
    rig.server.blob.put(key, data)
    old = os.stat(rig.server.blob.path(key)).st_mtime - 30 * 24 * 3600
    os.utime(rig.server.blob.path(key), (old, old))
    ck = rig.station.meta.find(Checkpoint)[0]
    rig.station.meta.update(Checkpoint, ck.id, artifact_key=key)
    real_holds, ran = Syncer._holds, []

    def holds_then_cleanup(self, srv, rec, state):
        real_holds(self, srv, rec, state)
        if isinstance(rec, Checkpoint) and rec.artifact_key == key:
            ran.append(collect_artifacts(srv, apply=True))  # between the check and the record landing

    monkeypatch.setattr(Syncer, "_holds", holds_then_cleanup)
    rep = rig.syncer.drain(0)
    assert rep.exit_code == 0 and ran and ran[0].refused is None, (rep.to_dict(), ran)
    assert rig.server.meta.get(Checkpoint, ck.id).artifact_key == key
    assert key not in ran[0].deleted and rig.server.blob.get(key) == data, ran[0]


def test_a_synced_artifact_the_cleanup_deleted_is_sent_again_before_its_record(tmp_path, monkeypatch):
    """J2 round 3: the artifact went up in an earlier pass and its record did not (a cut), then the server's cleanup
    deleted the old unreferenced file. A plain push (the agent loop, no recheck) holds the record and sends the
    file again first; the record never lands naming a file the server does not hold."""
    from rplat.improve.checkpoint import collect_artifacts
    from rplat.schema import Checkpoint
    from rplat.store.sync import Syncer

    rig = Rig(tmp_path)
    rig.run(episodes=1)
    data = b"a station trained artifact"
    key = f"checkpoints/{WS}/{sha(data)}.bcmlp"
    rig.station.blob.put(key, data)
    ck = rig.station.meta.find(Checkpoint)[0]
    rig.station.meta.update(Checkpoint, ck.id, artifact_key=key)
    real = Syncer._push_blob

    def push_then_cut(self, srv, row, *a):
        out = real(self, srv, row, *a)
        if row.item.ref == key:
            rig.net.up = False
        return out

    monkeypatch.setattr(Syncer, "_push_blob", push_then_cut)
    rig.syncer.scan()
    rig.syncer.push()
    monkeypatch.setattr(Syncer, "_push_blob", real)
    rig.net.up = True
    assert rig.outbox.get(SERVER, f"blob:{key}").state == SYNCED
    assert rig.server.meta.try_get(Checkpoint, ck.id) is None
    old = os.stat(rig.server.blob.path(key)).st_mtime - 30 * 24 * 3600
    os.utime(rig.server.blob.path(key), (old, old))
    assert key in collect_artifacts(rig.server, apply=True).deleted
    rig.syncer.scan()
    rig.syncer.push()
    rec = rig.server.meta.try_get(Checkpoint, ck.id)
    assert rec is None or rec.artifact_key != key or rig.server.blob.exists(key), "the record landed without its file"
    assert rig.outbox.get(SERVER, f"blob:{key}").state == PENDING
    rig.syncer.scan()
    rig.syncer.push()  # the next pass: the file first, then the record
    assert rig.server.meta.get(Checkpoint, ck.id).artifact_key == key and rig.server.blob.get(key) == data
