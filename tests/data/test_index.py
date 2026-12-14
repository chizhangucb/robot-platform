"""The Parquet index: built from raw alone, rebuilt to the same rows, labels kept apart (ADR 0007)."""
import json
import os

import pyarrow.parquet as pq
import pytest
from data_helpers import STEP, T0, jpeg, new_meta, new_writer, record_episode

from rplat.data.index import RAW_TABLES, TABLES, Index, build_records, describe
from rplat.data.session import SessionReader, recover_unsealed, sha256_file
from rplat.schema import Event, Stream, event_id, new_id, stream_id


def two_episode_session(path, **kw):
    w, clock = new_writer(path, **kw)
    w.event("clock_sync", {"offset_ns": 1000}, t_ns=clock.t)
    ck, task = new_id("ck"), new_id("task")
    ep1, nxt = record_episode(w, clock, steps=10, checkpoint_id=ck, task_id=task, task_version=2,
                              initial_condition={"seed": 7, "arm_start": {"follower": [0.1, 0.2, 0.3]}})
    ep2, nxt = record_episode(w, clock, steps=6, step0=nxt, checkpoint_id=ck, task_id=task, task_version=2)
    w.close()
    return w, ep1, ep2, ck, task


def snapshot_tables(idx, tables=RAW_TABLES):
    return {t: sorted(json.dumps(r, sort_keys=True, default=str) for r in idx.rows(t)) for t in tables}


def test_ingest_makes_the_five_tables_and_rebuilds_the_records(tmp_path):
    w, ep1, ep2, ck, task = two_episode_session(tmp_path / "s.mcap")
    idx = Index(tmp_path / "index")
    built = idx.ingest(tmp_path / "s.mcap")
    for t in RAW_TABLES:
        assert (tmp_path / "index" / f"{t}.parquet").exists()
    ses = idx.session(w.meta.session_id)
    assert (ses.id, ses.workspace_id, ses.station_id, ses.mode) == (w.meta.session_id, w.meta.workspace_id,
                                                                     w.meta.station_id, "sim")
    assert ses.sealed is True and ses.raw_sha256 == sha256_file(tmp_path / "s.mcap")
    assert ses.format_version == "1" and ses.started_at_ns == T0 and ses.ended_at_ns >= ses.started_at_ns
    eps = idx.episodes(ses.id)
    assert [(e.id, e.index, e.num_frames, e.arms) for e in eps] == [(ep1, 0, 10, ("follower",)),
                                                                     (ep2, 1, 6, ("follower",))]
    assert eps[0].checkpoint_id == ck and eps[0].task_id == task and eps[0].task_version == 2
    assert eps[0].initial_condition.seed == 7 and eps[0].end_reason == "finished" and eps[0].validity_flags == ()
    assert eps[0].start_time_ns < eps[0].end_time_ns < eps[1].start_time_ns
    assert eps[0].outcome == "unknown"  # not in raw: nobody has decided
    # ids derived from the file
    streams = {s.topic: s for s in idx.streams(ses.id)}
    assert streams["/arm/follower/joint_states"].id == stream_id(ses.id, "/arm/follower/joint_states")
    assert streams["/arm/follower/joint_states"].message_count == 18  # 16 steps and one sample after each end
    assert streams["/arm/follower/joint_states"].names == ("shoulder_pan", "elbow_flex", "gripper")
    assert streams["/camera/cam_top/image/compressed"].nominal_hz == 30.0
    assert streams["/camera/cam_top/image/compressed"].role == "cam_top"
    evs = idx.events(ses.id)
    assert all(e.id == event_id(ses.id, e.topic, e.sequence) for e in evs)
    assert [e.type for e in evs if e.type != "episode_end"][:2] == ["clock_sync", "episode_start"]
    assert len(evs) == 1 + 3 * 2
    assert built.session == ses
    desc = describe(ses, idx.streams(ses.id), eps)
    assert desc["episodes"][0]["frames"] == 10 and len(desc["streams"]) == 8
    rate = {s["topic"]: s["rate_hz"] for s in desc["streams"]}["/arm/follower/joint_states"]
    assert rate == pytest.approx(30.3, abs=0.5)  # 33 ms steps


def test_the_tables_are_real_parquet_you_can_query(tmp_path):
    w, ep1, ep2, *_ = two_episode_session(tmp_path / "s.mcap")
    idx = Index(tmp_path / "index")
    idx.ingest(tmp_path / "s.mcap")
    t = pq.read_table(tmp_path / "index" / "episode.parquet")
    assert t.column("episode_id").to_pylist() == [ep1, ep2] and t.column("num_frames").to_pylist() == [10, 6]
    assert t.column("complete").to_pylist() == [True, True]
    assert idx.table("label").num_rows == 0
    assert set(TABLES) == {"session", "episode", "stream", "event", "label"}


def test_the_index_rebuilds_from_raw_to_the_same_rows(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for n in range(3):
        two_episode_session(raw / f"s{n}.mcap")
    idx = Index(tmp_path / "index")
    ids = idx.rebuild(raw)
    assert len(ids) == 3
    before = snapshot_tables(idx)
    assert all(len(rows) for rows in before.values())
    for t in RAW_TABLES:  # lose the index completely
        os.remove(tmp_path / "index" / f"{t}.parquet")
    again = Index(tmp_path / "index2")
    assert again.rebuild(raw) == ids
    assert snapshot_tables(again) == before
    assert idx.rebuild(raw) == ids and snapshot_tables(idx) == before  # and in place


def test_what_people_decide_lives_in_labels_and_survives_a_rebuild(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    w, ep1, ep2, *_ = two_episode_session(raw / "s.mcap")
    digest = sha256_file(raw / "s.mcap")
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    idx.set_outcome(ep1, "success", member_id=new_id("mem"), judge_id=new_id("jdg"))
    idx.set_outcome(ep2, "failure")
    idx.add_label(ep2, "failure_label", "dropped the ball")
    idx.add_label(ep2, "label", "needs_regrasp")
    idx.add_label(ep2, "validity_flag", "needs_review")
    idx.add_label(ep1, "allowed_export", "lerobot_v3")
    idx.set_outcome(ep2, "success")  # corrected later: the latest decision wins
    idx.rebuild(raw)
    e1, e2 = idx.episodes(w.meta.session_id)
    assert (e1.outcome, e1.allowed_exports) == ("success", ("lerobot_v3",)) and e1.judge_id is not None
    assert (e2.outcome, e2.failure_label, e2.labels, e2.validity_flags) == ("success", "dropped the ball",
                                                                           ("needs_regrasp",), ("needs_review",))
    assert idx.table("label").num_rows == 8
    assert sha256_file(raw / "s.mcap") == digest  # raw never changed
    with pytest.raises(ValueError, match="outcome"):
        idx.set_outcome(ep1, "great")
    with pytest.raises(ValueError, match="validity flag"):
        idx.add_label(ep1, "validity_flag", "hmm")
    with pytest.raises(KeyError):
        idx.add_label(new_id("ep"), "label", "x")
    with pytest.raises(ValueError, match="label key"):
        idx.add_label(ep1, "mood", "x")


def test_a_late_sample_and_a_late_stream_give_the_validity_flag_but_a_session_end_does_not(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    ep1, nxt = record_episode(w, clock, steps=5, finish=False)  # ends, then a lagging camera
    t_inside = T0 + 2 * STEP
    w.end_episode(t_ns=clock.t)
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    clock.tick(600_000_000)
    w.poll()  # timeout: committed with the camera listed in late_streams
    w.image("cam_top", t_inside, jpeg(1))  # and then a camera frame from inside it arrives
    ep2, nxt = record_episode(w, clock, steps=4, step0=nxt, finish=False)  # ends with the session
    w.close()
    idx = Index(tmp_path / "index")
    idx.ingest(tmp_path / "s.mcap")
    a, b = idx.episodes(w.meta.session_id)
    assert a.validity_flags == ("late_sample_dropped",)
    assert b.validity_flags == () and b.end_reason == "aborted"  # session end listing every stream is no fault
    assert [e.type for e in idx.events(w.meta.session_id, type="late_sample_dropped")] == ["late_sample_dropped"]
    # only the timeout, no late frame: still flagged (a commit with late_streams)
    w2, clock = new_writer(tmp_path / "t.mcap", meta=new_meta())
    record_episode(w2, clock, steps=3, finish=False)
    w2.end_episode(t_ns=clock.t)
    w2.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    clock.tick(700_000_000)
    w2.poll()
    w2.close()
    idx.ingest(tmp_path / "t.mcap")
    assert idx.episodes(w2.meta.session_id)[0].validity_flags == ("late_sample_dropped",)


def test_an_unsealed_file_is_indexed_through_its_recovery_and_flagged(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    w, clock = new_writer(raw / "s.mcap")
    ep1, nxt = record_episode(w, clock, steps=6)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    w.abandon()
    digest = sha256_file(raw / "s.mcap")
    idx = Index(tmp_path / "index")
    built = idx.ingest(raw / "s.mcap")
    ses = idx.session(w.meta.session_id)
    assert ses.sealed is False and ses.raw_sha256 == digest and ses.raw_log_key == "sessions/s.mcap"
    assert ses.recovered_log_key == "sessions/s.recovered.mcap"
    assert ses.recovery_derivation_id == recover_unsealed(raw / "s.mcap").derivation.id == built.recovery.derivation.id
    assert (raw / "s.recovered.mcap").exists() and sha256_file(raw / "s.mcap") == digest
    eps = idx.episodes(ses.id)
    assert [e.id for e in eps] == [ep1]  # the episode in progress left nothing on disk
    assert eps[0].validity_flags == ("recovered",)
    before = snapshot_tables(idx)
    assert idx.rebuild(raw) == [ses.id]  # the recovered copy is not indexed on its own, and nothing changes
    assert snapshot_tables(idx) == before


def test_an_episode_with_a_start_and_no_commit_is_incomplete(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    w, clock = new_writer(raw / "s.mcap", chunk_bytes=2000)
    ep1, nxt = record_episode(w, clock, steps=4)
    ep2, _ = record_episode(w, clock, steps=15, step0=nxt, finish=False)  # chunks close by size, no commit
    w.abandon()
    idx = Index(tmp_path / "index")
    idx.ingest(raw / "s.mcap")
    a, b = idx.episodes(w.meta.session_id)
    assert a.validity_flags == ("recovered",) and a.id == ep1
    assert b.id == ep2 and set(b.validity_flags) == {"incomplete", "recovered"} and b.end_time_ns is None
    assert 0 < b.num_frames < 15
    assert idx.table("episode").column("complete").to_pylist() == [True, False]


def test_the_clock_correction_comes_from_a_later_clock_sync_event(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    w.event("clock_sync", {"offset_ns": 1_000}, t_ns=clock.t)
    w.event("clock_sync", {"offset_ns": 4_500}, t_ns=clock.tick(STEP))
    w.close()
    ses = Index(tmp_path / "i").ingest(tmp_path / "s.mcap").session
    assert ses.clock_correction_ns == 3_500 and ses.policy_loads == ()


def test_build_records_needs_no_index_and_reads_the_same_file_the_same_way(tmp_path):
    w, ep1, ep2, *_ = two_episode_session(tmp_path / "s.mcap")
    a = build_records(SessionReader(tmp_path / "s.mcap"))
    b = build_records(SessionReader(tmp_path / "s.mcap"))
    assert a.session == b.session and a.episodes == b.episodes and a.streams == b.streams and a.events == b.events
    assert all(isinstance(s, Stream) for s in a.streams) and all(isinstance(e, Event) for e in a.events)
