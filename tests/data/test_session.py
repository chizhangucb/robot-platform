"""Raw session files: write then read, chunks, commits, sealing, crash and recovery (ADR 0007)."""

import hashlib
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest
from data_helpers import JOINTS, STEP, Clock, chunks_of, jpeg, new_meta, new_writer, record_episode
from mcap.reader import make_reader

from rplat.data import msgs
from rplat.data.session import (
    COMMITS,
    CHUNK,
    EVENTS,
    WRITE_TIMES,
    EpisodeError,
    SealedError,
    SessionError,
    SessionReader,
    SessionWriter,
    recover_unsealed,
    sha256_file,
)
from rplat.schema import Frame, new_id

# ---------------------------------------------------------------- write then read is equal


def test_write_then_read_is_equal(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    w.add_policy()
    ep = new_id("ep")
    w.event("clock_sync", {"offset_ns": 5}, t_ns=clock.t)
    w.begin_episode(ep, t_ns=clock.t, source="sim", task_id=new_id("task"), task_version=1)
    sent = []
    for i in range(12):
        t = clock.tick(STEP)
        pos = [0.1 * i, -0.2 * i, 0.3]
        w.joint_states("follower", t, pos, [1.0, 2.0, 3.0], [0.5, 0.5, 0.5])
        w.image("cam_top", t, jpeg(i))
        w.action_commanded("follower", t, [p + 0.01 for p in pos])
        w.action_applied("follower", t + 2000, [p + 0.005 for p in pos])
        call = new_id("pc")
        w.control_step(
            "follower",
            t,
            i,
            control_source="policy",
            takeover_phase="autonomous",
            policy_call_id=call,
            chunk_offset=i % 5,
            flags=["clamped"] if i % 3 == 0 else [],
            applied_time_ns=t + 2000,
        )
        sent.append((t, pos, call, i % 5, ["clamped"] if i % 3 == 0 else []))
    w.end_episode(t_ns=clock.t)
    t = clock.tick(STEP)
    w.joint_states("follower", t, [0, 0, 0])
    w.image("cam_top", t, jpeg(99))
    assert w.committed
    w.close()

    r = SessionReader(tmp_path / "s.mcap")
    assert r.sealed and not r.torn
    assert r.meta.session_id == w.meta.session_id and r.meta.mode == "sim"
    joints = [m for m in r.messages(["/arm/follower/joint_states"])]
    assert [m.log_time_ns for m in joints[:12]] == [s[0] for s in sent]
    assert joints[3].data["name"] == list(JOINTS) and joints[3].data["position"] == sent[3][1]
    assert joints[3].data["velocity"] == [1.0, 2.0, 3.0] and joints[3].data["effort"] == [0.5] * 3
    images = [m for m in r.messages(["/camera/cam_top/image/compressed"])]
    assert [m.data["data"] for m in images[:12]] == [jpeg(i) for i in range(12)]
    assert images[0].data["format"] == "jpeg" and images[0].data["frame_id"] == "cam_top_optical_frame"
    assert images[0].data["timestamp"] == images[0].log_time_ns
    frames = list(r.frames())
    assert len(frames) == 12 and all(isinstance(f, Frame) for f in frames)
    for f, (t, pos, call, off, flags) in zip(frames, sent):
        assert (f.log_time_ns, f.episode_id, f.policy_call_id, f.chunk_offset, list(f.flags)) == (
            t,
            ep,
            call,
            off,
            flags,
        )
        assert f.commanded == pytest.approx([p + 0.01 for p in pos]) and f.applied == pytest.approx(
            [p + 0.005 for p in pos]
        )
        assert f.applied_time_ns == t + 2000 and f.write_time_ns is not None and f.write_time_ns >= f.log_time_ns
    assert [f.step for f in frames] == list(range(12))
    ev = r.events()
    assert [e["type"] for e in ev] == ["clock_sync", "episode_start", "episode_end", "episode_commit"]
    assert ev[1]["data"]["task_version"] == 1 and ev[0]["data"] == {"offset_ns": 5}


def test_sequence_is_a_per_channel_counter_from_zero(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=5)
    w.close()
    r = SessionReader(tmp_path / "s.mcap")
    for topic in (
        "/arm/follower/joint_states",
        "/arm/follower/control_step",
        "/camera/cam_top/image/compressed",
        EVENTS,
        COMMITS,
    ):
        seqs = [m.sequence for m in r.messages([topic], decode=False)]
        assert seqs == list(range(len(seqs))), topic
    seen = [(m.topic, m.sequence) for m in r.messages()]
    assert len(seen) == len(set(seen))


def test_log_time_is_capture_and_playback_is_in_capture_order(tmp_path):
    """A camera 40 ms late arrives after the joint sample it pairs with, yet plays in capture order."""
    w, clock = new_writer(tmp_path / "s.mcap")
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    capture = []
    for i in range(10):
        t_cap = clock.tick(STEP)
        w.joint_states("follower", t_cap, [0.0] * 3)
        clock.tick(40_000_000)  # the frame comes out of the camera 40 ms after capture
        w.image("cam_top", t_cap, jpeg(i), receive_ns=clock.t)
        capture.append(t_cap)
    w.close()
    r = SessionReader(tmp_path / "s.mcap")
    order = [m.log_time_ns for m in r.messages(["/arm/follower/joint_states", "/camera/cam_top/image/compressed"])]
    assert order == sorted(order)
    cam = list(r.messages(["/camera/cam_top/image/compressed"]))
    assert [m.log_time_ns for m in cam] == capture
    assert all(m.publish_time_ns - m.log_time_ns == 40_000_000 for m in cam)  # receive time kept apart
    assert all(m.write_time_ns >= m.publish_time_ns for m in cam)


# ---------------------------------------------------------------- chunks and write times


def _assert_chunks_carry_their_write_times(path):
    chunks = chunks_of(path)
    assert chunks
    for ch in chunks:
        assert ch[-1][0] == WRITE_TIMES, "every chunk ends with its WriteTimes record"
        assert all(t != WRITE_TIMES for t, _ in ch[:-1])
    r = SessionReader(path)
    wt = {}
    for m in r.messages([WRITE_TIMES]):
        wt[m.sequence] = m.data
    for ch, seq in zip(chunks, range(len(chunks))):
        d = wt[ch[-1][1]]
        listed = [(d["topics"][i], s) for i, s in zip(d["topic_index"], d["sequence"])]
        assert listed == ch[:-1], "the record lists exactly the other messages of its own chunk"
    for m in r.messages(decode=False):
        if m.topic != WRITE_TIMES:
            assert m.write_time_ns is not None, (m.topic, m.sequence)


def test_chunks_close_by_size_by_time_and_at_commit_and_each_carries_its_write_times(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap", chunk_bytes=50_000, chunk_seconds=1.0)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    big = b"\xff\xd8" + os.urandom(20_000) + b"\xff\xd9"
    for i in range(30):  # 600 KB: several size closes
        w.image("cam_top", clock.tick(STEP), big)
    n_size = len(chunks_of_file(tmp_path / "s.mcap"))
    assert n_size >= 10
    before = len(w._chunk)
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)  # a small write, then a second passes
    clock.tick(1_100_000_000)
    w.poll()
    assert w._chunk == [] and before < 5
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    w.end_episode(t_ns=clock.t)
    w.image("cam_top", clock.tick(STEP), jpeg(1))
    w.joint_states("follower", clock.t, [0.0] * 3)
    assert w.committed and w._chunk == []  # the commit closed the chunk it is in
    w.close()
    _assert_chunks_carry_their_write_times(tmp_path / "s.mcap")


def chunks_of_file(path):
    return chunks_of(path)


def test_the_library_never_closes_a_chunk_between_a_message_and_its_write_times(tmp_path):
    """3 MB of messages with the 1 MiB budget: every chunk on disk still ends with its WriteTimes record."""
    w, clock = new_writer(tmp_path / "s.mcap", cams=("cam_top", "cam_side"))
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    big = b"\xff\xd8" + os.urandom(300_000) + b"\xff\xd9"
    for _ in range(10):
        t = clock.tick(STEP)
        w.image("cam_top", t, big)
        w.image("cam_side", t, big)
    w.close()
    _assert_chunks_carry_their_write_times(tmp_path / "s.mcap")


def test_a_chunk_that_reaches_disk_whole_has_every_write_time(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=20)
    path = tmp_path / "s.mcap"
    _assert_chunks_carry_their_write_times(path)  # sealed
    w.close()
    _assert_chunks_carry_their_write_times(path)


# ---------------------------------------------------------------- commit


def test_an_ended_episode_waits_for_every_sensor_stream_to_catch_up(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    ep, _ = record_episode(w, clock, steps=5, finish=False)
    w.end_episode(t_ns=clock.t)
    assert not w.committed
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    assert not w.committed  # the camera has not delivered a sample captured after the end
    w.image("cam_top", clock.t, jpeg(1))
    assert w.committed
    w.close()
    commit = [e for e in SessionReader(tmp_path / "s.mcap").events() if e["type"] == "episode_commit"][0]
    assert commit["data"]["late_streams"] == [] and commit["data"]["episode_id"] == ep
    assert "session_end" not in commit["data"]


def test_the_commit_lists_the_last_sequence_of_every_topic(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=7)
    w.close()
    r = SessionReader(tmp_path / "s.mcap")
    c = [e for e in r.events() if e["type"] == "episode_commit"][0]["data"]
    last = c["last_sequence"]
    assert last["/arm/follower/control_step"] == 6 and last["/arm/follower/joint_states"] == 7
    assert last[EVENTS] == 1 and WRITE_TIMES not in last and COMMITS not in last  # the commit itself is not yet in
    assert (c["start_log_time_ns"], c["end_log_time_ns"]) == tuple(
        e["log_time_ns"] for e in r.events() if e["type"] in ("episode_start", "episode_end")
    )


def test_a_lagging_stream_times_out_after_half_a_second_and_is_listed(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=5, finish=False)
    w.end_episode(t_ns=clock.t)
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    clock.tick(400_000_000)
    w.poll()
    assert not w.committed
    clock.tick(150_000_000)
    w.poll()
    assert w.committed
    w.close()
    c = [e for e in SessionReader(tmp_path / "s.mcap").events() if e["type"] == "episode_commit"][0]["data"]
    assert c["late_streams"] == ["/camera/cam_top/image/compressed"] and "session_end" not in c


def test_the_next_episode_does_not_start_until_the_last_is_committed(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=3, finish=False)
    with pytest.raises(EpisodeError, match="still open"):
        w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    w.end_episode(t_ns=clock.t)
    with pytest.raises(EpisodeError, match="not committed"):
        w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    w.image("cam_top", clock.t, jpeg(0))
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")  # committed: fine
    w.close()


def test_a_sample_from_inside_a_committed_episode_is_written_but_dropped_from_it(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    t_inside = clock.t + 5 * STEP
    ep, _ = record_episode(w, clock, steps=10, cams=("cam_top",), finish=False)
    w.end_episode(t_ns=clock.t)
    clock.tick(STEP)
    w.joint_states("follower", clock.t, [0.0] * 3)
    clock.tick(600_000_000)
    w.poll()  # the camera never caught up: committed with it listed
    assert w.committed
    seq = w.image("cam_top", t_inside, jpeg(77))  # 0.6 s late, captured inside the episode
    w.close()
    r = SessionReader(tmp_path / "s.mcap")
    ev = r.events()
    dropped = [e for e in ev if e["type"] == "late_sample_dropped"]
    assert [d["data"] for d in dropped] == [
        {"episode_id": ep, "topic": "/camera/cam_top/image/compressed", "sequence": seq}
    ]
    assert any(m.sequence == seq for m in r.messages(["/camera/cam_top/image/compressed"]))  # still in the file
    commit = [e for e in ev if e["type"] == "episode_commit"][0]["data"]
    assert commit["last_sequence"]["/camera/cam_top/image/compressed"] < seq  # and outside the episode's range


def test_closing_with_an_open_episode_aborts_it_and_commits_without_blame(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=4, finish=False)
    w.close()
    ev = SessionReader(tmp_path / "s.mcap").events()
    assert [e["type"] for e in ev] == ["episode_start", "episode_end", "episode_commit"]
    assert ev[1]["data"]["reason"] == "aborted" and ev[2]["data"]["session_end"] is True
    assert ev[2]["data"]["late_streams"]  # nothing caught up, and that is not a fault


def test_the_writer_alone_writes_commits_and_episode_events(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    for t in ("episode_commit", "late_sample_dropped", "episode_start", "episode_end"):
        with pytest.raises(SessionError, match="own method"):
            w.event(t, {})
    w.close()


# ---------------------------------------------------------------- sealed


def test_a_sealed_file_refuses_writes_and_cannot_be_opened_again(tmp_path):
    path = tmp_path / "s.mcap"
    w, clock = new_writer(path)
    record_episode(w, clock, steps=3)
    w.close()
    digest = sha256_file(path)
    for call in (
        lambda: w.joint_states("follower", clock.t, [0.0] * 3),
        lambda: w.image("cam_top", clock.t, jpeg(1)),
        lambda: w.event("clock_sync", {}),
        lambda: w.begin_episode(new_id("ep"), source="sim"),
        lambda: w.add_camera("cam_x"),
    ):
        with pytest.raises(SealedError):
            call()
    w.close()  # closing twice is fine
    with pytest.raises(SessionError, match="written once"):
        SessionWriter(path, new_meta())
    assert not os.access(path, os.W_OK)
    with pytest.raises(PermissionError):
        open(path, "ab")
    assert sha256_file(path) == digest
    with open(path, "rb") as f:  # the stock reader is happy with it
        assert sum(1 for _ in make_reader(f).iter_messages()) > 0


def test_the_session_metadata_sits_outside_chunks_right_after_the_header(tmp_path):
    path = tmp_path / "s.mcap"
    w, clock = new_writer(path)
    w.abandon()  # nothing written yet but the header, the metadata and the channels' buffer
    r = SessionReader(path)
    assert not r.sealed and r.meta.session_id == w.meta.session_id and r.meta.format_version == "1"
    assert r.meta.snapshot_digest == "ab" * 32


# ---------------------------------------------------------------- crash and recovery


def test_a_crash_leaves_an_unsealed_file_the_stock_reader_refuses(tmp_path):
    path = tmp_path / "s.mcap"
    w, clock = new_writer(path)
    record_episode(w, clock, steps=5)
    w.abandon()
    with open(path, "rb") as f, pytest.raises(Exception):
        list(make_reader(f).iter_messages())
    r = SessionReader(path)
    assert not r.sealed
    assert [e["type"] for e in r.events()] == ["episode_start", "episode_end", "episode_commit"]


def test_recovery_keeps_whole_chunks_in_a_new_sealed_file_and_leaves_the_original_alone(tmp_path):
    path = tmp_path / "s.mcap"
    w, clock = new_writer(path)
    ep1, nxt = record_episode(w, clock, steps=6)
    ep2, nxt = record_episode(w, clock, steps=6, step0=nxt)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)  # in the buffer, never reaches the disk
    w.abandon()
    digest = sha256_file(path)
    size = path.stat().st_size
    rec = recover_unsealed(path)
    assert sha256_file(path) == digest and path.stat().st_size == size  # the original is untouched
    assert rec.path.name == "s.recovered.mcap" and rec.source_sha256 == digest
    d = rec.derivation
    assert d.operation == "recover_unsealed" and d.source_digests[w.meta.session_id] == digest
    r = SessionReader(rec.path)
    assert r.sealed
    commits = [e["data"]["episode_id"] for e in r.events() if e["type"] == "episode_commit"]
    assert commits == [ep1, ep2]
    assert {f.episode_id for f in r.frames()} == {ep1, ep2}
    _assert_chunks_carry_their_write_times(rec.path)
    again = recover_unsealed(path)  # repeatable: same derivation, the sealed copy is reused
    assert again.derivation.id == d.id and again.messages == rec.messages
    with pytest.raises(SessionError, match="sealed"):
        recover_unsealed(rec.path)


def test_a_torn_last_chunk_is_ignored_and_what_came_before_is_kept(tmp_path):
    path = tmp_path / "s.mcap"
    w, clock = new_writer(path, chunk_bytes=10_000)
    ep1, nxt = record_episode(w, clock, steps=5)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    big = b"\xff\xd8" + os.urandom(30_000) + b"\xff\xd9"
    for _ in range(4):
        w.image("cam_top", clock.tick(STEP), big)  # each closes a chunk
    w.abandon()
    raw = path.read_bytes()
    path.write_bytes(raw[:-1500])  # the OS lost the end of the last write
    r = SessionReader(path)
    assert not r.sealed and r.torn
    rec = recover_unsealed(path)
    assert rec.torn
    out = SessionReader(rec.path)
    assert out.sealed
    assert [e["data"]["episode_id"] for e in out.events() if e["type"] == "episode_commit"] == [ep1]
    _assert_chunks_carry_their_write_times(rec.path)


CHILD = textwrap.dedent("""
    import sys, time
    sys.path.insert(0, {tests!r})
    from data_helpers import *
    w, clock = new_writer(Path({path!r}))
    nxt = 0
    for i in range(3):
        ep, nxt = record_episode(w, clock, steps=8, step0=nxt)
        print("committed", ep, flush=True)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    for i in range(5):
        t = clock.tick(STEP)
        w.joint_states("follower", t, [0.0] * 3)
        w.image("cam_top", t, jpeg(1))
    print("mid-episode", flush=True)
    time.sleep(60)
""")


def test_killing_the_station_mid_episode_loses_at_most_that_episode(tmp_path):
    path = tmp_path / "s.mcap"
    tests = os.path.dirname(__file__)
    src = os.path.join(os.path.dirname(os.path.dirname(tests)), "src")
    code = CHILD.format(tests=tests, path=str(path)).replace(
        "from data_helpers import *",
        "from data_helpers import *\nfrom pathlib import Path\nfrom rplat.schema import new_id",
    )
    p = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": src}
    )
    committed = []
    try:
        for line in p.stdout:
            if line.startswith("committed"):
                committed.append(line.split()[1])
            if line.startswith("mid-episode"):
                break
        os.kill(p.pid, signal.SIGKILL)  # no cleanup, no footer
    finally:
        p.kill()
        p.wait()
    assert len(committed) == 3
    r = SessionReader(path)
    assert not r.sealed
    rec = recover_unsealed(path)
    out = SessionReader(rec.path)
    assert [e["data"]["episode_id"] for e in out.events() if e["type"] == "episode_commit"] == committed
    frames = list(out.frames())
    assert len(frames) == 24 and {f.episode_id for f in frames} == set(committed)
    assert [f.step for f in frames] == list(range(24))  # nothing from the three finished episodes is missing
    starts = [e for e in out.events() if e["type"] == "episode_start"]
    assert len(starts) in (3, 4)  # the episode in progress may be gone or present without a commit
    _assert_chunks_carry_their_write_times(rec.path)


def test_policy_chunks_and_predicted_futures_sit_on_their_adr_topics(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    w.add_policy(predicted_states=True, predicted_cameras=("cam_top",))
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    t_obs = clock.tick(STEP)
    s = w.joint_states("follower", t_obs, [0.0] * 3)
    t_resp = clock.tick(20_000_000)
    pc = new_id("pc")
    w.chunk(
        t_resp,
        policy_call_id=pc,
        checkpoint_id=new_id("ck"),
        names=[f"follower/{j}" for j in JOINTS],
        horizon=2,
        dt=0.033,
        data=[0.1] * 6,
        request_ns=t_obs,
        obs_capture_ns=t_obs,
        observations=[("/arm/follower/joint_states", t_obs, s)],
    )
    w.predicted_states(
        t_resp,
        policy_call_id=pc,
        names=["follower/shoulder_pan"],
        horizon=2,
        dt=0.033,
        data=[0.1, 0.2],
        obs_capture_ns=t_obs,
    )
    w.predicted_frame("cam_top", t_resp, policy_call_id=pc, offset=3, dt=0.033, image=jpeg(5), obs_capture_ns=t_obs)
    w.close()
    r = SessionReader(tmp_path / "s.mcap")
    c = list(r.messages([CHUNK]))[0]
    assert c.log_time_ns == t_resp and msgs.stamp_ns(c.data["header"]["stamp"]) == t_obs
    assert c.data["obs_topics"] == ["/arm/follower/joint_states"] and c.data["obs_sequence"] == [s]
    assert c.data["data"] == [0.1] * 6 and c.data["horizon"] == 2
    ps = list(r.messages(["/policy/predicted_states"]))[0].data
    assert ps["policy_call_id"] == pc and ps["data"] == [0.1, 0.2]
    pf = list(r.messages(["/policy/predicted/cam_top/image"]))[0].data
    assert pf["offset"] == 3 and pf["data"] == jpeg(5) and pf["format"] == "jpeg"


def test_a_with_block_seals_on_success_and_leaves_an_unsealed_file_on_error(tmp_path):
    clock = Clock()
    with SessionWriter(tmp_path / "ok.mcap", new_meta(), clock_ns=clock) as w:
        w.add_arm("follower", JOINTS, 30.0)
    assert SessionReader(tmp_path / "ok.mcap").sealed
    with pytest.raises(RuntimeError):
        with SessionWriter(tmp_path / "bad.mcap", new_meta(), clock_ns=clock) as w:
            w.add_arm("follower", JOINTS, 30.0)
            raise RuntimeError("the station fell over")
    assert not SessionReader(tmp_path / "bad.mcap").sealed


def test_wrong_value_counts_are_refused(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    with pytest.raises(SessionError, match="values for 3 joints"):
        w.joint_states("follower", clock.t, [0.0, 0.0])
    with pytest.raises(SessionError, match="not registered"):
        w.joint_states("ghost", clock.t, [0.0] * 3)
    w.close()


def test_sha_of_a_sealed_file_is_stable(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=2)
    w.close()
    h = hashlib.sha256((tmp_path / "s.mcap").read_bytes()).hexdigest()
    assert sha256_file(tmp_path / "s.mcap") == h
    time.sleep(0)


# ---------------------------------------------------------------- recovery destination and memory


def test_recovery_refuses_a_destination_that_is_another_sessions_file(tmp_path):
    a, clock = new_writer(tmp_path / "a.mcap")
    record_episode(a, clock, steps=3)
    a.abandon()
    b, clock = new_writer(tmp_path / "b.mcap")
    record_episode(b, clock, steps=3)
    b.close()
    before = sha256_file(tmp_path / "b.mcap")
    with pytest.raises(SessionError, match="not the recovery of"):
        recover_unsealed(tmp_path / "a.mcap", tmp_path / "b.mcap")
    assert sha256_file(tmp_path / "b.mcap") == before


def test_recovery_refuses_a_destination_recovered_from_other_bytes_of_the_same_session(tmp_path):
    w, clock = new_writer(tmp_path / "a.mcap")
    record_episode(w, clock, steps=3)
    w.abandon()
    good = recover_unsealed(tmp_path / "a.mcap")
    (tmp_path / "a2.mcap").write_bytes((tmp_path / "a.mcap").read_bytes() + b"\x00" * 12)  # other bytes
    with pytest.raises(SessionError, match="not the recovery of"):
        recover_unsealed(tmp_path / "a2.mcap", good.path)
    again = recover_unsealed(tmp_path / "a.mcap")  # its own recovery is accepted
    assert again.derivation.id == good.derivation.id and not list(tmp_path.glob("*.part"))


def test_recovery_destination_is_renamed_into_place_whole(tmp_path):
    w, clock = new_writer(tmp_path / "a.mcap")
    record_episode(w, clock, steps=3)
    w.abandon()
    stale = tmp_path / "a.recovered.mcap.99999999.part"
    stale.write_bytes(b"junk from a killed recovery")
    rec = recover_unsealed(tmp_path / "a.mcap")
    assert SessionReader(rec.path).sealed and not stale.exists()
    assert not list(tmp_path.glob("*.part"))
    assert not os.access(rec.path, os.W_OK)


def test_garbage_after_the_last_whole_chunk_is_a_torn_tail(tmp_path):
    w, clock = new_writer(tmp_path / "base.mcap")
    e1, n = record_episode(w, clock, steps=4)
    clock.tick(2_000_000_000)
    record_episode(w, clock, step0=n, steps=4, finish=False)
    w.abandon()
    base = (tmp_path / "base.mcap").read_bytes()
    for name, data in (("zeros_tail", base + b"\x00" * 4096), ("half_chunk_zeros", base[:-50] + b"\x00" * 50)):
        p = tmp_path / f"{name}.mcap"
        p.write_bytes(data)
        rec = recover_unsealed(p)
        assert rec.torn and SessionReader(rec.path).sealed
        assert [e["data"]["episode_id"] for e in SessionReader(rec.path).events() if e["type"] == "episode_commit"] == [
            e1
        ]


def test_recovery_reads_a_big_file_as_a_stream_not_all_at_once(tmp_path):
    """A 60 MB unsealed file is recovered with a small fraction of that in memory at any moment."""
    import tracemalloc

    w, clock = new_writer(tmp_path / "big.mcap")
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    for _ in range(60):  # random bytes, all different: incompressible, so the file is as big as the data
        w.image("cam_top", clock.tick(STEP), b"\xff\xd8" + os.urandom(1_000_000) + b"\xff\xd9")
        w.poll()
    w.abandon()
    size = (tmp_path / "big.mcap").stat().st_size
    assert size > 55_000_000
    tracemalloc.start()
    try:
        rec = recover_unsealed(tmp_path / "big.mcap")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"peak {peak / 1e6:.1f} MB for {size / 1e6:.0f} MB")
    assert rec.messages > 60
    assert peak < size / 4, f"peak {peak / 1e6:.0f} MB for a {size / 1e6:.0f} MB file: the file was read whole"


def test_two_concurrent_recoveries_never_publish_an_unfinished_file(tmp_path, monkeypatch):
    """The probe: a second recovery opens its temp file while the first is finishing, then dies."""
    import threading

    import rplat.data.session as sess

    src = tmp_path / "a.mcap"
    w, clock = new_writer(src)
    record_episode(w, clock, steps=4)
    w.abandon()
    Real = sess.FileWriter
    opened, release, errors = threading.Event(), threading.Event(), []

    class Interleave(Real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if threading.current_thread().name == "second":
                opened.set()
                release.wait(5)
                self.abandon()
                raise RuntimeError("simulated killed second recovery")

        def finish(self):
            t.start()
            assert opened.wait(5)
            super().finish()

    def second():
        try:
            sess.recover_unsealed(src)
        except RuntimeError as e:
            errors.append(str(e))

    t = threading.Thread(target=second, name="second")
    monkeypatch.setattr(sess, "FileWriter", Interleave)
    try:
        r = sess.recover_unsealed(src)
        assert SessionReader(r.path).sealed
    finally:
        release.set()
        t.join()
    assert errors == ["simulated killed second recovery"] and SessionReader(r.path).sealed


def test_a_loser_of_the_race_takes_the_winners_file_only_if_it_checks_out(tmp_path, monkeypatch):
    src = tmp_path / "a.mcap"
    w, clock = new_writer(src)
    record_episode(w, clock, steps=4)
    w.abandon()
    import rplat.data.session as sess

    first = sess.recover_unsealed(src, tmp_path / "other.mcap")
    real_link = os.link

    def lose(a, b, **kw):  # the winner got there first
        real_link(first.path, b)
        raise FileExistsError(b)

    monkeypatch.setattr(os, "link", lose)
    rec = sess.recover_unsealed(src)
    assert rec.derivation.id == first.derivation.id and not list(tmp_path.glob("*.part"))
    monkeypatch.undo()
    other, c2 = new_writer(tmp_path / "x.mcap")
    record_episode(other, c2, steps=2)
    other.close()
    src2 = tmp_path / "b.mcap"
    w2, c3 = new_writer(src2)
    record_episode(w2, c3, steps=2)
    w2.abandon()

    def lose_to_a_stranger(a, b, **kw):
        real_link(tmp_path / "x.mcap", b)
        raise FileExistsError(b)

    monkeypatch.setattr(os, "link", lose_to_a_stranger)
    with pytest.raises(SessionError, match="not the recovery of"):
        sess.recover_unsealed(src2)


@pytest.mark.parametrize("field", ["session_id", "source_sha256"])
def test_existing_recovery_metadata_is_checked_field_by_field(tmp_path, field):
    from rplat.adapters.mcap_io import FileWriter, RawFile
    from rplat.data.session import META_RECOVERY

    src = tmp_path / "a.mcap"
    w, clock = new_writer(src)
    record_episode(w, clock, steps=3)
    w.abandon()
    good = recover_unsealed(src)
    raw = RawFile(good.path)
    dst = tmp_path / "bad.mcap"
    fw = FileWriter(dst)
    for name, data in raw.metadata:
        data = dict(data)
        if name == META_RECOVERY:
            data[field] = "wrong"
        fw.metadata(name, data)
    ids = {
        cid: fw.channel(c.topic, c.schema_name, c.schema_encoding, c.schema_data, c.message_encoding, c.metadata)
        for cid, c in raw.channels.items()
    }
    for m in raw.iter_messages():
        fw.add(ids[m.channel.id], m.log_time, m.publish_time, m.sequence, m.data)
    fw.finish()
    before = sha256_file(dst)
    with pytest.raises(SessionError, match="not the recovery of"):
        recover_unsealed(src, dst)
    assert sha256_file(dst) == before
