"""The live recorder works: a short run through System 0 makes a sealed file with every stream."""

from live_record import ARM, CAM, record

from rplat.data.session import SessionReader


def test_a_short_recording_has_every_stream_and_complete_episodes(tmp_path):
    info = record(tmp_path / "live.mcap", seconds=4.0, episode_s=2.0)
    r = SessionReader(tmp_path / "live.mcap")
    assert r.sealed and info["episodes"] == 2 and info["steps"] == 120
    counts = {s.topic: s.message_count for s in r.streams()}
    assert counts[f"/arm/{ARM}/control_step"] == 120 and counts[f"/camera/{CAM}/image/compressed"] == 122
    assert counts["/policy/chunk"] == 24
    assert len(list(r.frames())) == 120
    assert [e["type"] for e in r.events()].count("episode_commit") == 2


def test_a_short_run_still_records_one_episode(tmp_path):
    info = record(tmp_path / "five.mcap", seconds=1.0)  # less than one 10 s episode
    r = SessionReader(tmp_path / "five.mcap")
    assert info["episodes"] == 1 and info["steps"] == 30
    assert [e["type"] for e in r.events()].count("episode_commit") == 1
