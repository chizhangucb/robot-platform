"""Rollout and watch: thin sources over recorded sessions. Nothing gets out that a check would stop."""

from pathlib import Path

import pytest
from data_helpers import STEP, Clock, new_meta
from rplat.adapters.data_source._recorded import write_fixture
from rplat.adapters.data_source.rollout import RolloutSource
from rplat.adapters.data_source.watch import WatchSource
from rplat.data.gate import gate_session
from rplat.data.index import Index
from rplat.data.session import SessionReader, SessionWriter
from rplat.data.source_ingest import Target, abandon, write_sessions
from rplat.schema import new_id

JOINTS = ("shoulder_pan", "elbow_flex", "gripper")


def session(
    raw: Path,
    idx: Index | None,
    mode="autonomous",
    *,
    source="policy",
    phase="autonomous",
    flags=(),
    steps=20,
    joints=True,
    commands=True,
    ingest=True,
) -> Path:
    clock = Clock()
    meta = new_meta(mode=mode, started_at_ns=clock.t)
    raw.mkdir(parents=True, exist_ok=True)
    w = SessionWriter(raw / f"{meta.session_id}.mcap", meta, clock_ns=clock, commit_wait_s=0.0)
    w.add_arm("follower", JOINTS, 30.0)
    w.begin_episode(new_id("ep"), source="sim", t_ns=clock.t)
    call = new_id("pc")
    for i in range(steps):
        t = clock.tick(STEP)
        q = [0.02 * i] * 3
        w.joint_states("follower", t, q)
        w.action_commanded("follower", t, [x + 0.01 for x in q])
        w.control_step(
            "follower",
            t,
            i,
            control_source=source,
            takeover_phase=phase,
            flags=flags,
            policy_call_id=call if source == "policy" else "",
            chunk_offset=i if source == "policy" else None,
        )
    w.end_episode(t_ns=clock.t)
    t = clock.tick(STEP)
    w.joint_states("follower", t, [0.0] * 3)
    w.poll()
    w.close()
    if idx is not None and ingest:
        idx.ingest(w.path)
    return w.path


@pytest.fixture(params=[(RolloutSource, "autonomous"), (WatchSource, "watch")], ids=["rollout", "watch"])
def kind(request):
    return request.param


def take(cls, raw, index, **kw):
    src = cls(raw, index, **kw)
    return src, list(src.episodes(100))


def test_clean_autonomous_sessions_give_their_episodes(tmp_path, kind):
    cls, mode = kind
    raw, index = write_fixture(tmp_path, mode, sessions=2, episodes=2)
    src, eps = take(cls, raw, index)
    assert len(eps) == 4 and not src.skipped
    e = eps[0]
    assert e.action_names == tuple(f"follower/{j}" for j in JOINTS) and len(e.frames) == 10
    assert {f.control_source for f in e.frames} == {"policy"} and e.source == "sim"
    assert e.rights["basis"] == "station_capture" and e.rights["origin"].startswith("session:") and e.rights["revision"]


def test_the_limit_is_kept_across_sessions(tmp_path, kind):
    cls, mode = kind
    raw, index = write_fixture(tmp_path, mode, sessions=3, episodes=2)
    assert len(list(cls(raw, index).episodes(3))) == 3


def test_a_source_only_takes_its_own_modes(tmp_path):
    raw, index = write_fixture(tmp_path / "a", "autonomous")
    watch = WatchSource(raw, index)
    assert list(watch.episodes(9)) == [] and all("mode" in why for why in watch.skipped.values())
    raw, index = write_fixture(tmp_path / "w", "watch")
    assert list(RolloutSource(raw, index).episodes(9)) == []


def test_a_round_trip_through_the_sink_passes_the_gate(tmp_path, kind):
    cls, mode = kind
    raw, index = write_fixture(tmp_path, mode, sessions=1, episodes=2)
    _, eps = take(cls, raw, index)
    t = Target(new_id("ws"), new_id("sta"), new_id("snap"), "ab" * 32, tmp_path / "out", mode)
    ws = write_sessions(eps, t, {"provenance": "session:copy"}, nominal_hz=30.0)
    assert len(ws) == 2 and all(gate_session(w.path).passed for w in ws)
    assert SessionReader(ws[0].path).meta.mode == mode
    abandon(ws)


@pytest.mark.parametrize(
    "why,kw,note",
    [
        ("a human step", {"source": "human"}, "not autonomous"),
        ("a takeover phase", {"phase": "correcting"}, "not autonomous"),
        ("a pause", {"phase": "pause"}, "not autonomous"),
        ("a stop latch", {"source": "safety_override", "flags": ("stop_latch",)}, "not autonomous"),
    ],
)
def test_an_episode_with_a_person_or_a_takeover_is_left_out_whole(tmp_path, kind, why, kw, note):
    cls, mode = kind
    raw, idx = tmp_path / "raw", Index(tmp_path / "idx")
    session(raw, idx, mode, **kw)
    session(raw, idx, mode)  # a clean one beside it
    src, eps = take(cls, raw, tmp_path / "idx")
    assert len(eps) == 1 and any(note in v for v in src.skipped.values()), (why, src.skipped)


def test_a_session_that_fails_the_gate_gives_nothing(tmp_path, kind):
    cls, mode = kind
    raw, idx = tmp_path / "raw", Index(tmp_path / "idx")
    clock = Clock()
    meta = new_meta(mode=mode, started_at_ns=clock.t)
    raw.mkdir()
    w = SessionWriter(raw / "bad.mcap", meta, clock_ns=clock, commit_wait_s=0.0)
    w.add_arm("follower", JOINTS, 30.0)
    w.begin_episode(new_id("ep"), source="sim", t_ns=clock.t)
    call = new_id("pc")
    for i in range(40):  # the joint state freezes while the command runs away
        t = clock.tick(STEP)
        w.joint_states("follower", t, [0.0] * 3)
        w.action_commanded("follower", t, [0.5 * i] * 3)
        w.control_step(
            "follower", t, i, control_source="policy", takeover_phase="autonomous", policy_call_id=call, chunk_offset=i
        )
    w.end_episode(t_ns=clock.t)
    w.joint_states("follower", clock.tick(STEP), [0.0] * 3)
    w.poll()
    w.close()
    idx.ingest(w.path)
    assert not gate_session(w.path).passed
    src, eps = take(cls, raw, tmp_path / "idx")
    assert eps == [] and "failed the integrity gate" in src.skipped["bad.mcap"]


def test_an_episode_flagged_in_the_index_is_left_out(tmp_path, kind):
    cls, mode = kind
    raw, idx = tmp_path / "raw", Index(tmp_path / "idx")
    a = session(raw, idx, mode)
    session(raw, idx, mode)
    flagged = idx.episodes(SessionReader(a).meta.session_id)[0]
    idx.add_label(flagged.id, "validity_flag", "test_only")
    src, eps = take(cls, raw, tmp_path / "idx")
    assert len(eps) == 1 and any("flagged" in v for v in src.skipped.values())


def test_a_session_not_in_the_index_gives_nothing(tmp_path, kind):
    cls, mode = kind
    raw = tmp_path / "raw"
    session(raw, None, mode)
    src, eps = take(cls, raw, tmp_path / "idx")
    assert eps == [] and "not in the index" in next(iter(src.skipped.values()))


def test_a_file_changed_since_it_was_indexed_gives_nothing(tmp_path, kind, monkeypatch):
    cls, mode = kind
    raw, idx = tmp_path / "raw", Index(tmp_path / "idx")
    session(raw, idx, mode)
    monkeypatch.setattr(
        "rplat.data.session.sha256_file", lambda path: "0" * 64
    )  # the bytes are no longer the hashed ones
    src, eps = take(cls, raw, tmp_path / "idx")
    assert eps == [] and "differ from the hash" in next(iter(src.skipped.values()))


def test_a_session_of_two_arms_needs_the_arm_named(tmp_path):
    clock = Clock()
    meta = new_meta(mode="autonomous", started_at_ns=clock.t)
    (tmp_path / "raw").mkdir()
    w = SessionWriter(tmp_path / "raw" / "two.mcap", meta, clock_ns=clock, commit_wait_s=0.0)
    for role in ("left", "right"):
        w.add_arm(role, JOINTS, 30.0)
    w.begin_episode(new_id("ep"), source="sim", t_ns=clock.t)
    call = new_id("pc")
    for i in range(10):
        t = clock.tick(STEP)
        for role in ("left", "right"):
            w.joint_states(role, t, [0.02 * i] * 3)
            w.action_commanded(role, t, [0.02 * i + 0.01] * 3)
            w.control_step(
                role, t, i, control_source="policy", takeover_phase="autonomous", policy_call_id=call, chunk_offset=i
            )
    w.end_episode(t_ns=clock.t)
    for role in ("left", "right"):
        w.joint_states(role, clock.tick(STEP), [0.0] * 3)
    w.poll()
    w.close()
    Index(tmp_path / "idx").ingest(w.path)
    src, eps = take(RolloutSource, tmp_path / "raw", tmp_path / "idx")
    assert eps == [] and "name one" in next(iter(src.skipped.values()))
    _, eps = take(RolloutSource, tmp_path / "raw", tmp_path / "idx", role="left")
    assert len(eps) == 1 and eps[0].action_names[0] == "left/shoulder_pan"


def test_an_unreadable_file_is_skipped_with_its_reason(tmp_path, kind):
    cls, mode = kind
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "junk.mcap").write_bytes(b"nope")
    src, eps = take(cls, raw, tmp_path / "idx")
    assert eps == [] and "junk.mcap" in src.skipped


def test_a_step_that_is_not_a_valid_frame_skips_the_session_not_the_run(tmp_path, kind):
    cls, mode = kind
    raw, idx = tmp_path / "raw", Index(tmp_path / "idx")
    session(raw, idx, mode, flags=("stop_latch",))  # a latch step must come from the safety override: not a valid frame
    session(raw, idx, mode)
    src, eps = take(cls, raw, tmp_path / "idx")
    assert len(eps) == 1 and any("valid frame" in v for v in src.skipped.values())
