"""The writer and the index reproduce what the F11 walking skeleton counted by hand (ADR 0007, ADR 0010).

The skeleton keeps the per-topic ``sequence`` counters itself and derives event and stream ids from them. Replaying
its run through ``SessionWriter`` and rebuilding the index from the file must give the same ids, the same counters,
the same commit records and the same frames.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
from data_helpers import Clock

from rplat.data.index import Index
from rplat.data.session import SessionMeta, SessionReader, SessionWriter
from rplat.safety import reset_stations

SKELETON = Path(__file__).resolve().parents[1] / "e2e" / "test_skeleton.py"


@pytest.fixture(scope="module")
def sk():
    spec = importlib.util.spec_from_file_location("skeleton_under_replay", SKELETON)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def replay(sk, tmp_path):
    reset_stations()
    (tmp_path / "skeleton").mkdir()
    run = sk.run_skeleton(tmp_path / "skeleton")
    reset_stations()
    ses = run.session
    clock = Clock(ses.started_at_ns)
    meta = SessionMeta(
        session_id=ses.id,
        workspace_id=ses.workspace_id,
        station_id=ses.station_id,
        snapshot_id=ses.snapshot_id,
        snapshot_digest=ses.snapshot_digest,
        mode=ses.mode,
        operator_id=ses.operator_id,
        planner_adapter=ses.planner_adapter,
        started_at_ns=ses.started_at_ns,
    )
    path = tmp_path / "raw" / f"{ses.id}.mcap"
    path.parent.mkdir()
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm(sk.ARM, list(sk.JOINTS), sk.HZ)
    w.add_policy()
    frames_of = {e.id: [f for f in run.frames if f.episode_id == e.id] for e in run.episodes}
    calls = {c.id: c for c in run.calls}
    sent_call: set[str] = set()
    plain = lambda e: e.model_dump(mode="json")["data"]  # noqa: E731
    for ev in run.events:
        if ev.type in ("clock_sync", "policy_load"):
            w.event(ev.type, plain(ev), t_ns=ev.log_time_ns)
        elif ev.type == "episode_start":
            data = plain(ev)
            ep = data.pop("episode_id")
            w.begin_episode(ep, t_ns=ev.log_time_ns, **data)
            for f in frames_of[ep]:
                clock.t = f.log_time_ns
                seq = w.joint_states(sk.ARM, f.log_time_ns, [0.0] * len(sk.JOINTS))
                if f.policy_call_id not in sent_call:
                    sent_call.add(f.policy_call_id)
                    c = calls[f.policy_call_id]
                    w.chunk(
                        c.response_time_ns,
                        policy_call_id=c.id,
                        checkpoint_id=c.checkpoint_id,
                        names=[f"{sk.ARM}/{j}" for j in sk.JOINTS],
                        horizon=c.horizon,
                        dt=c.dt,
                        data=[0.0] * (c.horizon * len(sk.JOINTS)),
                        request_ns=c.request_time_ns,
                        obs_capture_ns=c.obs_capture_time_ns,
                        observations=[(o.topic, o.log_time_ns, seq) for o in c.observations],
                    )
                w.action_commanded(sk.ARM, f.log_time_ns, list(f.commanded))
                w.action_applied(sk.ARM, f.applied_time_ns, list(f.applied))
                w.control_step(
                    sk.ARM,
                    f.log_time_ns,
                    f.step,
                    control_source=f.control_source,
                    takeover_phase=f.takeover_phase,
                    policy_call_id=f.policy_call_id,
                    chunk_offset=f.chunk_offset,
                    flags=f.flags,
                    applied_time_ns=f.applied_time_ns,
                )
        elif ev.type == "episode_end":
            clock.t = ev.log_time_ns
            w.end_episode(plain(ev)["reason"], t_ns=ev.log_time_ns)
        elif ev.type == "episode_commit":
            clock.t = ev.log_time_ns  # the sample captured after the end arrives, and the commit follows it
            w.joint_states(sk.ARM, ev.log_time_ns, [0.0] * len(sk.JOINTS))
            assert w.committed
    clock.t = run.session.ended_at_ns
    w.close()
    return run, path


def test_the_written_file_gives_the_ids_and_counters_the_skeleton_derived(replay, tmp_path):
    run, path = replay
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    ses = run.session
    got = {e.id: e for e in idx.events(ses.id)}
    for want in run.events:
        e = got.pop(want.id)  # the same derived id: session, topic, sequence
        assert (e.type, e.topic, e.sequence, e.log_time_ns) == (want.type, want.topic, want.sequence, want.log_time_ns)
        assert e.model_dump(mode="json")["data"] == want.model_dump(mode="json")["data"]
    assert not got, "the file holds no event the skeleton did not count"
    streams = {s.topic: s for s in idx.streams(ses.id)}
    for want in run.streams:
        s = streams[want.topic]
        assert s.id == want.id
        assert (s.message_count, s.first_log_time_ns, s.last_log_time_ns) == (
            want.message_count,
            want.first_log_time_ns,
            want.last_log_time_ns,
        ), want.topic
        assert (s.schema_name, s.kind, s.role) == (want.schema_name, want.kind, want.role)
        assert s.names == want.names and s.nominal_hz == want.nominal_hz


def test_the_episodes_and_frames_read_back_as_the_skeleton_wrote_them(replay, tmp_path):
    run, path = replay
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    for got, want in zip(idx.episodes(run.session.id), run.episodes):
        for f in (
            "id",
            "index",
            "task_id",
            "task_version",
            "trial_plan_id",
            "trial_index",
            "checkpoint_id",
            "source",
            "start_time_ns",
            "end_time_ns",
            "end_reason",
            "arms",
            "num_frames",
            "initial_condition",
        ):
            assert getattr(got, f) == getattr(want, f), f
        assert got.validity_flags == ()
    frames = list(SessionReader(path).frames())
    assert len(frames) == len(run.frames)
    for got, want in zip(frames, run.frames):
        assert got.write_time_ns is not None
        assert got.model_dump(exclude={"write_time_ns"}) == want.model_dump(exclude={"write_time_ns"})
    ses = idx.session(run.session.id)
    assert ses.policy_loads == run.session.policy_loads  # rebuilt from the policy_load event alone
    assert (ses.station_id, ses.snapshot_id, ses.snapshot_digest, ses.started_at_ns, ses.ended_at_ns) == (
        run.session.station_id,
        run.session.snapshot_id,
        run.session.snapshot_digest,
        run.session.started_at_ns,
        run.session.ended_at_ns,
    )
