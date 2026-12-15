"""Round 2: the episode's own start, physics that is named, rebuild by contents, cleanup that finishes."""
import signal
from pathlib import Path

import pytest
from b08_helpers import run_all, upgrade
from test_b10 import _gen, rig  # noqa: F401  fixture for this module

from rplat.adapters.data_source.sim_generator import SimGenError
from rplat.adapters.robot.sim6 import HOME
from rplat.data.index import Index
from rplat.data.session import SessionError, SessionMeta, SessionWriter, sha256_file
from rplat.schema import Derivation, new_id
from rplat.twin.gates import TwinState
from rplat.twin.generate import record_failure
from rplat.twin.reproduce import actions_of, reproduce
from rplat.twin.scene import scene_from_sim6


def _sealed(path: Path, *, mode: str = "teleop", source: str = "real") -> str:
    meta = SessionMeta(session_id=new_id("ses"), workspace_id=new_id("ws"), station_id=new_id("sta"),
                       snapshot_id=new_id("snap"), snapshot_digest="ab" * 32, mode=mode, started_at_ns=1000)
    w = SessionWriter(path, meta, clock_ns=lambda: 1000)
    w.add_arm("follower", ["j0"], 50)
    w.begin_episode(new_id("ep"), source=source, t_ns=1000, initial_condition={"seed": 1})
    w.joint_states("follower", 1000, [0], [0])
    w.action_commanded("follower", 1000, [0])
    w.action_applied("follower", 1000, [0])
    w.control_step("follower", 1000, 0, control_source="human", takeover_phase="autonomous", applied_time_ns=1000)
    w.end_episode(t_ns=1000)
    w.joint_states("follower", 2000, [0], [0])
    w.close()
    return meta.session_id


def test_unapplied_physics_saved_in_generated_provenance(rig, monkeypatch):  # noqa: F811
    from rplat.adapters.data_source import sim_generator as sg

    actual = []
    original = sg._open

    def capture(*args, **kwargs):
        robot, s0 = original(*args, **kwargs)
        actual.append(robot.model.geom("table").friction.tolist())
        return robot, s0

    monkeypatch.setattr(sg, "_open", capture)
    rig.scene = rig.scene.with_value("physics.table.friction", [0.01, 0.001, 0.001], "identified", "measured table")
    rig.state = TwinState()
    run_all(rig.scene, rig.state, image=True)
    result = _gen(rig, count=1)
    episode = rig.ds.index.episodes(result.session_id)[0]
    assert rig.scene.digest() in episode.rights.provenance
    assert actual[0] == pytest.approx([0.01, 0.001, 0.001])


def test_unknown_physics_is_refused_by_name():
    from rplat.adapters.data_source.sim_generator import replay_actions

    scene = scene_from_sim6().with_value("physics.ball.unimplemented_drag", 999.0, "measured", "review")
    with pytest.raises(SimGenError, match="physics.ball.unimplemented_drag"):
        replay_actions({"seed": 1}, [HOME, HOME], scene=scene)


def test_failure_recording_reset_matches_replay_reset(tmp_path, monkeypatch):
    from rplat.adapters.data_source import sim_generator as sg

    seen = []
    original = sg._open

    def opened(*args, **kwargs):
        robot, s0 = original(*args, **kwargs)
        reset = s0.scene_reset

        def capture(ic):
            reset(ic)
            seen.append((robot.truth()["ball_pos"], robot.truth()["tray_pos"],
                         robot.data.qpos[robot._qadr].tolist()))

        s0.scene_reset = capture
        return robot, s0

    monkeypatch.setattr(sg, "_open", opened)
    path = tmp_path / "failure.mcap"
    _sid, eid, _ball, success = record_failure(
        path, workspace_id="ws_0000000000000001", station_id="sta_0000000000000001",
        snapshot_id="snap_0000000000000001", snapshot_digest="ab" * 32, task_id="task_0000000000000001",
        seed=3, steps=4)
    assert success is False
    index = Index(tmp_path / "index")
    index.ingest(path)
    index.set_outcome(eid, "failure")
    episode = index.episode(eid)
    recorded = actions_of(episode, path, sha256_file(path))
    scene = upgrade(scene_from_sim6(), "L3").with_value("geometry.ball.radius_m", 0.04, "scan", "new measured ball")
    scene = scene.with_value("geometry.tray.pos_m", [0.3, 0.3, 0.1], "scan", "new measured tray")
    state = TwinState()
    run_all(scene, state, image=True)
    result = reproduce(scene, state, episode, recorded.actions, twin_id="tw_0000000000000001", hz=recorded.hz,
                       times_ns=recorded.times_ns, station_id=episode.station_id)
    assert seen[0] == seen[1] or not result.reproduced


def test_rebuild_preserves_real_capture_named_twin_generate(tmp_path):
    raw = tmp_path / "sessions"
    raw.mkdir()
    path = raw / "twin-generate-bench-capture.mcap"
    session_id = _sealed(path)
    index = Index(tmp_path / "index")
    index.ingest(path)
    assert index.episodes()[0].source == "real"
    rebuilt = index.rebuild(raw)
    assert session_id in rebuilt


def test_commit_first_index_failure_restores_absent_tables(tmp_path, monkeypatch):
    import os

    index = Index(tmp_path / "index")
    staged = {table: index._stage(table, []) for table in ("session", "episode")}
    original = os.replace

    def fail(src, dst):
        if str(dst) == str(index._path("episode")):
            raise OSError("episode rename failed")
        return original(src, dst)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        index._commit(staged)
    assert not index._path("session").exists()


def test_ingest_refuses_a_key_in_the_staging_folder(tmp_path):
    path = tmp_path / "sessions" / "ok.mcap"
    path.parent.mkdir()
    _sealed(path)
    key = str(tmp_path / "twin-generate-staging" / "ok.mcap")
    with pytest.raises(SessionError, match="staging"):
        Index(tmp_path / "index").ingest(path, raw_log_key=key)


@pytest.mark.parametrize("step,signum", [
    ("drop_session", signal.SIGINT),
    ("unlink", signal.SIGINT),
    ("forget", signal.SIGINT),
    ("drop_session", signal.SIGTERM),
])
def test_second_interrupt_during_cleanup_leaves_nothing(rig, monkeypatch, step, signum):  # noqa: F811
    """A second stop signal at each cleanup step still leaves no generated rows and no staging file."""
    import rplat.adapters.meta.rollback as rollback

    raised = KeyboardInterrupt if signum == signal.SIGINT else SystemExit
    if step == "forget":
        original_put = rig.ds.meta.put

        def put_then_stop(record):
            out = original_put(record)
            if getattr(record, "operation", None) == "twin_generate":
                signal.raise_signal(signum)
            return out

        monkeypatch.setattr(rig.ds.meta, "put", put_then_stop)
        original_forget = rollback.forget_derivation

        def forget_then_stop(meta, derivation_id):
            signal.raise_signal(signum)
            return original_forget(meta, derivation_id)

        monkeypatch.setattr(rollback, "forget_derivation", forget_then_stop)
    else:
        original_ingest = rig.ds.index.ingest

        def ingest_then_stop(*args, **kwargs):
            out = original_ingest(*args, **kwargs)
            signal.raise_signal(signum)
            return out

        monkeypatch.setattr(rig.ds.index, "ingest", ingest_then_stop)
        if step == "drop_session":
            original_drop = rig.ds.index.drop_session

            def drop_then_stop(session_id):
                signal.raise_signal(signum)
                return original_drop(session_id)

            monkeypatch.setattr(rig.ds.index, "drop_session", drop_then_stop)
        else:
            original_unlink = Path.unlink

            def unlink_then_stop(self, *args, **kwargs):
                if self.parent.name == "twin-generate-staging" and self.suffix == ".mcap":
                    signal.raise_signal(signum)
                return original_unlink(self, *args, **kwargs)

            monkeypatch.setattr(Path, "unlink", unlink_then_stop)

    with pytest.raises(raised):
        _gen(rig, count=1)
    assert [e for e in rig.ds.index.episodes() if e.source == "generated"] == []
    assert rig.ds.meta.find(Derivation, operation="twin_generate") == []
    assert list((rig.home / "sessions").glob("*.mcap")) == []
    assert list((rig.home / "twin-generate-staging").glob("*.mcap")) == []
    for session in rig.ds.index.sessions():
        assert "twin-generate-staging" not in (session.raw_log_key or "")
    assert (rig.home / "real.mcap").exists()
