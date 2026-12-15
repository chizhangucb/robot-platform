"""Round 1: recorded timing, station, initial conditions, geometry, and an atomic generate."""
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
from b08_helpers import run_all, upgrade
from test_b10 import _gen, rig  # noqa: F401  fixture for this module

from rplat.adapters.data_source.sim_generator import JOINTS
from rplat.adapters.robot.sim6 import HOME
from rplat.data.index import STAGING_MCAP_PREFIX, Index, RebuildError
from rplat.data.session import SessionMeta, SessionWriter
from rplat.schema import Derivation, InitialCondition, new_id
from rplat.twin.gates import TwinState
from rplat.twin.generate import GenerateRefused, generate
from rplat.twin.reproduce import MAX_COMMAND_GAP_NS, ReproduceRefused, command_timeline, reproduce
from rplat.twin.scene import scene_from_sim6


class Clock:
    def __init__(self, t: int = 1_000_000_000_000) -> None:
        self.t = t

    def __call__(self) -> int:
        return self.t


def _l3():
    scene = upgrade(scene_from_sim6(), "L3")
    state = TwinState()
    run_all(scene, state, image=True)
    return scene, state


def _episode(**kw):
    base = dict(id="ep_round1", outcome="failure", station_id="sta_sim",
                initial_condition=InitialCondition(seed=3))
    base.update(kw)
    return SimpleNamespace(**base)


def test_command_timeline_keeps_uneven_gaps_and_refuses_unusable_ones():
    times, hz = command_timeline([0, 20_000_000, 55_000_000, 77_000_000], "ep_j")
    assert times == (0, 20_000_000, 55_000_000, 77_000_000)
    assert hz == pytest.approx(1e9 / 22_000_000)  # median of 20, 35 and 22 ms
    with pytest.raises(ReproduceRefused, match="not finite"):
        command_timeline([0, float("nan")], "ep_nan")
    with pytest.raises(ReproduceRefused, match="not increasing"):
        command_timeline([10, 10, 20], "ep_flat")
    with pytest.raises(ReproduceRefused, match="not increasing"):
        command_timeline([20, 10], "ep_back")
    with pytest.raises(ReproduceRefused, match=str(MAX_COMMAND_GAP_NS)):
        command_timeline([0, MAX_COMMAND_GAP_NS + 1], "ep_gap")
    with pytest.raises(ReproduceRefused, match="unknown"):
        command_timeline([5], "ep_one")


def test_jittered_actions_replay_at_their_recorded_times():
    """Each command lands at its recorded time. The clock gap is the gap before that command."""
    from rplat.adapters.data_source.sim_generator import replay_actions

    times = (0, 20_000_000, 55_000_000, 77_000_000)
    rolled = replay_actions({"seed": 3}, [HOME, HOME, HOME, HOME], hz=50.0, times_ns=times)
    offsets = [f.time_ns - rolled.frames[0].time_ns for f in rolled.frames]
    assert offsets == [0, 20_000_000, 55_000_000, 77_000_000]


def test_reproduce_refuses_another_station(monkeypatch):
    scene, state = _l3()
    called = []
    monkeypatch.setattr("rplat.adapters.data_source.sim_generator.replay_actions", lambda *a, **k: called.append(1))
    with pytest.raises(ReproduceRefused, match="not the twin's station"):
        reproduce(scene, state, _episode(station_id="sta_bench"), [HOME, HOME], twin_id="tw_round1", hz=50.0,
                  station_id="sta_sim")
    assert called == []


def test_generate_refuses_demos_from_another_station(rig):  # noqa: F811
    with pytest.raises(GenerateRefused, match="another station"):
        generate(rig.ds, rig.rev, rig.scene, rig.state, rig_settings(), twin_id=rig.twin.id,
                 out_dir=rig.home / "sessions", station_id="sta_other", snapshot_id=rig.snap.id,
                 snapshot_digest=rig.snap.digest)
    assert list((rig.home / "sessions").glob("*.mcap")) == []


def rig_settings():
    from rplat.twin.generate import GeneratorSettings
    return GeneratorSettings(seed=1, count=1, steps=4)


def test_tray_height_is_applied_and_read_back():
    scene, state = _l3()
    seen = []
    from rplat.adapters.data_source import sim_generator as sg
    original = sg._open

    def opened(*args, **kwargs):
        robot, s0 = original(*args, **kwargs)
        reset = s0.scene_reset

        def capture(ic):
            reset(ic)
            seen.append(robot.truth()["tray_pos"])

        s0.scene_reset = capture
        return robot, s0

    import rplat.adapters.data_source.sim_generator as mod
    # patching the name replay_actions calls: _open is looked up in the module at call time
    monkey = pytest.MonkeyPatch()
    monkey.setattr(mod, "_open", opened)
    try:
        ic = InitialCondition(seed=3, objects={"tray": (0.20, 0.20, 0.5)})
        reproduce(scene, state, _episode(initial_condition=ic), [HOME, HOME], twin_id="tw_round1", hz=50.0,
                  station_id="sta_sim")
    finally:
        monkey.undo()
    assert seen[0] == pytest.approx([0.2, 0.2, 0.5])


def test_a_raised_tray_settles_for_the_time_that_was_simulated():
    """A ball resting in a raised tray counts. The settle clock is the sim time just run, not one nominal tick."""
    from rplat.adapters.data_source.sim_generator import NsClock, _open, _set_hold
    from rplat.adapters.robot.sim6 import SETTLE_S, TRAY_FLOOR_TOP

    robot, s0 = _open(50.0, NsClock(1_000_000_000_000), None)
    try:
        tx, ty = (float(v) for v in robot.model.body_pos[robot._tray_body][:2])
        radius = float(robot.model.geom("ball_geom").size[0])
        z = 0.1
        s0.scene_reset({"objects": {"tray": (tx, ty, z), "ball": (tx, ty, z + TRAY_FLOOR_TOP + radius)}})
        _set_hold(robot, int(SETTLE_S * 1e9))
        s0.command(list(HOME))
        assert robot.truth()["tray_pos"][2] == pytest.approx(z)
        assert robot.truth()["settled_s"] == pytest.approx(SETTLE_S, abs=1e-9)
        assert robot.task_success()
    finally:
        s0.stop()
        robot.disconnect()


def test_an_arm_start_sim6_cannot_apply_is_refused():
    scene, state = _l3()
    ic = InitialCondition(seed=3, arm_start={"leader": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    with pytest.raises(ReproduceRefused, match="cannot apply"):
        reproduce(scene, state, _episode(initial_condition=ic), [HOME, HOME], twin_id="tw_round1", hz=50.0,
                  station_id="sta_sim")


def test_a_tray_quaternion_is_refused_by_name():
    scene, state = _l3()
    ic = InitialCondition(seed=3, objects={"tray": (0.2, 0.2, 0.0, 1.0)})
    with pytest.raises(ReproduceRefused, match="quaternion"):
        reproduce(scene, state, _episode(initial_condition=ic), [HOME, HOME], twin_id="tw_round1", hz=50.0,
                  station_id="sta_sim")


def test_generate_applies_scene_geometry_or_refuses_it(rig, monkeypatch):  # noqa: F811
    from rplat.adapters.data_source import sim_generator as sg
    rig.scene = rig.scene.with_value("geometry.ball.radius_m", 0.04, "scan", "review measurement")
    rig.state = TwinState()
    run_all(rig.scene, rig.state, image=True)
    seen = []
    original = sg._open

    def opened(*args, **kwargs):
        robot, s0 = original(*args, **kwargs)
        seen.append(float(robot.model.geom("ball_geom").size[0]))
        return robot, s0

    monkeypatch.setattr(sg, "_open", opened)
    result = _gen(rig)
    episode = rig.ds.index.episodes(result.session_id)[0]
    assert seen[0] == pytest.approx(0.04)
    assert rig.scene.digest() in episode.rights.provenance
    rig.scene = rig.scene.with_value("geometry.custom.radius_m", 0.03, "scan", "no such geom")
    rig.state = TwinState()
    run_all(rig.scene, rig.state, image=True)
    before = list((rig.home / "sessions").glob("*.mcap"))
    with pytest.raises(GenerateRefused, match="geometry.custom.radius_m"):
        _gen(rig)
    assert list((rig.home / "sessions").glob("*.mcap")) == before


def test_failed_index_publish_leaves_no_generated_rows_or_files(rig, monkeypatch):  # noqa: F811
    import os
    original = os.replace

    def fail_episode_publish(src, dst):
        if os.fspath(dst) == os.fspath(rig.ds.index._path("episode")):
            raise OSError("injected episode index rename failure")
        return original(src, dst)

    monkeypatch.setattr(os, "replace", fail_episode_publish)
    with pytest.raises(OSError, match="episode index rename failure"):
        _gen(rig)
    added = [s for s in rig.ds.index.sessions() if s.mode == "sim"]
    files = list((rig.home / "sessions").glob("*.mcap")) + list((rig.home / "sessions").glob(".*.mcap"))
    staging = rig.home / "twin-generate-staging"
    assert not added
    assert not files
    assert staging.is_dir()
    assert list(staging.glob("*.mcap")) == []
    assert rig.ds.meta.find(Derivation, operation="twin_generate") == []


def test_a_derivation_stored_then_interrupted_is_removed(rig, monkeypatch):  # noqa: F811
    """Once the derivation row exists, a failure still leaves no row, no session and no file."""
    original = rig.ds.meta.put

    def store_then_fail(record):
        original(record)
        raise KeyboardInterrupt

    monkeypatch.setattr(rig.ds.meta, "put", store_then_fail)
    with pytest.raises(KeyboardInterrupt):
        _gen(rig, count=1)
    assert rig.ds.meta.find(Derivation, operation="twin_generate") == []
    assert [e for e in rig.ds.index.episodes() if e.source == "generated"] == []
    assert list((rig.home / "sessions").glob("*.mcap")) == []
    staging = rig.home / "twin-generate-staging"
    assert list(staging.glob(f"{STAGING_MCAP_PREFIX}*.mcap")) == []


def test_failed_refresh_leaves_no_generated_rows_or_files(rig, monkeypatch):  # noqa: F811
    original_refresh = rig.ds.refresh

    def fail_refresh():
        if any(e.source == "generated" for e in rig.ds.index.episodes()):
            raise OSError("injected refresh failure")
        return original_refresh()

    monkeypatch.setattr(rig.ds, "refresh", fail_refresh)
    with pytest.raises(OSError, match="refresh failure"):
        _gen(rig)
    added = [s for s in rig.ds.index.sessions() if s.mode == "sim"]
    generated = [e for e in rig.ds.index.episodes() if e.source == "generated"]
    files = list((rig.home / "sessions").glob("*.mcap")) + list((rig.home / "sessions").glob(".*.mcap"))
    assert not added and not generated and not files


def test_interrupt_then_rebuild_indexes_nothing(rig):  # noqa: F811
    """SIGINT and SIGTERM after the staging file exists. The live index and the staging directory end empty.

    A rebuild of the publish directory is not the check: a file left in staging is not in that directory.
    """
    import os

    import rplat.twin.generate as gen

    def run(where: str, signum: int) -> None:
        raised = KeyboardInterrupt if signum == signal.SIGINT else SystemExit
        if where == "sealed":
            holder = gen._write_with_seeds

            def boom(*args, **kwargs):
                out = holder(*args, **kwargs)
                signal.raise_signal(signum)
                return out

            gen._write_with_seeds = boom

            def restore():
                gen._write_with_seeds = holder
        elif where == "indexed":
            holder = rig.ds.index.ingest

            def boom(*args, **kwargs):
                out = holder(*args, **kwargs)
                signal.raise_signal(signum)
                return out

            rig.ds.index.ingest = boom

            def restore():
                rig.ds.index.ingest = holder
        elif where == "refreshed":
            holder = rig.ds.refresh

            def boom():
                holder()
                if any(e.source == "generated" for e in rig.ds.index.episodes()):
                    signal.raise_signal(signum)

            rig.ds.refresh = boom

            def restore():
                rig.ds.refresh = holder
        else:
            holder = os.replace

            def boom(src, dst, *args, **kwargs):
                out = holder(src, dst, *args, **kwargs)
                if STAGING_MCAP_PREFIX in Path(src).name and str(dst).endswith(".mcap"):
                    signal.raise_signal(signum)
                return out

            os.replace = boom

            def restore():
                os.replace = holder
        try:
            with pytest.raises(raised):
                _gen(rig, count=1)
        finally:
            restore()
        generated = [e for e in rig.ds.index.episodes() if e.source == "generated"]
        assert generated == []
        for session in rig.ds.index.sessions():
            assert "twin-generate-staging" not in (session.raw_log_key or "")
        staging = rig.home / "twin-generate-staging"
        assert list(staging.glob("*.mcap")) == []
        assert list((rig.home / "sessions").glob("*.mcap")) == []
        assert (rig.home / "real.mcap").exists()

    for signum in (signal.SIGINT, signal.SIGTERM):
        for where in ("sealed", "indexed", "refreshed", "moved"):
            run(where, signum)


def test_rebuild_reports_an_unreadable_session_instead_of_skipping_it(tmp_path):
    raw = tmp_path / "sessions"
    raw.mkdir()
    (raw / f"{STAGING_MCAP_PREFIX}abort.mcap").write_bytes(b"not a session")
    index = Index(tmp_path / "index")
    with pytest.raises(RebuildError, match=f"{STAGING_MCAP_PREFIX}abort.mcap"):
        index.rebuild(raw)
    assert index.sessions() == []


def test_actions_of_reads_a_jittered_recording(tmp_path):
    """A file whose commanded actions are not evenly spaced is still a recording."""
    from rplat.data.session import sha256_file
    from rplat.twin.reproduce import actions_of

    path = tmp_path / "jitter.mcap"
    clock = Clock()
    meta = SessionMeta(session_id=new_id("ses"), workspace_id=new_id("ws"), station_id=new_id("sta"),
                       snapshot_id=new_id("snap"), snapshot_digest="ab" * 32, mode="sim", started_at_ns=clock.t)
    gaps = (20_000_000, 35_000_000, 22_000_000)
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm("follower", JOINTS, 50.0)
    eid = new_id("ep")
    w.begin_episode(eid, source="sim", t_ns=clock.t, task_id=new_id("task"), task_version=1,
                    initial_condition={"seed": 3})
    t = clock.t
    for i, gap in enumerate(gaps):
        t += gap
        clock.t = t
        w.joint_states("follower", t, [0.0] * 6, [0.0] * 6)
        w.action_commanded("follower", t, list(HOME))
        w.action_applied("follower", t, list(HOME))
        w.control_step("follower", t, i, control_source="scripted_skill", takeover_phase="autonomous",
                       applied_time_ns=t)
    clock.t = t
    w.end_episode(t_ns=t)
    t += 20_000_000
    clock.t = t
    w.joint_states("follower", t, [0.0] * 6, [0.0] * 6)
    w.poll()
    w.close()
    index = Index(tmp_path / "index")
    index.ingest(path)
    episode = index.episode(eid)
    recorded = actions_of(episode, path, sha256_file(path))
    assert len(recorded.actions) == 3
    gaps_ns = [recorded.times_ns[i + 1] - recorded.times_ns[i] for i in range(2)]
    assert gaps_ns == [35_000_000, 22_000_000]
    assert min(gaps_ns) != max(gaps_ns)
