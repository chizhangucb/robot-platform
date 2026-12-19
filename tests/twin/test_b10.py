"""B10: a seeded failure replays, a shifted action distribution is refused, generated source survives."""

import json

import pytest
from b08_helpers import run_all, upgrade

from rplat.adapters.data_source.sim_generator import FULL_STEPS, GEN_STEPS, JOINTS
from rplat.data.derive import RevisionRecipe, revise
from rplat.data.gate import gate_session
from rplat.data.index import Index
from rplat.data.revision import Datasets
from rplat.data.session import SessionMeta, SessionWriter
from rplat.platform import Platform
from rplat.schema import DeviceBinding, StationSnapshot, new_id
from rplat.station.snapshot import ensure_station, save_snapshot
from rplat.twin.fidelity import VerdictRefused
from rplat.twin.gates import TwinState
from rollout_sessions import record_failure, record_reference
from rplat.twin.generate import GenerateRefused, GeneratorSettings, generate
from rplat.twin.reproduce import ReproduceRefused, reproduce
from rplat.twin.scene import scene_from_sim6

FAIL_SEED = 3  # scripted policy misses this ball; seeds 0 and 1 land it (probed on this machine)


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


def _arm():
    return DeviceBinding(
        role="follower",
        kind="arm",
        adapter="sim6",
        serial="sim6-follower",
        joint_names=JOINTS,
        command_space="joint_position",
    )


@pytest.fixture
def rig(tmp_path):
    return make_rig(tmp_path)


def grant(rig, episode_id: str, fmt: str) -> None:
    """Allow ``fmt`` for ``episode_id`` as an Admin of the rig's workspace does: through ``Index.decide_export``
    and every check of it (R2: ``add_label(..., "allowed_export", ...)`` is that call)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from export_helpers import admin_of

    rig.ds.index.add_label(
        episode_id, "allowed_export", fmt, member_id=admin_of(rig.platform.meta, rig.ws), meta=rig.platform.meta
    )


def make_rig(tmp_path):
    """The B10 rig: a sim6 station, an L3 twin, and a revision of two real demos. A plain function, so a child
    process can build one too."""
    platform = Platform.ephemeral(tmp_path)
    ws = new_id("ws")
    station = ensure_station(platform.meta, "sim6", ws)
    snap = save_snapshot(
        platform.meta,
        station,
        StationSnapshot(workspace_id=ws, station_id=station.id, version=1, devices=(_arm(),), control_hz=50.0),
    )
    index = Index(tmp_path / "index")
    ds = Datasets.from_platform(platform, index=index)
    task = new_id("task")
    scene, state = _l3()
    from rplat.schema import Twin

    twin = platform.meta.put(
        Twin(workspace_id=ws, station_id=station.id, fidelity_level="L3", scene_digest=scene.digest())
    )
    ref = tmp_path / "real.mcap"
    record_reference(
        ref,
        workspace_id=ws,
        station_id=station.id,
        snapshot_id=snap.id,
        snapshot_digest=snap.digest,
        task_id=task,
        seeds=(1, 2),
        steps=GEN_STEPS,
    )
    report = gate_session(ref)
    assert not report.failed, report.failed
    ds.index.ingest(ref, raw_log_key=str(ref.resolve()))
    ds.paths[report.session_id] = ref
    ds.refresh()
    done = revise(
        ds,
        RevisionRecipe.from_dict(
            {
                "name": "demos",
                "task": task,
                "sessions": [report.session_id],
                "steps": [
                    {"step": "split", "params": {"eval_fraction": 0}},
                    {"step": "mix", "params": {"weights": {"real": 1.0}}},
                ],
            }
        ),
    )
    return type(
        "Rig",
        (),
        {
            "platform": platform,
            "ds": ds,
            "station": station,
            "snap": snap,
            "task": task,
            "scene": scene,
            "state": state,
            "twin": twin,
            "rev": done.revision,
            "ws": ws,
            "home": tmp_path,
        },
    )()


def _gen(rig, **kw):
    settings = GeneratorSettings(
        seed=kw.pop("seed", 1),
        count=kw.pop("count", 2),
        steps=kw.pop("steps", GEN_STEPS),
        shift_joint=kw.pop("shift_joint", None),
        shift_rad=kw.pop("shift_rad", 0.0),
    )
    return generate(
        rig.ds,
        rig.rev,
        rig.scene,
        rig.state,
        settings,
        twin_id=rig.twin.id,
        out_dir=rig.home / "sessions",
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        **kw,
    )


def test_l1_refuses_failure_reproduction_by_name(sim6_scene, monkeypatch):
    called = []
    monkeypatch.setattr("rplat.adapters.data_source.sim_generator.replay_actions", lambda *a, **k: called.append(1))
    with pytest.raises(VerdictRefused, match="failure_reproduction"):
        reproduce(sim6_scene, TwinState(), object(), [(0.0,) * 6], twin_id="tw_0000000000000001")
    assert called == []


def test_l2_refuses_cotraining_by_name(sim6_scene, tmp_path):
    scene = upgrade(sim6_scene, "L2")
    state = TwinState()
    run_all(scene, state, image=False)
    with pytest.raises(VerdictRefused, match="cotraining_data"):
        generate(
            None,
            None,
            scene,
            state,
            GeneratorSettings(seed=1, count=1, steps=4),
            twin_id="tw_0000000000000001",
            out_dir=tmp_path,
            station_id="sta",
            snapshot_id="snap",
            snapshot_digest="ab" * 32,
        )


def test_missing_real_demos_are_refused(rig, tmp_path):
    path = tmp_path / "sim.mcap"
    record_failure(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seed=FAIL_SEED,
        steps=8,
    )
    rig.ds.index.ingest(path, raw_log_key=str(path.resolve()))
    from rplat.data.session import SessionReader

    sid = SessionReader(path).meta.session_id
    rig.ds.paths[sid] = path
    rig.ds.refresh()
    rev = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "sim-only",
                "task": rig.task,
                "sessions": [sid],
                "steps": [
                    {"step": "split", "params": {"eval_fraction": 0}},
                    {"step": "mix", "params": {"weights": {"sim": 1.0}}},
                ],
            }
        ),
    ).revision
    before = list((rig.home / "sessions").glob("*.mcap")) if (rig.home / "sessions").exists() else []
    with pytest.raises(GenerateRefused, match="no real demos"):
        generate(
            rig.ds,
            rev,
            rig.scene,
            rig.state,
            GeneratorSettings(seed=1, count=1, steps=GEN_STEPS),
            twin_id=rig.twin.id,
            out_dir=rig.home / "sessions",
            station_id=rig.station.id,
            snapshot_id=rig.snap.id,
            snapshot_digest=rig.snap.digest,
        )
    after = list((rig.home / "sessions").glob("*.mcap")) if (rig.home / "sessions").exists() else []
    assert after == before


def test_a_shifted_distribution_is_refused_and_writes_nothing(rig):
    out = rig.home / "sessions"
    with pytest.raises(GenerateRefused, match=r"follower/shoulder_pan mean"):
        _gen(rig, shift_joint="shoulder_pan", shift_rad=0.1)
    assert list(out.glob("*.mcap")) == []
    assert list(out.glob(".twin-generate-*.mcap")) == []


def test_changed_demos_leave_no_file(rig):
    demo = next(rig.home.glob("real.mcap"))
    out = rig.home / "sessions"

    def tamper():
        demo.chmod(0o644)
        demo.write_bytes(demo.read_bytes() + b"\x00")

    with pytest.raises(GenerateRefused, match="changed after it was read"):
        _gen(rig, before_commit=tamper)
    assert list(out.glob("*.mcap")) == []
    assert len(rig.ds.index.sessions()) == 1


def test_generated_episodes_ingest_and_keep_their_source(rig):
    done = _gen(rig, count=2)
    assert done.episodes_per_min >= 5
    eps = rig.ds.index.episodes(done.session_id)
    assert len(eps) == 2
    assert {e.source for e in eps} == {"generated"}
    assert {e.rights.provenance for e in eps} == {done.provenance}
    assert all(e.rights.provenance.startswith("sim:twin:") for e in eps)
    assert all(e.initial_condition.seed is not None for e in eps)
    fresh = Index(rig.home / "rebuilt")
    fresh.rebuild(rig.home / "sessions")
    # the demo file is not in sessions/; rebuild of the generated dir only
    again = fresh.episodes(done.session_id)
    assert [e.source for e in again] == ["generated", "generated"]
    assert again[0].rights.provenance == done.provenance
    assert again[0].rights.license == "internal"


def test_source_survives_revise_split_and_export(rig, tmp_path):
    done = _gen(rig, count=2)
    for eid in done.episode_ids:
        grant(rig, eid, "rlds")
    rig.ds.refresh()
    revised = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "derived",
                "task": rig.task,
                "sessions": [done.session_id],
                "steps": [
                    {"step": "trim_idle", "params": {"pad_frames": 1, "min_frames": 2}},
                    {"step": "split", "params": {"eval_fraction": 0}},
                ],
            }
        ),
    )
    derived = [rig.ds.episode(i) for i in revised.revision.episode_ids]
    assert derived and all(e.derived_from for e in derived)
    assert {e.source for e in derived} == {"generated"}
    assert {e.rights.provenance for e in derived} == {done.provenance}
    assert "generated" in revised.revision.mix or revised.revision.mix == {}
    from rplat.data.export import export_revision

    out = tmp_path / "export"
    export_revision(rig.ds, revised.revision, "rlds", out, fps=50)
    manifest = json.loads((out / "rplat_export.json").read_text())
    sources = {e["episode_source"] for e in manifest["episodes"]}
    provenances = {e["provenance"] for e in manifest["episodes"]}
    assert sources == {"generated"}
    assert provenances == {done.provenance}


def test_a_seeded_failure_reproduces(rig):
    path = rig.home / "fail.mcap"
    _sid, eid, ball, success = record_failure(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seed=FAIL_SEED,
        steps=FULL_STEPS,
    )
    assert success is False
    rig.ds.index.ingest(path, raw_log_key=str(path.resolve()))
    rig.ds.index.set_outcome(eid, "failure")
    rig.ds.paths[_sid] = path
    rig.ds.refresh()
    ep = rig.ds.index.episode(eid)
    from rplat.twin.reproduce import actions_of

    recorded = actions_of(ep, path, rig.ds.expected_sha256(_sid))
    result = reproduce(
        rig.scene,
        rig.state,
        ep,
        recorded.actions,
        twin_id=rig.twin.id,
        hz=recorded.hz,
        times_ns=recorded.times_ns,
        station_id=rig.station.id,
        states=recorded.states,
    )
    assert result.reproduced is True
    assert result.replay_succeeded is False
    assert result.seed == FAIL_SEED
    assert max(abs(a - b) for a, b in zip(result.ball_m, ball)) < 1e-6


def test_a_success_labeled_as_failure_does_not_count(rig):
    path = rig.home / "ok.mcap"
    _sid, eid, _ball, success = record_failure(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seed=0,
        steps=FULL_STEPS,
    )
    assert success is True
    rig.ds.index.ingest(path, raw_log_key=str(path.resolve()))
    rig.ds.index.set_outcome(eid, "failure")
    rig.ds.paths[_sid] = path
    ep = rig.ds.index.episode(eid)
    from rplat.twin.reproduce import actions_of

    recorded = actions_of(ep, path, rig.ds.expected_sha256(_sid))
    result = reproduce(
        rig.scene,
        rig.state,
        ep,
        recorded.actions,
        twin_id=rig.twin.id,
        hz=recorded.hz,
        times_ns=recorded.times_ns,
        station_id=rig.station.id,
        states=recorded.states,
    )
    assert result.reproduced is False
    assert "succeeded" in result.reason


def test_unknown_outcome_and_blank_condition_are_refused(rig):
    path = rig.home / "unk.mcap"
    _sid, eid, _ball, _ok = record_failure(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seed=FAIL_SEED,
        steps=8,
    )
    rig.ds.index.ingest(path, raw_log_key=str(path.resolve()))
    rig.ds.paths[_sid] = path
    ep = rig.ds.index.episode(eid)
    from rplat.twin.reproduce import actions_of

    recorded = actions_of(ep, path, rig.ds.expected_sha256(_sid))
    with pytest.raises(ReproduceRefused, match="outcome is 'unknown'"):
        reproduce(
            rig.scene,
            rig.state,
            ep,
            recorded.actions,
            twin_id=rig.twin.id,
            hz=recorded.hz,
            times_ns=recorded.times_ns,
            station_id=rig.station.id,
            states=recorded.states,
        )


def test_a_provenance_that_does_not_name_the_twin_is_refused():
    from rplat.data.index import _episode_rights
    from rplat.data.session import SessionError

    sd = {
        "provenance": "sim:not-a-twin:scene:abcd:generator:efgh",
        "license": "internal",
        "owner": "rplat",
        "consent": "sim-generated",
    }
    with pytest.raises(SessionError, match="provenance"):
        _episode_rights(sd, "generated", "sim", "ep_x")


def test_a_blank_source_is_refused_and_a_missing_one_stays_real():
    from rplat.data.index import _episode_source
    from rplat.data.session import SessionError

    assert _episode_source({}, "ep_old") == "real"
    with pytest.raises(SessionError, match="source"):
        _episode_source({"source": " "}, "ep_blank")
    with pytest.raises(SessionError, match="source"):
        _episode_source({"source": "captured"}, "ep_unknown")


def test_generated_restrictions_that_are_null_are_refused():
    from rplat.data.index import _episode_rights
    from rplat.data.session import SessionError

    sd = {
        "provenance": "sim:twin:tw_1:scene:" + "ab" * 32 + ":generator:" + "cd" * 32,
        "license": "internal",
        "owner": "rplat",
        "consent": "sim-generated",
        "restrictions": None,
    }
    with pytest.raises(SessionError, match="restrictions"):
        _episode_rights(sd, "generated", "sim", "ep_x")


def test_a_preexisting_draft_is_not_deleted(rig, monkeypatch):
    """Cleanup deletes only the file this run staged. A neighbour in the staging directory stays."""
    from rplat.schema import Derivation

    staging = rig.home / "twin-generate-staging"
    staging.mkdir(parents=True)
    other = staging / "other.mcap"
    other.write_bytes(b"another invocation owns this file")
    put = rig.ds.meta.put

    def deny(record):
        if isinstance(record, Derivation) and record.operation == "twin_generate":
            raise PermissionError("injected derivation write denied")
        return put(record)

    monkeypatch.setattr(rig.ds.meta, "put", deny)
    with pytest.raises(PermissionError, match="write denied"):
        _gen(rig)
    assert other.read_bytes() == b"another invocation owns this file"
    assert [p for p in staging.glob("*.mcap") if p != other] == []
    assert list((rig.home / "sessions").glob("*.mcap")) == []


def test_a_derivation_failure_leaves_no_published_session(rig, monkeypatch):
    from rplat.schema import Derivation

    put = rig.ds.meta.put

    def deny(record):
        if isinstance(record, Derivation) and record.operation == "twin_generate":
            raise PermissionError("injected derivation write denied")
        return put(record)

    monkeypatch.setattr(rig.ds.meta, "put", deny)
    with pytest.raises(PermissionError, match="write denied"):
        _gen(rig)
    generated = [e for e in rig.ds.index.episodes() if e.source == "generated"]
    assert list((rig.home / "sessions").glob("*.mcap")) == []
    assert generated == []
    assert rig.ds.meta.find(Derivation, operation="twin_generate") == []


def test_a_demo_flagged_invalid_before_commit_is_refused(rig):
    eid = rig.rev.episode_ids[0]

    def invalidate():
        rig.ds.index.add_label(eid, "validity_flag", "invalid")

    with pytest.raises(GenerateRefused, match="flagged invalid"):
        _gen(rig, before_commit=invalidate)
    assert list((rig.home / "sessions").glob("*.mcap")) == []


def test_a_demo_changed_during_the_write_is_refused(rig, monkeypatch):
    import rplat.twin.generate as mod

    write = mod._write_generated

    def change_after_write(*args, **kwargs):
        out = write(*args, **kwargs)
        demo = rig.home / "real.mcap"
        demo.chmod(0o644)
        demo.write_bytes(demo.read_bytes() + b"changed during output write")
        return out

    monkeypatch.setattr(mod, "_write_generated", change_after_write)
    with pytest.raises(GenerateRefused, match="changed after it was read"):
        _gen(rig)
    assert list((rig.home / "sessions").glob("*.mcap")) == []


def test_replay_uses_the_recorded_rate(rig):
    path = rig.home / "failure25hz.mcap"
    _sid, eid, _ball, succeeded = record_failure(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seed=0,
        steps=FULL_STEPS,
        hz=25,
    )
    assert succeeded is False
    rig.ds.index.ingest(path, raw_log_key=str(path.resolve()))
    rig.ds.index.set_outcome(eid, "failure")
    rig.ds.paths[_sid] = path
    ep = rig.ds.index.episode(eid)
    from rplat.twin.reproduce import actions_of

    recorded = actions_of(ep, path, rig.ds.expected_sha256(_sid))
    assert recorded.hz == pytest.approx(25.0)
    result = reproduce(
        rig.scene,
        rig.state,
        ep,
        recorded.actions,
        twin_id=rig.twin.id,
        hz=recorded.hz,
        times_ns=recorded.times_ns,
        station_id=rig.station.id,
        states=recorded.states,
    )
    assert result.reproduced is True
    assert result.replay_succeeded is False


def test_generation_runs_the_assessed_scene_physics(rig, monkeypatch):
    from b08_helpers import run_all

    from rplat.adapters.data_source import sim_generator

    target = float(rig.scene.values["physics.ball.mass_kg"].value) * 2
    rig.scene = rig.scene.with_value("physics.ball.mass_kg", target, "identified", "review-fit")
    rig.state = TwinState()
    run_all(rig.scene, rig.state, image=True)
    used = []
    open_sim = sim_generator._open

    def observe(*args, **kwargs):
        robot, s0 = open_sim(*args, **kwargs)
        used.append(float(robot.model.body_mass[robot.model.body("ball").id]))
        return robot, s0

    monkeypatch.setattr(sim_generator, "_open", observe)
    _gen(rig)
    assert used == [target]


def test_generated_without_provenance_is_not_indexed(tmp_path):
    clock = Clock()
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        started_at_ns=clock.t,
    )
    path = tmp_path / "bare.mcap"
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm("follower", JOINTS, 50.0)
    w.begin_episode(new_id("ep"), source="generated", t_ns=clock.t, initial_condition={"seed": 1})
    t = clock.t + 20_000_000
    clock.t = t
    w.joint_states("follower", t, [0.0] * 6, [0.0] * 6)
    w.action_commanded("follower", t, [0.1] * 6)
    w.action_applied("follower", t, [0.1] * 6)
    w.control_step("follower", t, 0, control_source="scripted_skill", takeover_phase="autonomous", applied_time_ns=t)
    clock.t = t
    w.end_episode(t_ns=t)
    t2 = t + 20_000_000
    clock.t = t2
    w.joint_states("follower", t2, [0.0] * 6, [0.0] * 6)
    w.poll()
    w.close()
    index = Index(tmp_path / "index")
    with pytest.raises(Exception, match="provenance"):
        index.ingest(path)
    assert index.sessions() == []
