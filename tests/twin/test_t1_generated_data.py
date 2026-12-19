"""T1: generated twin data is full length, states the rate it is stamped at, carries outcomes and velocities, keeps
a home-relative raw key, trains and never scores, shows in lineage, and says where it came from in a LeRobot export
(CHI-1005, CHI-1015, CHI-1019 item 3)."""

import json
import shutil
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from rollout_sessions import record_reference
from test_b10 import _gen, grant, make_rig, rig  # noqa: F401  fixture for this module

from rplat.adapters.data_source.sim_generator import FULL_STEPS, GEN_STEPS, HZ, JOINTS, full_steps
from rplat.adapters.pipeline_step.split import Split
from rplat.data.derive import RevisionRecipe, revise
from rplat.data.gate import gate_session
from rplat.data.index import Index
from rplat.data.revision import Datasets, lineage, render_lineage
from rplat.data.session import SessionReader, control_topic, joint_topic
from rplat.schema import StationSnapshot
from rplat.station.snapshot import save_snapshot
from rplat.twin.generate import GenerateRefused, GeneratorSettings, generate


def _snapshot(rig, hz):  # noqa: F811
    return save_snapshot(
        rig.platform.meta,
        rig.station,
        StationSnapshot(
            workspace_id=rig.ws, station_id=rig.station.id, version=2, devices=rig.snap.devices, control_hz=hz
        ),
    )


def _generate_at(rig, snap, hz, **kw):  # noqa: F811
    settings = GeneratorSettings(seed=1, count=kw.pop("count", 2), steps=kw.pop("steps", None), hz=hz, **kw)
    return generate(
        rig.ds,
        rig.rev,
        rig.scene,
        rig.state,
        settings,
        twin_id=rig.twin.id,
        out_dir=rig.home / "sessions",
        station_id=rig.station.id,
        snapshot_id=snap.id,
        snapshot_digest=snap.digest,
    )


def _add_demos(rig, name, seeds, steps):  # noqa: F811
    path = rig.home / f"{name}.mcap"
    record_reference(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seeds=seeds,
        steps=steps,
    )
    report = gate_session(path)
    assert not report.failed, report.failed
    rig.ds.index.ingest(path)
    rig.ds.paths[report.session_id] = path
    rig.ds.refresh()
    return report.session_id


# ---------------------------------------------------------------- full length by default (CHI-1005)


def test_the_default_episode_is_a_full_episode_at_the_rate_it_is_stamped():
    assert GeneratorSettings(seed=1, count=1).steps == full_steps(HZ) == FULL_STEPS
    assert GeneratorSettings(seed=1, count=1, hz=30.0).steps == 420  # 14 s at 30 Hz, not 40 ticks
    assert GeneratorSettings(seed=1, count=1, steps=7).steps == 7
    assert GeneratorSettings(seed=1, count=1).digest() != GeneratorSettings(seed=1, count=1, steps=GEN_STEPS).digest()
    with pytest.raises(GenerateRefused, match="steps"):
        GeneratorSettings(seed=1, count=1, steps=0)


def test_default_episodes_pass_against_full_length_demos_where_stubs_do_not(tmp_path):
    rig = make_rig(tmp_path)  # noqa: F811
    sid = _add_demos(rig, "full", (5, 6), FULL_STEPS)  # seeds that land the ball, as seeds 1 and 2 do
    full = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "full demos",
                "task": rig.task,
                "sessions": [sid],
                "steps": [{"step": "split", "params": {"eval_fraction": 0}}],
            }
        ),
    ).revision
    rig.rev = full
    with pytest.raises(GenerateRefused, match="action distribution differs"):
        _gen(rig, steps=GEN_STEPS)  # the old default: a stub prefix of the path
    done = _gen(rig, count=2, steps=None)
    assert done.steps == FULL_STEPS and len(done.episode_ids) == 2


# ---------------------------------------------------------------- one rate, stated and stamped (CHI-1019 item 3)


def test_a_rate_other_than_the_snapshot_states_is_refused_before_anything_runs(rig):  # noqa: F811
    snap30 = _snapshot(rig, 30.0)
    with pytest.raises(GenerateRefused, match="stamps frames at 50 Hz, station snapshot .* states 30 Hz"):
        _generate_at(rig, snap30, 50.0, steps=GEN_STEPS)
    assert not list((rig.home / "sessions").glob("*.mcap"))
    with pytest.raises(GenerateRefused, match="is not stored"):
        generate(
            rig.ds,
            rig.rev,
            rig.scene,
            rig.state,
            GeneratorSettings(seed=1, count=1, steps=4),
            twin_id=rig.twin.id,
            out_dir=rig.home / "sessions",
            station_id=rig.station.id,
            snapshot_id="snap_0000000000000000",
            snapshot_digest=rig.snap.digest,
        )
    with pytest.raises(GenerateRefused, match="digest"):
        _generate_at_digest = GeneratorSettings(seed=1, count=1, steps=4)
        generate(
            rig.ds,
            rig.rev,
            rig.scene,
            rig.state,
            _generate_at_digest,
            twin_id=rig.twin.id,
            out_dir=rig.home / "sessions",
            station_id=rig.station.id,
            snapshot_id=rig.snap.id,
            snapshot_digest="ab" * 32,
        )


def test_generated_frames_are_stamped_at_the_snapshot_rate(rig):  # noqa: F811
    snap30 = _snapshot(rig, 30.0)
    # 0.8 s, as long as the 40 tick demos at 50 Hz; what is checked here is the stamping, not the comparison
    done = _generate_at(rig, snap30, 30.0, steps=24, mean_tol_rad=1.0, std_tol_rad=1.0)
    reader = SessionReader(done.path)
    assert reader.meta.snapshot_id == snap30.id
    assert {s.nominal_hz for s in reader.streams() if s.kind in ("control_step", "joint_states")} == {30.0}
    steps = [m.log_time_ns for m in reader.messages([control_topic("follower")])]
    assert len(steps) == 2 * 24
    gaps = {b - a for a, b in zip(steps, steps[1:])}
    period = round(1e9 / 30.0)
    assert min(gaps) == period and gaps <= {period, 5 * period}  # 4 periods between episodes


# ---------------------------------------------------------------- outcome and velocities (CHI-1005)


def test_generated_sessions_carry_an_outcome_and_real_joint_velocities(rig):  # noqa: F811
    done = _gen(rig, count=2, steps=GEN_STEPS)
    reader = SessionReader(done.path)
    ends = [e for e in reader.events() if e["type"] == "episode_end"]
    assert len(ends) == 2
    evidence = [e["data"]["outcome_evidence"] for e in ends]
    assert all(ev["outcome"] in ("success", "failure") and len(ev["ball_pos"]) == 3 for ev in evidence)
    rig.ds.refresh()
    outcomes = [rig.ds.episode(eid).outcome for eid in done.episode_ids]
    assert outcomes == [ev["outcome"] for ev in evidence]
    assert done.succeeded == outcomes.count("success")
    vel = [m.data["velocity"] for m in reader.messages([joint_topic("follower")])]
    assert vel and all(len(v) == len(JOINTS) for v in vel)
    assert any(abs(x) > 1e-3 for v in vel for x in v), "the arm moves, so some velocity is not zero"


# ---------------------------------------------------------------- a home-relative raw key (CHI-1015)


def test_a_generated_session_keys_its_file_by_the_home_and_is_found_in_a_copied_home(rig, tmp_path):  # noqa: F811
    done = _gen(rig, count=1, steps=GEN_STEPS)
    name = done.path.rsplit("/", 1)[-1]
    row = rig.ds.index.session(done.session_id)
    assert row.raw_log_key == f"sessions/{name}"
    copy = tmp_path / "copied_home"
    shutil.copytree(rig.home, copy)
    shutil.rmtree(rig.home / "sessions")  # the old home's file is gone: a copy must read its own
    moved = Datasets(meta=rig.platform.meta, blob=rig.platform.blob, index=Index(copy / "index"), home=copy)
    assert moved.session_path(done.session_id) == copy / "sessions" / name
    assert moved.raw_bytes(done.session_id)[2] == row.raw_sha256


# ---------------------------------------------------------------- generated data trains, never scores (CHI-1005)


def _ep(eid, sid, source):
    return SimpleNamespace(id=eid, session_id=sid, source=source, validity_flags=(), derived_from=None)


@pytest.mark.parametrize("seed", range(8))
def test_split_keeps_every_generated_session_in_train(seed):
    eps = [_ep(f"ep_r{i}", f"ses_r{i}", "real") for i in range(3)]
    eps += [_ep(f"ep_g{i}", "ses_gen", "generated") for i in range(5)]
    out = Split().run(eps, {"eval_fraction": 0.9, "seed": seed})
    splits = {s["name"]: s["episode_ids"] for s in out.artifacts["splits"]}
    assert set(splits["train"]) >= {f"ep_g{i}" for i in range(5)}
    assert splits["eval"] and not any(e.startswith("ep_g") for e in splits["eval"])
    assert out.artifacts["eval"] == 2  # eval_fraction divides the three captured sessions only


def test_split_with_one_captured_session_beside_generated_is_refused_by_name():
    eps = [_ep("ep_r0", "ses_r0", "real"), _ep("ep_g0", "ses_gen", "generated")]
    with pytest.raises(ValueError, match="besides 1 generated, which only train"):
        Split().run(eps, {"eval_fraction": 0.2, "seed": 0})
    out = Split().run(eps, {"eval_fraction": 1.0, "seed": 0})
    splits = {s["name"]: s["episode_ids"] for s in out.artifacts["splits"]}
    assert splits == {"train": ["ep_g0"], "eval": ["ep_r0"]}


def test_revise_with_a_split_puts_no_generated_episode_in_eval(rig):  # noqa: F811
    done = _gen(rig, count=3, steps=GEN_STEPS)
    second = _add_demos(rig, "real2", (5, 6), GEN_STEPS)
    demos = sorted({rig.ds.episode(e).session_id for e in rig.rev.episode_ids})
    rev = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "mix",
                "task": rig.task,
                "sessions": [*demos, second, done.session_id],
                "steps": [{"step": "split", "params": {"eval_fraction": 0.5, "seed": 3}}],
            }
        ),
    ).revision
    by_role = {s.role: set(s.episode_ids) for s in rev.splits}
    assert set(done.episode_ids) <= by_role["train"]
    assert by_role["eval"] and not by_role["eval"] & set(done.episode_ids)


# ---------------------------------------------------------------- lineage (CHI-1005)


def test_data_lineage_shows_the_twin_generate_derivation(rig):  # noqa: F811
    done = _gen(rig, count=2, steps=GEN_STEPS)
    rev = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "cotrain",
                "task": rig.task,
                "sessions": [done.session_id],
                "steps": [{"step": "split", "params": {"eval_fraction": 0}}],
            }
        ),
    ).revision
    info = lineage(rig.ds, rev.id)
    ses = {s["session_id"]: s for s in info["sessions"]}[done.session_id]
    [made] = ses["made_by"]
    assert made["id"] == done.derivation_id and made["operation"] == "twin_generate"
    assert made["twin_id"] == rig.twin.id and made["demo_revision"] == rig.rev.id and made["digests_ok"]
    text = render_lineage(info)
    assert f"made by twin_generate  derivation {done.derivation_id}  twin {rig.twin.id}" in text
    demo_session = rig.ds.episode(rig.rev.episode_ids[0]).session_id
    assert demo_session in made["source_ids"] and demo_session in text


# ---------------------------------------------------------------- the LeRobot export says where it came from


def _exported(rig, tmp_path, count=2):  # noqa: F811
    from rplat.data.export import export_revision

    done = _gen(rig, count=count, steps=GEN_STEPS)
    for eid in done.episode_ids:
        grant(rig, eid, "lerobot")
    rig.ds.refresh()
    rev = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "gen",
                "task": rig.task,
                "sessions": [done.session_id],
                "steps": [{"step": "split", "params": {"eval_fraction": 0}}],
            }
        ),
    ).revision
    out = tmp_path / "export"
    export_revision(rig.ds, rev, "lerobot", out, fps=50)
    return done, out


def test_the_lerobot_export_carries_episode_source_and_provenance(rig, tmp_path):  # noqa: F811
    done, out = _exported(rig, tmp_path)
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["source"] == "generated"
    table = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pydict()
    assert table["episode_source"] == ["generated", "generated"]
    assert table["provenance"] == [done.provenance, done.provenance]
    assert table["rplat_episode_id"] == list(done.episode_ids)


def test_lerobot_write_refuses_an_episode_with_no_known_source(tmp_path):
    from rplat.data.export.base import ExportRefused
    from rplat.data.export.lerobot_v3 import write

    d = SimpleNamespace(episodes=[SimpleNamespace(episode_id="ep_x")])
    with pytest.raises(ExportRefused, match="ep_x: its source is unknown"):
        write(d, tmp_path / "out", sources={})


def test_an_exported_generated_set_is_never_imported_as_real(rig, tmp_path):  # noqa: F811
    from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport

    _done, out = _exported(rig, tmp_path)
    for given in ("real", "sim", None):
        with pytest.raises(ImportRefused, match="generated data is never imported"):
            LeRobotImport(out, source=given, units="radians")
    # an export written before info.json stated its source: the manifest still says what each episode was
    info = json.loads((out / "meta" / "info.json").read_text())
    del info["source"]
    (out / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(ImportRefused, match="rplat_export.json episode_source says 'generated'"):
        LeRobotImport(out, source="real", units="radians")
    (out / "rplat_export.json").write_text("{not json")
    with pytest.raises(ImportRefused, match="rplat_export.json cannot be read"):
        LeRobotImport(out, source="real", units="radians")


# ---------------------------------------------------------------- import sweep (CHI-1015)


def test_the_import_sweep_leaves_a_file_that_only_has_a_staging_name(tmp_path):
    from rplat.data import import_journal as ij

    raw = tmp_path / "sessions"
    raw.mkdir()
    odd = raw / f"{ij.STAGING}{'a' * 32}"
    odd.write_bytes(b"not an import")
    index = Index(tmp_path / "index")
    with index.locked():
        out = ij.sweep(raw, index)
    assert odd.read_bytes() == b"not an import"
    assert not (raw / ij.QUARANTINE).exists() and not out.quarantined
    assert "a" * 32 not in ij.import_ids_in(raw)


# ---------------------------------------------------------------- code (CHI-1005)


def test_require_level_assessment_refuses_a_scene_that_reaches_no_level(sim6_scene):
    from rplat.cli.twin import require_level_assessment
    from rplat.twin.fidelity import VerdictRefused
    from rplat.twin.gates import TwinState
    from rplat.twin.scene import Scene

    raw = {k: v.model_dump(mode="json") for k, v in sim6_scene.values.items() if k != "physics.gravity_mps2"}
    with pytest.raises(VerdictRefused, match="reaches no fidelity level: .*missing"):
        require_level_assessment(Scene.build("sim6", raw), TwinState())
    assert require_level_assessment(sim6_scene, TwinState()).level == "L1"


def test_test_helpers_are_not_in_production_code():
    import rplat.twin.generate as gen

    assert not hasattr(gen, "record_reference") and not hasattr(gen, "record_failure")


# ---------------------------------------------------------------- self-check findings (Grok pass)


def test_a_generated_episode_is_never_held_out(rig):  # noqa: F811
    from rplat.schema import HeldOutSet, new_id

    done = _gen(rig, count=2, steps=GEN_STEPS)
    second = _add_demos(rig, "real2", (5, 6), GEN_STEPS)
    demos = sorted({rig.ds.episode(e).session_id for e in rig.rev.episode_ids})
    recipe = {
        "name": "held",
        "task": rig.task,
        "sessions": [*demos, second, done.session_id],
        "steps": [{"step": "split", "params": {"eval_fraction": 0.0}}],
    }
    with pytest.raises(ValueError, match=f"episode {done.episode_ids[0]} is generated data, which never scores"):
        revise(
            rig.ds,
            RevisionRecipe.from_dict({**recipe, "held_out": {"episodes": [done.episode_ids[0]]}}),
            member_id=new_id("mem"),
        )
    # a set locked before this rule (straight into the store) still never puts generated data in eval
    rig.ds.meta.put(
        HeldOutSet(
            workspace_id=rig.ws, name="old", task_id=rig.task, episode_ids=done.episode_ids, locked_by=new_id("mem")
        )
    )
    out = revise(rig.ds, RevisionRecipe.from_dict({**recipe, "name": "after"}), member_id=new_id("mem"))
    assert not set(out.revision.episodes_in("eval")) & set(done.episode_ids)
    assert not set(out.revision.episode_ids) & set(done.episode_ids)


def test_the_recorded_velocity_is_the_one_read_with_the_state():
    from rplat.adapters.data_source.sim_generator import iter_rollouts

    [rolled] = iter_rollouts([1], steps=3)
    first = rolled.frames[0]
    assert first.state == (0.0, 0.0, 1.4, 0.3, 0.0, 0.0)  # the home pose, at rest before the first command
    assert all(abs(v) < 1e-9 for v in first.velocity), first.velocity
    assert any(abs(v) > 1e-3 for v in rolled.frames[1].velocity)


def test_a_mixed_export_is_refused_for_mixing_not_for_generated_data(tmp_path):
    from rplat.adapters.data_source._lerobot_fixture import write_dataset
    from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport

    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, source="real")
    info = json.loads((root / "meta" / "info.json").read_text())
    info["source"] = "mixed"
    (root / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(ImportRefused, match="mixes sources") as e:
        LeRobotImport(root, source="real", units="radians")
    assert "generated" not in str(e.value)


def test_a_held_out_draw_never_takes_a_generated_session(rig):  # noqa: F811
    from rplat.data.revision import held_out_sessions, lock_held_out
    from rplat.schema import new_id

    done = _gen(rig, count=2, steps=GEN_STEPS)
    demo = rig.rev.episode_ids[0]
    held = lock_held_out(
        rig.ds,
        workspace_id=rig.ws,
        task_id=rig.task,
        member_id=new_id("mem"),
        fraction=1.0,
        candidates=[demo, *done.episode_ids],
    )
    assert held is not None and not set(held.episode_ids) & set(done.episode_ids)
    assert done.session_id not in held_out_sessions(rig.ds, rig.ws)
