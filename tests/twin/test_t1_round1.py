"""T1 round 1: generated data never scores by any path, re-import reads every source marker, and recovery of a
generate run journal touches only the run's own files (PR 96 review, rules F1 to F3)."""

import hashlib
import json
import shutil
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_b10 import _gen, rig  # noqa: F401  fixture for this module
from test_t1_generated_data import _add_demos, _ep, _exported

from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport, fetch_dataset
from rplat.adapters.data_source.sim_generator import GEN_STEPS
from rplat.adapters.pipeline_step.split import Split
from rplat.data import generate_journal as gj
from rplat.data.derive import RevisionRecipe, revise
from rplat.data.loader import audit_view
from rplat.data.revision import (
    RevisionRefused,
    add_episodes,
    check_revision,
    make_derivation,
    new_revision,
    record_revision,
)
from rplat.schema import Derivation, Event, Split as SplitRecord, new_id

# ---------------------------------------------------------------- F1: generated data never scores, by any path


def _with_generated_in_eval(rig):  # noqa: F811
    """A revision stored straight into the meta store (as an older build could) with generated episodes in eval."""
    done = _gen(rig, count=2, steps=GEN_STEPS)
    eps = [*rig.rev.episode_ids, *done.episode_ids]
    rid = new_id("ds")
    drv = make_derivation(
        workspace_id=rig.ws,
        operation="add_episodes",
        params={"episode_ids": list(done.episode_ids)},
        source_ids=[rig.rev.id],
        source_digests={rig.rev.id: rig.rev.digest},
        output_id=rid,
    )
    rev = new_revision(
        rig.ds,
        revision_id=rid,
        workspace_id=rig.ws,
        name="old",
        task_id=rig.task,
        task_version=None,
        episode_ids=eps,
        mix={"real": 1.0, "generated": 1.0},
        splits=[
            SplitRecord(name="train", role="train", episode_ids=rig.rev.episode_ids),
            SplitRecord(name="eval", role="eval", episode_ids=done.episode_ids),
        ],
        parent_id=rig.rev.id,
        derivation=drv,
    )
    rig.ds.mirror(rig.ds.episode(e) for e in done.episode_ids)
    return done, record_revision(rig.ds, rev, drv)


def test_data_add_refuses_generated_episodes_in_eval_and_logs_it(rig):  # noqa: F811
    done = _gen(rig, count=2, steps=GEN_STEPS)
    with pytest.raises(RevisionRefused, match="is in the eval split, but it is generated data .*never scores"):
        add_episodes(rig.ds, rig.rev, list(done.episode_ids), split="eval", role="eval")
    logged = [e for e in rig.platform.meta.find(Event) if e.type == "dataset_refused"]
    assert logged and "generated data" in logged[-1].data["reason"]


def test_audit_and_check_refuse_a_stored_revision_with_generated_episodes_in_eval(rig):  # noqa: F811
    done, rev = _with_generated_in_eval(rig)
    with pytest.raises(
        RevisionRefused, match=f"episode {done.episode_ids[0]} is in the eval split, but it is generated data"
    ):
        check_revision(rig.ds, rev)
    rep = audit_view(rig.ds, rev)
    assert not rep.ok
    assert any("generated data trains, never scores" in f.message for f in rep.findings)


def test_a_session_made_by_twin_generate_is_generated_whatever_its_episodes_say(rig):  # noqa: F811
    from rplat.data.revision import generated_reason

    real = rig.ds.episode(rig.rev.episode_ids[0])
    assert generated_reason(rig.ds, real.id) is None
    rig.platform.meta.put(
        Derivation(
            workspace_id=rig.ws,
            operation="twin_generate",
            params={},
            source_ids=(real.session_id,),
            output_id=real.session_id,
        )
    )
    assert "made by twin_generate" in generated_reason(rig.ds, real.id)


def test_split_treats_a_session_the_runner_names_generated_as_generated():
    eps = [_ep(f"ep_r{i}", f"ses_r{i}", "real") for i in range(3)]
    out = Split().run(eps, {"eval_fraction": 1.0, "seed": 0, "generated_sessions": ["ses_r0"]})
    splits = {s["name"]: s["episode_ids"] for s in out.artifacts["splits"]}
    assert splits["train"] == ["ep_r0"] and sorted(splits["eval"]) == ["ep_r1", "ep_r2"]


def test_an_eval_fraction_that_would_leave_eval_empty_is_refused_by_name():
    gen = [_ep(f"ep_g{i}", "ses_gen", "generated") for i in range(3)]
    with pytest.raises(ValueError, match="eval_fraction 1 asks for an eval split, but no session can score"):
        Split().run(gen, {"eval_fraction": 1.0, "seed": 0})
    out = Split().run(gen, {"eval_fraction": 0.0, "seed": 0})  # asked for no eval: fine
    assert out.artifacts["eval"] == 0 and out.artifacts["train"] == 3


def test_revise_with_only_generated_sessions_refuses_eval_or_held_out_fraction_one(rig):  # noqa: F811
    done = _gen(rig, count=2, steps=GEN_STEPS)
    base = {"name": "gen", "task": rig.task, "sessions": [done.session_id]}
    with pytest.raises(ValueError, match="no session can score"):
        revise(
            rig.ds, RevisionRecipe.from_dict({**base, "steps": [{"step": "split", "params": {"eval_fraction": 1.0}}]})
        )
    with pytest.raises(
        RevisionRefused,
        match="held_out fraction 1 was asked, but every session this recipe could hold out is generated data",
    ):
        revise(
            rig.ds,
            RevisionRecipe.from_dict(
                {**base, "held_out": {"fraction": 1.0}, "steps": [{"step": "split", "params": {"eval_fraction": 0.0}}]}
            ),
            member_id=new_id("mem"),
        )
    # with a captured session beside it, fraction 1.0 holds the captured one out and it scores
    second = _add_demos(rig, "real2", (5, 6), GEN_STEPS)
    out = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                **base,
                "sessions": [second, done.session_id],
                "held_out": {"fraction": 1.0},
                "steps": [{"step": "split", "params": {"eval_fraction": 0.0}}],
            }
        ),
        member_id=new_id("mem"),
    )
    assert out.revision.episodes_in("eval") and not set(out.revision.episodes_in("eval")) & set(done.episode_ids)


# ---------------------------------------------------------------- F2: every source marker counts, local and hub


def _episodes_table(root):
    return root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"


def _edit_info(root, fn):
    p = root / "meta" / "info.json"
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def _edit_episodes(root, fn):
    p = _episodes_table(root)
    pq.write_table(fn(pq.read_table(p)), p)


def _drop_columns(*cols):
    return lambda t: t.drop_columns([c for c in cols if c in t.column_names])


def _forge(out, tmp_path, name, info=None, manifest="keep", episodes=None):
    d = tmp_path / name
    shutil.copytree(out, d)
    _edit_info(d, info or (lambda j: j.pop("source")))
    if manifest == "drop":
        (d / "rplat_export.json").unlink()
    elif manifest == "real":
        m = json.loads((d / "rplat_export.json").read_text())
        for e in m["episodes"]:
            e["episode_source"] = "real"
        (d / "rplat_export.json").write_text(json.dumps(m))
    if episodes is not None:
        _edit_episodes(d, episodes)
    return d


def test_every_generated_marker_refuses_an_import_as_real(rig, tmp_path):  # noqa: F811
    _done, out = _exported(rig, tmp_path)
    cases = {  # the live lane's forged copies, plus provenance as the only marker left
        "b_nosrc_noman": _forge(out, tmp_path, "b", manifest="drop"),
        "c_real": _forge(out, tmp_path, "c", info=lambda j: j.__setitem__("source", "real"), manifest="drop"),
        "d_man_real": _forge(out, tmp_path, "d", manifest="real"),
        "provenance_only": _forge(out, tmp_path, "p", manifest="drop", episodes=_drop_columns("episode_source")),
    }
    for name, root in cases.items():
        with pytest.raises(ImportRefused, match="generated data is never imported as real or sim"):
            LeRobotImport(root, source="real", units="radians")
    # with every marker stripped there is nothing left to read: the caller's word is all there is. E1 round 2: the
    # export's timing data (side table, recorded rates) is stripped too, since without its manifest it cannot be
    # verified and refuses the import by name
    bare = _forge(
        out, tmp_path, "h", manifest="drop", episodes=_drop_columns("episode_source", "provenance", "rplat_episode_id")
    )
    with pytest.raises(
        ImportRefused, match="rplat_export.json is missing or cannot be read, and the dataset carries rplat timing data"
    ):
        LeRobotImport(bare, source="real", units="radians")
    _edit_info(bare, lambda j: j.pop("recorded_rates_hz", None))
    _edit_episodes(bare, _drop_columns("recorded_hz"))
    (bare / "meta" / "rplat_frames.parquet").unlink()
    assert LeRobotImport(bare, source="real", units="radians").source == "real"


def test_markers_that_disagree_or_cannot_be_read_refuse_the_import(tmp_path):
    from rplat.adapters.data_source._lerobot_fixture import write_dataset

    root = write_dataset(tmp_path / "ds", episodes=2, frames=10, source="real")
    p = _episodes_table(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"episode_index": [0, 1], "episode_source": ["sim", "sim"]}), p)
    with pytest.raises(
        ImportRefused,
        match="source markers disagree: info.json says source 'real'; "
        "meta/episodes/chunk-000/file-000.parquet episode_source says 'sim'",
    ):
        LeRobotImport(root, units="radians")
    pq.write_table(pa.table({"episode_index": [0, 1], "episode_source": ["real", None]}), p)
    with pytest.raises(ImportRefused, match="column episode_source names no episode source for some episodes"):
        LeRobotImport(root, source="real", units="radians")
    p.write_bytes(b"not parquet")
    with pytest.raises(ImportRefused, match="file-000.parquet cannot be read as parquet"):
        LeRobotImport(root, source="real", units="radians")
    pq.write_table(pa.table({"episode_index": [0, 1], "episode_source": ["real", "real"]}), p)
    src = LeRobotImport(root, source="real", units="radians")
    assert src.source == "real" and "meta/episodes/chunk-000/file-000.parquet" in src.file_hashes


def test_a_hub_import_of_a_generated_export_reads_its_markers(rig, tmp_path):  # noqa: F811
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from test_lerobot_fetch import Hub

    _done, out = _exported(rig, tmp_path, count=1)
    _edit_info(out, lambda j: j.pop("source"))  # an export from before info.json said its source
    files = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    got = fetch_dataset("org/legacy-generated", tmp_path / "download", client=Hub(files).client())
    assert "rplat_export.json" in got.files and str(_episodes_table(out).relative_to(out)) in got.files
    with pytest.raises(ImportRefused, match="generated data is never imported as real or sim"):
        LeRobotImport(got.root, source="real", units="radians")


# ---------------------------------------------------------------- F3: recovery touches only the run's own files


RUN = "cd" * 16


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _forged_run(rig, target, state, *, derivation_id="drv_0000000000000000"):  # noqa: F811
    run = gj.Run(
        RUN,
        state,
        "ses_000000000000000x",
        str(target),
        str(rig.home / "sessions" / "nothing.mcap"),
        derivation_id,
        publishing_ns=None if state == gj.STAGED else 1,
    )
    gj.write_run(rig.ds.index.root, run)
    return run


@pytest.mark.parametrize("state", [gj.STAGED, gj.PUBLISHING])
@pytest.mark.parametrize("which", ["indexed", "copy"])
def test_a_forged_run_journal_never_deletes_or_moves_a_capture(rig, state, which):  # noqa: F811
    real = rig.home / "real.mcap"  # indexed (rig), the capture behind the demo revision
    target = real
    if which == "copy":  # an unindexed copy of a capture (a restored backup)
        target = rig.home / "sessions" / "restored-backup.mcap"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real, target)
    before = _sha(target)
    _forged_run(rig, target, state)
    lines = rig.ds.index.finish_generates(rig.platform.meta)
    assert target.is_file() and _sha(target) == before
    assert not (rig.home / "twin-generate-staging" / gj.QUARANTINE / RUN / target.name).exists()
    assert any(f"kept {target} in place, it is not the run's own" in line for line in lines), lines
    check_revision(rig.ds, rig.rev)  # the demo revision still reads its capture


def test_a_forged_run_journal_never_removes_a_derivation_it_did_not_make(rig):  # noqa: F811
    target = rig.home / "sessions" / "absent.mcap"
    _forged_run(rig, target, gj.STAGED, derivation_id=rig.rev.derivation_id)
    lines = rig.ds.index.finish_generates(rig.platform.meta)
    assert rig.platform.meta.try_get(Derivation, rig.rev.derivation_id) is not None
    assert any(f"kept derivation {rig.rev.derivation_id}" in line for line in lines), lines
    check_revision(rig.ds, rig.rev)


def test_a_file_with_the_runs_marker_is_kept_while_the_index_lists_it(rig):  # noqa: F811
    from pathlib import Path

    done = _gen(rig, count=1, steps=GEN_STEPS)
    path = Path(done.path)
    run = gj.Run(gj.marker_of(path)["run_id"], gj.STAGED, done.session_id, str(path), str(path), "drv_x")
    assert "the index lists its session" in gj._ours(rig.ds.index, run, path)
    # the same file under a key the index lists, for a session id the index does not: kept by key and by bytes
    rows = [{"session_id": "ses_other", "raw_log_key": str(path), "raw_sha256": None}]
    fake = SimpleNamespace(root=rig.ds.index.root, rows=lambda table: rows)
    assert "raw file of session ses_other" in gj._ours(fake, run, path)
    rows[0].update(raw_log_key="sessions/elsewhere.mcap", raw_sha256=_sha(path))
    assert "its bytes are the raw file of session ses_other" in gj._ours(fake, run, path)
    rows[0].update(raw_sha256="0" * 64)
    assert gj._ours(fake, run, path) is None  # the run's own, listed nowhere: recovery may remove it
