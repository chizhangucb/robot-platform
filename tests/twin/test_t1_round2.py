"""T1 round 2: generated is any stored marker, every reader of an episode's source uses that one test, v2
per-episode markers count on a local and a hub import, and quarantine never overwrites (PR 96 review, H1 to H4)."""

import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from test_b10 import _gen, rig  # noqa: F401  fixture for this module
from test_t1_generated_data import _add_demos

from rplat.adapters.data_source._lerobot_fixture import write_dataset
from rplat.adapters.data_source.lerobot_import import FetchRefused, ImportRefused, LeRobotImport, fetch_dataset
from rplat.adapters.data_source.sim_generator import GEN_STEPS
from rplat.data import generate_journal as gj
from rplat.data.derive import RevisionRecipe, revise
from rplat.data.index import Index
from rplat.data.loader import training_view
from rplat.data.revision import (
    RevisionRefused,
    add_episodes,
    check_revision,
    generated_reason,
    lineage,
    lock_held_out,
    make_derivation,
    new_revision,
    record_revision,
    render_lineage,
)
from rplat.data.session import SessionReader
from rplat.schema import Derivation, Split as SplitRecord, new_id
from rplat.twin.generate import GenerateRefused, real_demo_actions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from export_helpers import admin_of  # noqa: E402
from test_lerobot_fetch import Hub  # noqa: E402

# ---------------------------------------------------------------- H1: generated when any stored marker says so


def _second(rig):  # noqa: F811
    """A second real session, its first episode mirrored into the meta store."""
    sid = _add_demos(rig, "second", (5, 6), GEN_STEPS)
    ep = rig.ds.index.episodes(sid)[0]
    rig.ds.mirror([ep])
    return ep


def test_an_episode_the_meta_store_says_is_generated_never_scores_whatever_the_index_says(rig):  # noqa: F811
    ep = _second(rig)
    rig.platform.meta.put(ep.model_copy(update={"source": "generated"}))
    assert rig.ds.index.episode(ep.id).source == "real"
    assert "has source generated, as the meta store holds it" in generated_reason(rig.ds, ep.id)
    with pytest.raises(RevisionRefused, match=f"episode {ep.id} is in the eval split, but it is generated data"):
        add_episodes(rig.ds, rig.rev, [ep.id], split="eval", role="eval")
    # a revision stored straight into the meta store (as an older build could): the check refuses it too
    rid = new_id("ds")
    drv = make_derivation(
        workspace_id=rig.ws,
        operation="add_episodes",
        params={"episode_ids": [ep.id]},
        source_ids=[rig.rev.id],
        source_digests={rig.rev.id: rig.rev.digest},
        output_id=rid,
    )
    rev = record_revision(
        rig.ds,
        new_revision(
            rig.ds,
            revision_id=rid,
            workspace_id=rig.ws,
            name="old",
            task_id=rig.task,
            task_version=None,
            episode_ids=[*rig.rev.episode_ids, ep.id],
            mix={"real": 1.0},
            splits=[
                SplitRecord(name="train", role="train", episode_ids=rig.rev.episode_ids),
                SplitRecord(name="eval", role="eval", episode_ids=(ep.id,)),
            ],
            parent_id=rig.rev.id,
            derivation=drv,
        ),
        drv,
    )
    with pytest.raises(RevisionRefused, match="generated data trains, never scores"):
        check_revision(rig.ds, rev)
    with pytest.raises(ValueError, match=f"episode {ep.id} is generated data, which never scores"):
        lock_held_out(rig.ds, workspace_id=rig.ws, task_id=rig.task, member_id=new_id("mem"), episode_ids=[ep.id])


def test_stored_copies_that_disagree_on_the_source_count_as_generated(rig):  # noqa: F811
    ep = _second(rig)
    rig.platform.meta.put(ep.model_copy(update={"source": "sim"}))
    why = generated_reason(rig.ds, ep.id)
    assert "disagree on its source (index real, meta store sim)" in why
    with pytest.raises(ValueError, match="is generated data, which never scores"):
        lock_held_out(rig.ds, workspace_id=rig.ws, task_id=rig.task, member_id=new_id("mem"), episode_ids=[ep.id])


def test_mirroring_the_index_copy_never_erases_a_generated_marker(rig):  # noqa: F811
    from rplat.schema import Episode

    ep = _second(rig)
    rig.platform.meta.put(ep.model_copy(update={"source": "generated"}))
    rig.ds.mirror([rig.ds.index.episode(ep.id)])  # what add_episodes, lock_held_out and revise do
    assert rig.platform.meta.get(Episode, ep.id).source == "generated"
    assert generated_reason(rig.ds, ep.id)


# ---------------------------------------------------------------- H2: every reader of the source uses that test


def _made_by_twin_generate(rig, sid):  # noqa: F811
    rig.platform.meta.put(
        Derivation(workspace_id=rig.ws, operation="twin_generate", params={}, source_ids=(sid,), output_id=sid)
    )


def test_a_session_made_by_twin_generate_trains_and_exports_as_generated(rig, tmp_path):  # noqa: F811
    from rplat.data.export import export_revision

    sid = rig.ds.episode(rig.rev.episode_ids[0]).session_id
    member = admin_of(rig.platform.meta, rig.ws)
    recipe = RevisionRecipe.from_dict(
        {
            "name": "nomix",
            "task": rig.task,
            "sessions": [sid],
            "steps": [{"step": "split", "params": {"eval_fraction": 0}}],
        }
    )
    for eid in rig.rev.episode_ids:
        rig.ds.index.add_label(eid, "license", "internal", member_id=member, meta=rig.platform.meta)
    rig.ds.refresh()
    revise(rig.ds, recipe)  # the copies the demo revision holds were written before the licence: rewrite them (R2)
    for eid in rig.rev.episode_ids:
        rig.ds.index.add_label(eid, "allowed_export", "lerobot", member_id=member, meta=rig.platform.meta)
    rig.ds.refresh()
    nomix = revise(rig.ds, recipe).revision
    _made_by_twin_generate(rig, sid)
    # the demo revision weighs real only: its episodes are generated now, so it is refused, never read as real
    with pytest.raises(RevisionRefused, match="has source generated, which the mix has no weight for"):
        training_view(rig.ds, rig.rev)
    view = training_view(rig.ds, nomix)
    assert [e.source for e in view.episodes] == ["generated"] * len(nomix.episode_ids)
    with pytest.raises(GenerateRefused, match=r"no real demos in the training view \(sources present: generated\)"):
        real_demo_actions(view)
    out = tmp_path / "export"
    export_revision(rig.ds, nomix, "lerobot", out, fps=50)
    assert json.loads((out / "meta" / "info.json").read_text())["source"] == "generated"
    manifest = json.loads((out / "rplat_export.json").read_text())
    assert {e["episode_source"] for e in manifest["episodes"]} == {"generated"}
    table = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pydict()
    assert set(table["episode_source"]) == {"generated"}
    with pytest.raises(ImportRefused, match="generated data is never imported as real or sim"):
        LeRobotImport(out, source="real", units="radians")
    info = lineage(rig.ds, nomix.id)
    assert "made by twin_generate" in info["sessions"][0]["generated"]
    assert "generated data, trains only: session" in render_lineage(info)


def test_revise_steps_see_a_session_made_by_twin_generate_as_generated(rig):  # noqa: F811
    sid = rig.ds.episode(rig.rev.episode_ids[0]).session_id
    _made_by_twin_generate(rig, sid)
    with pytest.raises(RevisionRefused, match="source generated, wanted real"):
        revise(
            rig.ds,
            RevisionRecipe.from_dict(
                {
                    "name": "curated",
                    "task": rig.task,
                    "sessions": [sid],
                    "steps": [{"step": "curate", "params": {"sources": ["real"]}}],
                }
            ),
        )
    out = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "mixed",
                "task": rig.task,
                "sessions": [sid],
                "steps": [{"step": "mix", "params": {"weights": {"real": 1.0, "generated": 0.5}}}],
            }
        ),
    ).revision
    assert out.mix == {"generated": 0.5}


# ---------------------------------------------------------------- H3: v2 per-episode markers, local and hub


def _v2(tmp_path, name, lines):
    root = write_dataset(tmp_path / name, layout="v2", episodes=1, source=None)
    (root / "meta" / "episodes.jsonl").write_text(lines)
    return root


def _hub(root, tmp_path, name):
    files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    return fetch_dataset(f"org/{name}", tmp_path / "download", client=Hub(files).client())


@pytest.mark.parametrize(
    "row", [{"episode_source": "generated"}, {"provenance": "sim:twin:tw_test:scene:abc:generator:def"}]
)
def test_a_v2_episodes_jsonl_marker_refuses_a_local_and_a_hub_import(tmp_path, row):
    root = _v2(tmp_path, "v2", json.dumps({"episode_index": 0, **row}) + "\n")
    with pytest.raises(ImportRefused, match="meta/episodes.jsonl .*generated data is never imported as real or sim"):
        LeRobotImport(root, source="real", units="radians")
    got = _hub(root, tmp_path, "v2-generated")
    assert "meta/episodes.jsonl" in got.files and "meta/episodes.jsonl" not in got.skipped
    with pytest.raises(ImportRefused, match="meta/episodes.jsonl .*generated data is never imported as real or sim"):
        LeRobotImport(got.root, source="real", units="radians")


def test_a_v2_episodes_jsonl_that_agrees_imports_and_is_hashed(tmp_path):
    root = _v2(tmp_path, "v2", json.dumps({"episode_index": 0, "episode_source": "real"}) + "\n")
    src = LeRobotImport(root, source="real", units="radians")
    assert src.source == "real" and "meta/episodes.jsonl" in src.file_hashes
    with pytest.raises(ImportRefused, match="meta/episodes.jsonl episode_source says 'real' but source='sim'"):
        LeRobotImport(root, source="sim", units="radians")


def test_an_unreadable_or_unsupported_per_episode_file_refuses(tmp_path):
    root = _v2(tmp_path, "bad", "{not json\n")
    with pytest.raises(ImportRefused, match="meta/episodes.jsonl cannot be read as JSON lines"):
        LeRobotImport(root, source="real", units="radians")
    root = _v2(tmp_path, "gap", json.dumps({"episode_index": 0, "episode_source": ""}) + "\n")
    with pytest.raises(ImportRefused, match="names no episode source for some episodes"):
        LeRobotImport(root, source="real", units="radians")
    root = _v2(tmp_path, "other", json.dumps({"episode_index": 0}) + "\n")
    odd = root / "meta" / "episodes" / "chunk-000" / "file-000.jsonl"
    odd.parent.mkdir(parents=True)
    odd.write_text(json.dumps({"episode_index": 0, "episode_source": "generated"}) + "\n")
    with pytest.raises(
        ImportRefused, match="meta/episodes/chunk-000/file-000.jsonl: a per-episode file the import cannot read"
    ):
        LeRobotImport(root, source="real", units="radians")
    got = _hub(root, tmp_path, "other")  # fetched, so the import sees it and refuses, never skipped
    assert "meta/episodes/chunk-000/file-000.jsonl" in got.files
    with pytest.raises(ImportRefused, match="a per-episode file the import cannot read"):
        LeRobotImport(got.root, source="real", units="radians")
    odd.unlink()
    (root / "meta" / "episodes.json").write_text("[]")
    with pytest.raises(ImportRefused, match="meta/episodes.json: a per-episode file the import cannot read"):
        LeRobotImport(root, source="real", units="radians")


def test_a_hub_per_episode_file_a_fetch_would_not_take_refuses_the_fetch(tmp_path):
    root = _v2(tmp_path, "odd-name", json.dumps({"episode_index": 0}) + "\n")
    files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    files["meta/episodes/chunk 000/file 000.parquet"] = b"x"
    with pytest.raises(FetchRefused, match="may say where episodes came from"):
        fetch_dataset("org/odd-name", tmp_path / "download", client=Hub(files).client())


# ---------------------------------------------------------------- H4: quarantine never overwrites


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _publishing_run(rig, root):  # noqa: F811
    """A generated file the index never listed, and a run journal that says publishing under a fresh index: the
    run may have published to a lost index, so recovery quarantines its file."""
    done = _gen(rig, count=1, steps=GEN_STEPS)
    source = Path(done.path)
    index = Index(root / "new-index")
    draft = root / "staging" / "absent.mcap"
    run = gj.Run(
        gj.marker_of(source)["run_id"],
        gj.PUBLISHING,
        done.session_id,
        str(draft.resolve()),
        str(source.resolve()),
        done.derivation_id,
        publishing_ns=1,
    )
    assert gj._ours(index, run, source) is None
    gj.write_run(index.root, run)
    return index, run, source, draft.parent / gj.QUARANTINE / run.run_id


def test_quarantine_never_overwrites_a_capture_at_its_destination(rig, tmp_path):  # noqa: F811
    index, run, source, dest = _publishing_run(rig, tmp_path)
    dest.mkdir(parents=True)
    taken = dest / source.name
    (rig.home / "real.mcap").rename(taken)  # a restored real capture already where recovery would put the file
    (dest / "journal.json").write_bytes(b"someone else's notes")
    before, held = _sha(taken), SessionReader(taken).meta.session_id
    gen_sha = _sha(source)
    lines = []
    assert gj.finish(index, None, run, lines)
    assert _sha(taken) == before and SessionReader(taken).meta.session_id == held
    assert (dest / "journal.json").read_bytes() == b"someone else's notes"
    moved = dest / f"{source.stem}.1{source.suffix}"
    assert not source.exists() and _sha(moved) == gen_sha
    assert json.loads((dest / "journal.1.json").read_bytes())["run_id"] == run.run_id
    assert any(f"{taken} was taken, so {source} went to {moved}" in line for line in lines), lines


def test_quarantine_takes_a_fresh_folder_when_its_name_holds_a_file(rig, tmp_path):  # noqa: F811
    index, run, source, dest = _publishing_run(rig, tmp_path)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"a file, not ours")
    lines = []
    assert gj.finish(index, None, run, lines)
    assert dest.read_bytes() == b"a file, not ours"
    fresh = dest.with_name(f"{run.run_id}.1")
    assert (fresh / source.name).is_file() and (fresh / "journal.json").is_file() and not source.exists()
