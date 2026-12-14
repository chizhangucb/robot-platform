"""Exports are derived views of one revision digest, refused where an episode's allowed exports say no."""
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from dataset_helpers import World
from export_helpers import allow, pattern_specs, revision

from rplat.data import export as exp
from rplat.data.export import ExportRefused, export_revision
from rplat.data.loader import training_view
from rplat.data.revision import RevisionRefused, lock_held_out
from rplat.schema import Event

SRC = Path(__file__).resolve().parents[2] / "src" / "rplat" / "data" / "export"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def view_frames(world, rev):
    return list(training_view(world.ds, rev).frames())


def read_parquet(path):
    return pq.read_table(path).to_pydict()


# ---------------------------------------------------------------- lerobot


def test_lerobot_export_has_the_v3_layout_and_matches_the_view(world, tmp_path):
    rev, _ = revision(world, pattern_specs(3), sessions=2)
    out = tmp_path / "lr"
    done = export_revision(world.ds, rev, "lerobot", out)
    n = len(training_view(world.ds, rev))
    assert done.frames == n and done.episodes == 6
    info = json.loads((out / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["total_frames"] == n and info["total_episodes"] == 6
    assert info["fps"] == 30 and info["features"]["intervention"] == {"dtype": "bool", "shape": [1], "names": None}
    assert info["features"]["action"]["names"] == ["shoulder_pan", "elbow_flex", "gripper"]
    for rel in ("meta/tasks.parquet", "meta/stats.json", "meta/episodes/chunk-000/file-000.parquet",
                "data/chunk-000/file-000.parquet", "meta/rplat_frames.parquet", "rplat_export.json"):
        assert (out / rel).is_file(), rel
    data = read_parquet(out / "data/chunk-000/file-000.parquet")
    assert len(data["index"]) == n and data["index"] == list(range(n))
    eps = read_parquet(out / "meta/episodes/chunk-000/file-000.parquet")
    assert sum(eps["length"]) == n and eps["dataset_to_index"][-1] == n


def test_lerobot_export_loads_in_a_lerobot_dataset_reader(world, tmp_path):
    pytest.importorskip("lerobot", reason="needs the lerobot extra: uv sync --extra lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rev, _ = revision(world, pattern_specs(3), sessions=2)
    out = tmp_path / "lr"
    done = export_revision(world.ds, rev, "lerobot", out)
    ds = LeRobotDataset("rplat/export", root=out)
    assert ds.num_episodes == done.episodes and ds.num_frames == done.frames == len(training_view(world.ds, rev))
    assert len(ds) == done.frames
    item = ds[0]
    assert tuple(item["action"].shape) == (3,) and tuple(item["observation.state"].shape) == (3,)
    assert item["task"] == ds.meta.tasks.index[0]
    flags = [bool(ds[i]["intervention"].item()) for i in range(len(ds))]
    frames = view_frames(world, rev)
    assert flags == [f.control_source == "human" for f in frames]


def test_the_intervention_flag_survives_every_export(world, tmp_path):
    rev, _ = revision(world, pattern_specs(2))
    want = [f.control_source == "human" for f in view_frames(world, rev)]
    assert True in want and False in want
    export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    got = read_parquet(tmp_path / "a/data/chunk-000/file-000.parquet")["intervention"]
    assert got == want
    export_revision(world.ds, rev, "gr00t", tmp_path / "b")
    got = [x for k in range(2) for x in read_parquet(tmp_path / f"b/data/chunk-000/episode_{k:06d}.parquet")["intervention"]]
    assert got == want
    export_revision(world.ds, rev, "rlds", tmp_path / "c")
    got = [x for k in range(2) for x in read_parquet(tmp_path / f"c/steps/episode_{k:06d}.parquet")["is_intervention"]]
    assert got == want
    side = read_parquet(tmp_path / "a/meta/rplat_frames.parquet")  # the phase side table keeps the rest
    assert set(side["takeover_phase"]) == {"autonomous"} and set(side["control_source"]) == {"policy", "human"}


def test_values_are_the_views_frames(world, tmp_path):
    rev, _ = revision(world, pattern_specs(2))
    export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    d = read_parquet(tmp_path / "a/data/chunk-000/file-000.parquet")
    frames = view_frames(world, rev)
    np.testing.assert_allclose(np.array(d["action"]), np.array([f.action for f in frames]), atol=1e-6)
    np.testing.assert_allclose(np.array(d["observation.state"]), np.array([f.state for f in frames]), atol=1e-6)
    assert d["frame_index"][:3] == [0, 1, 2] and abs(d["timestamp"][1] - 1 / 30) < 1e-6


def test_gr00t_and_rlds_round_trip(world, tmp_path):
    rev, _ = revision(world, pattern_specs(2))
    frames = view_frames(world, rev)
    export_revision(world.ds, rev, "gr00t", tmp_path / "g")
    modality = json.loads((tmp_path / "g/meta/modality.json").read_text())
    assert modality["state"] == {"follower": {"start": 0, "end": 3}} and modality["action"]["follower"]["end"] == 3
    info = json.loads((tmp_path / "g/meta/info.json").read_text())
    assert info["total_frames"] == len(frames) and info["total_episodes"] == 2
    rows = [read_parquet(tmp_path / f"g/data/chunk-000/episode_{k:06d}.parquet") for k in range(2)]
    assert sum(len(r["index"]) for r in rows) == len(frames)
    np.testing.assert_allclose(np.array([a for r in rows for a in r["action"]]), np.array([f.action for f in frames]),
                               atol=1e-6)
    assert [r["next.done"][-1] for r in rows] == [True, True]
    export_revision(world.ds, rev, "rlds", tmp_path / "r")
    steps = [read_parquet(tmp_path / f"r/steps/episode_{k:06d}.parquet") for k in range(2)]
    assert [s["is_first"][0] for s in steps] == [True, True] and [s["is_last"][-1] for s in steps] == [True, True]
    assert sum(len(s["action"]) for s in steps) == len(frames)
    spec = json.loads((tmp_path / "r/rlds_features.json").read_text())
    assert [e["steps"] for e in spec["episodes"]] == [len(s["action"]) for s in steps]


# ---------------------------------------------------------------- derived view of one digest

def test_the_export_records_digest_version_and_the_allowed_decision(world, tmp_path):
    rev, _ = revision(world, pattern_specs(2))
    done = export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    m = json.loads((tmp_path / "lr/rplat_export.json").read_text())
    assert m["revision_digest"] == rev.digest and m["revision_id"] == rev.id
    assert m["exporter_version"] == exp.EXPORTER_VERSION and m["format"] == "lerobot"
    assert m["export_id"] == done.export_id and m["action_source"] == "commanded"
    assert len(m["allowed_exports_decision"]) == 2 and all(d["allowed"] for d in m["allowed_exports_decision"])
    assert all("lerobot" in c["allowed_exports"] for d in m["allowed_exports_decision"] for c in d["chain"])
    assert m["files"]["data/chunk-000/file-000.parquet"]
    ev = world.platform.meta.get(Event, done.export_id)
    assert ev.type == "dataset_exported" and ev.data["revision_digest"] == rev.digest
    assert ev.data["exporter_version"] == exp.EXPORTER_VERSION and set(ev.data["session_ids"]) <= set(m["sessions"])


def test_an_export_never_overwrites_and_leaves_no_partial_directory(world, tmp_path):
    rev, _ = revision(world, pattern_specs(1))
    out = tmp_path / "lr"
    export_revision(world.ds, rev, "lerobot", out)
    with pytest.raises(ExportRefused, match="never overwrites"):
        export_revision(world.ds, rev, "lerobot", out)
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


# ---------------------------------------------------------------- allowed exports: fail closed


def refused_log(world):
    return [e for e in world.platform.meta.find(Event, type="dataset_refused") if e.data.get("operation") == "export"]


def exported_log(world):
    return world.platform.meta.find(Event, type="dataset_exported")


def test_an_episode_that_does_not_allow_the_format_refuses_the_whole_job(world, tmp_path):
    ids = world.add(pattern_specs(3), name="s0")
    allow(world, ids[:2], ("lerobot",))  # the third has no allowed exports at all
    rev = world.revise([{"step": "curate"}]).revision
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    assert len(e.value.reasons) == 1 and ids[2] in e.value.reasons[0] and "does not allow a lerobot export" in e.value.reasons[0]
    assert not (tmp_path / "lr").exists() and not exported_log(world)
    log = refused_log(world)
    assert len(log) == 1 and log[0].data["format"] == "lerobot" and ids[2] in log[0].data["reason"]


def test_an_episode_that_allows_another_format_only_is_refused(world, tmp_path):
    ids = world.add(pattern_specs(2), name="s0")
    allow(world, ids, ("rlds",))
    rev = world.revise([{"step": "curate"}]).revision
    for fmt in ("lerobot", "gr00t"):
        with pytest.raises(ExportRefused, match="does not allow"):
            export_revision(world.ds, rev, fmt, tmp_path / fmt)
    export_revision(world.ds, rev, "rlds", tmp_path / "rlds")


def test_a_derived_episode_needs_every_link_to_allow_it(world, tmp_path):
    from rplat.schema import Episode

    ids = world.add(pattern_specs(2), name="s0")
    allow(world, ids, ("lerobot",))
    rev = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    assert not set(rev.episode_ids) & set(ids)  # the revision holds derived episodes
    export_revision(world.ds, rev, "lerobot", tmp_path / "ok")
    # narrow the stored (derived) episodes in the meta store: its source still allows it, the derived one no longer
    meta = world.platform.meta
    derived = [e for e in meta.find(Episode) if e.derived_from is not None]
    assert derived
    meta.update(Episode, derived[0].id, allowed_exports=())
    with pytest.raises(ExportRefused, match=derived[0].id):
        export_revision(world.ds, rev, "lerobot", tmp_path / "no")


def test_a_label_added_to_the_source_after_deriving_does_not_reach_the_derived_episode(world, tmp_path):
    ids = world.add(pattern_specs(2), name="s0")
    rev = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision  # nothing allowed yet
    allow(world, ids, ("lerobot",))
    with pytest.raises(ExportRefused, match="does not allow a lerobot export"):  # derive again after deciding
        export_revision(world.ds, rev, "lerobot", tmp_path / "x")


def test_unknown_rights_are_not_exportable(world, tmp_path):
    from rplat.schema import Episode

    rev, ids = revision(world, pattern_specs(2))
    meta = world.platform.meta
    ep = [e for e in meta.find(Episode) if e.id in rev.episode_ids][0]
    rights = ep.rights.model_copy(update={"license": "Unknown"})
    meta.update(Episode, ep.id, rights=rights)
    with pytest.raises(ExportRefused, match="rights are unknown"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "lr")


def test_a_rights_restriction_refuses_the_format_it_names(world, tmp_path):
    from rplat.schema import Episode

    rev, _ = revision(world, pattern_specs(2))
    meta = world.platform.meta
    ep = [e for e in meta.find(Episode) if e.id in rev.episode_ids][0]
    meta.update(Episode, ep.id, rights=ep.rights.model_copy(update={"restrictions": ("no_export:lerobot",)}))
    with pytest.raises(ExportRefused, match="no_export:lerobot"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    export_revision(world.ds, rev, "rlds", tmp_path / "rlds")  # only the named format
    meta.update(Episode, ep.id, rights=ep.rights.model_copy(update={"restrictions": ("no_export",)}))
    with pytest.raises(ExportRefused, match="no_export"):
        export_revision(world.ds, rev, "rlds", tmp_path / "rlds2")


def test_every_refused_episode_is_named(world, tmp_path):
    ids = world.add(pattern_specs(4), name="s0")
    allow(world, ids[:1], ("lerobot",))
    rev = world.revise([{"step": "curate"}]).revision
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    assert len(e.value.reasons) == 3 and all(any(i in r for r in e.value.reasons) for i in ids[1:])


def test_an_unknown_format_is_a_value_error(world, tmp_path):
    rev, _ = revision(world, pattern_specs(1))
    with pytest.raises(ValueError, match="unknown export format"):
        export_revision(world.ds, rev, "hdf5", tmp_path / "x")


# ---------------------------------------------------------------- whatever the training view refuses, an export refuses


def test_an_export_refuses_what_the_training_view_refuses(world, tmp_path):
    rev, ids = revision(world, pattern_specs(3))
    export_revision(world.ds, rev, "lerobot", tmp_path / "fine")
    world.index.add_label(ids[0], "validity_flag", "invalid")
    world.ds.refresh()
    with pytest.raises(RevisionRefused, match="invalid"):
        training_view(world.ds, rev)
    with pytest.raises(ExportRefused, match="invalid"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("flag", ["test_only", "forced_handoff"])
def test_test_only_and_forced_handoff_episodes_are_refused(world, tmp_path, flag):
    rev, ids = revision(world, pattern_specs(2))
    world.index.add_label(ids[1], "validity_flag", flag)
    with pytest.raises(ExportRefused, match=flag):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x")


def test_a_held_out_episode_is_refused(world, tmp_path):
    rev, ids = revision(world, pattern_specs(2))
    lock_held_out(world.ds, workspace_id=rev.workspace_id, task_id=world.task, member_id=world.member,
                  episode_ids=[ids[0]])
    with pytest.raises(ExportRefused, match="held-out"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_a_raw_file_whose_hash_does_not_match_is_refused(world, tmp_path):
    rev, ids = revision(world, pattern_specs(2))
    path = world.ds.session_path(world.ds.episode(ids[0]).session_id)
    path.chmod(0o644)
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(ExportRefused):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x")
    assert not (tmp_path / "x").exists() and not exported_log(world)


def test_a_gate_failed_recording_is_refused(world, tmp_path):
    from rplat.data import gate

    rev, ids = revision(world, pattern_specs(2))
    real = world.ds.gate_problem
    world.ds.gate_problem = lambda root: "frame_age (cam: stale)"  # what a failed A02 check looks like to the view
    try:
        with pytest.raises(ExportRefused, match="integrity gate"):
            export_revision(world.ds, rev, "lerobot", tmp_path / "x")
    finally:
        world.ds.gate_problem = real
    assert gate  # imported for the doc above


def test_a_refusal_that_lands_while_the_export_runs_voids_it(world, tmp_path, monkeypatch):
    from rplat.data.export import base

    rev, ids = revision(world, pattern_specs(3))
    real = base._episode_data
    calls = []

    def flag_after_first(view, ep, *a, **k):
        out = real(view, ep, *a, **k)
        calls.append(ep.id)
        if len(calls) == 1:
            world.index.add_label(ids[0], "validity_flag", "invalid")  # lands after the first episode was read
        return out

    monkeypatch.setattr(base, "_episode_data", flag_after_first)
    with pytest.raises(ExportRefused, match="invalid"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x")
    assert not (tmp_path / "x").exists() and not exported_log(world)


def test_rights_taken_away_while_the_export_runs_void_it(world, tmp_path, monkeypatch):
    from rplat.data.export import base
    from rplat.schema import Episode

    rev, ids = revision(world, pattern_specs(2))
    real = base._episode_data

    def restrict(view, ep, *a, **k):
        out = real(view, ep, *a, **k)
        e = world.platform.meta.find(Episode, id=ep.id)[0]
        world.platform.meta.update(Episode, e.id, rights=e.rights.model_copy(update={"restrictions": ("no_export",)}))
        return out

    monkeypatch.setattr(base, "_episode_data", restrict)
    with pytest.raises(ExportRefused, match="no_export"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_a_recording_at_another_rate_than_asked_is_refused_not_resampled(world, tmp_path):
    rev, _ = revision(world, pattern_specs(2))
    with pytest.raises(ExportRefused, match="not resampled"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x", fps=50)
    export_revision(world.ds, rev, "lerobot", tmp_path / "y", fps=30)


# ---------------------------------------------------------------- the rules that bind the source


def test_no_export_code_reads_around_the_checked_view():
    src = "\n".join(p.read_text() for p in SRC.glob("*.py"))
    assert "check=False" not in src
    assert not re.search(r"\b(read_tracks|cached_tracks|SessionReader|FrameSource\()", src)
    assert "training_view(ds, revision)" in src
    for name in ("lerobot", "tensorflow", "tfds", "rlds", "torch", "datasets", "pandas"):
        assert not re.search(rf"^\s*(import|from) {name}\b", src, re.M), name


def test_no_dash_characters_in_the_export_files():
    dash = chr(0x2014)
    for p in [*SRC.glob("*.py"), SRC.parent / "retention.py"]:
        assert dash not in p.read_text(), p
