"""Exports are derived views of one revision digest, refused where an episode's allowed exports say no."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from dataset_helpers import EpSpec, World
from export_helpers import allow, decide_license, grant_export, pattern_specs, revision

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
    for rel in (
        "meta/tasks.parquet",
        "meta/stats.json",
        "meta/episodes/chunk-000/file-000.parquet",
        "data/chunk-000/file-000.parquet",
        "meta/rplat_frames.parquet",
        "rplat_export.json",
    ):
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
    assert flags == [f.takeover_phase == "correcting" for f in frames]
    assert [ds[i]["control_source"] for i in range(len(ds))] == [f.control_source for f in frames]


def test_the_intervention_flag_survives_every_export(world, tmp_path):
    rev, _ = revision(world, pattern_specs(2))
    want = [f.takeover_phase == "correcting" for f in view_frames(world, rev)]
    assert True in want and False in want
    export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    got = read_parquet(tmp_path / "a/data/chunk-000/file-000.parquet")["intervention"]
    assert got == want
    export_revision(world.ds, rev, "gr00t", tmp_path / "b")
    got = [
        x
        for k in range(2)
        for x in read_parquet(tmp_path / f"b/data/chunk-000/episode_{k:06d}.parquet")["intervention"]
    ]
    assert got == want
    export_revision(world.ds, rev, "rlds", tmp_path / "c")
    got = [x for k in range(2) for x in read_parquet(tmp_path / f"c/steps/episode_{k:06d}.parquet")["is_intervention"]]
    assert got == want
    side = read_parquet(tmp_path / "a/meta/rplat_frames.parquet")  # the phase side table keeps the rest
    assert set(side["takeover_phase"]) == {"autonomous", "correcting"}
    assert set(side["control_source"]) == {"policy", "human"}


def test_values_are_the_views_frames(world, tmp_path):
    rev, _ = revision(world, pattern_specs(2))
    export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    d = read_parquet(tmp_path / "a/data/chunk-000/file-000.parquet")
    frames = view_frames(world, rev)
    np.testing.assert_allclose(np.array(d["action"]), np.array([f.applied for f in frames]), atol=1e-6)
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
    np.testing.assert_allclose(
        np.array([a for r in rows for a in r["action"]]), np.array([f.applied for f in frames]), atol=1e-6
    )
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
    assert m["export_id"] == done.export_id and m["action"] == "applied"
    assert m["applied_action_spec"]["arms"]["follower"] == {
        "space": "joint_position",
        "names": ["shoulder_pan", "elbow_flex", "gripper"],
    }
    assert len(m["allowed_exports_decision"]) == 2 and all(d["allowed"] for d in m["allowed_exports_decision"])
    assert all("lerobot" in c["allowed_exports"]["index"] for d in m["allowed_exports_decision"] for c in d["chain"])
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
    assert (
        len(e.value.reasons) == 1
        and ids[2] in e.value.reasons[0]
        and "does not allow a lerobot export" in e.value.reasons[0]
    )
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
    for i in ids:  # the licence is decided before deriving, the grant after (R2: a grant reads the copies first)
        decide_license(world.index, world.platform.meta, i, "internal")
    rev = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision  # nothing allowed yet
    for i in ids:
        grant_export(world.index, world.platform.meta, i, "lerobot")
    world.ds.refresh()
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


@pytest.mark.parametrize("fmt", ["lerobot", "gr00t", "rlds"])
@pytest.mark.parametrize("missing", [None, "", "   ", "Unknown"])
def test_a_missing_or_blank_license_is_not_exportable(world, tmp_path, fmt, missing):
    from rplat.schema import Episode

    rev, ids = revision(world, pattern_specs(1))
    meta = world.platform.meta
    meta.update(Episode, ids[0], rights=meta.get(Episode, ids[0]).rights.model_copy(update={"license": missing}))
    with pytest.raises(ExportRefused, match="rights are unknown") as e:
        export_revision(world.ds, rev, fmt, tmp_path / "out")
    assert ids[0] in e.value.reasons[0] and not (tmp_path / "out").exists()


def test_a_license_that_was_never_decided_is_not_exportable(world, tmp_path):
    ids = world.add(pattern_specs(1), name="s0")
    allow(world, ids, license=None)  # allowed to export, license never set
    rev = world.revise([{"step": "curate"}]).revision
    with pytest.raises(ExportRefused, match=r"license is None"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")


@pytest.mark.parametrize("fmt", ["lerobot", "gr00t", "rlds"])
def test_the_meta_store_can_take_an_export_back_when_the_index_allows_it(world, tmp_path, fmt):
    from rplat.schema import Episode

    rev, ids = revision(world, pattern_specs(1))
    assert fmt in world.ds.episode(ids[0]).allowed_exports  # the index still says yes
    world.platform.meta.put(world.platform.meta.get(Episode, ids[0]).model_copy(update={"allowed_exports": ()}))
    with pytest.raises(ExportRefused, match="does not allow a .* export in the meta"):
        export_revision(world.ds, rev, fmt, tmp_path / "out")


def test_a_license_decided_in_the_index_counts(world, tmp_path):
    rev, ids = revision(world, pattern_specs(1))
    assert world.ds.episode(ids[0]).rights.license == "internal"
    export_revision(world.ds, rev, "lerobot", tmp_path / "out")


@pytest.mark.parametrize("flag", ["test_only", "forced_handoff"])
def test_test_only_and_forced_handoff_episodes_are_refused(world, tmp_path, flag):
    rev, ids = revision(world, pattern_specs(2))
    world.index.add_label(ids[1], "validity_flag", flag)
    with pytest.raises(ExportRefused, match=flag):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x")


def test_a_held_out_episode_is_refused(world, tmp_path):
    rev, ids = revision(world, pattern_specs(2))
    lock_held_out(
        world.ds, workspace_id=rev.workspace_id, task_id=world.task, member_id=world.member, episode_ids=[ids[0]]
    )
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


# ---------------------------------------------------------------- the action is the applied action


def test_the_exported_action_is_the_applied_action_not_the_commanded_one(world, tmp_path):
    """System 0 clamps: the helper recordings command applied plus 0.01, so the two differ on every step."""
    rev, _ = revision(world, pattern_specs(2))
    frames = view_frames(world, rev)
    assert all(f.applied is not None and not np.allclose(f.applied, f.action) for f in frames)
    for fmt, path, col in (
        ("lerobot", "a/data/chunk-000/file-000.parquet", None),
        ("gr00t", "b/data/chunk-000/episode_{k:06d}.parquet", None),
        ("rlds", "c/steps/episode_{k:06d}.parquet", None),
    ):
        export_revision(world.ds, rev, fmt, tmp_path / path.split("/")[0])
        files = [path] if fmt == "lerobot" else [path.format(k=k) for k in range(2)]
        got = np.array([a for f in files for a in read_parquet(tmp_path / f)["action"]])
        np.testing.assert_allclose(got, np.array([f.applied for f in frames]), atol=1e-6)
        assert not np.allclose(got, np.array([f.action for f in frames]), atol=1e-3)
    side = read_parquet(tmp_path / "a/meta/rplat_frames.parquet")  # what was commanded is kept beside it
    np.testing.assert_allclose(np.array(side["commanded"]), np.array([f.action for f in frames]), atol=1e-6)


def test_a_step_with_no_applied_action_refuses_its_episode_and_the_job(world, tmp_path):
    ids = world.add([*pattern_specs(1), EpSpec(lead=4, move=20, trail=4, skip_applied=(7,))], name="s0")
    allow(world, ids)
    rev = world.revise([{"step": "curate"}]).revision
    with pytest.raises(ExportRefused, match="no applied action") as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert ids[1] in e.value.reasons[0] and "step" in e.value.reasons[0] and not (tmp_path / "out").exists()


def test_the_loader_gives_the_applied_action_through_the_checked_view(world):
    rev, _ = revision(world, pattern_specs(1))
    frames = view_frames(world, rev)
    assert frames and all(len(f.applied) == 3 for f in frames)
    assert np.allclose(np.array(frames[0].action) - np.array(frames[0].applied), 0.01)


# ---------------------------------------------------------------- time is never squashed


PAUSE = {i: "pause" for i in range(10, 15)}  # the view drops these five steps: a hole of six periods


def gap_world(world):
    ids = world.add(
        [EpSpec(lead=4, move=20, trail=4, phases=PAUSE, control={i: "policy" for i in range(10)}) for _ in range(2)],
        name="s0",
    )
    allow(world, ids)
    return world.revise([{"step": "curate"}]).revision, ids


def test_an_episode_with_a_gap_is_split_and_the_mapping_is_recorded(world, tmp_path):
    rev, ids = gap_world(world)
    frames = view_frames(world, rev)
    done = export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    assert done.episodes == 4 and done.source_episodes == 2 and done.frames == len(frames) == 2 * 23
    m = json.loads((tmp_path / "lr/rplat_export.json").read_text())
    assert [(e["episode_id"], e["segment"], e["frames"]) for e in m["episodes"]] == [
        (ids[0], 0, 10),
        (ids[0], 1, 13),
        (ids[1], 0, 10),
        (ids[1], 1, 13),
    ]
    assert len(m["gaps"]) == 2 and all(g["gap_ns"] > 1.5 * 1e9 / 30 for g in m["gaps"])
    d = read_parquet(tmp_path / "lr/data/chunk-000/file-000.parquet")
    assert d["frame_index"][:10] == list(range(10)) and d["frame_index"][10:12] == [0, 1]  # each piece restarts
    side = read_parquet(tmp_path / "lr/meta/rplat_frames.parquet")
    assert side["time_ns"] == [f.time_ns for f in frames]  # the real capture time of every frame is kept
    assert set(side["segment"]) == {0, 1}
    for i in range(len(d["timestamp"]) - 1):  # inside a piece, timestamp is frame_index / fps and real time agrees
        if d["episode_index"][i] == d["episode_index"][i + 1]:
            assert abs((side["time_ns"][i + 1] - side["time_ns"][i]) / 1e9 - 1 / 30) < 0.003


@pytest.mark.parametrize("fmt", ["gr00t", "rlds"])
def test_gr00t_and_rlds_keep_the_real_capture_times(world, tmp_path, fmt):
    rev, ids = gap_world(world)
    frames = view_frames(world, rev)
    export_revision(world.ds, rev, fmt, tmp_path / "x")
    pat = "data/chunk-000/episode_{k:06d}.parquet" if fmt == "gr00t" else "steps/episode_{k:06d}.parquet"
    rows = [read_parquet(tmp_path / "x" / pat.format(k=k)) for k in range(4)]
    assert [t for r in rows for t in r["capture_time_ns"]] == [f.time_ns for f in frames]
    if fmt == "gr00t":
        first = rows[0]
        assert first["timestamp"][0] == 0.0 and abs(first["timestamp"][1] - 0.033) < 1e-4  # real, not 1/30


def test_a_wrong_rate_is_refused_whatever_the_gaps(world, tmp_path):
    rev, _ = gap_world(world)
    with pytest.raises(ExportRefused, match="not resampled"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "x", fps=60)
    assert not (tmp_path / "x").exists()


def test_timestamps_that_drift_from_the_rate_inside_a_piece_are_refused(world):
    from rplat.data.export import base

    n = 30
    t = np.cumsum(np.full(n, 33_000_000 * 1.4, dtype=np.int64))  # every step 1.4 periods: under the gap limit
    e = base.EpisodeData(
        "ep_x",
        "ses_x",
        "t",
        t,
        np.zeros((n, 1), np.float32),
        np.zeros((n, 1), np.float32),
        np.zeros((n, 1), np.float32),
        np.zeros((n, 1), bool),
        np.empty((n, 1), object),
        np.empty((n, 1), object),
        np.zeros((n, 1), np.int64),
    )
    with pytest.raises(ExportRefused, match="drift"):
        base.split_at_gaps(e, 30, [])


# ---------------------------------------------------------------- the intervention flag


def test_a_pure_teleop_demonstration_is_not_an_intervention(world, tmp_path):
    ids = world.add([EpSpec(lead=4, move=20, trail=4)], name="s0")  # a person drove every step, no takeover
    allow(world, ids)
    rev = world.revise([{"step": "curate"}]).revision
    assert {f.control_source for f in view_frames(world, rev)} == {"human"}
    export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    d = read_parquet(tmp_path / "a/data/chunk-000/file-000.parquet")
    assert not any(d["intervention"]) and set(d["control_source"]) == {"human"}


# ---------------------------------------------------------------- the record, the rollback, the sweep


def test_the_event_exists_before_the_export_is_visible(world, tmp_path, monkeypatch):
    rev, _ = revision(world, pattern_specs(1))
    seen = []
    real = os.replace

    def watch(src, dst):
        seen.append([e for e in world.platform.meta.find(Event, type="dataset_exported")])
        return real(src, dst)

    monkeypatch.setattr(os, "replace", watch)
    export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    assert len(seen) == 1 and len(seen[0]) == 1


def test_an_export_that_cannot_become_visible_is_rolled_back_and_its_event_cancelled(world, tmp_path, monkeypatch):
    rev, _ = revision(world, pattern_specs(1))

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    assert not (tmp_path / "lr").exists() and not list(tmp_path.glob(".lr.partial-*"))
    assert not exported_log(world) and len(world.platform.meta.find(Event, type="dataset_export_cancelled")) == 1


def test_a_stale_partial_directory_is_swept_at_the_next_export_and_a_live_one_is_not(world, tmp_path):
    import subprocess

    rev, _ = revision(world, pattern_specs(1))
    dead = subprocess.Popen(["true"])
    dead.wait()
    stale = tmp_path / f".old.partial-{dead.pid}-1"
    mine = tmp_path / f".busy.partial-{os.getpid()}-1"  # a process that is alive: left alone
    for p in (stale, mine):
        p.mkdir()
        (p / "x").write_text("x")
    export_revision(world.ds, rev, "lerobot", tmp_path / "lr")
    assert not stale.exists() and mine.exists()


def test_the_dash_rule_covers_the_retention_file():
    dash = chr(0x2014)
    assert dash not in (SRC.parent / "retention.py").read_text()
