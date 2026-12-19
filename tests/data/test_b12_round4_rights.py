"""B12 round 4 (Codex review, coordinator rulings): training is a use like export, and an export never trusts a copied
licence. One check (``rplat.data.rights``) serves export, the training view, stats and the audit.

1. An episode whose licence is unknown, in conflict, or set by a row with no ``license_decided`` record serves no
   training frame (``training_view``, ``episode_frames``, ``len``), feeds no stats and shows in the audit.
2. A licence copied into the meta store (a revision mirrors the episode) needs a decision record naming it. With no
   index and no such record, the export is refused by name.
"""

import pytest
from dataset_helpers import World
from export_helpers import admin_of, pattern_specs, revision, side_door_grant, side_door_license
from import_helpers import write_dataset

from rplat.adapters.data_source.lerobot_import import LeRobotImport
from rplat.data.export import ExportRefused, export_decision, export_revision
from rplat.data.loader import TrainingView, audit_view, training_view
from rplat.data.revision import Datasets, RevisionRefused, train_episode_ids
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.data.stats import store_stats
from rplat.schema import Event, new_id

STATES = ["unknown", "conflict", "unrecorded"]


def imported_world(tmp_path, state):
    """Codex's probe: one imported episode, its licence unknown, in conflict, or set by a row with no record."""
    world = World(tmp_path / "world")
    kwargs = dict(episodes=1, video=False, license=None)
    if state == "conflict":
        kwargs.update(license="mit", info_license="apache-2.0")
    root = write_dataset(tmp_path / "source", **kwargs)
    src = LeRobotImport(root)
    world.ws = new_id("ws")
    target = Target(world.ws, new_id("sta"), new_id("snap"), "ab" * 32, world.home / "raw")
    written = write_sessions(src.episodes(10**6), target, src.provenance(), nominal_hz=src.fps)
    assert all(r.gate_passed for r in index_and_gate_all(written, world.index))
    for w in written:
        world.ds.paths[w.session_id] = w.path
    world.ds.refresh()
    ids = [ep.id for ep in world.index.episodes()]
    if state == "unrecorded":
        side_door_license(world.index, ids[0], "mit", member_id=admin_of(world.platform.meta, world.ws))
        for fmt in ("lerobot", "gr00t", "rlds"):  # a row past the checks: the checked grant refuses this licence
            side_door_grant(world.index, ids[0], fmt)
        world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision  # building a revision is not a use: the decision may follow
    return world, rev, ids[0]


@pytest.mark.parametrize("state", STATES)
def test_training_refuses_an_undecided_licence_at_every_read(tmp_path, state):
    world, rev, eid = imported_world(tmp_path, state)
    with pytest.raises(RevisionRefused, match="rights are unknown") as e:
        list(training_view(world.ds, rev).frames())
    assert eid in str(e.value) and "no training or export until" in str(e.value)
    view = TrainingView(world.ds, rev, [world.ds.episode(i) for i in train_episode_ids(rev)])  # no view check
    for read in (lambda: list(view.frames()), lambda: view.episode_frames(eid), lambda: len(view)):
        with pytest.raises(RevisionRefused, match="rights are unknown"):
            read()
    with pytest.raises(RevisionRefused, match="rights are unknown"):
        store_stats(world.ds, rev)
    rep = audit_view(world.ds, rev)
    assert any(f.check == "rights" and eid in f.message for f in rep.findings) and not rep.ok


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("fmt", ["lerobot", "gr00t", "rlds"])
def test_exports_refuse_an_undecided_licence(tmp_path, state, fmt):
    world, rev, eid = imported_world(tmp_path, state)
    d = export_decision(world.ds, eid, fmt)
    assert not d["allowed"] and "rights are unknown" in d["reason"], d
    with pytest.raises(ExportRefused):
        export_revision(world.ds, rev, fmt, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("fmt", ["lerobot", "gr00t", "rlds"])
def test_a_meta_only_export_cannot_use_a_copied_licence_with_no_decision(tmp_path, fmt):
    world = World(tmp_path / "world")
    rev, ids = revision(world, pattern_specs(1))
    side_door_license(world.index, ids[0], "apache-2.0", member_id=admin_of(world.platform.meta, world.ws))
    world.ds.refresh()
    assert not export_decision(world.ds, ids[0], fmt)["allowed"]
    rev = world.revise([{"step": "curate"}]).revision  # mirrors the episode, with the side door licence, into meta
    ds = Datasets.from_platform(world.platform)  # no index
    ds.paths = dict(world.ds.paths)
    d = export_decision(ds, ids[0], fmt)
    assert not d["allowed"] and "copied in the meta store has no decision behind it" in d["reason"], d
    with pytest.raises(ExportRefused, match="apache-2.0"):
        export_revision(ds, rev, fmt, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    with pytest.raises(RevisionRefused, match="no decision behind it"):  # nor does it train
        list(training_view(ds, rev).frames())


def test_a_meta_only_export_with_the_decision_recorded_still_works(tmp_path):
    world = World(tmp_path / "world")
    rev, ids = revision(world, pattern_specs(1))  # an Admin decided "internal" through add_label
    ds = Datasets.from_platform(world.platform)
    ds.paths = dict(world.ds.paths)
    assert export_decision(ds, ids[0], "lerobot")["allowed"]
    assert export_revision(ds, rev, "lerobot", tmp_path / "out").episodes == 1


def test_a_meta_only_copy_needs_the_latest_decision_and_a_tie_is_unclear(tmp_path):
    from rplat.data.index import license_decision_event

    world = World(tmp_path / "world")
    rev, ids = revision(world, pattern_specs(1))
    meta = world.platform.meta
    admin = admin_of(meta, world.ws)
    ds = Datasets.from_platform(world.platform)
    ds.paths = dict(world.ds.paths)
    (first,) = meta.find(Event, type="license_decided")
    t = first.data["time_ns"]
    meta.put(license_decision_event(world.ws, ids[0], "mit", admin, t + 1))  # a later decision: the copy is stale
    d = export_decision(ds, ids[0], "lerobot")
    assert not d["allowed"] and "latest recorded licence decision" in d["reason"]
    meta.put(license_decision_event(world.ws, ids[0], "internal", admin, t + 1))  # tied with it: unclear
    d = export_decision(ds, ids[0], "lerobot")
    assert not d["allowed"] and "tie at time" in d["reason"]


def test_a_forged_decision_record_at_another_id_is_not_a_decision(tmp_path):
    world = World(tmp_path / "world")
    rev, ids = revision(world, pattern_specs(1))
    meta = world.platform.meta
    side_door_license(world.index, ids[0], "apache-2.0", member_id=admin_of(meta, world.ws))
    world.ds.refresh()
    world.revise([{"step": "curate"}])
    meta.put(
        Event(
            workspace_id=world.ws,
            type="license_decided",
            episode_id=ids[0],  # a random id, right content
            data={
                "episode_id": ids[0],
                "license": "apache-2.0",
                "member_id": admin_of(meta, world.ws),
                "time_ns": 2**62,
            },
        )
    )
    ds = Datasets.from_platform(world.platform)
    ds.paths = dict(world.ds.paths)
    assert not export_decision(ds, ids[0], "lerobot")["allowed"]
