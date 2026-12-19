"""Every field of every record that feeds a training view is either in the revision digest or provably cannot change
the frames or values training sees (PR 27 round 2: ``arms`` was left out, integer mix weights hashed before the
schema made them floats).

Two halves. A spy records every attribute the view reads (``TrainingView``, ``FrameSource``, ``compute`` and the raw
byte check) and each must be in ``VIEW_FIELDS`` (or be a raw file location, which is never trusted). Then every field
of ``Episode``, ``Session``, ``DatasetRevision``, ``Split`` and ``Derivation`` is mutated: a field the digest covers
fails ``verify_revision``; any other field leaves the frames and the stats exactly as they were. The mutation tables
are keyed by the schema's own field lists, so a field added to a record fails here until it is classified."""

from datetime import timedelta

import pytest
from dataset_helpers import EpSpec, World

from rplat.data.loader import TrainingView
from rplat.data.revision import (
    LINEAGE_FIELDS,
    RAW_LOCATION_FIELDS,
    VIEW_FIELDS,
    RevisionRefused,
    check_revision,
    train_episode_ids,
    verify_revision,
)
from rplat.data.stats import compute
from rplat.schema import DatasetRevision, Derivation, Episode, HeldOutSet, Session, Split, new_id
from rplat.schema.data import PolicyLoad, Rights
from rplat.schema.examples import example_action_spec

STEPS = [
    {"step": "trim_idle"},
    {"step": "mix", "params": {"weights": {"sim": 1}}},
    {"step": "split", "params": {"eval_fraction": 0.5, "seed": 0}},
]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = World(tmp_path_factory.mktemp("digest"))
    for _ in range(2):
        w.add([EpSpec(task_id=w.task), EpSpec(task_id=w.task)])
    w.done = w.revise(STEPS)
    w.rev = w.done.revision
    check_revision(w.ds, w.rev)
    assert w.rev.episodes_in("train") and w.rev.episodes_in("eval")
    w.base = view_of(w.ds, w.rev)
    assert w.base[0] and w.base[1]["names"]
    return w


def view_of(ds, rev):
    """Everything a trainer gets from ``rev``: the frames, and the stats over them."""
    view = TrainingView(ds, rev, [ds.episode(i) for i in train_episode_ids(rev)])
    return list(view.frames()), compute(view.source, view.episodes)


def covered(kind):
    return set(VIEW_FIELDS.get(kind, ())) | set(LINEAGE_FIELDS.get(kind, ()))


def swap(monkeypatch, ds, name, key, record):
    """``ds.<name>(key)`` returns ``record`` from now on; every other key reads as before."""
    real = getattr(ds, name)
    monkeypatch.setattr(ds, name, lambda k: record if k == key else real(k))


def assert_digest_or_same_frames(w, rev, covered_here: bool, **kw):
    if covered_here:
        with pytest.raises(RevisionRefused, match="digest"):
            verify_revision(w.ds, rev, **kw)
    else:
        verify_revision(w.ds, rev, **kw)
        assert view_of(w.ds, rev) == w.base


# ---------------------------------------------------------------- what the view reads


class Spy:
    def __init__(self, obj, seen):
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_seen", seen)

    def __getattr__(self, name):
        self._seen.add(name)
        return getattr(self._obj, name)


def test_the_view_reads_only_fields_the_digest_covers(world, monkeypatch):
    w = world
    seen = {"Episode": set(), "Session": set(), "DatasetRevision": set(), "meta": set()}
    monkeypatch.setattr(w.ds, "paths", {})  # find files by their recorded location, so that is read too
    monkeypatch.setattr(w.ds, "raw_dir", w.home)
    monkeypatch.setattr(w.ds, "_hashed", {})
    real_session, real_get = w.ds.session, w.ds.meta.get
    monkeypatch.setattr(w.ds, "session", lambda sid: Spy(real_session(sid), seen["Session"]))
    rev = Spy(w.rev, seen["DatasetRevision"])
    eps = [Spy(w.ds.episode(i), seen["Episode"]) for i in train_episode_ids(rev)]

    def get(cls, i):
        seen["meta"].add(cls.__name__)
        return real_get(cls, i)

    monkeypatch.setattr(w.ds.meta, "get", get)
    view = TrainingView(w.ds, rev, eps)
    frames = list(view.frames())
    assert len(view) == len(frames) and compute(view.source, eps) == w.base[1]
    for sid in {e.session_id for e in eps}:
        assert w.ds.raw_problem(sid) is None
    assert frames == w.base[0]

    assert {"session_id", "start_time_ns", "end_time_ns", "arms", "source"} <= seen["Episode"]  # the spy works
    assert seen["Episode"] <= set(VIEW_FIELDS["Episode"]), seen["Episode"] - set(VIEW_FIELDS["Episode"])
    assert seen["Session"] <= set(VIEW_FIELDS["Session"]) | set(RAW_LOCATION_FIELDS)
    assert "raw_sha256" in seen["Session"]
    # episodes_in is the method that reads splits; workspace_id (digest covered, as lineage) only finds the
    # held-out sets the view checks again before each read, it never picks frames
    assert seen["DatasetRevision"] <= set(VIEW_FIELDS["DatasetRevision"]) | {"episodes_in", "workspace_id"}
    assert "workspace_id" in LINEAGE_FIELDS["DatasetRevision"]
    assert seen["meta"] <= {"Episode", "Session"}  # never a derivation, a held-out set or another revision


# ---------------------------------------------------------------- Episode


def episode_mutations(w, e):
    other = next(w.ds.episode(i) for i in w.rev.episodes_in("eval"))
    tp, ck = new_id("tp"), new_id("ck")
    return {
        "id": {"id": new_id("ep")},
        "workspace_id": {"workspace_id": new_id("ws")},
        "created_at": {"created_at": e.created_at + timedelta(days=1)},
        "session_id": {"session_id": other.session_id},
        "station_id": {"station_id": new_id("sta")},
        "index": {"index": e.index + 1},
        "task_id": {"task_id": new_id("task")},
        "task_version": {"task_version": 7},
        "trial_plan_id": {"trial_plan_id": tp, "checkpoint_id": ck},
        "trial_index": {"trial_plan_id": tp, "checkpoint_id": ck, "trial_index": 2},
        "checkpoint_id": {"checkpoint_id": ck},
        "planner_config_id": {"planner_config_id": new_id("plc")},
        "source": {"source": "real"},
        "initial_condition": {"initial_condition": {"seed": 12345, "sku": "cube"}},
        "start_time_ns": {"start_time_ns": e.start_time_ns + 1},
        "end_time_ns": {"end_time_ns": e.end_time_ns - 1},
        "end_reason": {"end_reason": "aborted"},
        "arms": {"arms": ("other_arm",)},
        "num_frames": {"num_frames": e.num_frames + 1},
        "outcome": {"outcome": "success"},
        "judge_id": {"judge_id": new_id("jdg")},
        "failure_label": {"failure_label": "dropped_ball"},
        "labels": {"labels": ("hard",)},
        "validity_flags": {"validity_flags": ("needs_review",)},
        "rights": {"rights": Rights(owner="someone", license="cc-by-4.0")},
        "allowed_exports": {"allowed_exports": ("lerobot_v3",)},
        "derived_from": {"derived_from": other.id},
        "data_key": {"data_key": "cache/frames.npz"},
    }


@pytest.mark.parametrize("field", sorted(Episode.model_fields))
def test_every_episode_field_is_in_the_digest_or_cannot_change_frames(world, monkeypatch, field):
    target = world.rev.episodes_in("train")[0]
    e = world.ds.episode(target)
    changed = Episode.model_validate({**e.model_dump(), **episode_mutations(world, e)[field]})
    assert getattr(changed, field) != getattr(e, field)
    swap(monkeypatch, world.ds, "episode", target, changed)
    assert_digest_or_same_frames(world, world.rev, field in covered("Episode"))


# ---------------------------------------------------------------- Session


def session_mutations(s):
    spec = example_action_spec()
    load = PolicyLoad(
        checkpoint_id=new_id("ck"),
        norm_stats_id=None,
        action_spec=spec,
        action_spec_sha256=spec.sha256(),
        log_time_ns=1,
    )
    return {
        "id": {"id": new_id("ses")},
        "workspace_id": {"workspace_id": new_id("ws")},
        "created_at": {"created_at": s.created_at + timedelta(days=1)},
        "station_id": {"station_id": new_id("sta")},
        "snapshot_id": {"snapshot_id": new_id("snap")},
        "snapshot_digest": {"snapshot_digest": "a" * 64},
        "mode": {"mode": "teleop" if s.mode != "teleop" else "sim"},
        "operator_id": {"operator_id": new_id("mem")},
        "format_version": {"format_version": "99"},
        "rplat_version": {"rplat_version": "9.9.9"},
        "planner_adapter": {"planner_adapter": "rule"},
        "planner_version": {"planner_version": "2"},
        "tool_server_version": {"tool_server_version": "3"},
        "policy_loads": {"policy_loads": (load,)},
        "started_at_ns": {"started_at_ns": (s.started_at_ns or 0) + 1},
        "ended_at_ns": {"ended_at_ns": (s.ended_at_ns or 0) + 1},
        "clock_correction_ns": {"clock_correction_ns": s.clock_correction_ns + 5},
        "sealed": {"sealed": not s.sealed},
        "recovery_derivation_id": {"recovery_derivation_id": new_id("drv")},
        "raw_log_key": None,  # a location: see below
        "recovered_log_key": None,
        "raw_sha256": {"raw_sha256": "0" * 64},
    }


@pytest.mark.parametrize("field", sorted(Session.model_fields))
def test_every_session_field_is_in_the_digest_or_cannot_change_frames(world, monkeypatch, field):
    sid = world.ds.episode(world.rev.episodes_in("train")[0]).session_id
    s = world.ds.session(sid)
    update = session_mutations(s)[field]
    if field in RAW_LOCATION_FIELDS:  # never trusted: only finds a file whose bytes must hash to raw_sha256
        assert update is None
        other = world.ds.episode(world.rev.episodes_in("eval")[0]).session_id
        own = world.ds.paths[sid]
        copy = world.home / f"moved-{sid}.mcap"  # the same bytes somewhere else
        copy.write_bytes(own.read_bytes())
        monkeypatch.setattr(world.ds, "paths", {k: v for k, v in world.ds.paths.items() if k != sid})
        for path, ok in ((world.ds.paths[other], False), (copy, True)):
            moved = Session.model_validate({**s.model_dump(), field: str(path.resolve())})
            swap(monkeypatch, world.ds, "session", sid, moved)
            assert world.ds.session_path(sid) == path.resolve()
            if ok:
                check_revision(world.ds, world.rev)
                assert view_of(world.ds, world.rev) == world.base
            else:
                with pytest.raises(RevisionRefused, match="not the one the index recorded"):
                    check_revision(world.ds, world.rev)
                with pytest.raises(RevisionRefused):
                    from rplat.data.loader import training_view

                    training_view(world.ds, world.rev)
        return
    changed = Session.model_validate({**s.model_dump(), **update})
    swap(monkeypatch, world.ds, "session", sid, changed)
    assert_digest_or_same_frames(world, world.rev, field in VIEW_FIELDS["Session"])


# ---------------------------------------------------------------- DatasetRevision and Split


def revision_mutations(w, rev):
    extra = next(i for i in w.ds.captured() if i not in rev.episode_ids)
    base = w.done.revisions[0]
    held = HeldOutSet(workspace_id=rev.workspace_id, name="empty", task_id=rev.task_id, locked_by=w.member)
    train, ev = (next(s for s in rev.splits if s.role == r) for r in ("train", "eval"))
    return {
        "id": {"id": new_id("ds")},
        "workspace_id": {"workspace_id": new_id("ws")},
        "created_at": {"created_at": rev.created_at + timedelta(days=1)},
        "name": {"name": "renamed"},
        "task_id": {"task_id": new_id("task")},
        "task_version": {"task_version": 3},
        "parent_id": {"parent_id": base.id},  # covered through the parent's digest
        "derivation_id": {"derivation_id": base.derivation_id},  # covered through the derivation's content
        "episode_ids": {"episode_ids": (*rev.episode_ids, extra)},
        "splits": {
            "splits": (
                Split(name="train", role="train", episode_ids=ev.episode_ids),
                Split(name="eval", role="eval", episode_ids=train.episode_ids),
            )
        },
        "mix": {"mix": {"sim": 2.0}},
        "held_out_set_id": ({"held_out_set_id": held.id}, held),  # covered through the set's episodes
        "digest": {"digest": "0" * 64},
    }


BY_CONTENT = {"parent_id", "derivation_id", "held_out_set_id", "digest"}


@pytest.mark.parametrize("field", sorted(DatasetRevision.model_fields))
def test_every_revision_field_is_in_the_digest_or_cannot_change_frames(world, monkeypatch, field):
    rev = world.rev
    update = revision_mutations(world, rev)[field]
    if isinstance(update, tuple):
        update, held = update
        real = world.ds.meta.get
        monkeypatch.setattr(world.ds.meta, "get", lambda cls, i: held if i == held.id else real(cls, i))
    changed = DatasetRevision.model_validate({**rev.model_dump(), **update})
    assert getattr(changed, field) != getattr(rev, field)
    assert_digest_or_same_frames(world, changed, field in covered("DatasetRevision") | BY_CONTENT)


@pytest.mark.parametrize("field", sorted(Split.model_fields))
def test_every_split_field_is_in_the_digest(world, field):
    rev = world.rev
    train = next(s for s in rev.splits if s.role == "train")
    update = {
        "name": {"name": "fit"},
        "role": {"role": "eval"},
        "episode_ids": {"episode_ids": train.episode_ids[:-1]},
    }[field]
    splits = tuple(Split.model_validate({**s.model_dump(), **update}) if s is train else s for s in rev.splits)
    changed = DatasetRevision.model_validate({**rev.model_dump(), "splits": splits})
    assert_digest_or_same_frames(world, changed, True)


# ---------------------------------------------------------------- Derivation


DERIVATION_COVERED = {"operation", "params", "source_digests"}


@pytest.mark.parametrize("field", sorted(Derivation.model_fields))
def test_every_derivation_field_is_in_the_digest_or_cannot_change_frames(world, field):
    d = world.platform.meta.get(Derivation, world.rev.derivation_id)
    params = d.model_dump(mode="json")["params"]
    update = {
        "id": {"id": new_id("drv")},
        "workspace_id": {"workspace_id": new_id("ws")},
        "created_at": {"created_at": d.created_at + timedelta(days=1)},
        "operation": {"operation": "other"},
        "params": {"params": {**params, "params": {"eval_fraction": 0.25}}},
        "source_ids": {"source_ids": (new_id("ds"),)},
        "source_digests": {"source_digests": {k: "0" * 64 for k in d.source_digests}},
        "output_id": {"output_id": new_id("ds")},
        "rplat_version": {"rplat_version": "0.0.0-other"},
    }[field]
    changed = Derivation.model_validate({**d.model_dump(), **update})
    # the view never reads a derivation (see the spy above), so an uncovered field cannot change frames
    assert_digest_or_same_frames(world, world.rev, field in DERIVATION_COVERED, derivation=changed)


def test_the_digest_field_lists_name_real_fields():
    """A typo in ``VIEW_FIELDS`` or ``LINEAGE_FIELDS`` would cover nothing; each name is a field of its record."""
    for kind, cls in (("Episode", Episode), ("Session", Session), ("DatasetRevision", DatasetRevision)):
        assert covered(kind) <= set(cls.model_fields), covered(kind) - set(cls.model_fields)
    assert set(RAW_LOCATION_FIELDS) <= set(Session.model_fields)
