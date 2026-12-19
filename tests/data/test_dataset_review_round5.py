"""The round 4 review's findings, each as a test: a view serves only its own train episodes inside their pinned
windows, a refusal made at use binds every later read, and a recipe can name a crashed file."""

import os

import pytest
from dataset_helpers import EpSpec, World, record_session
from test_dataset_review_round4 import rewrite_actions

from rplat.data.derive import revise
from rplat.data.index import Index
from rplat.data.loader import training_view
from rplat.data.revision import RevisionRefused, lock_held_out, train_episode_ids
from rplat.data.session import SessionWriter


@pytest.fixture
def two(tmp_path):
    """Three sessions: two clean episodes in one, an invalid sibling with them, and a second clean session."""
    w = World(tmp_path)
    w.ids = w.add([EpSpec(), EpSpec(), EpSpec()])
    w.index.add_label(w.ids[2], "validity_flag", "invalid")
    w.other = w.add([EpSpec()])
    w.rev = w.revise([{"step": "curate"}]).revision
    return w


# ---- P1: episode_frames served any episode, with any window


def test_an_excluded_invalid_sibling_is_never_served(two):
    w = two
    view = training_view(w.ds, w.rev)
    bad = w.ds.episode(w.ids[2])
    assert bad.id not in w.rev.episode_ids
    with pytest.raises(RevisionRefused, match="not a train episode of revision"):
        view.episode_frames(bad)
    with pytest.raises(RevisionRefused, match="not a train episode of revision"):
        view.episode_frames(bad.id)


def test_an_eval_episode_is_never_served_by_the_training_view(tmp_path):
    w = World(tmp_path)
    w.add([EpSpec()])
    w.add([EpSpec()])
    rev = w.revise([{"step": "split", "params": {"eval_fraction": 0.5}}]).revision
    ev = rev.episodes_in("eval")
    assert ev
    view = training_view(w.ds, rev)
    with pytest.raises(RevisionRefused, match="not a train episode"):
        view.episode_frames(ev[0])


def test_a_wider_window_passed_in_is_ignored_the_pinned_one_is_used(two):
    w = two
    view = training_view(w.ds, w.rev)
    eid = sorted(train_episode_ids(w.rev))[0]
    pinned = view.episode_frames(eid)
    ep = w.ds.episode(eid)
    wide = ep.model_copy(update={"start_time_ns": 0, "end_time_ns": 2**62, "arms": ()})
    assert pinned and view.episode_frames(wide) == pinned
    assert all(ep.start_time_ns <= f.time_ns <= ep.end_time_ns for f in pinned)


# ---- P1: a view built before a lock or a flag kept serving


def test_a_lock_after_the_view_was_built_binds_the_first_read(two):
    w = two
    view = training_view(w.ds, w.rev)
    lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=[w.ids[0]])
    with pytest.raises(RevisionRefused, match="held out now"):
        list(view.frames())
    with pytest.raises(RevisionRefused, match="held out now"):
        view.episode_frames(w.ids[1])  # the whole session is held out
    with pytest.raises(RevisionRefused, match="held out now"):
        len(view)


def test_a_flag_after_the_view_was_built_binds_the_first_read(two):
    w = two
    view = training_view(w.ds, w.rev)
    w.index.add_label(w.ids[0], "validity_flag", "test_only")
    with pytest.raises(RevisionRefused, match="flagged test_only now"):
        view.episode_frames(w.ids[0])
    assert view.episode_frames(w.other[0])  # another clean episode still reads


def test_a_cached_verdict_never_outlives_a_flag_or_a_lock(two):
    w = two
    view = training_view(w.ds, w.rev)
    assert view.episode_frames(w.ids[0])  # read once: the clean verdict is cached
    Index(w.index.root).add_label(w.ids[0], "validity_flag", "forced_handoff")  # another writer, same files
    with pytest.raises(RevisionRefused, match="flagged forced_handoff now"):
        view.episode_frames(w.ids[0])
    assert view.episode_frames(w.other[0])
    lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=[w.other[0]])
    with pytest.raises(RevisionRefused, match="held out now"):
        view.episode_frames(w.other[0])


def test_a_lock_in_the_middle_of_a_read_stops_it(two):
    w = two
    view = training_view(w.ds, w.rev)
    it = view.frames()
    first = next(it)
    later = [e for e in view.episodes if e.session_id != w.ds.episode(first.episode_id).session_id]
    assert later
    lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=[later[0].id])
    with pytest.raises(RevisionRefused, match="held out now"):
        list(it)


def test_a_derived_episode_is_refused_when_its_source_is_flagged_later(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec(), EpSpec()])
    w.add([EpSpec()])
    rev = w.revise([{"step": "trim_idle"}]).revision
    view = training_view(w.ds, rev)
    derived = [w.ds.episode(e.id) for e in view.episodes if w.ds.episode(e.id).derived_from is not None]
    assert derived
    root = derived[0].derived_from
    assert root in ids
    w.index.add_label(root, "validity_flag", "invalid")
    with pytest.raises(RevisionRefused, match=f"its source {root}"):
        view.episode_frames(derived[0])


# ---- P2: a recipe naming the crashed original was refused


def crash(tmp_path, monkeypatch):
    real = SessionWriter.close
    monkeypatch.setattr(SessionWriter, "close", SessionWriter.abandon)
    path, ids = record_session(tmp_path / "crash.mcap", [EpSpec()])
    monkeypatch.setattr(SessionWriter, "close", real)
    return path, ids


def test_a_recipe_naming_a_crashed_file_reads_its_recovered_copy(tmp_path, monkeypatch):
    path, ids = crash(tmp_path, monkeypatch)
    w = World(tmp_path / "world")
    result = revise(w.ds, w.recipe([], sessions=[str(path)]))
    assert result.revision.episode_ids == tuple(ids)
    sid = w.ds.episode(ids[0]).session_id
    assert w.ds.session_path(sid) == tmp_path / "crash.recovered.mcap"
    assert list(training_view(w.ds, result.revision).frames())


def test_a_recipe_naming_a_crashed_file_refuses_an_edited_copy(tmp_path, monkeypatch):
    path, ids = crash(tmp_path, monkeypatch)
    w = World(tmp_path / "world")
    rev = revise(w.ds, w.recipe([], sessions=[str(path)])).revision
    copy = tmp_path / "crash.recovered.mcap"
    rewrite_actions(copy, tmp_path / "changed.mcap")
    os.chmod(copy, 0o644)
    copy.write_bytes((tmp_path / "changed.mcap").read_bytes())
    with pytest.raises(RevisionRefused, match="recovered copy"):
        training_view(w.ds, rev)
