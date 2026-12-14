"""The round 5 review's findings, each as a test: the use check reads fresh state with no cache (meta store
flags, any store object, writes a file stat misses), refusals bind from the next episode boundary with a record
of an episode that finished after one landed, and a view's episodes are pinned copies."""
import dataclasses
import io
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from dataset_helpers import EpSpec, World

from rplat.data.loader import training_view
from rplat.data.revision import REFUSAL_EVENT, RevisionRefused, lock_held_out
from rplat.schema import Episode, Event, HeldOutSet


def refusals(w, episode_id):
    return [e for e in w.ds.meta.find(Event) if e.type == REFUSAL_EVENT and e.data.get("episode_id") == episode_id]


# ---- 1: flags on a derived episode in the meta store, through this or another store object


@pytest.mark.parametrize("other_store", [False, True])
@pytest.mark.parametrize("flag", ["invalid", "test_only", "forced_handoff"])
def test_a_meta_store_flag_on_a_derived_episode_binds_the_next_read(tmp_path, flag, other_store):
    w = World(tmp_path)
    w.add([EpSpec()])
    rev = w.revise([{"step": "trim_idle"}]).revision
    view = training_view(w.ds, rev)
    ep = next(e for e in view.episodes if w.ds.episode(e.id).derived_from)
    assert view.episode_frames(ep.id)
    meta = w.ds.meta.reopen() if other_store else w.ds.meta
    meta.update(Episode, ep.id, validity_flags=(flag,))
    with pytest.raises(RevisionRefused, match=f"flagged {flag} now"):
        view.episode_frames(ep.id)


def test_a_meta_store_flag_on_a_captured_episode_binds_the_next_read(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    rev = w.revise([]).revision  # revise mirrors captured episodes into the meta store
    view = training_view(w.ds, rev)
    assert view.episode_frames(ids[0])
    w.ds.meta.reopen().update(Episode, ids[0], validity_flags=("invalid",))
    with pytest.raises(RevisionRefused, match="flagged invalid now"):
        view.episode_frames(ids[0])


def test_a_held_out_set_put_through_another_store_binds_the_next_read(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec(), EpSpec()])
    rev = w.revise([]).revision
    view = training_view(w.ds, rev)
    assert view.episode_frames(ids[0])
    w.ds.meta.reopen().put(HeldOutSet(workspace_id=w.ws, name="direct", task_id=w.task, episode_ids=(ids[1],),
                                      locked_by=w.member))
    with pytest.raises(RevisionRefused, match="held out now"):
        view.episode_frames(ids[0])


def test_a_held_out_set_stays_write_once(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    h = HeldOutSet(workspace_id=w.ws, name="direct", task_id=w.task, episode_ids=tuple(ids), locked_by=w.member)
    w.ds.meta.put(h)
    with pytest.raises(TypeError, match="write-once"):
        w.ds.meta.update(HeldOutSet, h.id, episode_ids=())


# ---- 4: an in-place label write that leaves size (and, simulated, every stat field) unchanged


@pytest.mark.parametrize("same_tick", [False, True])
def test_an_in_place_label_write_a_stat_cannot_see_binds_the_next_read(tmp_path, monkeypatch, same_tick):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    w.index.add_label(ids[0], "validity_flag", "recovered")
    p = w.index._path("label")

    def encode(table):
        out = io.BytesIO()
        pq.write_table(table, out, compression="NONE")
        return out.getvalue()

    table = pq.read_table(p)
    clean = encode(table)
    rows = table.to_pylist()
    rows[0]["value"] = "test_only"
    bad = encode(type(table).from_pylist(rows, schema=table.schema))
    assert len(clean) == len(bad)
    p.write_bytes(clean)
    view = training_view(w.ds, w.revise([]).revision)
    assert view.episode_frames(ids[0])
    if same_tick:
        st, real = p.stat(), Path.stat
        monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: st if self == p else real(self, *a, **kw))
    with p.open("r+b") as f:
        f.write(bad)
    assert "test_only" in w.index.episodes()[0].validity_flags
    with pytest.raises(RevisionRefused, match="flagged test_only now"):
        view.episode_frames(ids[0])


# ---- 2: a paused iterator: the episode being read finishes, the refusal binds from the next episode, recorded


@pytest.mark.parametrize("change", ["flag", "lock"])
def test_a_refusal_mid_episode_binds_from_the_next_episode_and_is_recorded(tmp_path, change):
    w = World(tmp_path)
    ids = w.add([EpSpec(), EpSpec()])  # one session, two episodes
    rev = w.revise([]).revision
    view = training_view(w.ds, rev)
    whole = {e.id: view.episode_frames(e.id) for e in view.episodes}
    first_id = view.episodes[0].id
    it = view.frames()
    first = next(it)
    assert first.episode_id == first_id
    if change == "flag":
        w.index.add_label(first_id, "validity_flag", "invalid")
    else:
        lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=[ids[0]])
    rest = []
    try:
        for f in it:
            if f.episode_id != first_id:
                break  # the first episode is done; its record is written when its read ends
            rest.append(f)
        else:
            raise AssertionError("the iterator ended without reaching the next episode")
        assert change == "flag", "the lock holds the whole session out: the second episode must be refused"
    except RevisionRefused as e:
        assert change == "lock" and "held out now" in str(e)
    assert [first, *rest] == whole[first_id]  # the started episode finished its frames
    recs = refusals(w, first_id)
    assert len(recs) == 1 and "binds from the next episode" in recs[0].data["read"]
    assert ("flagged invalid now" if change == "flag" else "held out now") in recs[0].data["reason"]


def test_a_flag_on_one_episode_mid_read_leaves_the_next_clean_episode_readable(tmp_path):
    w = World(tmp_path)
    w.add([EpSpec(), EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    first_id, second_id = view.episodes[0].id, view.episodes[1].id
    it = view.frames()
    next(it)
    w.index.add_label(first_id, "validity_flag", "invalid")
    got = list(it)
    assert {f.episode_id for f in got} == {first_id, second_id}
    assert len(refusals(w, first_id)) == 1 and not refusals(w, second_id)
    with pytest.raises(RevisionRefused, match="flagged invalid now"):
        view.episode_frames(first_id)


def test_no_record_when_nothing_landed_during_a_read(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    assert list(view.frames())
    assert not refusals(w, ids[0])


# ---- 3: pinned episodes are copies


def test_mutating_the_records_a_view_was_built_from_changes_nothing(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec(), EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    before = {i: view.episode_frames(i) for i in ids}
    for i in ids:
        ep = w.ds.episode(i)  # the very record the view was built from (the cached captured one)
        ep.end_time_ns = 2**62
        ep.start_time_ns = 0
        ep.arms = ("different_arm",)
    assert w.ds.episode(ids[0]).end_time_ns == 2**62
    assert {i: view.episode_frames(i) for i in ids} == before
    assert list(view.frames()) == [f for i in [e.id for e in view.episodes] for f in before[i]]


def test_a_caller_record_cannot_widen_or_rearm_the_pinned_episode(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec(), EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    ep = w.ds.episode(ids[0])
    pinned = view.episode_frames(ep)
    end = ep.end_time_ns
    ep.end_time_ns = 2**62
    widened = view.episode_frames(ep)
    assert widened == pinned and not any(f.time_ns > end for f in widened)
    ep.arms = ("different_arm",)
    assert view.episode_frames(ep) == pinned


def test_the_pinned_episodes_cannot_be_changed(tmp_path):
    w = World(tmp_path)
    w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.episodes[0].end_time_ns = 2**62
    assert isinstance(view.episodes[0].arms, tuple)
