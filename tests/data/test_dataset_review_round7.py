"""The round 6 review's findings, each as a test: a refusal that lands during a read is recorded however the
read ends, whenever a frame was served, and ``len`` refuses a refused episode but records nothing (it serves no
frames)."""

import gc

import pytest
from dataset_helpers import EpSpec, World

from rplat.data.loader import training_view
from rplat.data.revision import REFUSAL_EVENT, RevisionRefused, lock_held_out
from rplat.schema import Episode, Event


def events(w, eid=None):
    return [
        e for e in w.ds.meta.find(Event) if e.type == REFUSAL_EVENT and (eid is None or e.data.get("episode_id") == eid)
    ]


# ---- 1: the record is made in a finally: exhaustion, close, collection, a consumer's exception


@pytest.mark.parametrize("close_after", ["first", "last"])
def test_closing_a_read_early_still_records_a_refusal_that_landed_during_it(tmp_path, close_after):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    count = len(view.episode_frames(ids[0]))
    it = view.frames()
    next(it)
    w.index.add_label(ids[0], "validity_flag", "invalid")
    if close_after == "last":
        for _ in range(count - 1):
            next(it)
    it.close()
    got = events(w, ids[0])
    assert len(got) == 1
    assert got[0].data["frames_served"] == (1 if close_after == "first" else count)
    assert "flagged invalid now" in got[0].data["reason"]


def test_a_read_dropped_and_collected_still_records(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    it = view.frames()
    next(it)
    lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=ids)
    del it
    gc.collect()
    assert len(events(w, ids[0])) == 1


def test_a_consumers_exception_mid_read_still_records(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    with pytest.raises(KeyboardInterrupt):
        for i, _ in enumerate(view.frames()):
            if i == 0:
                w.ds.meta.reopen().update(Episode, ids[0], validity_flags=("test_only",))
            if i == 2:
                raise KeyboardInterrupt
    got = events(w, ids[0])
    assert len(got) == 1 and got[0].data["frames_served"] == 3


def test_nothing_is_recorded_when_no_frame_was_served(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    it = view.frames()
    it.close()  # never started
    w.index.add_label(ids[0], "validity_flag", "invalid")
    it = view.frames()
    with pytest.raises(RevisionRefused):
        next(it)  # refused at the boundary: nothing served
    assert not events(w)


def test_closing_a_clean_read_records_nothing(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    it = view.frames()
    next(it)
    it.close()
    assert not events(w, ids[0])


# ---- 2: len serves no frames (ruling: no record), but refuses a refused episode before it counts


@pytest.mark.parametrize("change", ["flag", "lock"])
def test_len_counts_without_a_record_when_a_refusal_lands_during_the_count(tmp_path, monkeypatch, change):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    expected = len(view)
    real_tracks = view.source.tracks

    def tracks(session_id):
        out = real_tracks(session_id)  # the use check passed; the count has not been made yet
        if change == "flag":
            w.ds.meta.reopen().update(Episode, ids[0], validity_flags=("invalid",))
        else:
            lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=ids)
        return out

    monkeypatch.setattr(view.source, "tracks", tracks)
    assert len(view) == expected  # the count that started finishes; no frame was served
    assert not events(w)
    monkeypatch.setattr(view.source, "tracks", real_tracks)
    with pytest.raises(RevisionRefused, match="flagged invalid now" if change == "flag" else "held out now"):
        len(view)  # the next count refuses before it counts
    assert not events(w)


@pytest.mark.parametrize("flag", ["invalid", "test_only", "forced_handoff"])
def test_len_refuses_a_refused_episode_before_counting(tmp_path, monkeypatch, flag):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    view = training_view(w.ds, w.revise([]).revision)
    assert len(view)
    w.ds.meta.reopen().update(Episode, ids[0], validity_flags=(flag,))
    counted = []
    real_arrays = view.source.arrays
    monkeypatch.setattr(view.source, "arrays", lambda ep: counted.append(ep.id) or real_arrays(ep))
    with pytest.raises(RevisionRefused, match=f"flagged {flag} now"):
        len(view)
    assert counted == []
