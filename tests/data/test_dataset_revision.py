"""Revisions are write-once, hashed, checked before use, and walk back to raw sessions."""
import pytest
from dataset_helpers import EpSpec, World

from rplat import slots
from rplat.data.revision import (
    REFUSAL_EVENT,
    RevisionRefused,
    add_episodes,
    check_revision,
    lineage,
    lock_held_out,
    render_lineage,
    verify_revision,
)
from rplat.schema import DatasetRevision, Derivation, Event, HeldOutSet, new_id


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    w.sessions = [w.add([EpSpec() for _ in range(2)]) for _ in range(3)]  # the unit of separation is the session
    w.eps = [e for ses in w.sessions for e in ses]
    return w


def refusals(w):
    return [e for e in w.platform.meta.find(Event, type=REFUSAL_EVENT)]


def test_a_revision_cannot_be_changed(world):
    rev = world.revise([{"step": "curate"}]).revision
    with pytest.raises(Exception):
        rev.name = "other"
    with pytest.raises(TypeError, match="write-once"):
        rev.model_copy(update={"episode_ids": rev.episode_ids[:1]})
    altered = DatasetRevision.model_validate({**rev.model_dump(), "episode_ids": rev.episode_ids[:-1]})
    with pytest.raises(ValueError, match="write-once"):
        world.platform.meta.put(altered)
    stored = world.platform.meta.get(DatasetRevision, rev.id)
    assert stored == rev and stored.episode_ids == rev.episode_ids


def test_an_edited_revision_fails_its_digest_even_when_no_store_saw_it(world):
    rev = world.revise([{"step": "curate"}]).revision
    verify_revision(world.ds, rev)
    edited = DatasetRevision.model_validate({**rev.model_dump(), "episode_ids": rev.episode_ids[:-1]})
    with pytest.raises(RevisionRefused, match="digest"):
        verify_revision(world.ds, edited)
    with pytest.raises(RevisionRefused, match="digest"):
        check_revision(world.ds, edited)


def test_the_digest_covers_splits_and_mix(world):
    rev = world.revise([{"step": "mix", "params": {"weights": {"sim": 1.0}}},
                        {"step": "split", "params": {"eval_fraction": 0.3}}]).revision
    assert rev.mix == {"sim": 1.0} and rev.splits
    for change in ({"mix": {"sim": 2.0}}, {"splits": []}):
        with pytest.raises(RevisionRefused):
            verify_revision(world.ds, DatasetRevision.model_validate({**rev.model_dump(), **change}))


def test_every_step_is_one_revision_with_a_derivation_that_names_its_source_hash(world):
    done = world.revise([{"step": "trim_idle"}, {"step": "curate"}])
    meta = world.platform.meta
    assert len(done.revisions) == 3
    for parent, child in zip(done.revisions, done.revisions[1:]):
        d = meta.get(Derivation, child.derivation_id)
        assert child.parent_id == parent.id and d.source_ids == (parent.id,)
        assert d.source_digests == {parent.id: parent.digest} and d.operation in ("trim_idle", "curate")
    first = meta.get(Derivation, done.revisions[0].derivation_id)
    assert first.operation == "select" and all(h for h in first.source_digests.values())


def test_a_held_out_episode_cannot_be_added_and_the_refusal_is_logged(world):
    done = world.revise([{"step": "curate"}], held_out={"episodes": world.eps[:3]}, member=world.member)
    held = world.platform.meta.get(HeldOutSet, done.held_out_set_id).episode_ids
    assert held and not set(held) & set(done.revision.episode_ids)
    with pytest.raises(RevisionRefused, match="held-out"):
        add_episodes(world.ds, done.revision, [held[0]])
    (log,) = refusals(world)
    assert log.severity == "warn" and held[0] in log.data["episode_ids"] and "held-out" in log.data["reason"]
    assert world.platform.meta.get(DatasetRevision, done.revision.id) == done.revision  # untouched


def test_a_trim_of_a_held_out_episode_is_refused_too(world):
    done = world.revise([{"step": "curate"}], held_out={"episodes": world.eps[:3]}, member=world.member)
    held = world.platform.meta.get(HeldOutSet, done.held_out_set_id).episode_ids[0]
    files = {s.id: str(world.ds.session_path(s.id)) for s in world.index.sessions()}
    (trim,) = slots.create("pipeline_step", "trim_idle").run([world.ds.episode(held)], {"sessions": files}).derived
    world.platform.meta.put(trim)
    with pytest.raises(RevisionRefused, match="held-out"):
        add_episodes(world.ds, done.revision, [trim.id])
    assert len(refusals(world)) == 1


def test_a_later_held_out_lock_refuses_a_revision_made_before_it(world):
    rev = world.revise([{"step": "curate"}]).revision
    check_revision(world.ds, rev)
    lock_held_out(world.ds, workspace_id=rev.workspace_id, task_id=world.task, member_id=world.member,
                  episode_ids=[rev.episode_ids[0]])
    with pytest.raises(RevisionRefused, match="held-out"):
        check_revision(world.ds, rev)


def test_a_held_out_set_only_grows(world):
    ws = world.ds.episode(world.eps[0]).workspace_id
    a = lock_held_out(world.ds, workspace_id=ws, task_id=world.task, member_id=world.member, episode_ids=world.eps[:1])
    again = lock_held_out(world.ds, workspace_id=ws, task_id=world.task, member_id=world.member,
                          episode_ids=world.eps[1:2])  # same session: nothing new
    b = lock_held_out(world.ds, workspace_id=ws, task_id=world.task, member_id=world.member,
                      episode_ids=[world.sessions[1][0]])
    assert set(a.episode_ids) == set(world.sessions[0])  # the whole session is held out
    assert again.id == a.id and set(a.episode_ids) < set(b.episode_ids) and b.id != a.id


@pytest.mark.parametrize("flag", ["invalid", "test_only", "forced_handoff"])
def test_a_flag_set_after_the_revision_was_made_blocks_its_use(world, flag):
    rev = world.revise([{"step": "curate"}]).revision
    check_revision(world.ds, rev)
    world.index.add_label(rev.episode_ids[0], "validity_flag", flag)
    world.ds.refresh()
    with pytest.raises(RevisionRefused, match=flag):
        check_revision(world.ds, rev)


def test_a_flag_on_the_captured_episode_blocks_its_trim(world):
    rev = world.revise([{"step": "trim_idle"}]).revision
    root = world.ds.episode(rev.episode_ids[0]).derived_from
    world.index.add_label(root, "validity_flag", "test_only")
    world.ds.refresh()
    with pytest.raises(RevisionRefused, match="its source"):
        check_revision(world.ds, rev)


def test_flagged_episodes_are_left_out_when_the_revision_is_made(world):
    world.index.add_label(world.eps[0], "validity_flag", "forced_handoff")
    world.index.add_label(world.eps[1], "validity_flag", "test_only")
    world.ds.refresh()
    done = world.revise([{"step": "curate"}])
    assert world.eps[0] not in done.revision.episode_ids and "forced_handoff" in done.dropped[world.eps[0]]
    assert "test_only" in done.dropped[world.eps[1]]


def test_an_episode_for_another_task_is_left_out(world):
    other = world.add([EpSpec(task_id=new_id("task"))])
    done = world.revise([{"step": "curate"}])
    assert other[0] not in done.revision.episode_ids and "for task" in done.dropped[other[0]]


def test_a_revision_for_another_task_than_its_episodes_is_refused(world):
    rev = world.revise([{"step": "curate"}]).revision
    world.add([EpSpec(task_id=new_id("task"))])
    extra = world.ds.captured()
    tasked = next(e for e in extra.values() if e.task_id)
    with pytest.raises(RevisionRefused, match="for task"):
        add_episodes(world.ds, rev, [tasked.id])


def test_lineage_walks_back_to_the_raw_sessions_and_their_hashes(world):
    done = world.revise([{"step": "trim_idle"}, {"step": "curate"}, {"step": "split"}])
    info = lineage(world.ds, done.revision.id)
    assert [n["derivation"]["operation"] for n in info["chain"]] == ["split", "curate", "trim_idle", "select"]
    assert all(n["digest_ok"] and n["derivation"]["digests_ok"] for n in info["chain"])
    assert len(info["sessions"]) == 3
    ses = info["sessions"][0]
    assert all(x["raw_sha256"] and set(x["episodes"]) <= set(world.eps) for x in info["sessions"])
    text = render_lineage(info)
    assert ses["session_id"] in text and ses["raw_sha256"][:16] in text and "select" in text


def test_add_makes_a_new_revision_and_leaves_the_old_one(world):
    done = world.revise([{"step": "curate"}], sessions=[world.index.sessions()[0].id])
    rev = done.revision
    assert len(rev.episode_ids) == 2
    world.add([EpSpec()])
    new_ep = next(i for i in world.ds.captured() if i not in world.eps)
    new = add_episodes(world.ds, rev, [new_ep])
    assert new.parent_id == rev.id and new_ep in new.episode_ids and new_ep not in rev.episode_ids
    assert world.platform.meta.get(Derivation, new.derivation_id).operation == "add_episodes"
    assert len(refusals(world)) == 0


def test_a_held_out_fraction_picks_by_session_and_the_same_seed_picks_the_same(tmp_path, monkeypatch):
    """Session ids are fixed here (CHI-1002): with random ids the number of sessions the seeded hash puts under
    the fraction is binomial(24, 0.25), under 2 in about 1 run of 111, so the test failed now and then. With fixed
    ids the pick is the same every run, and it is checked exactly against the hash."""
    import data_helpers

    from rplat.data.revision import _unit
    from rplat.schema.ids import derived_id

    count = iter(range(10**6))
    monkeypatch.setattr(data_helpers, "new_id", lambda prefix: derived_id(prefix, "a03-held-out", str(next(count))))
    w = World(tmp_path)
    ids = [w.add([EpSpec(lead=2, move=4, trail=2)])[0] for _ in range(24)]
    ws = w.ds.episode(ids[0]).workspace_id
    a = lock_held_out(w.ds, workspace_id=ws, task_id=w.task, member_id=w.member, fraction=0.25, seed=7, candidates=ids)
    sessions = {i: w.ds.episode(i).session_id for i in ids}
    assert set(a.episode_ids) == {i for i in ids if _unit(7, sessions[i]) < 0.25}  # by session, by the seeded hash
    assert 2 <= len(a.episode_ids) <= 12
    same = lock_held_out(w.ds, workspace_id=ws, task_id=w.task, member_id=w.member, fraction=0.25, seed=7,
                         candidates=ids)
    assert same.id == a.id  # nothing new to lock
    assert lock_held_out(World(tmp_path / "other").ds, workspace_id=ws, task_id=w.task, member_id=w.member) is None
