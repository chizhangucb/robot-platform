"""Each probe the PR 27 round 1 reviewers wrote, as a test. The unit of separation is the raw session: train and
eval never share one, and a held-out episode holds its whole session out."""

import sys
from pathlib import Path

import pytest
from dataset_helpers import EpSpec, World

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "faults")]

from rplat import slots  # noqa: E402
from rplat.data.derive import RevisionRecipe, revise  # noqa: E402
from rplat.data.loader import audit_view, training_view  # noqa: E402
from rplat.data.revision import RevisionRefused, add_episodes, check_revision, lock_held_out, verify_revision  # noqa: E402
from rplat.data.stats import StaleStats, store_stats, verify_stats  # noqa: E402
from rplat.schema import CheckException, DatasetRevision, Episode, HeldOutSet, Split, new_id  # noqa: E402

SPLIT = [{"step": "trim_idle"}, {"step": "split", "params": {"eval_fraction": 0.5, "seed": 0}}]


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    w.sessions = [w.add([EpSpec() for _ in range(3)]) for _ in range(4)]
    w.eps = [e for s in w.sessions for e in s]
    return w


def sessions_of(w, ids):
    return {w.ds.episode(i).session_id for i in ids}


def trim_of(w, ep_id):
    files = {s.id: str(w.ds.session_path(s.id)) for s in w.index.sessions()}
    (trim,) = slots.create("pipeline_step", "trim_idle").run([w.ds.episode(ep_id)], {"sessions": files}).derived
    w.platform.meta.put(trim)
    return trim


# ---- the same origin or session on both sides (both reviewers)


def test_split_puts_no_session_on_both_sides(world):
    rev = world.revise(SPLIT).revision
    assert not sessions_of(world, rev.episodes_in("train")) & sessions_of(world, rev.episodes_in("eval"))
    check_revision(world.ds, rev)


def test_a_sibling_of_an_eval_episode_cannot_be_added_to_train(world):
    rev = world.revise(SPLIT).revision
    ev = rev.episodes_in("eval")[0]
    root = world.ds.episode(ev).derived_from
    with pytest.raises(RevisionRefused, match="eval"):
        add_episodes(world.ds, rev, [root])
    sibling = next(
        e for e in world.eps if world.ds.episode(e).session_id == world.ds.episode(ev).session_id and e != root
    )
    with pytest.raises(RevisionRefused, match="eval"):
        add_episodes(world.ds, rev, [sibling])


def test_an_eval_episode_is_never_moved_into_train(world):
    rev = world.revise(SPLIT).revision
    ev = rev.episodes_in("eval")[0]
    with pytest.raises(RevisionRefused, match="does not move between splits"):
        add_episodes(world.ds, rev, [ev])
    assert len(world.platform.meta.find(DatasetRevision, parent_id=rev.id)) == 0


def test_a_trim_of_an_eval_episode_cannot_be_added_to_train(world):
    rev = world.revise(SPLIT).revision
    root = world.ds.episode(rev.episodes_in("eval")[0]).derived_from
    trim = trim_of(world, root)
    with pytest.raises(RevisionRefused, match="eval"):
        add_episodes(world.ds, rev, [trim.id])


def test_check_revision_refuses_a_revision_whose_train_and_eval_share_a_session(world):
    rev = world.revise(SPLIT).revision
    first = world.revise([{"step": "curate"}]).revision  # all four sessions, no splits yet
    a, b = world.sessions[0][:2]
    from rplat.data.revision import make_derivation, new_revision

    rid = new_id("ds")
    drv = make_derivation(
        workspace_id=rev.workspace_id,
        operation="hand",
        params={},
        source_ids=[first.id],
        source_digests={first.id: first.digest},
        output_id=rid,
    )
    bad = new_revision(
        world.ds,
        revision_id=rid,
        workspace_id=rev.workspace_id,
        name="bad",
        task_id=rev.task_id,
        task_version=None,
        episode_ids=[a, b],
        derivation=drv,
        parent_id=first.id,
        splits=[Split(name="train", role="train", episode_ids=(a,)), Split(name="eval", role="eval", episode_ids=(b,))],
    )
    with pytest.raises(RevisionRefused, match="share session"):
        check_revision(world.ds, bad, drv)


def test_the_audit_reports_an_eval_origin_in_the_training_view(world):
    rev = world.revise(SPLIT).revision
    report = audit_view(world.ds, rev)
    assert report.ok, report.render()


# ---- a gate-failed recording never trains (both reviewers)


def make_world_with_fault(tmp_path, fault="frozen_camera", episodes=3):
    import gate_faults
    from rplat.data.session import SessionReader

    w = World(tmp_path)
    path, ids = gate_faults.build(tmp_path / "fault.mcap", fault, episodes=episodes)
    w.index.ingest(path)
    sid = SessionReader(path).meta.session_id
    w.ds.paths[sid] = path
    w.ws = SessionReader(path).meta.workspace_id
    w.ds.refresh()
    return w, path, ids, sid


@pytest.mark.parametrize(
    "steps",
    [
        [{"step": "curate"}],  # no integrity step in the recipe
        [{"step": "trim_idle"}, {"step": "integrity"}, {"step": "curate"}, {"step": "stats"}],  # after the trims
    ],
)
def test_a_gate_failed_recording_never_trains_whatever_the_recipe_lists(tmp_path, steps):
    w, path, ids, sid = make_world_with_fault(tmp_path)
    from rplat.data.gate import gate_session

    failed = {i for i in ids if gate_session(path).failed_for(i)}
    assert failed
    good = [i for i in ids if i not in failed]
    recipe = RevisionRecipe.from_dict({"name": "g", "task": w.task, "sessions": [str(path)], "steps": steps})
    if not good:
        with pytest.raises(RevisionRefused):
            revise(w.ds, recipe)
        return
    done = revise(w.ds, recipe)
    roots = {e.id: (w.ds.episode(e.id).derived_from or e.id) for e in training_view(w.ds, done.revision).episodes}
    assert not set(roots.values()) & failed
    assert audit_view(w.ds, done.revision).ok


def test_check_revision_refuses_a_gate_failed_origin_even_through_a_trim(tmp_path):
    w, path, ids, sid = make_world_with_fault(tmp_path)
    from rplat.data.gate import gate_session

    bad = next(i for i in ids if gate_session(path).failed_for(i))
    base = revise(
        w.ds,
        RevisionRecipe.from_dict(
            {
                "name": "ok",
                "task": w.task,
                "sessions": [str(path)],
                "steps": [{"step": "integrity"}, {"step": "curate"}],
            }
        ),
    )
    trim = trim_of(w, bad)
    with pytest.raises(RevisionRefused, match="integrity gate"):
        add_episodes(w.ds, base.revision, [trim.id])
    with pytest.raises(RevisionRefused, match="integrity gate"):
        add_episodes(w.ds, base.revision, [bad])


def test_a_recorded_exception_lets_the_failed_check_through(tmp_path):
    w, path, ids, sid = make_world_with_fault(tmp_path)
    from rplat.data.gate import gate_session

    rep = gate_session(path)
    bad = next(i for i in ids if rep.failed_for(i))
    exc = CheckException(
        workspace_id=rep.workspace_id,
        check="repeated_frames",
        skipped_by=new_id("mem"),
        reason="the camera sees a still scene",
        session_id=sid,
    )
    w.platform.meta.put(exc)
    done = revise(
        w.ds,
        RevisionRecipe.from_dict({"name": "e", "task": w.task, "sessions": [str(path)], "steps": [{"step": "curate"}]}),
    )
    assert bad in done.revision.episode_ids


# ---- held out under any task never trains; no task id gets no pass


def test_an_episode_held_out_under_another_task_never_trains(world):
    first = world.revise([{"step": "curate"}], held_out={"episodes": [world.eps[0]]}, member=world.member)
    held = set(world.platform.meta.get(HeldOutSet, first.held_out_set_id).episode_ids)
    assert world.eps[0] in held
    world.task = new_id("task")  # another task, same workspace
    other = world.revise([{"step": "curate"}])
    assert not held & set(other.revision.episode_ids)
    assert other.revision.episode_ids
    # and the old way in is shut too
    with pytest.raises(RevisionRefused, match="held-out"):
        add_episodes(world.ds, other.revision, [world.eps[0]])


def test_an_episode_with_no_task_id_gets_no_pass(world):
    assert world.ds.episode(world.eps[0]).task_id is None
    world.revise([{"step": "curate"}], held_out={"episodes": [world.eps[0]]}, member=world.member)
    world.task = new_id("task")
    other = world.revise([{"step": "curate"}, {"step": "split", "params": {"eval_fraction": 0.5}}])
    assert not set(world.sessions[0]) & set(other.revision.episodes_in("train"))


def test_a_later_lock_under_another_task_refuses_an_old_revision(world):
    rev = world.revise([{"step": "curate"}]).revision
    lock_held_out(
        world.ds,
        workspace_id=rev.workspace_id,
        task_id=new_id("task"),
        member_id=world.member,
        episode_ids=[world.eps[0]],
    )
    with pytest.raises(RevisionRefused, match="held-out"):
        training_view(world.ds, rev)


# ---- the validity flag is read fresh (fix 4)


def test_a_flag_added_after_a_look_is_seen_without_a_refresh(world):
    rev = world.revise(SPLIT).revision
    check_revision(world.ds, rev)
    victim = rev.episodes_in("train")[0]
    world.index.add_label(world.ds.episode(victim).derived_from, "validity_flag", "invalid")  # no ds.refresh()
    with pytest.raises(RevisionRefused, match="invalid"):
        check_revision(world.ds, rev)
    with pytest.raises(RevisionRefused, match="invalid"):
        training_view(world.ds, rev)


# ---- the digest covers content (fix 5)


def test_the_same_recipe_on_the_same_data_gives_the_same_digest(world):
    steps = [{"step": "trim_idle"}, {"step": "curate"}, {"step": "split", "params": {"eval_fraction": 0.5}}]
    a = world.revise(steps).revision
    b = world.revise(steps).revision
    assert a.id != b.id and a.digest == b.digest
    assert a.episode_ids == b.episode_ids and a.splits == b.splits


def test_a_different_recipe_gives_another_digest(world):
    a = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    b = world.revise([{"step": "trim_idle", "params": {"pad_frames": 1}}, {"step": "curate"}]).revision
    assert a.digest != b.digest


def test_a_changed_episode_window_changes_what_the_digest_covers(world):
    rev = world.revise([{"step": "trim_idle"}]).revision
    check_revision(world.ds, rev)
    ns = store_stats(world.ds, rev)
    e = world.ds.episode(rev.episode_ids[0])
    world.platform.meta.update(Episode, e.id, end_time_ns=e.start_time_ns)
    with pytest.raises(RevisionRefused, match="digest"):
        verify_revision(world.ds, rev)
    with pytest.raises(RevisionRefused, match="digest"):
        check_revision(world.ds, rev)
    with pytest.raises(StaleStats):
        verify_stats(world.ds, ns, rev)
    with pytest.raises(RevisionRefused):
        training_view(world.ds, rev)
