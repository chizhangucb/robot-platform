"""Norm stats are a versioned artifact, recomputed from the pinned training episodes and verified at use."""

import hashlib

import numpy as np
import pytest
from dataset_helpers import EpSpec, World

from rplat.data.loader import training_view
from rplat.data.revision import add_episodes, canonical, lock_held_out
from rplat.data.stats import StaleStats, load_artifact, stats_for, store_stats, verify_stats
from rplat.schema import NormStats, new_id


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    for _ in range(5):  # five sessions: the split is by session
        w.add([EpSpec(phases={3: "pause", 4: "rewind"}) for _ in range(2)])
    w.done = w.revise(
        [{"step": "curate"}, {"step": "split", "params": {"eval_fraction": 0.2, "seed": 1}}, {"step": "stats"}]
    )
    return w


def test_stats_match_numpy_over_the_trainable_frames_only(world):
    rev, ns = world.done.revision, world.done.stats
    art = verify_stats(world.ds, ns, rev)
    frames = list(training_view(world.ds, rev).frames())
    state = np.array([f.state for f in frames])
    action = np.array([f.action for f in frames])
    i = art["names"].index("state/follower/elbow_flex")
    j = art["names"].index("action/follower/gripper")
    assert art["count"][i] == len(frames) and art["mean"][i] == pytest.approx(state[:, 1].mean())
    assert art["std"][i] == pytest.approx(state[:, 1].std()) and art["max"][j] == pytest.approx(action[:, 2].max())
    assert art["names"][0].startswith("action/follower/")


def test_stats_are_a_versioned_artifact_with_a_digest_of_their_bytes(world):
    rev, ns = world.done.revision, world.done.stats
    assert ns.dataset_revision_id == rev.id and set(ns.episode_ids) == set(rev.episodes_in("train"))
    assert hashlib.sha256(world.platform.blob.get(ns.artifact_key)).hexdigest() == ns.digest
    again = store_stats(world.ds, rev)
    assert again.id != ns.id and again.digest == ns.digest  # a new version, the same numbers
    assert stats_for(world.ds, rev).id == again.id and world.platform.meta.get(NormStats, ns.id) == ns


def test_stats_made_for_an_older_revision_are_refused_for_a_newer_one(world):
    rev, ns = world.done.revision, world.done.stats
    world.add([EpSpec()])
    new_ep = next(i for i in world.ds.captured() if i not in rev.episode_ids)
    newer = add_episodes(world.ds, rev, [new_ep])
    with pytest.raises(StaleStats, match="made for revision"):
        verify_stats(world.ds, ns, newer)


def test_stats_over_other_episodes_than_the_revision_trains_on_are_refused(world):
    rev, ns = world.done.revision, world.done.stats
    wrong = NormStats(
        workspace_id=ns.workspace_id,
        dataset_revision_id=rev.id,
        episode_ids=ns.episode_ids[:-1],
        names=ns.names,
        artifact_key=ns.artifact_key,
        digest=ns.digest,
    )
    world.platform.meta.put(wrong)
    with pytest.raises(StaleStats, match="pin other episodes"):
        verify_stats(world.ds, wrong, rev)


def test_stats_whose_artifact_bytes_changed_are_refused(world):
    rev, ns = world.done.revision, world.done.stats
    world.platform.blob.put(ns.artifact_key, world.platform.blob.get(ns.artifact_key) + b" ")
    with pytest.raises(StaleStats, match="do not match the recorded digest"):
        verify_stats(world.ds, ns, rev)
    with pytest.raises(StaleStats):
        load_artifact(world.ds, ns)


def test_stats_with_a_missing_artifact_are_refused(world):
    rev, ns = world.done.revision, world.done.stats
    world.platform.blob.delete(ns.artifact_key)
    with pytest.raises(StaleStats, match="missing"):
        verify_stats(world.ds, ns, rev)


def replace_raw(world, sid, value=99.0):
    """Swap a session's file for another recording with the same ids and different numbers."""
    import os
    from data_helpers import STEP, Clock
    from dataset_helpers import ARM, JOINTS

    from rplat.data.session import SessionReader, SessionWriter

    path = world.ds.session_path(sid)
    meta = SessionReader(path).meta
    eps = sorted(world.index.episodes(sid), key=lambda e: e.index)
    tmp = path.with_suffix(".replacement.mcap")
    clock = Clock()
    out = SessionWriter(tmp, meta, clock_ns=clock)
    out.add_arm(ARM, JOINTS, 30.0)
    for e in eps:
        out.begin_episode(e.id, t_ns=clock.t, source="sim", initial_condition={"seed": e.index})
        for i in range(46):
            t = clock.tick(STEP)
            out.joint_states(ARM, t, [value] * 3, [0.0] * 3)
            out.action_commanded(ARM, t, [value] * 3)
            out.action_applied(ARM, t + 1000, [value] * 3)
            out.control_step(ARM, t, i, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000)
        out.end_episode(t_ns=clock.t)
        t = clock.tick(STEP)
        out.joint_states(ARM, t, [value] * 3, [0.0] * 3)
        out.poll()
        clock.tick(STEP * 3)
    out.close()
    os.chmod(path, 0o644)
    path.write_bytes(tmp.read_bytes())


def test_a_replaced_recording_is_refused_by_the_default_check_without_recompute(world):
    rev, ns = world.done.revision, world.done.stats
    sid = world.ds.episode(rev.episodes_in("train")[0]).session_id
    verify_stats(world.ds, ns, rev)
    replace_raw(world, sid)
    with pytest.raises(StaleStats, match="on disk .*is not the one"):
        verify_stats(world.ds, ns, rev)  # the default, no recompute


def test_a_raw_file_that_is_untouched_is_not_hashed_again(world, monkeypatch):
    rev, ns = world.done.revision, world.done.stats
    import rplat.data.session as session_mod

    def boom(path):
        raise AssertionError("an untouched file was hashed")

    monkeypatch.setattr(session_mod, "sha256_file", boom)
    verify_stats(world.ds, ns, rev)


def test_stats_computed_from_a_raw_file_the_index_says_changed_are_refused(world, monkeypatch):
    rev, ns = world.done.revision, world.done.stats
    real = world.ds.session

    def changed(sid):
        return real(sid).model_copy(update={"raw_sha256": "0" * 64})

    monkeypatch.setattr(world.ds, "session", changed)
    with pytest.raises(Exception, match="changed|digest"):
        verify_stats(world.ds, ns, rev)


def test_recomputing_from_the_pinned_episodes_catches_numbers_that_do_not_come_from_the_data(world):
    rev, ns = world.done.revision, world.done.stats
    verify_stats(world.ds, ns, rev, recompute=True)
    art = load_artifact(world.ds, ns)
    art["mean"][0] += 1.0
    forged = canonical(art).encode()
    key = f"norm_stats/{rev.workspace_id}/{new_id('ns')}.json"
    world.platform.blob.put(key, forged)
    fake = NormStats(
        workspace_id=ns.workspace_id,
        dataset_revision_id=rev.id,
        episode_ids=ns.episode_ids,
        names=ns.names,
        artifact_key=key,
        digest=hashlib.sha256(forged).hexdigest(),
    )
    world.platform.meta.put(fake)
    verify_stats(world.ds, fake, rev)  # the cheap check cannot tell
    with pytest.raises(StaleStats, match="recomputing"):
        verify_stats(world.ds, fake, rev, recompute=True)


def test_stats_are_refused_once_a_pinned_episode_is_held_out_later(world):
    rev, ns = world.done.revision, world.done.stats
    lock_held_out(
        world.ds,
        workspace_id=rev.workspace_id,
        task_id=world.task,
        member_id=world.member,
        episode_ids=[rev.episodes_in("train")[0]],
    )
    with pytest.raises(StaleStats, match="refused"):
        verify_stats(world.ds, ns, rev)


def test_a_revision_with_no_trainable_frame_gives_no_stats(tmp_path):
    w = World(tmp_path)
    w.add([EpSpec(lead=0, move=3, trail=0, phases={0: "pause", 1: "sync", 2: "blend"})])
    rev = w.revise([{"step": "curate"}]).revision
    with pytest.raises(ValueError, match="no trainable frame"):
        store_stats(w.ds, rev)
