"""Each bug the PR 27 round 2 review (Codex) found, as a test. Field by field coverage of the digest is in
``test_dataset_digest_fields.py``."""

import os

import pytest
from dataset_helpers import EpSpec, World
from test_dataset_stats import replace_raw

from rplat import slots
from rplat.data.loader import RawFileChanged, file_key, training_view
from rplat.data.revision import (
    RevisionRefused,
    add_episodes,
    canonical,
    check_revision,
    lock_held_out,
    new_revision,
    train_episode_ids,
    verify_revision,
)
from rplat.data.session import sha256_file
from rplat.data.stats import StaleStats, load_artifact, store_stats, verify_stats
from rplat.schema import DatasetRevision, Episode, NormStats, new_id


@pytest.fixture
def one(tmp_path):
    """One session, one episode, trimmed: the revision trains on a derived episode."""
    w = World(tmp_path)
    w.add([EpSpec()])
    w.rev = w.revise([{"step": "trim_idle"}]).revision
    w.sid = w.ds.episode(w.rev.episode_ids[0]).session_id
    return w


def sessions_of(w, ids):
    return {w.ds.episode(i).session_id for i in ids}


def frames(w, rev):
    return list(training_view(w.ds, rev).frames())


# ---- 1. P1 revision.py:229, the digest left out Episode.arms


def test_editing_the_arm_filter_refuses_the_revision_the_view_and_the_stats(one):
    ns = store_stats(one.ds, one.rev)
    assert frames(one, one.rev)
    one.platform.meta.update(Episode, one.rev.episode_ids[0], arms=("other_arm",))  # would read 0 frames
    with pytest.raises(RevisionRefused, match="digest"):
        check_revision(one.ds, one.rev)
    with pytest.raises(RevisionRefused, match="digest"):
        training_view(one.ds, one.rev)
    with pytest.raises(StaleStats, match="digest"):
        verify_stats(one.ds, ns, one.rev)


# ---- 2. P1 stats.py:115, raw data replaced before the stats were computed


def test_a_raw_file_replaced_before_stats_gives_no_view_and_no_stats(one):
    replace_raw(one, one.sid)
    assert sha256_file(one.ds.session_path(one.sid)) != one.ds.session(one.sid).raw_sha256
    with pytest.raises(RevisionRefused, match="not the one the index recorded"):
        check_revision(one.ds, one.rev)
    with pytest.raises(RevisionRefused, match="not the one the index recorded"):
        training_view(one.ds, one.rev)
    with pytest.raises(RevisionRefused, match="not the one the index recorded"):
        store_stats(one.ds, one.rev)


def test_stats_record_the_hash_of_the_bytes_they_read_which_is_the_indexed_hash(one):
    ns = store_stats(one.ds, one.rev)
    art = load_artifact(one.ds, ns)
    path = one.ds.session_path(one.sid)
    assert art["sources"] == {one.sid: sha256_file(path)}
    assert art["sources"][one.sid] == one.ds.session(one.sid).raw_sha256
    assert art["files"] == {one.sid: list(file_key(path))}


def test_stats_computed_elsewhere_are_refused_if_the_file_moved_before_they_were_stored(one):
    read_at = {one.sid: one.ds.raw_bytes(one.sid)[1:]}
    eps = [one.ds.episode(i) for i in train_episode_ids(one.rev)]
    path = one.ds.session_path(one.sid)
    out = slots.create("pipeline_step", "stats").run(eps, {"sessions": {one.sid: str(path)}})
    numbers = out.artifacts["stats"]
    os.chmod(path, 0o644)
    path.write_bytes(path.read_bytes())  # the same bytes, but nothing can show it was the same file throughout
    with pytest.raises(StaleStats, match="changed between computing its stats and storing them"):
        store_stats(one.ds, one.rev, numbers, read_at=read_at)
    with pytest.raises(ValueError, match="read_at"):
        store_stats(one.ds, one.rev, numbers)
    store_stats(one.ds, one.rev, numbers, read_at={one.sid: one.ds.raw_bytes(one.sid)[1:]})


def test_stats_that_name_other_bytes_than_the_indexed_raw_file_are_refused(one):
    ns = store_stats(one.ds, one.rev)
    art = load_artifact(one.ds, ns)
    art["sources"] = {one.sid: "0" * 64}
    forged = canonical(art).encode()
    key = f"norm_stats/{one.rev.workspace_id}/{new_id('ns')}.json"
    one.platform.blob.put(key, forged)
    import hashlib

    fake = NormStats(
        workspace_id=ns.workspace_id,
        dataset_revision_id=one.rev.id,
        episode_ids=ns.episode_ids,
        names=ns.names,
        artifact_key=key,
        digest=hashlib.sha256(forged).hexdigest(),
    )
    with pytest.raises(StaleStats, match="other than the raw file the index recorded"):
        verify_stats(one.ds, fake, one.rev)


# ---- 3. P2 stats.py:157, a same-size edit that keeps mtime bypassed the check


def edit_in_place(path, keep_mtime):
    st = path.stat()
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 1
    os.chmod(path, 0o644)
    path.write_bytes(raw)
    if keep_mtime:
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    now = path.stat()
    assert now.st_size == st.st_size and (not keep_mtime or now.st_mtime_ns == st.st_mtime_ns)
    assert now.st_ctime_ns != st.st_ctime_ns  # the one a user cannot set back


@pytest.mark.parametrize("keep_mtime", [False, True])
def test_a_same_size_edit_is_refused_even_when_mtime_is_kept(one, keep_mtime):
    ns = store_stats(one.ds, one.rev)
    verify_stats(one.ds, ns, one.rev)  # hashed once, trusted while the file key holds
    edit_in_place(one.ds.session_path(one.sid), keep_mtime)
    with pytest.raises(StaleStats, match="not the one"):
        verify_stats(one.ds, ns, one.rev)
    with pytest.raises(RevisionRefused, match="not the one the index recorded"):
        check_revision(one.ds, one.rev)
    with pytest.raises(RevisionRefused):
        training_view(one.ds, one.rev)


def test_a_file_edited_after_the_view_was_checked_is_never_read(one):
    view = training_view(one.ds, one.rev)
    edit_in_place(one.ds.session_path(one.sid), keep_mtime=True)
    with pytest.raises(RawFileChanged):
        list(view.frames())


def test_a_fresh_process_trusts_the_hash_in_the_stats_only_while_the_file_key_holds(one, monkeypatch):
    from rplat.data import session as session_mod
    from rplat.data.revision import Datasets

    ns = store_stats(one.ds, one.rev)
    fresh = Datasets.from_platform(one.platform, index=one.index)
    fresh.paths.update(one.ds.paths)
    hashed = []
    real = session_mod.sha256_file
    monkeypatch.setattr(session_mod, "sha256_file", lambda p: hashed.append(p) or real(p))
    verify_stats(fresh, ns, one.rev)
    assert hashed == []  # the artifact's key for the file still holds
    edit_in_place(one.ds.session_path(one.sid), keep_mtime=True)
    fresh2 = Datasets.from_platform(one.platform, index=one.index)
    fresh2.paths.update(one.ds.paths)
    with pytest.raises(StaleStats):
        verify_stats(fresh2, ns, one.rev)
    assert hashed  # the key moved, so it was hashed again


# ---- 4. P2 split.py:52, two valid sessions with one held out were refused


def test_two_sessions_with_one_held_out_give_one_train_and_one_eval_session(tmp_path):
    w = World(tmp_path)
    held = w.add([EpSpec()])
    w.add([EpSpec()])
    done = w.revise([{"step": "split", "params": {"eval_fraction": 0.5}}], held_out={"episodes": held}, member=w.member)
    rev = done.revision
    assert len(rev.episodes_in("train")) == 1 and rev.episodes_in("eval") == tuple(held)
    assert not sessions_of(w, rev.episodes_in("train")) & sessions_of(w, rev.episodes_in("eval"))
    check_revision(w.ds, rev)
    assert frames(w, rev)


def test_held_out_sessions_count_toward_the_eval_fraction(tmp_path):
    w = World(tmp_path)
    held = w.add([EpSpec()])
    for _ in range(3):
        w.add([EpSpec()])
    rev = w.revise(
        [{"step": "split", "params": {"eval_fraction": 0.5}}], held_out={"episodes": held}, member=w.member
    ).revision
    assert len(sessions_of(w, rev.episodes_in("eval"))) == 2  # half of four: the held-out one and one more
    assert len(sessions_of(w, rev.episodes_in("train"))) == 2


def test_a_held_out_session_outside_the_recipe_does_not_make_one_session_splittable(tmp_path):
    w = World(tmp_path)
    elsewhere = w.add([EpSpec()])
    only = w.add([EpSpec(), EpSpec()])
    lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=elsewhere)
    with pytest.raises(ValueError, match="cannot split 1 session"):
        w.revise([{"step": "split", "params": {"eval_fraction": 0.5}}], sessions=[w.ds.episode(only[0]).session_id])


# ---- 5. P2 revision.py:490, adding eval data to an unsplit parent emptied its train view


def test_adding_eval_episodes_to_an_unsplit_revision_keeps_its_training_episodes(tmp_path):
    w = World(tmp_path)
    train = w.add([EpSpec()])
    ev = w.add([EpSpec()])
    rev = w.revise([{"step": "curate"}], sessions=[w.ds.episode(train[0]).session_id]).revision
    assert not rev.splits
    added = add_episodes(w.ds, rev, ev, split="eval", role="eval")
    assert set(train_episode_ids(added)) == set(train_episode_ids(rev)) == set(train)
    assert added.episodes_in("eval") == tuple(ev)
    assert frames(w, added) == frames(w, rev)


def test_adding_to_eval_an_episode_of_a_session_the_unsplit_parent_trains_on_is_refused(tmp_path):
    w = World(tmp_path)
    a, b = w.add([EpSpec(), EpSpec()])
    rev = new_revision(
        w.ds, revision_id=new_id("ds"), workspace_id=w.ws, name="r", task_id=w.task, task_version=None, episode_ids=[a]
    )  # unsplit: a trains
    w.platform.meta.put(rev)
    with pytest.raises(RevisionRefused, match="share session"):
        add_episodes(w.ds, rev, [b], split="eval", role="eval")


# ---- 6. P2 revision.py:274, integer mix weights were hashed before the schema made them floats


@pytest.mark.parametrize("weight", [0, 1, 2])
def test_integer_mix_weights_hash_the_way_the_stored_revision_holds_them(tmp_path, weight):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    as_int = new_revision(
        w.ds,
        revision_id=new_id("ds"),
        workspace_id=w.ws,
        name="r",
        task_id=w.task,
        task_version=None,
        episode_ids=ids,
        mix={"sim": weight},
    )
    as_float = new_revision(
        w.ds,
        revision_id=new_id("ds"),
        workspace_id=w.ws,
        name="r",
        task_id=w.task,
        task_version=None,
        episode_ids=ids,
        mix={"sim": float(weight)},
    )
    assert as_int.digest == as_float.digest
    check_revision(w.ds, as_int)
    w.platform.meta.put(as_int)
    stored = w.platform.meta.get(DatasetRevision, as_int.id)
    verify_revision(w.ds, stored)
    assert {f.weight for f in frames(w, stored)} == {float(weight)}


def test_every_revision_of_a_recipe_verifies_after_it_is_stored(tmp_path):
    w = World(tmp_path)
    for _ in range(3):
        w.add([EpSpec(), EpSpec()])
    done = w.revise(
        [
            {"step": "trim_idle"},
            {"step": "mix", "params": {"weights": {"sim": 1}}},
            {"step": "split", "params": {"eval_fraction": 0.4}},
            {"step": "stats"},
        ]
    )
    for r in done.revisions:
        verify_revision(w.ds, w.platform.meta.get(DatasetRevision, r.id))
    later = add_episodes(w.ds, done.revision, [])
    verify_revision(w.ds, w.platform.meta.get(DatasetRevision, later.id))
    verify_stats(w.ds, done.stats, done.revision, recompute=True)


def test_a_wrong_hash_in_a_stats_artifact_never_poisons_the_raw_check(one):
    """The artifact's file key spares a hash only when it claims the index's own hash: a claim of other bytes
    is not taken, so the revision itself still checks clean."""
    store_stats(one.ds, one.rev)
    path = one.ds.session_path(one.sid)
    one.ds.remember_raw(one.sid, file_key(path), "0" * 64)
    check_revision(one.ds, one.rev)
    from rplat.data.revision import Datasets

    fresh = Datasets.from_platform(one.platform, index=one.index)
    fresh.paths.update(one.ds.paths)
    fresh.remember_raw(one.sid, file_key(path), "0" * 64)
    check_revision(fresh, one.rev)
