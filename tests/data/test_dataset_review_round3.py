"""What a fresh read of the dataset code found after round 2, each as a test: ways data that should not train
reached a training view, or a valid dataset was refused."""

import math

import dataset_helpers
import pytest
from dataset_helpers import EpSpec, World

from rplat.data.derive import derived_episode
from rplat.data.loader import TrainingView, audit_view, training_view
from rplat.data.revision import (
    RevisionRefused,
    add_episodes,
    check_revision,
    lock_held_out,
    new_revision,
    train_episode_ids,
)
from rplat.data.stats import store_stats, verify_stats
from rplat.schema import new_id


def manual(w, ids, **kw):
    rev = new_revision(
        w.ds,
        revision_id=new_id("ds"),
        workspace_id=w.ws,
        name="r",
        task_id=w.task,
        task_version=None,
        episode_ids=ids,
        **kw,
    )
    w.platform.meta.put(rev)
    return rev


def unchecked_frames(w, rev):
    return list(TrainingView(w.ds, rev, [w.ds.episode(i) for i in train_episode_ids(rev)]).frames())


# ---- a derived episode read past its source's window: an invalid sibling's frames trained under a clean id


def test_a_derived_window_wider_than_its_source_is_refused(tmp_path):
    w = World(tmp_path)
    a, b = w.add([EpSpec(), EpSpec()])
    w.index.add_label(b, "validity_flag", "invalid")
    src, bad = w.ds.episode(a), w.ds.episode(b)
    wide = derived_episode(src, "trim_idle", 1, {"pad_frames": 999}, end_time_ns=bad.end_time_ns)
    w.platform.meta.put(wide)
    rev = manual(w, [wide.id])
    leaked = [f for f in unchecked_frames(w, rev) if f.time_ns > src.end_time_ns]
    assert leaked  # without the check, the invalid episode's frames are in the view as the trim's
    with pytest.raises(RevisionRefused, match="not inside the window of its source"):
        check_revision(w.ds, rev)
    with pytest.raises(RevisionRefused, match="not inside the window"):
        training_view(w.ds, rev)


def test_a_derived_episode_cannot_read_more_arms_or_another_session_than_its_source(tmp_path):
    w = World(tmp_path)
    (a,) = w.add([EpSpec()])
    (other,) = w.add([EpSpec()])
    src = w.ds.episode(a)
    all_arms = derived_episode(src, "x", 1, {"k": 1}, arms=())  # no filter: every arm of the session
    moved = derived_episode(src, "x", 1, {"k": 2}, session_id=w.ds.episode(other).session_id)
    for e, why in ((all_arms, "arms its source"), (moved, "its source")):
        w.platform.meta.put(e)
        with pytest.raises(RevisionRefused, match=why):
            check_revision(w.ds, manual(w, [e.id]))


def test_a_trim_inside_its_source_still_passes(tmp_path):
    w = World(tmp_path)
    w.add([EpSpec(), EpSpec()])
    rev = w.revise([{"step": "trim_idle"}]).revision
    check_revision(w.ds, rev)


# ---- a commanded action that is not a finite number reached the view and the stats


def test_a_non_finite_action_never_trains_and_stats_stay_finite(tmp_path, monkeypatch):
    real = dataset_helpers.SessionWriter.action_commanded
    calls = []

    def nan_once(self, role, t, values):
        calls.append(t)
        return real(self, role, t, [math.nan] * len(values) if len(calls) == 20 else values)

    monkeypatch.setattr(dataset_helpers.SessionWriter, "action_commanded", nan_once)
    w = World(tmp_path)
    w.add([EpSpec()])
    monkeypatch.undo()
    rev = w.revise([{"step": "curate"}]).revision
    frames = list(training_view(w.ds, rev).frames())
    assert frames and all(math.isfinite(x) for f in frames for x in f.action)
    assert len(frames) == 46 - 1
    ns = store_stats(w.ds, rev)
    art = verify_stats(w.ds, ns, rev, recompute=True)
    assert all(math.isfinite(x) for k in ("mean", "std", "min", "max") for x in art[k])
    assert audit_view(w.ds, rev).ok


# ---- two sessions with the same arm role and another joint order: one stats column mixed two joints


def test_stats_and_the_audit_refuse_to_mix_joint_orders(tmp_path, monkeypatch):
    w = World(tmp_path)
    w.add([EpSpec()])
    monkeypatch.setattr(dataset_helpers, "JOINTS", tuple(reversed(dataset_helpers.JOINTS)))
    w.add([EpSpec()])
    monkeypatch.undo()
    rev = w.revise([{"step": "curate"}]).revision
    with pytest.raises(ValueError, match="mix joints"):
        store_stats(w.ds, rev)
    with pytest.raises(ValueError, match="mix joints"):
        w.revise([{"step": "curate"}, {"step": "stats"}])
    rep = audit_view(w.ds, rev)
    assert [f.check for f in rep.findings] == ["columns"]


# ---- a held-out episode was refused even for the eval split, the one place it belongs


def test_a_held_out_episode_can_join_an_eval_split_but_never_train(tmp_path):
    w = World(tmp_path)
    train = w.add([EpSpec()])
    held = w.add([EpSpec(), EpSpec()])
    rev = w.revise([{"step": "curate"}], sessions=[w.ds.episode(train[0]).session_id]).revision
    lock_held_out(w.ds, workspace_id=w.ws, task_id=w.task, member_id=w.member, episode_ids=held[:1])
    with pytest.raises(RevisionRefused, match="held-out session"):
        add_episodes(w.ds, rev, held[:1])
    scored = add_episodes(w.ds, rev, held, split="eval", role="eval")
    assert scored.episodes_in("eval") == tuple(held) and set(train_episode_ids(scored)) == set(train)
    check_revision(w.ds, scored)
    with pytest.raises(RevisionRefused, match="held-out"):
        add_episodes(w.ds, scored, held[:1], split="fit", role="train")


# ---- a corrupt raw file crashed the check (a reader exception) instead of refusing


def test_a_corrupt_raw_file_is_refused_not_a_crash(tmp_path):
    """About a third of single byte flips make the reader raise something other than the errors the gate check
    used to catch (zstd, mcap end of file, struct); about two thirds pass the gate, which is why bytes are hashed."""
    import os

    from rplat.data.gate import gate_session
    from rplat.data.session import SessionError

    w = World(tmp_path)
    (a,) = w.add([EpSpec()])
    rev = w.revise([]).revision
    path = w.ds.session_path(w.ds.episode(a).session_id)
    os.chmod(path, 0o644)
    orig = path.read_bytes()
    for off in range(64, len(orig), 37):
        raw = bytearray(orig)
        raw[off] ^= 0xFF
        path.write_bytes(raw)
        try:
            gate_session(path)
        except (KeyError, OSError, ValueError, SessionError):
            continue
        except Exception:  # noqa: BLE001 - the kind that used to escape check_revision
            break
    else:
        pytest.fail("no byte flip made the reader raise an unexpected error")
    assert w.ds.gate_problem(w.ds.episode(a)).startswith("no readable raw file")
    with pytest.raises(RevisionRefused, match="not the one the index recorded"):
        check_revision(w.ds, rev)


# ---- a sample that came after its episode's commit trained as state once an exception let the gate through


def record_with_a_late_joint_sample(path, k=20, n=40):
    """One episode whose joint sample at step ``k`` arrives only after the episode was committed, holding 777."""
    from data_helpers import STEP, Clock, new_meta
    from dataset_helpers import ARM, JOINTS

    from rplat.data.session import SessionWriter

    clock = Clock()
    meta = new_meta(workspace_id=new_id("ws"), station_id=new_id("sta"), started_at_ns=clock.t)
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm(ARM, JOINTS, 30.0)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim", initial_condition={"seed": 0})
    late_t = None
    for i in range(n):
        t = clock.tick(STEP)
        pos = [0.01 * i] * len(JOINTS)
        if i == k:
            late_t = t
        else:
            w.joint_states(ARM, t, pos, [0.0] * len(JOINTS))
        w.action_commanded(ARM, t, pos)
        w.action_applied(ARM, t + 1000, pos)
        w.control_step(ARM, t, i, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000)
    w.end_episode(t_ns=clock.t)
    w.joint_states(ARM, clock.tick(STEP), pos, [0.0] * len(JOINTS))
    w.poll()  # committed
    w.joint_states(ARM, late_t, [777.0] * len(JOINTS), [0.0] * len(JOINTS))
    w.close()


def test_a_sample_that_came_after_its_commit_never_trains(tmp_path):
    from rplat.data.session import SessionReader
    from rplat.schema import CheckException

    path = tmp_path / "late.mcap"
    record_with_a_late_joint_sample(path)
    w = World(tmp_path)
    meta = SessionReader(path).meta
    w.ws = meta.workspace_id
    w.index.ingest(path)
    w.ds.paths[meta.session_id] = path
    w.ds.refresh()
    (ep,) = w.index.episodes(meta.session_id)
    assert "late_sample_dropped" in ep.validity_flags
    w.platform.meta.put(
        CheckException(
            workspace_id=w.ws,
            check="timestamp_order",
            skipped_by=w.member,
            reason="a lagging joint stream",
            session_id=meta.session_id,
        )
    )
    rev = w.revise([]).revision  # the exception lets the gate through
    frames = list(training_view(w.ds, rev).frames())
    assert len(frames) == 40 and not [f for f in frames if 777.0 in f.state]
