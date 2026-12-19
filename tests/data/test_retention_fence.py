"""C05 round 2: nothing that references a raw session can land after retention's last look.

The meta store fences every id a ``raw_session_deleting`` event names and refuses, in the writer's own transaction,
any record that depends on one (one enforcement point for every writer). Retention rechecks every session that
shares a blob key with one it deletes. Readers refuse a revision that reads a session being deleted. A deleting
event left behind by a crash is resolved by the next run. Each test here failed on c91c31d.
"""

import threading
import time

import pytest
from dataset_helpers import World, record_session
from export_helpers import allow, pattern_specs

from rplat.data import retention
from rplat.data.export import ExportRefused, export_revision
from rplat.data.retention_lease import Lease
from rplat.data.revision import RevisionRefused, deleting_sessions, record_revision
from rplat.schema import DatasetRevision, Derivation, Event, Trial, new_id
from rplat.store.integrity import Fenced

T0 = 1_800_000_000_000_000_000
NOW = T0 + 100 * 86400 * 10**9
RULE = retention.Rule(older_than_days=30)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def session_of(world, name, n=1):
    ids = world.add(pattern_specs(n), name=name)
    ses = world.ds.session(world.ds.episode(ids[0]).session_id)
    world.ds.blob.put(ses.raw_log_key, world.ds.session_path(ses.id).read_bytes())
    return ses, ids


def revision_of(world, ids):
    rid, did = new_id("ds"), new_id("drv")
    drv = Derivation(id=did, workspace_id=world.ws, operation="select", source_ids=tuple(ids), output_id=rid)
    rev = DatasetRevision(
        id=rid, workspace_id=world.ws, name="new", task_id=world.task, episode_ids=tuple(ids), derivation_id=did
    )
    return rev, drv


def verdict(plan, sid):
    return next(v for v in plan.verdicts if v.session_id == sid)


# ---------------------------------------------------------------- P1-a: shared keys


def test_a_shared_key_is_kept_when_a_session_sharing_it_gains_a_dependent_after_the_plan(world, tmp_path, monkeypatch):
    """Sessions A and B share one blob key. After the plan, a revision protects B. Deleting A must not delete the
    key: the recheck covers every session holding it, and the whole group is cancelled."""
    ids = []
    for name in ("a", "b"):
        p, ep = record_session(tmp_path / f"{name}.mcap", pattern_specs(1), ws=world.ws)
        world.index.ingest(p, raw_log_key="sessions/shared.mcap")
        world.ds.refresh()
        world.ws = world.ds.episode(ep[0]).workspace_id
        ids.append(ep[0])
    world.ds.blob.put("sessions/shared.mcap", p.read_bytes())
    target = sorted(world.ds.episode(e).session_id for e in ids)[1]
    target_ep = next(e for e in ids if world.ds.episode(e).session_id == target)
    real = retention.plan

    def plan_then_revision(*a, **kw):
        result = real(*a, **kw)
        record_revision(world.ds, *revision_of(world, [target_ep]))
        return result

    monkeypatch.setattr(retention, "plan", plan_then_revision)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert world.ds.blob.exists("sessions/shared.mcap"), result.render()
    assert all(v.keep for v in result.verdicts), result.render()
    assert verdict(result, target).reason == "has_dependents"
    other = next(v for v in result.verdicts if v.session_id != target)
    assert other.reason == "shared_key" and target in other.detail
    assert deleting_sessions(world.ds, [v.session_id for v in result.verdicts]) == []  # both fences lifted


def test_a_shared_key_is_deleted_only_when_every_holder_is_marked_deleting(world, tmp_path, monkeypatch):
    sids = []
    for name in ("a", "b"):
        p, ep = record_session(tmp_path / f"{name}.mcap", pattern_specs(1), ws=world.ws)
        world.index.ingest(p, raw_log_key="sessions/shared.mcap")
        world.ds.refresh()
        world.ws = world.ds.episode(ep[0]).workspace_id
        sids.append(world.ds.episode(ep[0]).session_id)
    world.ds.blob.put("sessions/shared.mcap", p.read_bytes())
    marked_when_deleted = []
    real = world.ds.blob.delete

    def delete(key):
        marked_when_deleted.append(deleting_sessions(world.ds, sids))
        return real(key)

    monkeypatch.setattr(world.ds.blob, "delete", delete)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [v.reason for v in result.verdicts] == ["deleted", "deleted"]
    assert marked_when_deleted == [sorted(sids)]  # one delete, with both holders fenced


# ---------------------------------------------------------------- P1-b: every writer goes through the fence


def test_a_trial_written_during_the_delete_is_refused_by_the_meta_store(world, monkeypatch):
    """Probe: a trial written after the final recheck used to be stored, and then its raw data was deleted."""
    ses, ids = session_of(world, "t")
    trial = Trial(
        workspace_id=ses.workspace_id,
        plan_id=new_id("tp"),
        index=0,
        checkpoint_id=new_id("ck"),
        station_id=ses.station_id,
        episode_id=ids[0],
        success=True,
    )
    refused = []
    delete = world.ds.blob.delete

    def write_trial_then_delete(key):
        try:
            world.ds.meta.put(trial)
        except Fenced as e:
            refused.append(str(e))
        return delete(key)

    monkeypatch.setattr(world.ds.blob, "delete", write_trial_then_delete)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    v = result.verdicts[0]
    assert refused and ids[0] in refused[0] and "retention is deleting" in refused[0]
    assert world.ds.meta.try_get(Trial, trial.id) is None  # never stored, so never stranded
    assert v.reason == "deleted" and v.late_dependents == {}


def test_a_trial_written_while_the_fence_commits_is_refused_across_store_instances(world):
    """Two store instances on one SQLite file (as two processes): the fence's transaction is held open; a trial
    written meanwhile waits for it and is then refused, never stored."""
    ses, ids = session_of(world, "x")
    meta = world.platform.meta
    other = meta.reopen()
    inside, go = threading.Event(), threading.Event()
    real_set_links = meta._db._set_links

    def slow_set_links(s, record):
        real_set_links(s, record)
        if getattr(record, "type", None) == retention.DELETING:
            inside.set()
            go.wait(5)

    meta._db._set_links = slow_set_links
    lease = Lease(world.ds, renew=False).__enter__()
    lease.for_marker(ses.workspace_id)  # its lease row first, so the paused write below is the marker's
    t = threading.Thread(target=lambda: retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease))
    t.start()
    assert inside.wait(5)
    trial = Trial(
        workspace_id=ses.workspace_id,
        plan_id=new_id("tp"),
        index=0,
        checkpoint_id=new_id("ck"),
        station_id=ses.station_id,
        episode_id=ids[0],
        success=True,
    )
    out = []
    w = threading.Thread(target=lambda: out.append(_try_put(other, trial)))
    w.start()
    time.sleep(0.3)  # the trial's write is now waiting on the fence's transaction
    go.set()
    t.join(10)
    w.join(40)
    lease.__exit__(None, None, None)
    assert out and isinstance(out[0], Fenced), out
    assert other.try_get(Trial, trial.id) is None


def _try_put(store, rec):
    try:
        store.put(rec)
        return "stored"
    except Exception as e:  # noqa: BLE001 - the test inspects what it was
        return e


def test_a_dependent_stored_before_the_fence_is_seen_by_the_recheck(world, monkeypatch):
    ses, ids = session_of(world, "y")
    real = retention._mark
    trial = Trial(
        workspace_id=ses.workspace_id,
        plan_id=new_id("tp"),
        index=0,
        checkpoint_id=new_id("ck"),
        station_id=ses.station_id,
        episode_id=ids[0],
        success=True,
    )

    def trial_then_mark(*a, **k):
        world.ds.meta.put(trial)  # lands after the plan, just before the fence
        return real(*a, **k)

    monkeypatch.setattr(retention, "_mark", trial_then_mark)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(result, ses.id).reason == "has_dependents" and "trial" in verdict(result, ses.id).dependents
    assert world.ds.blob.exists(ses.raw_log_key) and deleting_sessions(world.ds, [ses.id]) == []


# ---------------------------------------------------------------- P2-a: refused revisions, readers, crash recovery


def test_a_revision_refused_during_the_delete_is_never_stored_or_trainable(world, monkeypatch):
    """Probe: the refused revision used to stay stored and served 28 frames after its raw blob was deleted."""
    ses, ids = session_of(world, "r")
    real = retention.dependents
    calls, refused = [], []

    def recheck(ds, s=None):
        result = real(ds, s)
        calls.append(1)
        if len(calls) == 2:
            try:
                world.revise([{"step": "curate"}], sessions=[ses.id])
            except RevisionRefused as e:
                refused.append(str(e))
        return result

    monkeypatch.setattr(retention, "dependents", recheck)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert refused and ("retention is deleting" in refused[0] or "being deleted by retention" in refused[0])
    assert world.ds.meta.find(DatasetRevision) == []  # nothing left to discover as valid
    assert verdict(result, ses.id).reason == "deleted" and not world.ds.blob.exists(ses.raw_log_key)
    logged = [e.data.get("reason", "") for e in world.ds.meta.find(Event, type="dataset_refused")]
    assert any("retention is deleting" in r or "being deleted by retention" in r for r in logged)


@pytest.mark.parametrize("state", [retention.DELETING, retention.DELETED])
def test_every_reader_refuses_a_revision_that_reads_a_session_being_deleted(world, tmp_path, state):
    """A revision stored before the session was marked: the training view, stats and export all refuse it."""
    from rplat.data.loader import training_view
    from rplat.data.revision import check_revision, use_problem
    from rplat.data.stats import store_stats

    ses, ids = session_of(world, "z")
    allow(world, ids)
    rev = world.revise([{"step": "curate"}]).revision
    world.ds.meta.put(Event(workspace_id=ses.workspace_id, type=state, session_id=ses.id))
    for read in (
        lambda: training_view(world.ds, rev),
        lambda: check_revision(world.ds, rev),
        lambda: store_stats(world.ds, rev),
    ):
        with pytest.raises(RevisionRefused, match="being deleted by retention"):
            read()
    with pytest.raises(ExportRefused, match="being deleted by retention"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert "being deleted by retention" in use_problem(world.ds, rev, rev.episode_ids[0])


def test_recovery_aborts_an_interrupted_delete_when_dependents_now_exist(world):
    """Branch 1: a deleting event left behind, raw bytes still there, and a dependent that landed before the
    fence: the event becomes raw_session_delete_aborted and the session is kept (and writable again)."""
    ses, ids = session_of(world, "c")
    rev, drv = revision_of(world, ids)
    record_revision(world.ds, rev, drv)
    world.ds.meta.put(
        Event(
            workspace_id=ses.workspace_id, type=retention.DELETING, session_id=ses.id, data={"keys": [ses.raw_log_key]}
        )
    )  # its run died: no process named
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [v.reason for v in result.recovered] == ["has_dependents"]
    assert verdict(result, ses.id).reason == "has_dependents"
    assert world.ds.blob.exists(ses.raw_log_key)
    assert deleting_sessions(world.ds, [ses.id]) == []
    assert len(world.ds.meta.find(Event, type=retention.ABORTED)) == 1
    record_revision(world.ds, *revision_of(world, ids))  # the fence is lifted


def test_recovery_finishes_an_interrupted_delete_with_no_dependents(world):
    """Branch 2: nothing depends on it: the delete is finished and recorded."""
    ses, ids = session_of(world, "d")
    with Lease(world.ds) as lease:  # a run that is over: its lease is released
        retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [(v.session_id, v.reason) for v in result.recovered] == [(ses.id, "deleted")]
    assert not world.ds.blob.exists(ses.raw_log_key)
    assert [e.type for e in world.ds.meta.find(Event, session_id=ses.id) if e.type.startswith("raw_session")] == [
        retention.DELETED
    ]


def test_a_crash_in_the_blob_delete_is_finished_by_the_next_run(world, monkeypatch):
    ses, ids = session_of(world, "e")
    monkeypatch.setattr(world.ds.blob, "delete", lambda key: (_ for _ in ()).throw(OSError("disk gone")))
    with pytest.raises(OSError):
        retention.apply(world.ds, RULE, now_ns=NOW)
    assert deleting_sessions(world.ds, [ses.id]) == [ses.id]  # left behind, still fencing
    monkeypatch.undo()
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [v.reason for v in result.recovered] == ["deleted"] and not world.ds.blob.exists(ses.raw_log_key)


def test_a_deleting_event_of_a_live_run_is_left_alone(world):
    """Round 3: liveness is the run's lease, not a process id (more in test_retention_lease.py)."""
    ses, ids = session_of(world, "f")
    with Lease(world.ds) as live:
        retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, live)
        assert retention.recover(world.ds, now_ns=NOW) == []
        result = retention.apply(world.ds, RULE, now_ns=NOW)  # nor does a second run start deleting it
        assert verdict(result, ses.id).reason == "deleting" and verdict(result, ses.id).keep
    assert world.ds.blob.exists(ses.raw_log_key)
    assert len(world.ds.meta.find(Event, type=retention.DELETING)) == 1


# ---------------------------------------------------------------- Codex probe: an export naming an unknown session


def test_an_export_naming_a_session_no_store_holds_keeps_the_workspace(world):
    ses, ids = session_of(world, "g", n=2)
    other, _ = session_of(world, "h")
    world.ds.meta.put(
        Event(workspace_id=world.ws, type="dataset_exported", data={"session_ids": [ses.id, new_id("ses")]})
    )
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert all(v.keep for v in result.verdicts), result.render()
    assert verdict(result, other.id).reason == retention.UNRESOLVED


# ---------------------------------------------------------------- Grok self-check (round 2): blob keys, honest results


def _holder_like(src, now):
    from rplat.schema import Session

    data = src.model_dump()
    data.update(id=new_id("ses"), ended_at_ns=now, recovered_log_key=None, recovery_derivation_id=None)
    return Session.model_validate(data)


def test_a_session_taking_up_a_fenced_blob_key_is_refused(world, monkeypatch):
    """A session stored after the holder recheck, just before the blob delete, used to keep a key whose bytes
    were then deleted. The fence names the keys too: such a session is refused."""
    from rplat.schema import Session

    ses, _ = session_of(world, "k")
    new, refused = _holder_like(ses, NOW), []
    real = world.ds.blob.delete

    def delete(k):
        try:
            world.ds.meta.put(new)
        except Fenced as e:
            refused.append(str(e))
        return real(k)

    monkeypatch.setattr(world.ds.blob, "delete", delete)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert refused and f"key:{ses.raw_log_key}" in refused[0]
    assert world.ds.meta.try_get(Session, new.id) is None and verdict(result, ses.id).reason == "deleted"


def test_recovery_refuses_a_session_taking_up_the_key_it_deletes(world, monkeypatch):
    from rplat.schema import Session

    ses, _ = session_of(world, "kr")
    with Lease(world.ds) as lease:  # a run that is over: its lease is released
        retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease)
    new, refused = _holder_like(ses, NOW), []
    real = world.ds.blob.delete

    def delete(k):
        try:
            world.ds.meta.put(new)
        except Fenced:
            refused.append(1)
        return real(k)

    monkeypatch.setattr(world.ds.blob, "delete", delete)
    assert [v.reason for v in retention.recover(world.ds, now_ns=NOW)] == ["deleted"]
    assert refused and world.ds.meta.try_get(Session, new.id) is None


def test_a_holder_outside_the_meta_store_after_the_delete_is_reported(world, tmp_path, monkeypatch):
    """The index is not behind the fence: a session indexed with the key during the delete is reported loudly."""
    ses, _ = session_of(world, "ki")
    real = world.ds.blob.delete

    def delete(k):
        p, _ = record_session(tmp_path / "late.mcap", pattern_specs(1), ws=world.ws)
        world.index.ingest(p, raw_log_key=ses.raw_log_key)
        return real(k)

    monkeypatch.setattr(world.ds.blob, "delete", delete)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    v = verdict(result, ses.id)
    assert v.reason == "deleted" and "is also session" in v.detail
    late = world.ds.meta.find(Event, type=retention.LATE)
    assert len(late) == 1 and late[0].data["key_holder"] and late[0].severity == "error"


def test_a_check_that_cannot_run_after_the_delete_is_not_reported_as_clean(world, monkeypatch):
    ses, _ = session_of(world, "u")
    real = retention.dependents

    def dependents(ds, session_ids=None):
        if not ds.blob.exists(ses.raw_log_key):
            raise LookupError("episode index unreadable")
        return real(ds, session_ids)

    monkeypatch.setattr(retention, "dependents", dependents)
    v = verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id)
    assert v.reason == "deleted" and "could not run" in v.detail and "unreadable" in v.detail
    assert world.ds.meta.find(Event, type=retention.LATE)[0].data["unchecked"]
