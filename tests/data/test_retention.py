"""Retention never touches a raw session that anything still references, and deletes through the blob store."""
import pytest
from dataset_helpers import World
from export_helpers import allow, pattern_specs

from rplat.data import retention
from rplat.data.export import export_revision
from rplat.schema import DatasetRevision, Derivation, Event, HeldOutSet, NormStats, new_id

T0 = 1_800_000_000_000_000_000  # the recordings of the test helpers start here
NOW = T0 + 100 * 86400 * 10**9  # 100 days later: every session is over 30 days old
RULE = retention.Rule(older_than_days=30)


class RecordingBlob:
    """The blob store with every delete noted, so the test can show deletes go through its API."""

    def __init__(self, inner):
        self.inner, self.deleted = inner, []

    def delete(self, key):
        self.deleted.append(key)
        self.inner.delete(key)

    def __getattr__(self, name):
        return getattr(self.inner, name)


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path / "w")
    w.ds.blob = RecordingBlob(w.platform.blob)
    return w


def session_of(world, name, n=1):
    """A session with ``n`` episodes whose raw bytes also sit in the blob store under its key."""
    ids = world.add(pattern_specs(n), name=name)
    ses = world.ds.session(world.ds.episode(ids[0]).session_id)
    world.ds.blob.put(ses.raw_log_key, world.ds.session_path(ses.id).read_bytes())
    return ses, ids


def verdict(plan, sid):
    return next(v for v in plan.verdicts if v.session_id == sid)


def test_a_session_with_no_dependent_is_a_dry_run_candidate_and_nothing_is_deleted(world):
    ses, _ = session_of(world, "a")
    p = retention.plan(world.ds, RULE, now_ns=NOW)
    v = verdict(p, ses.id)
    assert v.reason == "deletable" and not v.keep and not p.applied
    assert world.ds.blob.exists(ses.raw_log_key) and world.ds.blob.deleted == []


def test_apply_deletes_through_the_blob_store_and_records_it(world):
    ses, _ = session_of(world, "a")
    keep, _ = session_of(world, "b")
    world.platform.meta.put(DatasetRevision(workspace_id=keep.workspace_id, name="r", task_id=world.task,
                                            episode_ids=(world.index.episodes(keep.id)[0].id,)))
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "deleted" and verdict(p, keep.id).reason == "has_dependents"
    assert world.ds.blob.deleted == [ses.raw_log_key] and not world.ds.blob.exists(ses.raw_log_key)
    assert world.ds.blob.exists(keep.raw_log_key)
    ev = world.platform.meta.find(Event, type="raw_session_deleted")
    assert len(ev) == 1 and ev[0].session_id == ses.id


def test_a_recent_session_is_kept(world):
    ses, _ = session_of(world, "a")
    ended = world.ds.session(ses.id).ended_at_ns
    p = retention.plan(world.ds, RULE, now_ns=ended + 86400 * 10**9)
    assert verdict(p, ses.id).reason == "recent"


def test_a_session_not_in_the_blob_store_is_never_touched(world):
    ids = world.add(pattern_specs(1), name="loose")  # its file is on disk but not a blob key
    sid = world.ds.episode(ids[0]).session_id
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, sid).reason == "not_in_blob_store" and world.ds.session_path(sid).is_file()
    assert world.ds.blob.deleted == []


def test_a_key_outside_the_blob_store_is_not_deleted(world, tmp_path):
    from dataset_helpers import record_session

    path, ids = record_session(tmp_path / "abs.mcap", pattern_specs(1))
    world.index.ingest(path)  # no raw_log_key given: the key is the absolute path of the file
    world.ds.refresh()
    ses = world.index.sessions()[0]
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "not_in_blob_store" and path.is_file() and world.ds.blob.deleted == []


# every kind of dependent protects its session ---------------------------------------------------


def make_revision(world, ses, ids):
    world.platform.meta.put(DatasetRevision(workspace_id=ses.workspace_id, name="r", task_id=world.task,
                                            episode_ids=tuple(ids)))


def make_derivation_from_session(world, ses, ids):
    world.platform.meta.put(Derivation(workspace_id=ses.workspace_id, operation="recover_unsealed", source_ids=(ses.id,),
                                       output_id=new_id("ses")))


def make_derivation_from_episode(world, ses, ids):
    world.platform.meta.put(Derivation(workspace_id=ses.workspace_id, operation="trim_idle", source_ids=(ids[0],),
                                       output_id=new_id("ep")))


def make_derived_episode(world, ses, ids):
    world.platform.meta.put(world.ds.episode(ids[0]).derive())


def make_held_out(world, ses, ids):
    world.platform.meta.put(HeldOutSet(workspace_id=ses.workspace_id, name="h", task_id=world.task,
                                       episode_ids=(ids[0],), locked_by=world.member))


def make_stats(world, ses, ids):
    world.platform.meta.put(NormStats(workspace_id=ses.workspace_id, dataset_revision_id=new_id("ds"),
                                      episode_ids=(ids[0],), digest="0" * 64))


def make_export_event(world, ses, ids):
    world.platform.meta.put(Event(workspace_id=ses.workspace_id, type="dataset_exported",
                                  data={"session_ids": [ses.id]}))


KINDS = {
    "revision": make_revision, "derivation": make_derivation_from_session,
    "derivation from episode": make_derivation_from_episode, "derived_episode": make_derived_episode,
    "held_out_set": make_held_out, "stats": make_stats, "export": make_export_event,
}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_every_kind_of_dependent_protects_its_session(world, kind):
    ses, ids = session_of(world, "a")
    other, _ = session_of(world, "b")
    KINDS[kind](world, ses, ids)
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "has_dependents", p.render()
    assert verdict(p, other.id).reason == "deleted"  # the rule still does its job on what nothing references
    assert world.ds.blob.exists(ses.raw_log_key) and ses.raw_log_key not in world.ds.blob.deleted
    assert world.ds.session_path(ses.id).is_file()


def test_the_kinds_are_the_ones_named_in_the_module():
    assert set(retention.KINDS) == {"revision", "derivation", "held_out_set", "stats", "export"}
    assert {k for k in KINDS if " " not in k} >= set(retention.KINDS) - {"stats", "export", "derivation"} | {"derived_episode"}


def test_a_real_revision_derivation_stats_and_export_protect_their_sessions(world, tmp_path):
    ses, ids = session_of(world, "a")
    allow(world, ids, ("lerobot",))
    done = world.revise([{"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"}],
                        sessions=[ses.id])
    deps = retention.dependents(world.ds)[ses.id]
    assert {"revision", "derivation", "stats"} <= set(deps)
    export_revision(world.ds, done.revision, "lerobot", tmp_path / "x")
    assert "export" in retention.dependents(world.ds)[ses.id]
    assert verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id).reason == "has_dependents"
    assert world.ds.blob.exists(ses.raw_log_key)


def test_an_export_event_names_the_sessions_it_was_made_from(world, tmp_path):
    ses, ids = session_of(world, "a")
    allow(world, ids, ("lerobot",))
    done = world.revise([{"step": "curate"}], sessions=[ses.id])
    export_revision(world.ds, done.revision, "lerobot", tmp_path / "x")
    deps = retention.dependents(world.ds)[ses.id]
    assert deps["export"]


def test_a_dependent_made_between_the_plan_and_the_apply_still_protects(world, monkeypatch):
    ses, ids = session_of(world, "a")
    real = retention.plan

    def plan_then_a_revision_lands(ds, rule, **kw):
        p = real(ds, rule, **kw)
        make_revision(world, ses, ids)
        return p

    monkeypatch.setattr(retention, "plan", plan_then_a_revision_lands)
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "has_dependents" and world.ds.blob.deleted == []


def test_a_reference_that_cannot_be_resolved_keeps_every_session_of_the_workspace(world):
    ses, ids = session_of(world, "a")
    other, _ = session_of(world, "b")
    world.platform.meta.put(DatasetRevision(workspace_id=ses.workspace_id, name="r", task_id=world.task,
                                            episode_ids=(new_id("ep"),)))  # names an episode no store holds
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    for sid in (ses.id, other.id):
        v = verdict(p, sid)
        assert v.reason == "unresolved" and v.keep and "in no store" in v.detail
    assert world.ds.blob.deleted == [] and world.ds.blob.exists(ses.raw_log_key)
    with pytest.raises(LookupError, match="in no store"):
        retention.dependents(world.ds, {ses.id})


def test_no_episode_index_means_nothing_is_deleted(world):
    ses, _ = session_of(world, "a")
    world.ds.mirror(world.index.episodes())  # the session is known to the meta store, its episodes only to the index
    world.ds.index = None
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "unresolved" and "no episode index" in verdict(p, ses.id).detail
    assert world.ds.blob.deleted == [] and world.ds.blob.exists(ses.raw_log_key)


def test_a_meta_store_with_no_reference_index_deletes_nothing(world):
    ses, _ = session_of(world, "a")

    class Bare:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            if name in ("referrers", "referrers_many"):
                raise AttributeError(name)
            return getattr(self.inner, name)

    world.ds.meta = Bare(world.platform.meta)
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "unresolved" and world.ds.blob.exists(ses.raw_log_key)


def test_a_features_hardware_proof_protects_the_bench_session(world):
    from rplat.schema.ops import FeatureStatus, Proof

    ses, _ = session_of(world, "bench")
    world.platform.meta.put(FeatureStatus(workspace_id=ses.workspace_id, feature="C05",
                                          hardware_proven=Proof(evidence="bench", by=world.member,
                                                                session_id=ses.id)))
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "has_dependents" and "feature_status" in verdict(p, ses.id).dependents
    assert world.ds.blob.exists(ses.raw_log_key)


def test_a_trial_that_names_an_episode_protects_its_session(world):
    from rplat.schema.measuring import Trial

    ses, ids = session_of(world, "trial")
    world.platform.meta.put(Trial(workspace_id=ses.workspace_id, plan_id=new_id("tp"), index=0,
                                  checkpoint_id=new_id("ck"), station_id=new_id("sta"), episode_id=ids[0],
                                  success=True))
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "has_dependents" and "trial" in verdict(p, ses.id).dependents
    assert world.ds.blob.exists(ses.raw_log_key)


def test_an_export_event_that_names_only_episodes_still_protects_the_session(world):
    ses, ids = session_of(world, "old")
    world.platform.meta.put(Event(workspace_id=ses.workspace_id, type="dataset_exported",
                                  data={"export_id": "x", "episode_ids": [ids[0]]}))
    assert verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id).reason == "has_dependents"
    assert world.ds.blob.exists(ses.raw_log_key)


def test_an_export_event_that_names_nothing_resolvable_keeps_everything(world):
    ses, _ = session_of(world, "old")
    world.platform.meta.put(Event(workspace_id=ses.workspace_id, type="dataset_exported", data={"export_id": "x"}))
    v = verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id)
    assert v.reason == "unresolved" and "names no session" in v.detail and world.ds.blob.exists(ses.raw_log_key)


def test_a_blob_key_that_a_kept_session_also_uses_is_never_deleted(world, tmp_path):
    """Two sessions indexed from files of the same name get the same key: deleting the unreferenced one's would
    delete the referenced one's bytes."""
    from dataset_helpers import record_session

    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    pa, ia = record_session(tmp_path / "x" / "session.mcap", pattern_specs(1))
    pb, ib = record_session(tmp_path / "y" / "session.mcap", pattern_specs(1))
    world.index.ingest(pa, raw_log_key="sessions/session.mcap")
    world.index.ingest(pb, raw_log_key="sessions/session.mcap")
    world.ds.refresh()
    sa = world.ds.episode(ia[0]).session_id
    sb = world.ds.episode(ib[0]).session_id
    world.ds.blob.put("sessions/session.mcap", pb.read_bytes())
    world.platform.meta.put(DatasetRevision(workspace_id=world.ds.session(sb).workspace_id, name="r",
                                            task_id=world.task, episode_ids=(ib[0],)))
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, sb).reason == "has_dependents"
    assert verdict(p, sa).reason == "shared_key" and sb in verdict(p, sa).detail
    assert world.ds.blob.exists("sessions/session.mcap") and world.ds.blob.deleted == []


def test_a_revision_that_lands_after_the_last_check_is_refused_not_stranded(world, monkeypatch):
    """The dependents check runs, a revision is recorded, then the delete: the revision's own write finds the
    delete marker and is refused, and the late dependent is reported."""
    from rplat.data.revision import RevisionRefused, record_revision

    ses, ids = session_of(world, "race")
    real = retention.dependents
    calls, refused = [], []

    def dependents(ds, s=None):
        out = real(ds, s)
        calls.append(1)
        if len(calls) == 2:  # the apply-time check just returned "none"; a revise commits right now
            rid, did = new_id("ds"), new_id("drv")
            drv = Derivation(id=did, workspace_id=ses.workspace_id, operation="select", source_ids=(ids[0],),
                             output_id=rid)
            rev = DatasetRevision(id=rid, workspace_id=ses.workspace_id, name="new", task_id=world.task,
                                  episode_ids=(ids[0],), derivation_id=did)
            try:
                record_revision(world.ds, rev, drv)
            except RevisionRefused as e:
                refused.append(str(e))
        return out

    monkeypatch.setattr(retention, "dependents", dependents)
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert len(refused) == 1 and "retention is deleting" in refused[0]  # the writer was told no
    # the meta store refused it in its own write (the fence), so nothing was stored and nothing is stranded
    assert world.platform.meta.find(DatasetRevision) == [] and world.platform.meta.find(Derivation) == []
    assert verdict(p, ses.id).reason == "deleted" and verdict(p, ses.id).late_dependents == {}
    assert world.platform.meta.find(Event, type="raw_session_deleted_while_referenced") == []


def test_a_revision_written_while_a_session_is_marked_deleting_is_refused(world):
    from rplat.data.revision import RevisionRefused, record_revision

    ses, ids = session_of(world, "a")
    from rplat.data.retention_lease import Lease

    with Lease(world.ds) as lease:
        retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease)  # retention's own marker: it fences
    rid, did = new_id("ds"), new_id("drv")
    drv = Derivation(id=did, workspace_id=ses.workspace_id, operation="select", source_ids=(ids[0],), output_id=rid)
    rev = DatasetRevision(id=rid, workspace_id=ses.workspace_id, name="n", task_id=world.task, episode_ids=(ids[0],),
                          derivation_id=did)
    with pytest.raises(RevisionRefused, match="retention is deleting"):
        record_revision(world.ds, rev, drv)
    assert world.platform.meta.try_get(DatasetRevision, rid) is None


def test_a_cancelled_delete_leaves_the_session_writable_again(world, monkeypatch):
    from rplat.data.revision import deleting_sessions

    ses, ids = session_of(world, "a")
    real = retention.plan
    monkeypatch.setattr(retention, "plan", lambda *a, **k: (lambda p: (make_revision(world, ses, ids), p)[1])(real(*a, **k)))
    p = retention.apply(world.ds, RULE, now_ns=NOW)  # a dependent lands after the plan: the apply cancels its marker
    assert verdict(p, ses.id).reason == "has_dependents"
    assert deleting_sessions(world.ds, [ses.id]) == []
    assert len(world.platform.meta.find(Event, type="raw_session_delete_cancelled")) == 1


def test_stale_partial_export_directories_are_reported(world, tmp_path):
    import subprocess

    dead = subprocess.Popen(["true"])
    dead.wait()
    out = tmp_path / "exports"
    out.mkdir()
    (out / f".lr.partial-{dead.pid}-5").mkdir()
    world.platform.meta.put(Event(workspace_id=new_id("ws"), type="dataset_exported",
                                  data={"path": str(out / "lr"), "session_ids": []}))
    session_of(world, "a")
    p = retention.plan(world.ds, RULE, now_ns=NOW)
    assert any(".lr.partial-" in x for x in p.partials)


def test_a_rule_with_no_age_keeps_everything(world):
    ses, _ = session_of(world, "a")
    p = retention.apply(world.ds, retention.Rule(), now_ns=NOW)
    assert verdict(p, ses.id).reason == "recent" and world.ds.blob.deleted == []


def test_the_workspace_filter_limits_candidates(world):
    ses, _ = session_of(world, "a")
    p = retention.apply(world.ds, retention.Rule(older_than_days=30, workspace_id=new_id("ws")), now_ns=NOW)
    assert p.verdicts == [] and world.ds.blob.exists(ses.raw_log_key)


def test_retention_calls_only_the_blob_api_to_delete():
    """Raw bytes are deleted through the blob API. The one file removal is a station's working copy of a key whose
    blob was just deleted (S3, CHI-980), bound to the recorded bytes in ``_drop_working_copies``."""
    import inspect
    import re
    from pathlib import Path

    pat = r"\.unlink\(|os\.remove|shutil\.rmtree|\.rmdir\("
    src = (Path(retention.__file__)).read_text()
    own = inspect.getsource(retention._drop_working_copies)
    assert len(re.findall(pat, src)) == len(re.findall(pat, own)) == 1
    assert "ds.blob.delete" in src
