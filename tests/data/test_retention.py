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
    "derivation from episode": make_derivation_from_episode, "derived episode": make_derived_episode,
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


def test_a_store_that_cannot_be_read_deletes_nothing(world):
    ses, ids = session_of(world, "a")
    world.platform.meta.put(DatasetRevision(workspace_id=ses.workspace_id, name="r", task_id=world.task,
                                            episode_ids=(new_id("ep"),)))  # names an episode no store holds
    with pytest.raises(LookupError, match="in no store"):
        retention.apply(world.ds, RULE, now_ns=NOW)
    assert world.ds.blob.deleted == [] and world.ds.blob.exists(ses.raw_log_key)


def test_a_rule_with_no_age_keeps_everything(world):
    ses, _ = session_of(world, "a")
    p = retention.apply(world.ds, retention.Rule(), now_ns=NOW)
    assert verdict(p, ses.id).reason == "recent" and world.ds.blob.deleted == []


def test_the_workspace_filter_limits_candidates(world):
    ses, _ = session_of(world, "a")
    p = retention.apply(world.ds, retention.Rule(older_than_days=30, workspace_id=new_id("ws")), now_ns=NOW)
    assert p.verdicts == [] and world.ds.blob.exists(ses.raw_log_key)


def test_retention_calls_only_the_blob_api_to_delete():
    import re
    from pathlib import Path

    src = (Path(retention.__file__)).read_text()
    assert not re.search(r"\.unlink\(|os\.remove|shutil\.rmtree|\.rmdir\(", src)
    assert "ds.blob.delete" in src
