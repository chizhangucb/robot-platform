"""The fence (``rplat.store.integrity``): while a ``raw_session_deleting`` or ``raw_session_deleted`` event names an
id, every meta adapter refuses any record that depends on it, in the writer's own write. One enforcement point for
every writer, so a writer that forgets to check cannot land after retention's last look (C05 round 2)."""
import pytest

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.schema import (
    DatasetRevision,
    Derivation,
    Episode,
    Event,
    HeldOutSet,
    NormStats,
    Session,
    Trial,
    new_id,
)
from rplat.store.integrity import Fenced

WS, STA = new_id("ws"), new_id("sta")
SES, EP, EP2 = new_id("ses"), new_id("ep"), new_id("ep")


@pytest.fixture(params=["fake", "sqlite"])
def store(request, tmp_path):
    return FakeMetaStore() if request.param == "fake" else SQLiteStore(str(tmp_path / "m.sqlite"))


def fence(store, type="raw_session_deleting"):
    return store.put(Event(workspace_id=WS, type=type, session_id=SES, data={"fenced": [SES, EP]}))


def dependents():
    """One record of every kind that depends on the session or its episode (the writers C05 names)."""
    rid, did = new_id("ds"), new_id("drv")
    return {
        "trial": Trial(workspace_id=WS, plan_id=new_id("tp"), index=0, checkpoint_id=new_id("ck"), station_id=STA,
                       episode_id=EP, success=True),
        "revision": DatasetRevision(id=rid, workspace_id=WS, name="r", task_id=new_id("task"), episode_ids=(EP,),
                                    derivation_id=did),
        "derivation": Derivation(id=did, workspace_id=WS, operation="select", source_ids=(EP,), output_id=rid),
        "derived_episode": Episode(workspace_id=WS, session_id=SES, station_id=STA, index=0, derived_from=EP),
        "held_out_set": HeldOutSet(workspace_id=WS, name="h", task_id=new_id("task"), episode_ids=(EP,),
                                   locked_by=new_id("mem")),
        "stats": NormStats(workspace_id=WS, dataset_revision_id=rid, episode_ids=(EP,), names=("a",),
                           artifact_key="k", digest="0" * 64),
        "export_event": Event(workspace_id=WS, type="dataset_exported", data={"session_ids": [SES]}),
        "any_event": Event(workspace_id=WS, type="something_new", episode_id=EP),
    }


@pytest.mark.parametrize("kind", sorted(dependents()))
def test_every_kind_of_dependent_is_refused_while_the_session_is_fenced(store, kind):
    fence(store)
    rec = dependents()[kind]
    with pytest.raises(Fenced, match="retention is deleting"):
        store.put(rec)
    assert store.try_get(type(rec), rec.id) is None


@pytest.mark.parametrize("kind", sorted(dependents()))
def test_a_deleted_session_stays_fenced(store, kind):
    ev = fence(store)
    store.update(Event, ev.id, type="raw_session_deleted")
    with pytest.raises(Fenced):
        store.put(dependents()[kind])


@pytest.mark.parametrize("lifted", ["raw_session_delete_cancelled", "raw_session_delete_aborted"])
def test_a_cancelled_or_aborted_delete_lifts_the_fence(store, lifted):
    ev = fence(store)
    store.update(Event, ev.id, type=lifted)
    for rec in dependents().values():
        store.put(rec)


def test_an_update_that_would_depend_on_a_fenced_id_is_refused(store):
    t = store.put(Trial(workspace_id=WS, plan_id=new_id("tp"), index=0, checkpoint_id=new_id("ck"), station_id=STA,
                        episode_id=EP2, success=True))
    fence(store)
    with pytest.raises(Fenced):
        store.update(Trial, t.id, episode_id=EP)
    assert store.get(Trial, t.id).episode_id == EP2


def test_the_sessions_own_records_and_retentions_own_events_are_not_refused(store):
    fence(store)
    store.put(Session(id=SES, workspace_id=WS, station_id=STA, snapshot_id=new_id("snap"), snapshot_digest="0" * 64,
                      mode="sim", format_version="1", rplat_version="0", started_at_ns=1))
    store.put(Episode(id=EP, workspace_id=WS, session_id=SES, station_id=STA, index=0))  # captured: its own
    for t in ("dataset_refused", "dataset_export_cancelled", "raw_session_deleted_while_referenced",
              "raw_session_delete_cancelled"):
        store.put(Event(workspace_id=WS, type=t, session_id=SES, data={"ids": [EP]}))
    store.put(Event(workspace_id=WS, type="joint_limit", session_id=SES, episode_id=EP, topic="/events", sequence=0))


def test_an_unrelated_record_is_not_refused(store):
    fence(store)
    store.put(Trial(workspace_id=WS, plan_id=new_id("tp"), index=0, checkpoint_id=new_id("ck"), station_id=STA,
                    episode_id=EP2, success=True))


def _session(id, key):
    return Session(id=id, workspace_id=WS, station_id=STA, snapshot_id=new_id("snap"), snapshot_digest="0" * 64,
                   mode="sim", format_version="1", rplat_version="0", started_at_ns=1, raw_log_key=key)


def test_a_session_holding_a_fenced_key_is_refused_unless_it_is_the_one_being_deleted(store):
    store.put(Event(workspace_id=WS, type="raw_session_deleting", session_id=SES, data={"keys": ["sessions/a.mcap"]}))
    store.put(_session(SES, "sessions/a.mcap"))  # its own record: allowed
    other = new_id("ses")
    with pytest.raises(Fenced, match="key:sessions/a.mcap"):
        store.put(_session(other, "sessions/a.mcap"))
    store.put(_session(new_id("ses"), "sessions/b.mcap"))  # another key: allowed
