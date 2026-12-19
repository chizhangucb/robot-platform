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


@pytest.fixture(params=["fake", "sqlite", "postgres"])
def store(request, tmp_path):
    """Every meta adapter. Postgres runs against a live database (CHI-985: ``RPLAT_PG_URL`` and
    ``--force-enable-socket``, as CI's postgres job does), in a schema of its own, dropped afterwards."""
    if request.param == "fake":
        yield FakeMetaStore()
    elif request.param == "sqlite":
        yield SQLiteStore(str(tmp_path / "m.sqlite"))
    else:
        from rplat.adapters.meta.postgres import PostgresStore

        url, schema = request.getfixturevalue("pg_schema")
        s = PostgresStore(url, schema)
        try:
            yield s
        finally:
            s.engine.dispose()


def fence(store, type="raw_session_deleting"):
    return store.put(Event(workspace_id=WS, type=type, session_id=SES, data={"fenced": [SES, EP]}))


def dependents():
    """One record of every kind that depends on the session or its episode (the writers C05 names)."""
    rid, did = new_id("ds"), new_id("drv")
    return {
        "trial": Trial(
            workspace_id=WS,
            plan_id=new_id("tp"),
            index=0,
            checkpoint_id=new_id("ck"),
            station_id=STA,
            episode_id=EP,
            success=True,
        ),
        "revision": DatasetRevision(
            id=rid, workspace_id=WS, name="r", task_id=new_id("task"), episode_ids=(EP,), derivation_id=did
        ),
        "derivation": Derivation(id=did, workspace_id=WS, operation="select", source_ids=(EP,), output_id=rid),
        "derived_episode": Episode(workspace_id=WS, session_id=SES, station_id=STA, index=0, derived_from=EP),
        "held_out_set": HeldOutSet(
            workspace_id=WS, name="h", task_id=new_id("task"), episode_ids=(EP,), locked_by=new_id("mem")
        ),
        "stats": NormStats(
            workspace_id=WS, dataset_revision_id=rid, episode_ids=(EP,), names=("a",), artifact_key="k", digest="0" * 64
        ),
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
    t = store.put(
        Trial(
            workspace_id=WS,
            plan_id=new_id("tp"),
            index=0,
            checkpoint_id=new_id("ck"),
            station_id=STA,
            episode_id=EP2,
            success=True,
        )
    )
    fence(store)
    with pytest.raises(Fenced):
        store.update(Trial, t.id, episode_id=EP)
    assert store.get(Trial, t.id).episode_id == EP2


def test_the_sessions_own_records_and_retentions_own_events_are_not_refused(store):
    fence(store)
    store.put(
        Session(
            id=SES,
            workspace_id=WS,
            station_id=STA,
            snapshot_id=new_id("snap"),
            snapshot_digest="0" * 64,
            mode="sim",
            format_version="1",
            rplat_version="0",
            started_at_ns=1,
        )
    )
    store.put(Episode(id=EP, workspace_id=WS, session_id=SES, station_id=STA, index=0))  # captured: its own
    for t in (
        "dataset_refused",
        "dataset_export_cancelled",
        "raw_session_deleted_while_referenced",
        "raw_session_delete_cancelled",
    ):
        store.put(Event(workspace_id=WS, type=t, session_id=SES, data={"ids": [EP]}))
    store.put(Event(workspace_id=WS, type="joint_limit", session_id=SES, episode_id=EP, topic="/events", sequence=0))


def test_an_unrelated_record_is_not_refused(store):
    fence(store)
    store.put(
        Trial(
            workspace_id=WS,
            plan_id=new_id("tp"),
            index=0,
            checkpoint_id=new_id("ck"),
            station_id=STA,
            episode_id=EP2,
            success=True,
        )
    )


def _session(id, key):
    return Session(
        id=id,
        workspace_id=WS,
        station_id=STA,
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        format_version="1",
        rplat_version="0",
        started_at_ns=1,
        raw_log_key=key,
    )


def test_a_session_holding_a_fenced_key_is_refused_unless_it_is_the_one_being_deleted(store):
    store.put(Event(workspace_id=WS, type="raw_session_deleting", session_id=SES, data={"keys": ["sessions/a.mcap"]}))
    store.put(_session(SES, "sessions/a.mcap"))  # its own record: allowed
    other = new_id("ses")
    with pytest.raises(Fenced, match="key:sessions/a.mcap"):
        store.put(_session(other, "sessions/a.mcap"))
    store.put(_session(new_id("ses"), "sessions/b.mcap"))  # another key: allowed


# ---------------------------------------------------------------- C05 round 3, finding 3: an upgrade keeps the fences


def _pre_fence(path):
    """A store as an rplat from before the fences table left it: records and links, no fences table (and so no
    ``store_upgrades`` either, which came after it)."""
    import sqlite3

    old = SQLiteStore(path)
    yield old
    old.engine.dispose()
    with sqlite3.connect(path) as c:
        c.execute("DROP TABLE fences")
        c.execute("DROP TABLE store_upgrades")


def _upgraded(tmp_path, *events):
    path = str(tmp_path / "old.sqlite")
    gen = _pre_fence(path)
    old = next(gen)
    for e in events:
        old.put(e)
    next(gen, None)
    return SQLiteStore(path)


def test_upgrade_existing_deleted_event(tmp_path):
    """Codex round 3: the fences table started empty on an upgrade, so a trial naming a deleted episode was
    accepted. Opening the old store now builds the fence rows from the deletion events it holds."""
    new = _upgraded(
        tmp_path, Event(workspace_id=WS, type="raw_session_deleted", session_id=SES, data={"fenced": [SES, EP]})
    )
    with pytest.raises(Fenced):
        new.put(dependents()["trial"])


def test_upgrade_legacy_deletion_event_fences_session(tmp_path):
    """A deletion event that names only its session and keys (round 1 shape) fences the session and its keys."""
    from rplat.schema import CheckException

    new = _upgraded(
        tmp_path,
        Event(
            workspace_id=WS,
            type="raw_session_deleted",
            session_id=SES,
            data={"keys": ["sessions/deleted.mcap"], "older_than_days": 30},
        ),
    )
    with pytest.raises(Fenced):
        new.put(CheckException(workspace_id=WS, check="check", skipped_by=new_id("mem"), reason="t", session_id=SES))
    with pytest.raises(Fenced, match="key:sessions/deleted.mcap"):
        new.put(_session(new_id("ses"), "sessions/deleted.mcap"))


def test_upgrade_of_a_mid_delete_store_fences_and_is_idempotent(tmp_path):
    """A ``raw_session_deleting`` event (a delete under way at the upgrade) fences too; opening again adds no row
    and fails nothing; a cancelled delete is not a fence."""
    from sqlalchemy import func, select

    from rplat.adapters.meta._sql import Fence

    other = new_id("ses")
    new = _upgraded(
        tmp_path,
        Event(workspace_id=WS, type="raw_session_deleting", session_id=SES, data={"fenced": [SES, EP]}),
        Event(workspace_id=WS, type="raw_session_delete_cancelled", session_id=other, data={"fenced": [other]}),
    )
    count = select(func.count()).select_from(Fence)
    with new.engine.connect() as c:
        n = c.execute(count).scalar()
    again = new.reopen()
    with again.engine.connect() as c:
        assert c.execute(count).scalar() == n
    with pytest.raises(Fenced):
        again.put(dependents()["revision"])
    again.put(Event(workspace_id=WS, type="new_consumer", data={"session": other}))  # not fenced


def _during_the_scan(store, write):
    """Run ``write`` from another thread while ``store``'s backfill scans, and report whether it had to wait for
    the backfill's transaction (it is still running a second later)."""
    import threading

    real = store._db._fence_bodies
    seen: dict = {}

    def scan(s):
        t = threading.Thread(target=lambda: seen.setdefault("out", _try(write)))
        t.start()
        t.join(timeout=1.0)
        seen["waited"], seen["thread"] = t.is_alive(), t
        return real(s)

    store._db._fence_bodies = scan
    return seen


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - the test inspects what it was
        return e


def test_a_backfill_never_puts_back_a_fence_cancelled_meanwhile(two):
    """Grok round 3: the backfill read the fence events, then inserted their rows in a later transaction, so a
    cancel landing between the two was undone (the session stayed fenced for good). The scan now runs inside the
    backfill's own locked transaction: a cancel sent during it waits, then lands after, and the lift is real."""
    from sqlalchemy import delete, func, select

    from rplat.adapters.meta._sql import Fence, Upgrade

    a, b = two
    ev = fence(a)
    with a.engine.begin() as c:  # a database whose backfill has not run yet (CHI-999: it runs once)
        c.execute(delete(Upgrade))
    seen = _during_the_scan(a, lambda: b.update(Event, ev.id, type="raw_session_delete_cancelled"))
    a._db._backfill_fences()
    seen["thread"].join(60)
    assert seen["waited"], "the cancel did not wait for the backfill's transaction"
    assert isinstance(seen["out"], Event), seen["out"]
    with a.engine.connect() as c:
        assert c.execute(select(func.count()).select_from(Fence)).scalar() == 0
    b.put(dependents()["trial"])  # the lift is real


def test_an_event_written_during_the_backfill_scan_waits_for_it(two):
    """Grok, D1 self-check: the scan ran before the backfill's transaction, so an event written in between by a
    build from before the fences table (no fence rows of its own) was never fenced, and the mark then stopped every
    later scan. Now such a write waits until the scan, the rows and the mark have committed together."""
    from sqlalchemy import delete, insert

    from rplat.adapters.meta._sql import Row, Upgrade

    a, b = two
    with a.engine.begin() as c:
        c.execute(delete(Upgrade))
    late = Event(workspace_id=WS, type="raw_session_deleted", session_id=SES, data={"fenced": [SES, EP]})

    def old_build_write():
        with b.engine.begin() as c:  # as an rplat from before the fences table wrote it: the row alone
            c.execute(
                insert(Row).values(
                    kind="event",
                    id=late.id,
                    created_at=late.created_at,
                    workspace_id=WS,
                    session_id=SES,
                    body=late.model_dump_json(),
                    version=1,
                )
            )
        return "written"

    seen = _during_the_scan(a, old_build_write)
    a._db._backfill_fences()
    seen["thread"].join(60)
    assert seen["waited"], "a write landed inside the backfill's scan"
    assert seen["out"] == "written"


# ---------------------------------------------------------------- CHI-985: the fence lock across two connections


@pytest.fixture(params=["sqlite", "postgres"])
def two(request, tmp_path):
    """Two store instances on one database, as two processes would hold them."""
    if request.param == "sqlite":
        a = SQLiteStore(str(tmp_path / "m.sqlite"))
    else:
        from rplat.adapters.meta.postgres import PostgresStore

        url, schema = request.getfixturevalue("pg_schema")
        a = PostgresStore(url, schema)
    b = a.reopen()
    try:
        yield a, b
    finally:
        a.engine.dispose()
        b.engine.dispose()


def _paused(store, when):
    """Pause ``store``'s write transaction of a record for which ``when(record)`` holds, right after its fence
    check and link rows, before its commit. Returns (inside, go) events."""
    import threading

    inside, go = threading.Event(), threading.Event()
    real = store._db._set_links

    def set_links(s, record):
        real(s, record)
        if when(record):
            inside.set()
            assert go.wait(30), "never released"

    store._db._set_links = set_links
    return inside, go


def _run(fn):
    import threading

    out: list = []

    def body():
        try:
            out.append(fn())
        except Exception as e:  # noqa: BLE001 - the test inspects what it was
            out.append(e)

    t = threading.Thread(target=body)
    t.start()
    return t, out


def test_a_dependent_written_while_a_fence_commits_waits_then_is_refused(two):
    """The fence's transaction is open (its rows written, not committed). A trial written through another
    connection waits for it (Postgres: its SHARE lock on fences waits for the fence's ROW EXCLUSIVE), then sees the
    fence and is refused. Nothing is stored."""
    a, b = two
    inside, go = _paused(a, lambda r: getattr(r, "type", None) == "raw_session_deleting")
    tf, fout = _run(lambda: fence(a))
    assert inside.wait(30)
    trial = dependents()["trial"]
    tt, tout = _run(lambda: b.put(trial))
    tt.join(timeout=1.0)
    assert tt.is_alive(), f"the trial did not wait for the fence's transaction: {tout}"
    go.set()
    tf.join(30)
    tt.join(60)
    assert fout and isinstance(fout[0], Event), fout
    assert tout and isinstance(tout[0], Fenced), tout
    assert b.try_get(Trial, trial.id) is None and a.try_get(Trial, trial.id) is None


def test_a_fence_written_while_a_dependent_commits_waits_and_the_dependent_lands_first(two):
    """The other order: a trial's transaction is open past its fence check. The fence write waits for it, so the
    trial commits first and is there for retention's recheck, which runs after the fence commits."""
    a, b = two
    trial = dependents()["trial"]
    inside, go = _paused(b, lambda r: r.id == trial.id)
    tt, tout = _run(lambda: b.put(trial))
    assert inside.wait(30)
    tf, fout = _run(lambda: fence(a))
    tf.join(timeout=1.0)
    assert tf.is_alive(), f"the fence did not wait for the dependent's transaction: {fout}"
    go.set()
    tt.join(30)
    tf.join(60)
    assert tout == [trial] and fout and isinstance(fout[0], Event), (tout, fout)
    assert a.get(Trial, trial.id) == trial  # visible to the recheck
