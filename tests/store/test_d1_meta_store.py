"""D1: the SQL meta store's first open is safe to race (CHI-1027), and the fence backfill runs once per database
(CHI-999). Each test here failed on origin/main 2a11c1e."""

import threading

import pytest
from sqlalchemy import delete, event, func, select

from rplat.adapters.meta import _sql
from rplat.adapters.meta.postgres import PostgresStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.schema import Event, Trial, new_id
from rplat.store.integrity import Fenced

WS = new_id("ws")


@pytest.fixture(params=["sqlite", "postgres"])
def opener(request, tmp_path):
    """A function that opens a new store on one fresh database, as a new process would."""
    if request.param == "sqlite":
        path = str(tmp_path / "fresh.sqlite")
        made: list = []

        def open_sqlite():
            made.append(SQLiteStore(path))
            return made[-1]

        yield open_sqlite
        for s in made:
            s.engine.dispose()
    else:
        url, schema = request.getfixturevalue("pg_schema")
        made = []

        def open_pg():
            made.append(PostgresStore(url, schema))
            return made[-1]

        yield open_pg
        for s in made:
            s.engine.dispose()


def test_two_first_opens_of_a_new_database_both_succeed(opener):
    """CHI-1027: two rplat commands on a new home raced to create the tables, and one failed with "table records
    already exists". The second opener here runs exactly between the first one's check and its CREATE TABLE (the
    ``before_create`` hook fires after the check). Both must open, and both must work."""
    errors: list[BaseException] = []
    other: list = []

    def second_open():
        try:
            other.append(opener())
        except BaseException as e:  # noqa: BLE001 - reported by the assert below
            errors.append(e)

    def between_check_and_create(*_a, **_k):
        t = threading.Thread(target=second_open)
        t.start()
        t.join(timeout=3)  # on a fixed store the second opener waits for the first one's lock: no deadlock
        between_check_and_create.thread = t

    event.listen(_sql.Base.metadata, "before_create", between_check_and_create, once=True)
    try:
        first = opener()
    finally:
        if event.contains(_sql.Base.metadata, "before_create", between_check_and_create):
            event.remove(_sql.Base.metadata, "before_create", between_check_and_create)
    t = getattr(between_check_and_create, "thread", None)
    if t is not None:
        t.join(timeout=60)
    assert not errors, errors
    assert other, "the second open did not finish"
    trial = Trial(
        workspace_id=WS,
        plan_id=new_id("tp"),
        index=0,
        checkpoint_id=new_id("ck"),
        station_id=new_id("sta"),
        episode_id=new_id("ep"),
        success=True,
    )
    first.put(trial)
    assert other[0].get(Trial, trial.id) == trial
    assert other[0].spent_tokens().spend("tok_a", 2**62, 1)
    assert first.usage_ledger("blobs").used() == 0


# ---------------------------------------------------------------- CHI-999: the fence backfill runs once


def _no_scan(monkeypatch):
    def refuse(*_a):
        raise AssertionError("the open read every event body to rebuild fences again")

    monkeypatch.setattr(_sql.SQLRecords, "_fence_bodies", refuse)


def test_a_second_open_does_not_scan_the_events_again(tmp_path, monkeypatch):
    path = str(tmp_path / "m.sqlite")
    first = SQLiteStore(path)
    ses, ep = new_id("ses"), new_id("ep")
    first.put(Event(workspace_id=WS, type="raw_session_deleting", session_id=ses, data={"fenced": [ses, ep]}))
    _no_scan(monkeypatch)
    again = SQLiteStore(path)
    with pytest.raises(Fenced):  # the fence still holds: its rows were written with the event
        again.put(
            Trial(
                workspace_id=WS,
                plan_id=new_id("tp"),
                index=0,
                checkpoint_id=new_id("ck"),
                station_id=new_id("sta"),
                episode_id=ep,
                success=True,
            )
        )


def test_a_store_from_before_the_mark_is_backfilled_once_then_never_scanned(tmp_path, monkeypatch):
    """A database written by an rplat from before ``store_upgrades``: its fence events may have no fence rows (an
    rplat from before the fences table). The first open builds them and records it; later opens read nothing."""
    path = str(tmp_path / "m.sqlite")
    old = SQLiteStore(path)
    ses, ep = new_id("ses"), new_id("ep")
    old.put(Event(workspace_id=WS, type="raw_session_deleted", session_id=ses, data={"fenced": [ses, ep]}))
    with old.engine.begin() as c:  # as an old rplat left it: no fence rows, no mark
        c.execute(delete(_sql.Fence))
        c.execute(delete(_sql.Upgrade))
    old.engine.dispose()
    upgraded = SQLiteStore(path)
    with upgraded.engine.connect() as c:
        assert c.execute(select(func.count()).select_from(_sql.Fence)).scalar() == 2
        assert c.execute(select(_sql.Upgrade.name)).scalars().all() == [_sql.FENCE_BACKFILL]
    _no_scan(monkeypatch)
    again = SQLiteStore(path)
    with pytest.raises(Fenced):
        again.put(
            Trial(
                workspace_id=WS,
                plan_id=new_id("tp"),
                index=0,
                checkpoint_id=new_id("ck"),
                station_id=new_id("sta"),
                episode_id=ep,
                success=True,
            )
        )


def test_the_postgres_migrations_record_the_backfill(pg_schema, monkeypatch):
    """A schema made by the migrations alone already holds the mark: the adapter's first open scans nothing."""
    from test_postgres_live import _apply
    from sqlalchemy import create_engine

    from rplat.adapters.meta.postgres import sqlalchemy_url

    url, schema = pg_schema
    admin = create_engine(sqlalchemy_url(url), future=True)
    try:
        _apply(admin, schema)
    finally:
        admin.dispose()
    _no_scan(monkeypatch)
    store = PostgresStore(url, schema)
    try:
        assert store._db._upgraded(_sql.FENCE_BACKFILL)
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------- D1 round 2, G2: the migration's mark covers a scan

MARK_MIGRATION = "20261217000000_store_upgrades.sql"


def _run_migration(c, schema, name):
    """Apply one migration file in the open transaction of ``c``, as ``test_postgres_live._apply`` does."""
    from pathlib import Path

    from sqlalchemy import text

    c.execute(text(f'SET LOCAL search_path TO "{schema}"'))
    sql = (Path(__file__).resolve().parents[2] / "supabase" / "migrations" / name).read_text()
    for stmt in sql.split(";\n"):
        if "".join(ln for ln in stmt.splitlines() if not ln.strip().startswith("--")).strip():
            c.exec_driver_sql(stmt)


def _admin(url):
    from sqlalchemy import create_engine

    from rplat.adapters.meta.postgres import sqlalchemy_url

    return create_engine(sqlalchemy_url(url), future=True)


def test_a_deletion_stored_between_the_fence_migration_and_the_mark_stays_fenced(pg_schema):
    """Codex probe_migration_mark_gap: after 20261216000000_fences.sql, an rplat from before the fences table stores
    a deletion (its record and links, no fence rows). 20261217000000_store_upgrades.sql then wrote the mark without a
    scan, so no open ever built that deletion's fence rows and a dependent of the deleted episode was stored. The
    mark is now written in the same transaction as a scan that covers every event up to it."""
    from sqlalchemy import text
    from test_postgres_live import _apply

    url, schema = pg_schema
    admin = _admin(url)
    try:
        _apply(admin, schema, before=MARK_MIGRATION)
        old = PostgresStore(url, schema)
        ses, ep = new_id("ses"), new_id("ep")
        try:
            old.put(
                Event(
                    workspace_id=WS,
                    type="raw_session_deleted",
                    session_id=ses,
                    data={"fenced": [ses, ep], "keys": ["sessions/deleted.mcap"]},
                )
            )
            with old.engine.begin() as c:  # as the older rplat left it: no fence rows, no store_upgrades
                c.execute(delete(_sql.Fence))
                c.execute(text("DROP TABLE store_upgrades"))
        finally:
            old.engine.dispose()
        with admin.begin() as c:
            _run_migration(c, schema, MARK_MIGRATION)
    finally:
        admin.dispose()
    store = PostgresStore(url, schema)
    try:
        assert store._db._upgraded(_sql.FENCE_BACKFILL)
        with pytest.raises(Fenced):
            store.put(
                Trial(
                    workspace_id=WS,
                    plan_id=new_id("tp"),
                    index=0,
                    checkpoint_id=new_id("ck"),
                    station_id=new_id("sta"),
                    episode_id=ep,
                    success=True,
                )
            )
    finally:
        store.engine.dispose()


def test_no_event_lands_between_the_migrations_scan_and_its_mark(pg_schema):
    """The mark's migration holds every writer of ``records`` off until it commits, so no event can land after its
    scan and before its mark: a record written meanwhile waits (here, past a lock timeout)."""
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError
    from test_postgres_live import _apply

    url, schema = pg_schema
    admin, writer = _admin(url), _admin(url)
    try:
        _apply(admin, schema, before=MARK_MIGRATION)
        with admin.connect() as c:
            c.begin()
            _run_migration(c, schema, MARK_MIGRATION)  # scanned and marked, not yet committed
            with writer.connect() as w:
                w.execute(text(f'SET search_path TO "{schema}"'))
                w.execute(text("SET lock_timeout = '300ms'"))
                with pytest.raises(OperationalError, match="lock timeout"):
                    w.execute(
                        text("INSERT INTO records (kind, id, workspace_id, body) VALUES ('event', :id, :ws, '{}')"),
                        {"id": new_id("ev"), "ws": WS},
                    )
            c.commit()
    finally:
        admin.dispose()
        writer.dispose()
