"""Live: the migrations applied to a throwaway schema of the real database, and the adapter used on them.

Skipped unless RPLAT_PG_URL is set and the run has --force-enable-socket. Everything it creates lives in a schema
named ``rplat_migration_<random>``, dropped at the end, so no row or table is left behind.
"""

import os
import secrets
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("RPLAT_PG_URL"), reason="env:RPLAT_PG_URL not set")
MIGRATIONS = Path(__file__).resolve().parents[2] / "supabase" / "migrations"


@pytest.fixture
def schema(request):
    if not request.config.getoption("--force-enable-socket"):
        pytest.skip("talks to a real service; run with --force-enable-socket")
    from sqlalchemy import create_engine, text

    from rplat.adapters.meta.postgres import check_session_url, sqlalchemy_url

    url = os.environ["RPLAT_PG_URL"]
    check_session_url(url)
    name = f"rplat_migration_{secrets.token_hex(4)}"
    admin = create_engine(sqlalchemy_url(url), future=True)
    with admin.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{name}"'))
    try:
        yield admin, name
    finally:
        with admin.begin() as c:
            c.execute(text(f'DROP SCHEMA "{name}" CASCADE'))
        admin.dispose()


def _apply(admin, name, before: str | None = None):
    """Apply the migrations (only those whose file name sorts before ``before``, when given)."""
    from sqlalchemy import text

    with admin.begin() as c:
        c.execute(text(f'SET LOCAL search_path TO "{name}"'))
        for f in sorted(MIGRATIONS.glob("*.sql")):
            if before is not None and f.name >= before:
                continue
            for stmt in f.read_text().split(";\n"):
                if "".join(ln for ln in stmt.splitlines() if not ln.strip().startswith("--")).strip():
                    c.exec_driver_sql(stmt)


def _columns(admin, name):
    from sqlalchemy import inspect

    insp = inspect(admin)
    return {t: sorted(c["name"] for c in insp.get_columns(t, schema=name)) for t in insp.get_table_names(schema=name)}


def test_migrations_apply_twice_and_the_adapter_works_on_them(schema):
    from rplat.adapters.meta.postgres import PostgresStore
    from rplat.schema import Station, Task, new_id

    admin, name = schema
    _apply(admin, name)
    _apply(admin, name)  # safe to run again
    made = _columns(admin, name)
    assert {"records", "links", "spent_tokens", "blob_ledger_stores", "blob_ledger_objects"} <= set(made)

    store = PostgresStore(os.environ["RPLAT_PG_URL"], name)
    try:
        ws = new_id("ws")
        st = store.put(Station(workspace_id=ws, name="live"))
        assert store.get(Station, st.id) == st
        v1 = store.put(Task(workspace_id=ws, key="k", name="k", success_criteria="x"))
        with pytest.raises(ValueError, match="already exists"):
            store.put(Task(workspace_id=ws, key="k", name="k", success_criteria="y"))
        assert store.referrers(v1.id) == []
        led = store.spent_tokens()
        import time

        n = time.time_ns()
        assert led.spend("tok_live", n + 60 * 10**9, n) and not led.spend("tok_live", n + 60 * 10**9, n)
        assert led.is_spent("tok_live")
        assert _columns(admin, name) == made, "the adapter changed a table the migration made"
    finally:
        store.engine.dispose()


def test_the_fences_migration_fences_what_an_old_store_deleted(schema):
    """C05 round 3, finding 3: a schema from before the fences table, holding a session deleted (and one mid-delete)
    then, is upgraded by the migration alone: its fence rows exist before any adapter opens it, the table has row
    level security, and a write naming a deleted session is then refused."""
    from sqlalchemy import text

    from rplat.adapters.meta.postgres import PostgresStore
    from rplat.schema import Event, Trial, new_id
    from rplat.store.integrity import Fenced, refs_of

    admin, name = schema
    _apply(admin, name, before="20261216000000_fences.sql")
    ws, gone, going, ep = new_id("ws"), new_id("ses"), new_id("ses"), new_id("ep")
    old = [
        Event(
            workspace_id=ws,
            type="raw_session_deleted",
            session_id=gone,
            data={"fenced": [gone, ep], "keys": ["sessions/gone.mcap", 7, ""]},
        ),
        Event(workspace_id=ws, type="raw_session_deleting", session_id=going, data={"keys": ["sessions/going.mcap"]}),
        Event(workspace_id=ws, type="raw_session_delete_cancelled", session_id=new_id("ses"), data={}),
    ]
    with admin.begin() as c:  # written as the adapter of that time wrote them: a record row and its links
        c.execute(text(f'SET LOCAL search_path TO "{name}"'))
        for e in old:
            c.execute(
                text(
                    "INSERT INTO records (kind, id, created_at, workspace_id, session_id, body, version) "
                    "VALUES ('event', :id, now(), :ws, :ses, :body, 1)"
                ),
                {"id": e.id, "ws": ws, "ses": e.session_id, "body": e.model_dump_json()},
            )
            for dst, path in refs_of(e).items():
                c.execute(
                    text(
                        "INSERT INTO links (src_id, dst_id, src_kind, workspace_id, path) "
                        "VALUES (:s, :d, 'event', :ws, :p)"
                    ),
                    {"s": e.id, "d": dst, "ws": ws, "p": path},
                )
    _apply(admin, name)
    _apply(admin, name)  # idempotent
    with admin.begin() as c:
        c.execute(text(f'SET LOCAL search_path TO "{name}"'))
        rows = sorted(tuple(r) for r in c.execute(text("SELECT dst_id, owner FROM fences")))
        rls = c.execute(
            text(
                "SELECT c.relrowsecurity FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = :n AND c.relname = 'fences'"
            ),
            {"n": name},
        ).scalar()
    assert rows == sorted(
        [(gone, gone), (ep, gone), ("key:sessions/gone.mcap", gone), (going, going), ("key:sessions/going.mcap", going)]
    ), rows
    assert rls is True
    store = PostgresStore(os.environ["RPLAT_PG_URL"], name)
    try:
        with pytest.raises(Fenced):
            store.put(
                Trial(
                    workspace_id=ws,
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
