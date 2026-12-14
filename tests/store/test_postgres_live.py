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


def _apply(admin, name):
    from sqlalchemy import text

    with admin.begin() as c:
        c.execute(text(f'SET LOCAL search_path TO "{name}"'))
        for f in sorted(MIGRATIONS.glob("*.sql")):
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
