"""Live: the Postgres meta store never leaves an rplat table open to Supabase's REST API.

Skipped unless RPLAT_PG_URL is set and the run has --force-enable-socket. Everything lives in schemas named
``rplat_rls_<random>``, dropped at the end.

- A fresh schema with no migration: the store makes its tables at run time, each with row level security on.
- A schema holding a table made without it (an older rplat): the store refuses to open.
"""

import os
import secrets

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("RPLAT_PG_URL"), reason="env:RPLAT_PG_URL not set")


@pytest.fixture
def admin(request):
    if not request.config.getoption("--force-enable-socket"):
        pytest.skip("talks to a real service; run with --force-enable-socket")
    from sqlalchemy import create_engine, text

    from rplat.adapters.meta.postgres import check_session_url, sqlalchemy_url

    url = os.environ["RPLAT_PG_URL"]
    check_session_url(url)
    eng = create_engine(sqlalchemy_url(url), future=True)
    made = []

    def schema():
        name = f"rplat_rls_{secrets.token_hex(4)}"
        with eng.begin() as c:
            c.execute(text(f'CREATE SCHEMA "{name}"'))
        made.append(name)
        return name

    try:
        yield eng, schema, url
    finally:
        with eng.begin() as c:
            for name in made:
                c.execute(text(f'DROP SCHEMA "{name}" CASCADE'))
        eng.dispose()


def test_tables_made_at_run_time_have_row_level_security(admin):
    from sqlalchemy import text

    from rplat.adapters.meta.postgres import PostgresStore, rplat_tables

    eng, schema, url = admin
    name = schema()
    store = PostgresStore(url, name)
    store.spent_tokens()
    store.usage_ledger("rls-test")
    store.engine.dispose()
    with eng.connect() as c:
        rows = dict(
            c.execute(
                text(
                    "SELECT c.relname, c.relrowsecurity FROM pg_class c JOIN pg_namespace n "
                    "ON n.oid = c.relnamespace WHERE n.nspname = :s AND c.relkind = 'r'"
                ),
                {"s": name},
            ).all()
        )
    assert {t.name for t in rplat_tables()} <= set(rows) and all(rows.values()), rows


def test_an_open_table_stops_the_store(admin):
    from sqlalchemy import text

    from rplat.adapters.meta.postgres import PostgresStore

    eng, schema, url = admin
    name = schema()
    with eng.begin() as c:
        c.execute(
            text(
                f'CREATE TABLE "{name}".spent_tokens (token_id varchar(40) primary key, '
                "expires_at_ns bigint not null, spent_at_ns bigint not null)"
            )
        )
    with pytest.raises(RuntimeError, match="no row level security"):
        PostgresStore(url, name)
