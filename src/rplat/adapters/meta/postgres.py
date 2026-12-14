"""Meta store in Postgres, including Supabase."""
from __future__ import annotations

import contextlib
import os
import re
import secrets
from pathlib import Path
from typing import Iterator

from rplat.adapters.meta._base import SQLBackedStore
from rplat.slots import register

_SCHEMA = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


TRANSACTION_POOLER_PORT = 6543  # Supabase's transaction pooler


def check_session_url(url: str) -> None:
    """Refuse the Supabase transaction pooler (port 6543). It hands each statement to a different server
    connection, so a ``search_path`` option, a multi-statement transaction and the compare-and-set on a row
    version are not safe there. Use the direct connection or the session pooler (port 5432)."""
    from urllib.parse import urlsplit

    try:
        port = urlsplit(url).port
    except ValueError:
        return  # a malformed url fails properly when it is opened
    if port == TRANSACTION_POOLER_PORT:
        raise ValueError(f"RPLAT_PG_URL uses port {TRANSACTION_POOLER_PORT} (the transaction pooler); "
                         "use the direct connection or the session pooler (port 5432)")


def sqlalchemy_url(url: str) -> str:
    for scheme in ("postgres://", "postgresql://"):
        if url.startswith(scheme):
            return "postgresql+psycopg://" + url[len(scheme):]
    return url


def rplat_tables() -> list:
    """Every table the SQL meta adapters create (records, links, the blob ledger, spent start tokens)."""
    from rplat.adapters.meta import _ledger, _spent
    from rplat.adapters.meta import _sql as sql

    return [*sql.Base.metadata.tables.values(), *_ledger._md.tables.values(), *_spent._md.tables.values()]


_RLS_HOOKED = False


def rls_on_create() -> None:
    """Turn on row level security in the same transaction that creates any rplat table on Postgres.

    Supabase serves every table in the schema through its REST API to the anon key and to every signed-in user;
    a table this adapter makes at run time (``create_all``) would be open there until the migration ran. With
    RLS on and no policy, only the owner (this connection) and the service role reach it."""
    global _RLS_HOOKED
    if _RLS_HOOKED:
        return
    from sqlalchemy import DDL, event

    for t in rplat_tables():
        event.listen(t, "after_create", DDL(f"ALTER TABLE {t.name} ENABLE ROW LEVEL SECURITY")
                     .execute_if(dialect="postgresql"))
    _RLS_HOOKED = True


def refuse_open_tables(engine) -> None:
    """Refuse to run on a schema holding an rplat table without row level security (made by an older rplat):
    apply ``supabase/migrations/20261215000000_login.sql`` first."""
    from sqlalchemy import text

    names = [t.name for t in rplat_tables()]
    with engine.connect() as c:
        rows = c.execute(text("SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                              "WHERE n.nspname = current_schema() AND c.relkind = 'r' "
                              "AND c.relname = ANY(:names) AND NOT c.relrowsecurity"), {"names": names}).all()
    if rows:
        engine.dispose()
        raise RuntimeError(f"tables {sorted(r[0] for r in rows)} have no row level security, so Supabase's REST API "
                           "serves them to anyone with the anon key; apply supabase/migrations first")


@register("meta", "postgres")
class PostgresStore(SQLBackedStore):
    """Records in Postgres (Supabase or any). ``schema`` puts the table in that schema instead of public."""

    REQUIRES = ("env:RPLAT_PG_URL", "pkg:psycopg")
    BLOCKS = "the shared server database"

    def __init__(self, url: str | None = None, schema: str | None = None):
        self.url = url or os.environ["RPLAT_PG_URL"]
        check_session_url(self.url)
        if schema is not None and not _SCHEMA.match(schema):
            raise ValueError(f"bad schema name {schema!r}")
        self.schema = schema
        args = {"options": f"-csearch_path={schema}"} if schema else None
        rls_on_create()
        self._open(sqlalchemy_url(self.url), args)
        refuse_open_tables(self.engine)

    def reopen(self) -> "PostgresStore":
        return PostgresStore(self.url, self.schema)

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["PostgresStore"]:
        """A throwaway schema ``rplat_conformance_<random>``, dropped with everything in it afterwards."""
        from sqlalchemy import create_engine, text

        url = os.environ["RPLAT_PG_URL"]
        check_session_url(url)
        schema = f"rplat_conformance_{secrets.token_hex(4)}"
        admin = create_engine(sqlalchemy_url(url), future=True)
        try:
            with admin.begin() as c:
                c.execute(text(f'CREATE SCHEMA "{schema}"'))
            store = cls(url, schema)
            try:
                yield store
            finally:
                store.engine.dispose()
                with admin.begin() as c:
                    c.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        finally:
            admin.dispose()
