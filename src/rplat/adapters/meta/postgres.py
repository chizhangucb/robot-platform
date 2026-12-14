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
        self._open(sqlalchemy_url(self.url), args)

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
