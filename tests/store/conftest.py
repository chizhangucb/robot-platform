"""Shared by the store tests: a throwaway Postgres schema when a live Postgres is given (CHI-985).

Live Postgres runs only with ``RPLAT_PG_URL`` set and ``--force-enable-socket`` (CI's postgres job, or a local
container, see ``.github/workflows/ci.yml``). Everything lives in a schema dropped at the end.
"""

import os

import pytest


def pg_url(request) -> str:
    """The live Postgres URL, or skip with the unmet requirement named."""
    url = os.environ.get("RPLAT_PG_URL")
    if not url:
        pytest.skip("env:RPLAT_PG_URL not set")
    if not request.config.getoption("--force-enable-socket"):
        pytest.skip("talks to a real Postgres; run with --force-enable-socket")
    return url


@pytest.fixture
def pg_schema(request):
    """``(url, schema)``: a fresh, empty schema on the live Postgres, dropped afterwards."""
    import secrets

    from sqlalchemy import create_engine, text

    from rplat.adapters.meta.postgres import check_session_url, sqlalchemy_url

    url = pg_url(request)
    check_session_url(url)
    name = f"rplat_test_{secrets.token_hex(4)}"
    admin = create_engine(sqlalchemy_url(url), future=True)
    with admin.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{name}"'))
    try:
        yield url, name
    finally:
        with admin.begin() as c:
            c.execute(text(f'DROP SCHEMA "{name}" CASCADE'))
        admin.dispose()
