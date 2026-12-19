"""supabase/migrations matches the tables the SQL adapters use, and the Postgres adapter refuses the transaction pooler."""

import re
from pathlib import Path

import pytest

MIGRATIONS = Path(__file__).resolve().parents[2] / "supabase" / "migrations"


def _sql() -> str:
    files = sorted(MIGRATIONS.glob("*.sql"))
    assert files, "no migrations"
    return "\n".join(f.read_text() for f in files).lower()


def _tables() -> dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r"create table if not exists (\w+) \((.*?)\n\);", _sql(), re.S)}


def _orm_tables():
    from rplat.adapters.meta import _ledger, _spent, _sql as sql

    return [*sql.Base.metadata.tables.values(), *_ledger._md.tables.values(), *_spent._md.tables.values()]


def test_every_table_and_column_is_in_a_migration():
    have = _tables()
    for t in _orm_tables():
        assert t.name in have, f"no migration creates {t.name}"
        for c in t.columns:
            assert re.search(rf"\b{c.name}\b", have[t.name]), f"{t.name}.{c.name} is not in the migration"
            assert (
                c.nullable
                == (
                    "not null"
                    not in next((ln for ln in have[t.name].splitlines() if re.match(rf"\s*{c.name}\s", ln)), "")
                )
                or c.primary_key
            ), f"{t.name}.{c.name} nullability differs"


def test_every_index_is_in_a_migration():
    sql = _sql()
    for t in _orm_tables():
        for ix in t.indexes:
            assert re.search(rf"index if not exists {ix.name}\b", sql), f"index {ix.name} is not in the migration"
            assert ("create unique index" in sql) or not ix.unique


def test_migrations_use_no_em_dash():
    assert chr(0x2014) not in "".join(f.read_text() for f in MIGRATIONS.glob("*.sql"))


@pytest.mark.parametrize(
    "url", ["postgresql://u:p@h:6543/postgres", "postgres://u:p@aws-0-x.pooler.supabase.com:6543/postgres"]
)
def test_the_transaction_pooler_is_refused(url):
    from rplat.adapters.meta.postgres import check_session_url

    with pytest.raises(ValueError, match="transaction pooler"):
        check_session_url(url)


@pytest.mark.parametrize("url", ["postgresql://u:p@db.x.supabase.co:5432/postgres", "postgresql://u:p@h/postgres", "x"])
def test_direct_and_session_urls_pass(url):
    from rplat.adapters.meta.postgres import check_session_url

    check_session_url(url)
