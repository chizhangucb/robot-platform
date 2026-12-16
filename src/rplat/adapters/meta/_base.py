"""The light half of the SQL meta adapters: delegates to ``_sql.SQLRecords``, built on first use."""
from __future__ import annotations

from typing import Any

from rplat.slots import MetaStore


class SQLBackedStore(MetaStore):
    """A meta adapter whose records live in one SQL table (``rplat.adapters.meta._sql``)."""

    def _open(self, url: str, connect_args: dict[str, Any] | None = None) -> None:
        from rplat.adapters.meta._sql import SQLRecords

        self._db = SQLRecords(url, connect_args)

    @property
    def engine(self) -> Any:
        return self._db.engine

    @property
    def Session(self) -> Any:  # noqa: N802 (the SQLAlchemy session factory)
        return self._db.Session

    @property
    def store_key(self) -> str:
        """Names the database: a SQLite file by its real path, Postgres by host, port, database and schema."""
        return self._db.key

    def hold_writes(self, timeout_s: float) -> Any:
        """A context that holds every writer of the database off and yields a function listing every stored row
        as ``(kind, id, body)``, read under that hold. See ``SQLRecords.hold_writes``."""
        return self._db.hold_writes(timeout_s)

    def put(self, record):
        return self._db.put(record)

    def get(self, cls, id):
        return self._db.get(cls, id)

    def find(self, cls, **where):
        return self._db.find(cls, **where)

    def update(self, cls, id, **fields):
        return self._db.update(cls, id, **fields)

    def usage_ledger(self, store: str) -> Any:
        """The storage quota's usage for one blob store, in this same database (see ``rplat.store.quota``)."""
        from rplat.adapters.meta._ledger import SQLLedger

        return SQLLedger(self.engine, store)

    def get_versioned(self, cls, id):
        """``(record, row version)``: pass the version to ``put_expecting``."""
        return self._db.get_versioned(cls, id)

    def put_expecting(self, record, version: int):
        """Replace a stored mutable record only if it is still at ``version`` (``StaleVersion`` if it moved)."""
        return self._db.put_expecting(record, version)

    def put_if_unmoved(self, record, expect):
        """Store the write-once ``record`` (or nothing) only if every ``(kind, id)`` in ``expect`` is still at its
        version, under the database's write lock (``StaleVersion`` if any moved)."""
        return self._db.put_if_unmoved(record, expect)

    def referrers(self, dst_id: str, workspace_id: str | None = None) -> list[tuple[str, str, str]]:
        """``(kind, id, field path)`` of every stored record that names ``dst_id`` (lineage and impact queries)."""
        return self._db.referrers(dst_id, workspace_id)

    def referrers_many(self, dst_ids: list[str], workspace_id: str | None = None) -> list[tuple[str, str, str, str]]:
        """``referrers`` for many ids at once: ``(dst id, kind, id, field path)``."""
        return self._db.referrers_many(dst_ids, workspace_id)

    def spent_tokens(self) -> Any:
        """Spent start tokens in this same database (see ``rplat.store.spent``)."""
        return self._db.spent_tokens()
