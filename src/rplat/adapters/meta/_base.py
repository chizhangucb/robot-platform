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

    def put(self, record):
        return self._db.put(record)

    def get(self, cls, id):
        return self._db.get(cls, id)

    def find(self, cls, **where):
        return self._db.find(cls, **where)

    def update(self, cls, id, **fields):
        return self._db.update(cls, id, **fields)

    def usage_ledger(self) -> Any:
        """The storage quota's usage tables, in this same database (see ``rplat.store.quota``)."""
        if getattr(self, "_ledger", None) is None:
            from rplat.adapters.meta._ledger import SQLLedger

            self._ledger = SQLLedger(self.engine)
        return self._ledger
