"""In-memory meta store. Stores JSON, never the live object, so a caller cannot change a stored record."""
from __future__ import annotations

import itertools
import threading
from typing import Any, Callable

from rplat.slots import MetaStore, register


class _Shared:
    """The data several store instances share, as one database file would be."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.rows: dict[tuple[str, str], tuple[str, Any, int]] = {}  # (kind, id) -> (json, created_at, seq)
        self.seq = itertools.count()
        self.ledger: Any = None


@register("meta", "fake")
class FakeMetaStore(MetaStore):
    """Records as JSON in a dict, shared by every ``reopen``. Tests only."""

    FAKE = True

    def __init__(self, _shared: _Shared | None = None):
        self._db = _shared or _Shared()
        self._before_write: Callable[[], None] | None = None  # test seam: runs before the check and write

    def reopen(self) -> "FakeMetaStore":
        return FakeMetaStore(self._db)

    def usage_ledger(self):
        """The storage quota's in-memory usage, shared by every ``reopen``."""
        from rplat.store.quota import MemoryLedger

        with self._db.lock:
            if self._db.ledger is None:
                self._db.ledger = MemoryLedger()
            return self._db.ledger

    def put(self, record):
        from rplat.schema import WriteOnce

        if self._before_write is not None:
            self._before_write()
        kind, rid = record.record_kind(), record.id
        body = record.model_dump_json()
        cls = type(record)
        with self._db.lock:  # check and write under one lock: no other instance can slip in between
            old = self._db.rows.get((kind, rid))
            if old is not None:
                stored = cls.model_validate_json(old[0])
                if isinstance(record, WriteOnce):
                    if stored == record:
                        return record  # an equal record again: nothing changes
                    raise ValueError(f"{kind} {rid} is write-once and already stored")
                if stored.workspace_id != record.workspace_id or stored.created_at != record.created_at:
                    raise ValueError(f"{kind} {rid}: a put cannot change workspace_id or created_at")
                self._db.rows[(kind, rid)] = (body, stored.created_at, old[2])
            else:
                self._db.rows[(kind, rid)] = (body, record.created_at, next(self._db.seq))
        return record

    def get(self, cls, id):
        with self._db.lock:
            row = self._db.rows.get((cls.record_kind(), id))
        if row is None:
            raise KeyError(f"{cls.record_kind()} {id} not found")
        return cls.model_validate_json(row[0])

    def find(self, cls, **where):
        kind = cls.record_kind()
        with self._db.lock:
            rows = sorted((r for (k, _), r in self._db.rows.items() if k == kind), key=lambda r: (r[1], r[2]))
        out = [cls.model_validate_json(r[0]) for r in rows]
        return [r for r in out if all(_get(r, k) == v for k, v in where.items())]

    def update(self, cls, id, **fields):
        with self._db.lock:
            new = self.get(cls, id).model_copy(update=fields)
            self.put(new)
            return new


def _get(obj: Any, dotted: str) -> Any:
    for part in dotted.split("__"):
        obj = obj.get(part) if isinstance(obj, dict) else getattr(obj, part, None)
    return obj
