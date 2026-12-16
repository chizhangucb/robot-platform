"""In-memory meta store. Stores JSON, never the live object, so a caller cannot change a stored record."""
from __future__ import annotations

import contextlib
import itertools
import json
import threading
from typing import Any, Callable

from rplat.slots import MetaStore, register


class _Shared:
    """The data several store instances share, as one database file would be."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.rows: dict[tuple[str, str], tuple[str, Any, int]] = {}  # (kind, id) -> (json, created_at, seq)
        self.seq = itertools.count()
        self.ledgers: dict[str, Any] = {}
        self.links: dict[str, dict[str, tuple[str, str, str]]] = {}  # dst id -> src id -> (kind, workspace, path)
        self.spent: dict[str, int] = {}  # token id -> expiry
        self.versions: dict[tuple[str, str], int] = {}  # (kind, id) -> how many times it was written
        self.fences: dict[str, dict[str, str | None]] = {}  # fenced id -> fence event id -> its session
        self.key = f"fake:{id(self)}"


class _FakeSpent:
    """Spent start tokens shared by every ``reopen``, as the SQL adapters keep them in the database."""

    def __init__(self, db: "_Shared"):
        self._db = db
        self.key = db.key

    def is_spent(self, token_id: str) -> bool:
        with self._db.lock:
            return token_id in self._db.spent

    def spend(self, token_id: str, expires_at_ns: int, now_ns: int) -> bool:
        with self._db.lock:
            for t in [t for t, exp in self._db.spent.items() if exp <= now_ns]:
                del self._db.spent[t]
            if token_id in self._db.spent:
                return False
            self._db.spent[token_id] = expires_at_ns
            return True


@register("meta", "fake")
class FakeMetaStore(MetaStore):
    """Records as JSON in a dict, shared by every ``reopen``. Tests only."""

    FAKE = True

    def __init__(self, _shared: _Shared | None = None):
        self._db = _shared or _Shared()
        self._before_write: Callable[[], None] | None = None  # test seam: runs before the check and write

    def reopen(self) -> "FakeMetaStore":
        return FakeMetaStore(self._db)

    @property
    def store_key(self) -> str:
        return self._db.key

    @contextlib.contextmanager
    def hold_writes(self, timeout_s: float):
        """The SQL adapters' ``hold_writes``: the lock every write takes, within ``timeout_s`` or ``WritesBusy``."""
        from rplat.store.integrity import WritesBusy

        if not self._db.lock.acquire(timeout=max(0.0, timeout_s)):
            raise WritesBusy(f"the meta store's write lock was not free within {timeout_s:g} s")
        try:
            yield lambda: iter([(k, i, row[0]) for (k, i), row in list(self._db.rows.items())])
        finally:
            self._db.lock.release()

    def usage_ledger(self, store: str):
        """The storage quota's in-memory usage for one blob store, shared by every ``reopen``."""
        from rplat.store.quota import MemoryLedger

        with self._db.lock:
            return self._db.ledgers.setdefault(store, MemoryLedger())

    def spent_tokens(self):
        return _FakeSpent(self._db)

    def referrers(self, dst_id, workspace_id=None):
        with self._db.lock:
            found = [(k, src, path) for src, (k, ws, path) in self._db.links.get(dst_id, {}).items()
                     if workspace_id is None or ws == workspace_id]
        return sorted(found, key=lambda r: (r[0], r[1]))

    def _set_links(self, record) -> None:
        from rplat.store.integrity import fence_ids, fence_owner, refs_of, touches_fences

        for srcs in self._db.links.values():
            srcs.pop(record.id, None)
        for dst, path in refs_of(record).items():
            self._db.links.setdefault(dst, {})[record.id] = (record.record_kind(), record.workspace_id, path)
        if touches_fences(record):
            for srcs in self._db.fences.values():
                srcs.pop(record.id, None)
            for dst in fence_ids(record) or ():
                self._db.fences.setdefault(dst, {})[record.id] = fence_owner(record)

    def _check_fence(self, record) -> None:
        """Refuse a record that depends on a fenced id. Called under the lock, right before the write."""
        from rplat.store.integrity import Fenced, dependent_refs, fenced_hits

        owners = {r: set(self._db.fences[r].values()) for r in dependent_refs(record) if self._db.fences.get(r)}
        hits = fenced_hits(record, owners)
        if hits:
            raise Fenced(record, hits)

    def get_versioned(self, cls, id):
        with self._db.lock:
            return self.get(cls, id), self._db.versions[(cls.record_kind(), id)]

    def put_expecting(self, record, version: int):
        from rplat.schema import WriteOnce
        from rplat.store.integrity import StaleVersion

        if isinstance(record, WriteOnce):
            raise TypeError(f"{record.record_kind()} is write-once: it has no versions to expect")
        with self._db.lock:
            key = (record.record_kind(), record.id)
            if key not in self._db.rows:
                raise KeyError(f"{key[0]} {key[1]} not found")
            if self._db.versions[key] != version:
                raise StaleVersion(f"{key[0]} {key[1]} changed since it was read "
                                   f"(version {self._db.versions[key]}, expected {version})")
            return self.put(record)

    def put_if_unmoved(self, record, expect):
        """Insert ``record`` as a new row (or nothing; an existing row must be equal) only if every ``(kind, id)``
        in ``expect`` is still at its version (``None``: not stored), under the one lock every write takes
        (``StaleVersion`` if any moved)."""
        from rplat.store.integrity import StaleVersion

        with self._db.lock:
            moved = sorted(k for k, v in expect.items() if self._db.versions.get(k) != v)
            if moved:
                raise StaleVersion("written since they were read: " + ", ".join(
                    f"{k} {i} (version {self._db.versions.get((k, i))}, expected {expect[(k, i)]})"
                    for k, i in moved))
            if record is None:
                return None
            old = self._db.rows.get((record.record_kind(), record.id))
            if old is not None:
                if type(record).model_validate_json(old[0]) == record:
                    return record
                raise ValueError(f"{record.record_kind()} {record.id} is already stored, with other fields")
            return self.put(record)

    def put(self, record):
        from rplat.schema import WriteOnce
        from rplat.store.integrity import (
            chain_key,
            chain_problem,
            duplicate_message,
            foreign_message,
            frozen_changes,
            frozen_message,
            refs_by_kind,
        )

        if self._before_write is not None:
            self._before_write()
        kind, rid = record.record_kind(), record.id
        body = record.model_dump_json()
        cls = type(record)
        with self._db.lock:  # check and write under one lock: no other instance can slip in between
            for k, ids in refs_by_kind(record).items():
                for dst in ids:
                    if (row := self._db.rows.get((k, dst))) is not None and json.loads(row[0])[
                            "workspace_id"] != record.workspace_id:
                        raise ValueError(foreign_message(record, dst))
            old = self._db.rows.get((kind, rid))
            if old is not None:
                stored = cls.model_validate_json(old[0])
                if isinstance(record, WriteOnce):
                    if stored == record:
                        return record  # an equal record again: nothing changes
                    raise ValueError(f"{kind} {rid} is write-once and already stored")
                if stored.workspace_id != record.workspace_id or stored.created_at != record.created_at:
                    raise ValueError(f"{kind} {rid}: a put cannot change workspace_id or created_at")
                if bad := frozen_changes(stored, record):
                    raise ValueError(frozen_message(record, bad))
                self._check_fence(record)
                self._db.rows[(kind, rid)] = (body, stored.created_at, old[2])
            else:
                if isinstance(record, WriteOnce):
                    if problem := chain_problem(record, self._try_get):
                        raise ValueError(problem)
                    ck = chain_key(record)
                    if ck is not None and any(
                            o.workspace_id == record.workspace_id and chain_key(o) == ck
                            for o in (cls.model_validate_json(r[0]) for (k, _), r in self._db.rows.items()
                                      if k == kind)):
                        raise ValueError(duplicate_message(record))
                self._check_fence(record)
                self._db.rows[(kind, rid)] = (body, record.created_at, next(self._db.seq))
            self._db.versions[(kind, rid)] = self._db.versions.get((kind, rid), 0) + 1
            self._set_links(record)
        return record

    def _try_get(self, cls, id):
        row = self._db.rows.get((cls.record_kind(), id))
        return None if row is None else cls.model_validate_json(row[0])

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
