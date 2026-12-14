"""Workspace scoping in the store: a ``ScopedStore`` can only see and write one workspace's records.

``scoped(meta, workspace_id)`` wraps any meta store. Reads of another workspace's record raise the same
``KeyError`` as a record that is not there (so an id says nothing about whether it exists elsewhere), ``find``
only returns this workspace (the filter runs in the database on the indexed ``workspace_id`` column), and a put
of another workspace's record is refused. Lineage and impact queries (``rplat.store.lineage``) take a
``ScopedStore`` only, so they cannot cross workspaces.
"""
from __future__ import annotations

from typing import Any, TypeVar

from rplat.schema import ALL_RECORDS, Record, is_id
from rplat.store.integrity import refs_of

R = TypeVar("R", bound=Record)


class WorkspaceMismatch(ValueError):
    """A record of another workspace was handed to a scoped store."""


class ScopedStore:
    """One workspace's view of a meta store."""

    def __init__(self, store: Any, workspace_id: str):
        if not is_id(workspace_id, "ws"):
            raise ValueError(f"workspace id must be a ws_ id, got {workspace_id!r}")
        self.store = store
        self.workspace_id = workspace_id

    def put(self, record: R) -> R:
        if record.workspace_id != self.workspace_id:
            raise WorkspaceMismatch(f"{record.record_kind()} {record.id} is in workspace {record.workspace_id}, "
                                    f"this store is scoped to {self.workspace_id}")
        return self.store.put(record)

    def get(self, cls: type[R], id: str) -> R:
        rec = self.store.get(cls, id)
        if rec.workspace_id != self.workspace_id:
            raise KeyError(f"{cls.record_kind()} {id} not found")  # the same words as a record that is not stored
        return rec

    def try_get(self, cls: type[R], id: str | None) -> R | None:
        if not id:
            return None
        try:
            return self.get(cls, id)
        except KeyError:
            return None

    def find(self, cls: type[R], **where: Any) -> list[R]:
        if where.get("workspace_id", self.workspace_id) != self.workspace_id:
            return []  # asking for another workspace through this one finds nothing
        where["workspace_id"] = self.workspace_id
        return [r for r in self.store.find(cls, **where) if r.workspace_id == self.workspace_id]

    def all(self, cls: type[R]) -> list[R]:
        return self.find(cls)

    def update(self, cls: type[R], id: str, **fields: Any) -> R:
        self.get(cls, id)  # KeyError for another workspace's record
        return self.store.update(cls, id, **fields)

    def get_versioned(self, cls: type[R], id: str) -> tuple[R, int]:
        """The record and the version it was read at (for ``put_expecting``); the stores that keep versions."""
        rec, version = self.store.get_versioned(cls, id)
        if rec.workspace_id != self.workspace_id:
            raise KeyError(f"{cls.record_kind()} {id} not found")
        return rec, version

    def put_expecting(self, record: R, version: int) -> R:
        """Replace a stored record only if it is still at ``version``; ``StaleVersion`` if it changed since."""
        if record.workspace_id != self.workspace_id:
            raise WorkspaceMismatch(f"{record.record_kind()} {record.id} is in workspace {record.workspace_id}, "
                                    f"this store is scoped to {self.workspace_id}")
        return self.store.put_expecting(record, version)

    def referrers(self, dst_id: str) -> list[tuple[str, str, str]]:
        """``(kind, id, field path)`` of every record in this workspace that names ``dst_id``."""
        fast = getattr(self.store, "referrers", None)
        if fast is not None:
            return list(fast(dst_id, self.workspace_id))
        out = []  # a store with no reference index: look at every record
        for cls in ALL_RECORDS:
            for r in self.find(cls):
                if (path := refs_of(r).get(dst_id)) is not None:
                    out.append((r.record_kind(), r.id, path))
        return sorted(out, key=lambda r: (r[0], r[1]))


    def referrers_many(self, dst_ids: list[str]) -> list[tuple[str, str, str, str]]:
        """``(dst id, kind, id, field path)`` for every record in this workspace naming any of ``dst_ids``."""
        fast = getattr(self.store, "referrers_many", None)
        if fast is not None:
            return list(fast(list(dst_ids), self.workspace_id))
        return sorted((d, k, i, p) for d in dst_ids for k, i, p in self.referrers(d))


def scoped(store: Any, workspace_id: str) -> ScopedStore:
    """``store`` limited to ``workspace_id``. A store that is already scoped to another workspace is refused."""
    if isinstance(store, ScopedStore):
        if store.workspace_id != workspace_id:
            raise WorkspaceMismatch(f"already scoped to {store.workspace_id}, cannot scope to {workspace_id}")
        return store
    return ScopedStore(store, workspace_id)
