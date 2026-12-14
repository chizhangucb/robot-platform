"""Lineage and impact queries over the references between records.

- ``lineage(store, id)``: everything the record depends on, back to its roots: a trial to its trial plan and
  checkpoint, a checkpoint to its dataset revision, recipe and job, a revision to its snapshot, and so on.
- ``impact(store, id)``: everything that depended on the record: what to look at before changing or retiring
  a snapshot, revision or checkpoint.

Both take a ``ScopedStore`` (``rplat.store.scope.scoped``), so neither can read across workspaces. An id that
is named but not stored in the workspace shows as ``found=False`` in the chain.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from rplat.schema import ALL_RECORDS, Record, is_id
from rplat.store.integrity import refs_of
from rplat.store.scope import ScopedStore

_BY_PREFIX: dict[str, type[Record]] = {c.PREFIX: c for c in ALL_RECORDS}


@dataclass(frozen=True)
class Node:
    id: str
    kind: str  # the record kind its id prefix names ("?" for none)
    depth: int  # 0 is the record asked about
    parent: str | None  # the node that led here
    via: str  # the field of the record that names this one ("" for the root)
    found: bool  # stored in this workspace

    def to_dict(self) -> dict:
        return asdict(self)


def record_class(id: str) -> type[Record] | None:
    """The record type an id's prefix names, or None."""
    return _BY_PREFIX.get(id.split("_", 1)[0]) if is_id(id) else None


def _kind(id: str) -> str:
    cls = record_class(id)
    return cls.record_kind() if cls else "?"


def lineage(store: ScopedStore, id: str, max_depth: int = 50) -> list[Node]:
    """The record and everything it names, depth first, each once. ``KeyError`` if ``id`` is not stored here."""
    root = _load(store, id)
    if root is None:
        raise KeyError(f"{id} not found in workspace {store.workspace_id}")
    out = [Node(id, _kind(id), 0, None, "", True)]
    seen = {id}

    def walk(rec: Record, depth: int) -> None:
        if depth >= max_depth:
            return
        for dst, path in refs_of(rec).items():
            if dst in seen:
                continue
            seen.add(dst)
            nxt = _load(store, dst)
            out.append(Node(dst, _kind(dst), depth + 1, rec.id, path, nxt is not None))
            if nxt is not None:
                walk(nxt, depth + 1)

    walk(root, 0)
    return out


def impact(store: ScopedStore, id: str, max_depth: int = 50) -> list[Node]:
    """Every record that names ``id``, and every record that names those, breadth first, each once. Empty when
    nothing depends on it. The record itself need not be stored (a dependent may name one that was lost)."""
    out: list[Node] = []
    seen = {id}
    level = [id]
    for depth in range(1, max_depth + 1):
        nxt = []
        for dst, kind, src, path in store.referrers_many(level):  # one query per level, not per record
            if src not in seen:
                seen.add(src)
                out.append(Node(src, kind, depth, dst, path, True))
                nxt.append(src)
        if not nxt:
            break
        level = nxt
    return out


def _load(store: ScopedStore, id: str) -> Record | None:
    cls = record_class(id)
    return store.try_get(cls, id) if cls else None
