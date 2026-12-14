"""Rules every meta adapter applies on ``put``, kept in one place so the fake, SQLite and Postgres agree.

- Frozen fields: a put of a mutable record cannot change a field declared ``frozen`` (lineage ids such as
  ``checkpoint_id``), so a rebuilt record cannot repoint what a record came from.
- Version chains (task, recipe): one v1 per key, versions are 1, 2, 3 with no gap, and a version names the one
  before it. Each version is one more than the version it replaces, so a chain cannot loop.
- References: every id a record names, for the lineage and impact queries (``rplat.store.lineage``).
"""
from __future__ import annotations

from typing import Any, Callable

from rplat.schema import ALL_RECORDS, Record, is_id

#: fields that name the record itself or its workspace, not something it depends on
_NOT_REFS = frozenset({"id", "workspace_id"})
#: record kinds that form a version chain
CHAINED = frozenset({"task", "recipe"})


def frozen_changes(stored: Record, new: Record) -> list[str]:
    """Names of frozen fields whose value differs between the stored record and the one being put."""
    out = []
    for name, f in type(new).model_fields.items():
        if f.frozen and name not in ("id", "workspace_id", "created_at") and getattr(stored, name) != getattr(new, name):
            out.append(name)
    return out


def frozen_message(record: Record, names: list[str]) -> str:
    return f"{record.record_kind()} {record.id}: a put cannot change frozen field(s) {', '.join(names)}"


def chain_key(record: Record) -> str | None:
    """The slot a chained record takes in its chain, ``key#version``, or None for any other record."""
    if record.record_kind() in CHAINED:
        return f"{record.key}#{record.version}"  # type: ignore[attr-defined]
    return None


def chain_problem(record: Record, previous: Callable[[type[Record], str], Record | None]) -> str | None:
    """Why this chained record cannot join its chain, or None. Version 1 is unique per key and version through
    ``chain_key``; this checks a later version names an existing version one lower, same workspace and key."""
    if chain_key(record) is None or record.version == 1:  # type: ignore[attr-defined]
        return None
    pid = record.previous_id  # type: ignore[attr-defined]
    prev = previous(type(record), pid)
    where = f"{record.record_kind()} {record.key} version {record.version}"  # type: ignore[attr-defined]
    if prev is None or prev.workspace_id != record.workspace_id:
        return f"{where}: previous version {pid} is not stored in this workspace"
    if prev.key != record.key or prev.version != record.version - 1:  # type: ignore[attr-defined]
        return f"{where}: previous_id must be version {record.version - 1} of the same key (no gaps, no cycles)"  # type: ignore[attr-defined]
    return None


def duplicate_message(record: Record) -> str:
    return (f"{record.record_kind()} {record.key} version {record.version} already exists in this workspace "  # type: ignore[attr-defined]
            "(one v1 per key, one record per version)")


def refs_of(record: Record) -> dict[str, str]:
    """Every id the record names: ``{id: field path}`` (the first path that names it)."""
    out: dict[str, str] = {}

    def walk(v: Any, path: str) -> None:
        if isinstance(v, str):
            if is_id(v) and v != record.id:
                out.setdefault(v, path)
        elif hasattr(v, "model_dump"):  # a nested model (a Proof, a Split): its ids count too
            walk(v.model_dump(), path)
        elif isinstance(v, dict) or hasattr(v, "items"):
            for k, x in v.items():
                walk(k, f"{path}.{k}" if path else str(k))
                walk(x, f"{path}.{k}" if path else str(k))
        elif isinstance(v, (list, tuple, set, frozenset)):
            for i, x in enumerate(v):
                walk(x, f"{path}[{i}]")

    for name in type(record).model_fields:
        if name not in _NOT_REFS:
            walk(getattr(record, name), name)
    return out


_BY_PREFIX: dict[str, type[Record]] = {c.PREFIX: c for c in ALL_RECORDS}


def kind_of_id(id: str) -> str | None:
    """The record kind an id's prefix names, or None."""
    cls = _BY_PREFIX.get(id.split("_", 1)[0]) if is_id(id) else None
    return cls.record_kind() if cls else None


def refs_by_kind(record: Record) -> dict[str, list[str]]:
    """The ids the record names, grouped by the kind their prefix names."""
    out: dict[str, list[str]] = {}
    for dst in refs_of(record):
        if (k := kind_of_id(dst)) is not None:
            out.setdefault(k, []).append(dst)
    return out


def foreign_message(record: Record, dst: str) -> str:
    return (f"{record.record_kind()} {record.id}: {refs_of(record)[dst]} names {dst}, which is in another "
            f"workspace than {record.workspace_id}")


class StaleVersion(ValueError):
    """A put that expected the stored record at one version found it at another: someone changed it since."""
