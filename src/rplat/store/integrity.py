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


# ---------------------------------------------------------------- fences (retention's deletion protocol)
#
# Retention writes a ``raw_session_deleting`` event before it deletes a raw session's bytes, naming the session and
# every episode that reads it. While that event, or the ``raw_session_deleted`` it turns into, is stored, it
# *fences* every id it names: every meta adapter refuses, in the same transaction as the write, any record that
# names a fenced id and depends on it. So a trial, a revision, a derivation, a held-out set, stats, an export
# event or any later kind of record can never land after retention's last look: one check, here, for every writer.

#: Event types that fence the ids they name.
FENCE_EVENTS = frozenset({"raw_session_deleting", "raw_session_deleted"})
#: Event types that name a fenced session without depending on it: retention's own (the fence and what it turns
#: into), refusal log lines and export rollbacks. They are never refused and never count as dependents.
NOT_DEPENDENT_EVENTS = frozenset({*FENCE_EVENTS, "raw_session_delete_cancelled", "raw_session_delete_aborted",
                                  "raw_session_deleted_while_referenced", "dataset_refused",
                                  "dataset_export_cancelled"})
#: A fenced blob key, as a fence row names it: a session record that holds the key is refused unless the session
#: is itself one of those fencing it (so no session can take up a key retention is deleting).
KEY_PREFIX = "key:"
#: Every event type a fence event can become; a write of one of these rewrites the fence rows of its id.
FENCE_LIFECYCLE = frozenset({*FENCE_EVENTS, "raw_session_delete_cancelled", "raw_session_delete_aborted"})


class WritesBusy(RuntimeError):
    """``hold_writes`` could not take the database's write lock in time: another writer holds it."""


class HoldUnsupported(RuntimeError):
    """This meta adapter cannot hold every writer off (``hold_writes``)."""


class Fenced(ValueError):
    """A record names an id that retention is deleting (or has deleted): refused, nothing written."""

    def __init__(self, record: Record, hits: list[str]):
        self.record_kind, self.record_id, self.ids = record.record_kind(), record.id, sorted(hits)
        super().__init__(f"{record.record_kind()} {record.id} names {', '.join(self.ids[:5])}"
                         + (f" (+{len(self.ids) - 5})" if len(self.ids) > 5 else "")
                         + ", which retention is deleting or has deleted (raw_session_deleting): refused")


def fence_ids(record: Record) -> list[str] | None:
    """What ``record`` fences if it is a fence event, else None: every id it names, and each blob key in its
    ``data.keys`` as ``key:<key>``."""
    if record.record_kind() == "event" and getattr(record, "type", None) in FENCE_EVENTS:
        keys = getattr(record, "data", {}).get("keys") or ()
        return sorted({*refs_of(record), *(KEY_PREFIX + k for k in keys if isinstance(k, str) and k)})
    return None


def fence_owner(record: Record) -> str | None:
    """The session a fence event deletes (it may name its own keys)."""
    return getattr(record, "session_id", None)


def fenced_hits(record: Record, owners: dict[str, set[str | None]]) -> list[str]:
    """Which of ``record``'s dependent refs are fenced, given ``owners``: fenced ref -> the sessions whose fences
    name it. A session naming a fenced blob key is let through only when it is one of those sessions."""
    return sorted(r for r in dependent_refs(record) if owners.get(r)
                  and not (r.startswith(KEY_PREFIX) and record.id in owners[r]))


def touches_fences(record: Record) -> bool:
    """Whether writing ``record`` may add or remove fence rows: an event of a fence lifecycle type."""
    return record.record_kind() == "event" and getattr(record, "type", None) in FENCE_LIFECYCLE


def dependent_refs(record: Record) -> list[str]:
    """The ids ``record`` depends on, which a fence refuses. A session's own records depend on nothing here: the
    session itself (but a session holding a fenced blob key: ``fenced_hits``), its streams, its captured episodes (``derived_from`` None), the events read from its file
    (``topic`` set) as far as they name their own session, and the events in ``NOT_DEPENDENT_EVENTS``."""
    kind = record.record_kind()
    if kind == "session":  # a session depends on nothing here, but the blob keys it holds count
        return [KEY_PREFIX + k for k in (getattr(record, "raw_log_key", None), getattr(record, "recovered_log_key",
                                                                                         None)) if k]
    if kind == "stream":
        return []
    if kind == "episode" and getattr(record, "derived_from", None) is None:
        return []
    refs = list(refs_of(record))
    if kind == "event":
        if getattr(record, "type", None) in NOT_DEPENDENT_EVENTS:
            return []
        if getattr(record, "topic", None) is not None:  # read from a session's file: its own session and episode
            own = {getattr(record, "session_id", None), getattr(record, "episode_id", None)}
            refs = [r for r in refs if r not in own]
    return refs
