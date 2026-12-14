"""Retention: which raw sessions may be deleted, and only those nothing references.

A raw session is the one thing that cannot be remade (ADR 0007). A retention rule only ever says which sessions
are *old enough to be candidates*. Whether one may go is decided by its dependents, never by the rule.

**What counts as a dependent.** The base is the meta store's reference index (``meta.referrers_many``): every
stored record that names the session or any of its episodes, at any depth of the record (a revision, a derivation
including ``recover_unsealed``, a stored derived episode, a held-out set, a stats artifact, an export event, a
trial, a feature's hardware proof, anything added later). Only the session's own records are not dependents: its
captured episodes, its streams, and the events read from its file. Anything else that names it keeps it.

**Fail closed.** A session is kept, with the reason ``unresolved``, when a reference cannot be resolved: no episode
index, a revision, held-out set, stats or export naming an episode no store holds, an export event naming no
session and no resolvable episode, or a meta store with no reference index. A key shared with any session that is
kept is never deleted (``shared_key``). Nothing is guessed.

**Deleting.** ``plan`` never deletes. ``apply`` deletes only what ``plan`` marks deletable, one session at a time:
it writes a ``raw_session_deleting`` event first, then checks the dependents again, then deletes through the blob
store API (``BlobStore.delete``; a key that is not a blob key is ``not_in_blob_store`` and never touched), then
turns the event into ``raw_session_deleted``. Whatever starts depending on a session (a revision, a held-out set,
stats, an export) writes its record and then looks for that event (``revision.refuse_if_deleting``), so of a
delete and a new dependent at least one sees the other: the dependent is refused, never silently stranded. If a
dependent is somehow found after the delete, it is reported (``late_dependents``) and recorded as an error event.
The default everywhere is the dry run. Stale ``.partial-*`` export directories are reported too.
"""
from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rplat.data.export.base import EXPORT_EVENT, stale_partials
from rplat.data.revision import DELETING_EVENTS, Datasets
from rplat.schema import (
    DatasetRevision,
    Derivation,
    Episode,
    Event,
    HeldOutSet,
    NormStats,
    Session,
)
from rplat.schema.ops import FeatureStatus

DELETING = "raw_session_deleting"
DELETED = "raw_session_deleted"
CANCELLED = "raw_session_delete_cancelled"
LATE = "raw_session_deleted_while_referenced"
#: Events that name a session without depending on it: retention's own, refusal log lines, export rollbacks.
OWN_EVENTS = frozenset({*DELETING_EVENTS, CANCELLED, LATE, "dataset_refused", "dataset_export_cancelled"})
#: Dependent kinds the module names by what they are; any other kind of record is named by its own kind.
KINDS = ("revision", "derivation", "held_out_set", "stats", "export")
_NAMED = {"dataset_revision": "revision", "norm_stats": "stats"}
UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class Rule:
    """Sessions that ended at least ``older_than_days`` ago are candidates. A rule with no age keeps everything."""

    older_than_days: float | None = None
    workspace_id: str | None = None


@dataclass
class Verdict:
    session_id: str
    keep: bool
    reason: str  # recent, not_in_blob_store, has_dependents, unresolved, shared_key, deletable, deleted
    keys: tuple[str, ...] = ()
    dependents: dict[str, list[str]] = field(default_factory=dict)
    detail: str = ""
    late_dependents: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "keep": self.keep, "reason": self.reason, "keys": list(self.keys),
                "dependents": self.dependents, "detail": self.detail, "late_dependents": self.late_dependents}


@dataclass
class Plan:
    rule: Rule
    applied: bool
    verdicts: list[Verdict]
    partials: list[str] = field(default_factory=list)

    @property
    def deletable(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.reason in ("deletable", "deleted")]

    def to_dict(self) -> dict[str, Any]:
        return {"dry_run": not self.applied, "older_than_days": self.rule.older_than_days,
                "sessions": [v.to_dict() for v in self.verdicts],
                "deletable": [v.session_id for v in self.verdicts if v.reason == "deletable"],
                "deleted": [v.session_id for v in self.verdicts if v.reason == "deleted"],
                "stale_partial_exports": self.partials}

    def render(self) -> str:
        head = ("retention: applied" if self.applied else "retention: dry run (nothing deleted; pass --apply)")
        lines = [head]
        for v in self.verdicts:
            dep = "; ".join(f"{k} {', '.join(ids[:3])}" + (f" +{len(ids) - 3}" if len(ids) > 3 else "")
                            for k, ids in v.dependents.items())
            lines.append(f"  {v.session_id}  {v.reason}" + (f"  kept by {dep}" if dep else "")
                         + (f"  ({v.detail})" if v.detail else ""))
        lines += [f"  stale partial export, safe to remove: {p}" for p in self.partials]
        return "\n".join(lines)


def _sessions(ds: Datasets) -> dict[str, Session]:
    found: dict[str, Session] = {s.id: s for s in ds.meta.find(Session)}
    if ds.index is not None:
        found.update({s.id: s for s in ds.index.sessions()})  # the index is the newer view
    return found


def _episodes(ds: Datasets) -> dict[str, Episode]:
    """Every episode in the index and the meta store, by id."""
    out = {e.id: e for e in ds.meta.find(Episode)}
    if ds.index is not None:
        out.update({e.id: e for e in ds.index.episodes()})
    return out


def _referrers(ds: Datasets, ids: list[str]) -> list[tuple[str, str, str, str]]:
    """``(dst, kind, src id, path)`` for every record naming any of ``ids``. A meta store without a reference index
    cannot say, which is an error here (nothing is deleted)."""
    many = getattr(ds.meta, "referrers_many", None)
    if many is not None:
        return list(many(ids))
    one = getattr(ds.meta, "referrers", None)
    if one is None:
        raise LookupError("the meta store has no reference index (referrers): cannot tell what depends on a session")
    return [(d, k, i, p) for d in ids for (k, i, p) in one(d)]


def _unresolved(ds: Datasets, eps: dict[str, Episode]) -> dict[str, str]:
    """Workspace id -> why a reference there cannot be resolved to a session (so every session of that workspace
    is kept). Empty when every reference resolves."""
    bad: dict[str, str] = {}

    def check(ws: str, what: str, ids: Iterable[str]) -> None:
        missing = [i for i in ids if i not in eps]
        if missing and ws not in bad:
            bad[ws] = f"{what} names episode {missing[0]}, which is in no store"

    for r in ds.meta.find(DatasetRevision):
        check(r.workspace_id, f"revision {r.id}", r.episode_ids)
    for h in ds.meta.find(HeldOutSet):
        check(h.workspace_id, f"held-out set {h.id}", h.episode_ids)
    for n in ds.meta.find(NormStats):
        check(n.workspace_id, f"stats {n.id}", n.episode_ids)
    for d in ds.meta.find(Derivation):
        check(d.workspace_id, f"derivation {d.id}", [x for x in d.source_ids if x.startswith("ep_")])
    sessions = set(_sessions(ds))
    for ev in ds.meta.find(Event, type=EXPORT_EVENT):
        ses, epi = list(ev.data.get("session_ids", ())), list(ev.data.get("episode_ids", ()))
        if not any(x in sessions for x in ses) and not any(x in eps for x in epi) and ev.workspace_id not in bad:
            bad[ev.workspace_id] = f"export {ev.id} names no session and no episode that any store holds"
        else:
            check(ev.workspace_id, f"export {ev.id}", epi)
    return bad


def _ids_in(v: Any) -> Iterable[str]:
    from rplat.schema import is_id

    if isinstance(v, str):
        if is_id(v):
            yield v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from _ids_in(k)
            yield from _ids_in(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _ids_in(x)


def dependents(ds: Datasets, session_ids: Iterable[str] | None = None) -> dict[str, dict[str, list[str]]]:
    """For each session, what still references it: kind -> ids, read fresh from the stores. The session's own
    records are not dependents. A session with an empty mapping has no dependent. Raises ``LookupError`` when a
    reference cannot be resolved (see the module doc), so a caller never reads "none" from a store it could not
    read."""
    ds.refresh()
    sessions = _sessions(ds)
    want = set(session_ids) if session_ids is not None else set(sessions)
    if ds.index is None:
        raise LookupError("no episode index: cannot tell which episodes a session holds, so what names them")
    eps = _episodes(ds)
    mine: dict[str, set[str]] = {s: {s} for s in want}
    for e in eps.values():
        if e.session_id in mine:
            mine[e.session_id].add(e.id)
    owner = {i: s for s, ids in mine.items() for i in ids}
    own_eps = {e.id for e in eps.values() if e.derived_from is None}
    out: dict[str, dict[str, set[str]]] = {s: {} for s in want}
    for dst, kind, rid, _ in _referrers(ds, sorted(owner)):
        sid = owner[dst]
        if kind == "episode" and rid in own_eps and eps.get(rid) is not None and eps[rid].session_id == sid:
            continue  # the session's own captured episode
        if kind == "stream":
            continue
        if kind == "event":
            ev = ds.meta.try_get(Event, rid)
            if ev is not None and (ev.type in OWN_EVENTS or (ev.topic is not None and ev.session_id == sid)):
                continue
            label = "export" if ev is not None and ev.type == EXPORT_EVENT else "event"
        else:
            label = _NAMED.get(kind, kind)
        out[sid].setdefault(label, set()).add(rid)
    for fs in ds.meta.find(FeatureStatus):  # nested proofs: scanned directly, not only through the link rows
        for ref in _ids_in(fs.model_dump(mode="json")):
            if ref in owner:
                out[owner[ref]].setdefault("feature_status", set()).add(fs.id)
    bad = _unresolved(ds, eps)
    for sid in want:
        ws = sessions[sid].workspace_id if sid in sessions else None
        if ws in bad:
            raise LookupError(bad[ws])
    return {s: {k: sorted(v) for k, v in kinds.items()} for s, kinds in out.items()}


def _now() -> int:
    return time.time_ns()


def _keys(s: Session) -> tuple[str, ...]:
    return tuple(dict.fromkeys(k for k in (s.raw_log_key, s.recovered_log_key) if k))


def _ended_ns(s: Session) -> int | None:
    return s.ended_at_ns if s.ended_at_ns is not None else s.started_at_ns


def _in_blob(ds: Datasets, keys: tuple[str, ...]) -> bool:
    """Whether every key is a key of the blob store (a path outside it, such as an absolute one, is not)."""
    if not keys or ds.blob is None:
        return False
    try:
        return all(ds.blob.exists(k) for k in keys)
    except ValueError:
        return False


def _partials(ds: Datasets) -> list[str]:
    parents: set[Path] = set()
    if ds.home is not None:
        parents.add(Path(ds.home) / "exports")
    for ev in ds.meta.find(Event, type=EXPORT_EVENT):
        if ev.data.get("path"):
            parents.add(Path(ev.data["path"]).parent)
    return sorted(str(p) for parent in parents for p in stale_partials(parent))


def plan(ds: Datasets, rule: Rule, *, now_ns: int | None = None) -> Plan:
    """What the rule would do. Deletes nothing."""
    now = _now() if now_ns is None else now_ns
    everyone = _sessions(ds)
    sessions = {sid: s for sid, s in everyone.items()
                if rule.workspace_id is None or s.workspace_id == rule.workspace_id}
    verdicts: dict[str, Verdict] = {}
    old = {sid for sid, s in sessions.items() if rule.older_than_days is not None and _ended_ns(s) is not None
           and now - _ended_ns(s) >= rule.older_than_days * 86400e9}
    try:
        deps = dependents(ds, old) if old else {}
        why_not: str | None = None
    except LookupError as e:
        deps, why_not = {}, str(e)
    for sid in sorted(sessions):
        s = sessions[sid]
        keys = _keys(s)
        if sid not in old:
            verdicts[sid] = Verdict(sid, True, "recent", keys)
        elif why_not is not None:
            verdicts[sid] = Verdict(sid, True, UNRESOLVED, keys, detail=why_not)
        elif deps[sid]:
            verdicts[sid] = Verdict(sid, True, "has_dependents", keys, deps[sid])
        elif not _in_blob(ds, keys):
            verdicts[sid] = Verdict(sid, True, "not_in_blob_store", keys)
        else:
            verdicts[sid] = Verdict(sid, False, "deletable", keys)
    changed = True
    while changed:  # a key another kept session uses is never deleted
        changed = False
        kept_keys: dict[str, str] = {}
        for sid, s in everyone.items():
            v = verdicts.get(sid)
            if v is None or v.keep:
                for k in _keys(s):
                    kept_keys.setdefault(k, sid)
        for sid, v in verdicts.items():
            if v.reason == "deletable":
                shared = next((k for k in v.keys if k in kept_keys), None)
                if shared is not None:
                    v.keep, v.reason = True, "shared_key"
                    v.detail = f"blob key {shared} is also session {kept_keys[shared]}'s, which is kept"
                    changed = True
    return Plan(rule, False, [verdicts[s] for s in sorted(verdicts)], _partials(ds))


def apply(ds: Datasets, rule: Rule, *, now_ns: int | None = None) -> Plan:
    """Delete what ``plan`` marks deletable, through the blob store, one session at a time under the protocol in
    the module doc. Any error listing the stores deletes nothing."""
    first = plan(ds, rule, now_ns=now_ns)
    sessions = _sessions(ds)
    for v in first.verdicts:
        if v.reason != "deletable":
            continue
        ses = sessions[v.session_id]
        mark = Event(workspace_id=ses.workspace_id, type=DELETING, session_id=v.session_id, severity="warn",
                     data={"keys": list(v.keys), "older_than_days": rule.older_than_days})
        ds.meta.put(mark)  # from here on a new dependent sees it
        try:
            again = dependents(ds, {v.session_id})[v.session_id]  # fresh: a dependent made since the plan counts
        except LookupError as e:
            ds.meta.update(Event, mark.id, type=CANCELLED)
            v.keep, v.reason, v.detail = True, UNRESOLVED, str(e)
            continue
        if again:
            ds.meta.update(Event, mark.id, type=CANCELLED)
            v.keep, v.reason, v.dependents = True, "has_dependents", again
            continue
        for k in v.keys:
            ds.blob.delete(k)
        ds.meta.update(Event, mark.id, type=DELETED, severity="info")
        v.reason = "deleted"
        try:
            late = dependents(ds, {v.session_id})[v.session_id]
        except LookupError:
            late = {}
        if late:  # reported loudly: something landed past the check and past the event
            v.late_dependents = late
            ds.meta.put(Event(workspace_id=ses.workspace_id, type=LATE, session_id=v.session_id, severity="error",
                              data={"dependents": late}))
    first.applied = True
    return first
