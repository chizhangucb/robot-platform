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

**Deleting.** ``plan`` never deletes. ``apply`` deletes only what ``plan`` marks deletable, one key group at a
time. A key group is every session that shares a blob key with another, transitively: a shared key is deleted
only when every session holding it is deletable and marked deleting. For a group, ``apply``:

1. writes a ``raw_session_deleting`` event for every session in it. The event names the session and every episode
   that reads it (captured and derived), and it *fences* them in the meta store (``rplat.store.integrity``): from
   its commit on, every meta adapter refuses, in the writer's own transaction, any record that depends on a fenced
   id. One enforcement point covers every writer: trials, revisions, derivations, derived episodes, held-out sets,
   stats, export events and any later kind of record.
2. checks the dependents of every session in the group again, fresh, and that no other session holds the keys.
   Anything found (a dependent that landed before the fence) cancels the whole group
   (``raw_session_delete_cancelled``, which lifts the fence).
3. deletes through the blob store API (``BlobStore.delete``; a key that is not a blob key is
   ``not_in_blob_store`` and never touched), then turns each event into ``raw_session_deleted`` (still a fence).

**Crash recovery.** A ``raw_session_deleting`` event left behind by a run that died (its process is gone, or it
names none) is resolved by the next ``apply``, before it plans: if anything depends on the session now, or a
session that is not being deleted holds one of its keys, the event becomes ``raw_session_delete_aborted`` and
the session is kept (unless its bytes are already all gone, which is recorded as deleted, with the dependents as
``late_dependents``); otherwise the delete is finished. Readers (``check_revision``, ``use_problem``: the training
view, stats, exports) refuse any revision that reads a session with a deleting or deleted event.

The default everywhere is the dry run. Stale ``.partial-*`` export directories are reported too.
"""
from __future__ import annotations

import os
import platform as _platform
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rplat.data.export.base import EXPORT_EVENT, stale_partials
from rplat.data.revision import DELETING_EVENTS, Datasets, deleting_sessions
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
from rplat.store.integrity import NOT_DEPENDENT_EVENTS

DELETING = "raw_session_deleting"
DELETED = "raw_session_deleted"
CANCELLED = "raw_session_delete_cancelled"
ABORTED = "raw_session_delete_aborted"
LATE = "raw_session_deleted_while_referenced"
assert set(DELETING_EVENTS) == {DELETING, DELETED}
#: Events that name a session without depending on it: retention's own, refusal log lines, export rollbacks. The
#: meta store's fence exempts exactly these (``rplat.store.integrity.NOT_DEPENDENT_EVENTS``).
OWN_EVENTS = NOT_DEPENDENT_EVENTS
#: A deleting event written on another host counts as left behind only after this long.
FOREIGN_STALE_S = 3600.0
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
    reason: str  # recent, deleting, not_in_blob_store, has_dependents, unresolved, shared_key, deletable, deleted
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
    recovered: list[Verdict] = field(default_factory=list)  # interrupted deletes this run resolved

    @property
    def deletable(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.reason in ("deletable", "deleted")]

    def to_dict(self) -> dict[str, Any]:
        return {"dry_run": not self.applied, "older_than_days": self.rule.older_than_days,
                "sessions": [v.to_dict() for v in self.verdicts],
                "deletable": [v.session_id for v in self.verdicts if v.reason == "deletable"],
                "deleted": [v.session_id for v in self.verdicts if v.reason == "deleted"],
                "recovered": [v.to_dict() for v in self.recovered],
                "stale_partial_exports": self.partials}

    def render(self) -> str:
        head = ("retention: applied" if self.applied else "retention: dry run (nothing deleted; pass --apply)")
        lines = [head]
        for v in self.recovered:
            lines.append(f"  {v.session_id}  interrupted delete resolved: {v.reason}"
                         + (f"  ({v.detail})" if v.detail else ""))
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
        if not ses and not epi and ev.workspace_id not in bad:
            bad[ev.workspace_id] = f"export {ev.id} names no session and no episode"
        missing = [x for x in ses if x not in sessions]
        if missing and ev.workspace_id not in bad:
            bad[ev.workspace_id] = f"export {ev.id} names session {missing[0]}, which is in no store"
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
    busy = {e.session_id for e in ds.meta.find(Event, type=DELETING)}
    for sid in sorted(sessions):
        s = sessions[sid]
        keys = _keys(s)
        if sid not in old:
            verdicts[sid] = Verdict(sid, True, "recent", keys)
        elif sid in busy:
            verdicts[sid] = Verdict(sid, True, "deleting", keys,
                                    detail="a retention run is deleting it (or died doing so: the next apply resolves it)")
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


def _holders(sessions: dict[str, Session]) -> dict[str, set[str]]:
    """Blob key -> every session that holds it."""
    out: dict[str, set[str]] = {}
    for sid, s in sessions.items():
        for k in _keys(s):
            out.setdefault(k, set()).add(sid)
    return out


def _group(start: Iterable[str], sessions: dict[str, Session], holders: dict[str, set[str]]) -> set[str]:
    """``start`` and every session that shares a blob key with one of them, transitively."""
    out, todo = set(), list(start)
    while todo:
        sid = todo.pop()
        if sid in out:
            continue
        out.add(sid)
        s = sessions.get(sid)
        for k in _keys(s) if s is not None else ():
            todo.extend(holders.get(k, ()))
    return out


def _fenced_ids(ds: Datasets, session_id: str) -> list[str]:
    """The session and every episode that reads it: its captured episodes and every derived episode whose chain
    reaches one, from the index and the meta store."""
    eps = _episodes(ds)
    ids = {session_id} | {e.id for e in eps.values() if e.session_id == session_id}
    grew = True
    while grew:
        more = {e.id for e in eps.values() if e.derived_from in ids and e.id not in ids}
        ids |= more
        grew = bool(more)
    return sorted(ids)


def _mark(ds: Datasets, ses: Session, keys: tuple[str, ...], rule: Rule, group: set[str]) -> Event:
    mark = Event(workspace_id=ses.workspace_id, type=DELETING, session_id=ses.id, severity="warn",
                 data={"keys": list(keys), "older_than_days": rule.older_than_days,
                       "fenced": _fenced_ids(ds, ses.id), "group": sorted(group - {ses.id}),
                       "pid": os.getpid(), "host": _platform.node()})
    ds.meta.put(mark)  # the fence: from its commit on, no record that depends on the session can be written
    return mark


def _shared_by_others(group: set[str], keys: Iterable[str], holders: dict[str, set[str]]) -> str | None:
    for k in sorted(set(keys)):
        other = sorted(holders.get(k, set()) - group)
        if other:
            return f"blob key {k} is also session {other[0]}'s, which is not being deleted"
    return None


def _delete_group(ds: Datasets, rule: Rule, group: list[Verdict], sessions: dict[str, Session]) -> None:
    """Fence, recheck, delete, record, for one key group (see the module doc). Verdicts are updated in place."""
    sids = {v.session_id for v in group}
    marks = {v.session_id: _mark(ds, sessions[v.session_id], v.keys, rule, sids) for v in group}

    def cancel(reason: str, detail: str, deps: dict[str, dict[str, list[str]]] | None = None) -> None:
        """Lift the fence of the whole group and keep every session in it."""
        deps = deps or {}
        for v in group:
            ds.meta.update(Event, marks[v.session_id].id, type=CANCELLED)
            v.keep = True
            if v.session_id in deps:
                v.reason, v.dependents, v.detail = "has_dependents", deps[v.session_id], ""
            else:
                v.reason, v.detail = reason, detail

    try:
        again = dependents(ds, sids)  # fresh: a dependent that landed before the fence counts
    except LookupError as e:
        cancel(UNRESOLVED, str(e))
        return
    keys = sorted({k for v in group for k in v.keys})
    other = _shared_by_others(sids, keys, _holders(_sessions(ds)))
    if other is not None:
        cancel("shared_key", other)
        return
    held = {sid: deps for sid, deps in again.items() if deps}
    if held:
        cancel("shared_key", f"shares a blob key with session {sorted(held)[0]}, which has dependents", held)
        return
    for k in keys:
        ds.blob.delete(k)
    for v in group:
        ds.meta.update(Event, marks[v.session_id].id, type=DELETED, severity="info")
        v.reason = "deleted"
    _late(ds, group, {sid: sessions[sid].workspace_id for sid in sids}, keys)


def _late(ds: Datasets, group: list[Verdict], workspaces: dict[str, str], keys: Iterable[str]) -> None:
    """After the delete: a dependent, or another session holding a deleted key, is reported loudly (the fence
    should make both impossible; an index-only session is outside the meta store's fence). A check that cannot
    run is said so: the verdict stays ``deleted`` (the bytes are gone) with the reason in ``detail``."""
    sids = {v.session_id for v in group}
    try:
        late = dependents(ds, sids)
        why = ""
    except LookupError as e:
        late, why = {}, f"deleted, but the check after the delete could not run: {e}"
    holder = _shared_by_others(sids, keys, _holders(_sessions(ds)))
    for v in group:
        data: dict[str, Any] = {}
        if late.get(v.session_id):
            v.late_dependents = late[v.session_id]
            data["dependents"] = late[v.session_id]
        if why:
            v.detail, data["unchecked"] = why, why
        if holder:
            v.detail = "; ".join(x for x in (v.detail, f"deleted, but {holder}") if x)
            data["key_holder"] = holder
        if data:
            ds.meta.put(Event(workspace_id=workspaces[v.session_id], type=LATE, session_id=v.session_id,
                              severity="error", data=data))


def _left_behind(ev: Event, now_ns: int) -> bool:
    """Whether a deleting event's run is gone: it names no process, its process is this one or is dead on this
    host, or it was written on another host more than ``FOREIGN_STALE_S`` ago."""
    pid, host = ev.data.get("pid"), ev.data.get("host")
    if not isinstance(pid, int) or not host:
        return True
    if host == _platform.node():
        if pid == os.getpid():
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False
    return (now_ns - int(ev.created_at.timestamp() * 1e9)) / 1e9 > FOREIGN_STALE_S


def recover(ds: Datasets, *, now_ns: int | None = None) -> list[Verdict]:
    """Resolve the deleting events of runs that died (see the module doc). Returns a verdict per session."""
    now = _now() if now_ns is None else now_ns
    stale = {e.session_id: e for e in ds.meta.find(Event, type=DELETING) if e.session_id and _left_behind(e, now)}
    if not stale:
        return []
    sessions = _sessions(ds)
    holders = _holders(sessions)
    out: list[Verdict] = []
    done: set[str] = set()
    for sid in sorted(stale):
        if sid in done:
            continue
        group = _group([sid], sessions, holders)
        done |= group
        mine = {s: stale[s] for s in group if s in stale}
        keys = sorted({k for s in group if s in sessions for k in _keys(sessions[s])})
        reason, why = "", ""
        try:
            deps = {s: d for s, d in dependents(ds, group).items() if d}
        except LookupError as e:
            deps, reason, why = {}, UNRESOLVED, str(e)
        unmarked = sorted(group - set(deleting_sessions(ds, group)))
        if unmarked and not reason:
            reason, why = "shared_key", f"blob key held by session {unmarked[0]}, which is not being deleted"
        if deps and not reason:
            reason, why = "has_dependents", f"depended on by {', '.join(sorted(deps))}"
        present = [k for k in keys if _in_blob(ds, (k,))]
        if reason and present:
            for s, ev in mine.items():
                ds.meta.update(Event, ev.id, type=ABORTED, data={
                    **ev.data, "aborted": reason, "detail": why, "missing_keys": sorted(set(keys) - set(present))})
                out.append(Verdict(s, True, "has_dependents" if s in deps else reason,
                                   _keys(sessions[s]) if s in sessions else (), deps.get(s, {}),
                                   detail=f"interrupted delete aborted ({reason}: {why})"))
            continue
        if reason:
            for s, ev in mine.items():  # every byte is already gone: say so, with what depends on it
                ds.meta.update(Event, ev.id, type=DELETED, severity="info")
                v = Verdict(s, False, "deleted", _keys(sessions[s]) if s in sessions else (),
                            detail=f"interrupted delete: the bytes were already gone ({reason}: {why})")
                if deps.get(s):
                    v.late_dependents = deps[s]
                    ds.meta.put(Event(workspace_id=ev.workspace_id, type=LATE, session_id=s, severity="error",
                                      data={"dependents": deps[s]}))
                out.append(v)
            continue
        for k in present:
            ds.blob.delete(k)
        finished = []
        for s, ev in mine.items():
            ds.meta.update(Event, ev.id, type=DELETED, severity="info")
            finished.append(Verdict(s, False, "deleted", _keys(sessions[s]) if s in sessions else (),
                                    detail="interrupted delete finished"))
        _late(ds, finished, {s: ev.workspace_id for s, ev in mine.items()}, keys)
        out += finished
    return out


def apply(ds: Datasets, rule: Rule, *, now_ns: int | None = None) -> Plan:
    """Resolve interrupted deletes, then delete what ``plan`` marks deletable, through the blob store, one key group
    at a time under the protocol in the module doc. Any error listing the stores deletes nothing."""
    recovered = recover(ds, now_ns=now_ns)
    first = plan(ds, rule, now_ns=now_ns)
    sessions = _sessions(ds)
    holders = _holders(sessions)
    by_id = {v.session_id: v for v in first.verdicts}
    done: set[str] = set()
    for v in first.verdicts:
        if v.reason != "deletable" or v.session_id in done:
            continue
        sids = _group([v.session_id], sessions, holders)
        done |= sids
        group = [by_id[s] for s in sorted(sids) if s in by_id]
        if len(group) != len(sids) or any(g.reason != "deletable" for g in group):
            for g in group:  # plan marks these shared_key already; never delete a key a kept session holds
                if g.reason == "deletable":
                    g.keep, g.reason = True, "shared_key"
                    g.detail = "a session sharing its blob keys is kept"
            continue
        _delete_group(ds, rule, group, sessions)
    first.applied = True
    first.recovered = recovered
    return first
