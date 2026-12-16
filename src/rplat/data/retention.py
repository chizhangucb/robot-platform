"""Retention: which raw sessions may be deleted, and only those nothing references.

A raw session is the one thing that cannot be remade (ADR 0007). A retention rule only ever says which sessions
are *old enough to be candidates*. Whether one may go is decided by its dependents, never by the rule.

**What counts as a dependent.** The base is the meta store's reference index (``meta.referrers_many``): every
stored record that names the session or any of its episodes, at any depth of the record (a revision, a derivation
including ``recover_unsealed``, a stored derived episode, a held-out set, a stats artifact, an export event, a
trial, a feature's hardware proof, anything added later). Only the session's own records are not dependents: its
captured episodes, its streams, and the events read from its file. Anything else that names it keeps it. On a
station that syncs (B07), a session whose record or files are not yet synced to every server its outbox lists is
kept too (``unsynced``, ``rplat.store.sync.sync_holds``), on every path that deletes.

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
2. checks that no other run is deleting (or has deleted) any session of the group, then the dependents of every
   session in the group again, fresh, and that no other session holds the keys. Anything found (another run's
   marker, a dependent that landed before the fence) cancels the whole group (``raw_session_delete_cancelled``,
   which lifts this run's fence only).
3. deletes through the blob store API (``BlobStore.delete``; a key that is not a blob key is
   ``not_in_blob_store`` and never touched), removes the working copy of each key in the home (``<home>/<key>``: a
   station run's session file, stored under the same key, CHI-980) when it holds the recorded bytes, then turns each
   event into ``raw_session_deleted`` (still a fence).

**Crash recovery.** Every ``apply`` holds a lease for its whole run (``rplat.data.retention_lease``: a ``flock``
on a lease file under the home, and a lease row in the meta store that the run renews), and each marker names it.
A ``raw_session_deleting`` marker is resolved by a later ``apply`` only when its lease is provably gone; a marker
of a live run, this process's own included, is never touched, whatever else is wrong. The recovering run first
takes the marker over (compare-and-set, under its own lease), then: if anything depends on the session now, or a
session that is not being deleted holds one of its keys, the marker becomes ``raw_session_delete_aborted`` and the
session is kept (unless its bytes are already all gone, which is recorded as deleted, with the dependents as
``late_dependents``); otherwise the delete is finished. A reference that cannot be resolved means keep everything
and change nothing: the marker stays, the fence stays. Readers (``check_revision``, ``use_problem``: the training
view, stats, exports) refuse any revision that reads a session with a deleting or deleted event.

**Exports waiting to be retracted.** ``apply`` also retries export retractions that failed or were interrupted
(``rplat.data.export.base.retry_retractions``), reads again the permissions of every published export against the snapshot its manifest
binds (``recheck_exports``: one whose check after it became visible never finished, CHI-999, and one checked
before, so a permission changed after its check voids it, F3), and reports both; a dry run only reports them. A
retraction moves an export out of place only while its path still holds the export it checked, and a blob key is
deleted only while it holds the bytes the session recorded (F1). An export still readable when it had to be retracted makes ``rplat retention run --apply`` exit 3, as export
does. ``apply`` also removes the lease files of runs that are over (``retention_lease.sweep_files``), and a marker
whose lease cannot be read is resolved only by a person (``resolve_unreadable``, ``rplat retention resolve``).

The default everywhere is the dry run. Stale ``.partial-*`` export directories are reported too.
"""
from __future__ import annotations

import contextvars
import hashlib
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from rplat.data.export.base import (
    EXPORT_EVENT,
    RETRACTION_FAILED,
    export_parents,
    pending_retractions,
    recheck_exports,
    retry_retractions,
    stale_partials,
)
from rplat.data.retention_lease import Gone, Lease, lease_of, prove_gone, sweep_files
from rplat.data.revision import DELETING_EVENTS, Datasets, blob_sha256, deleting_sessions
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
#: Dependent kinds the module names by what they are; any other kind of record is named by its own kind.
KINDS = ("revision", "derivation", "held_out_set", "stats", "export")
_NAMED = {"dataset_revision": "revision", "norm_stats": "stats"}
UNRESOLVED = "unresolved"
#: A blob key holds other bytes than the session being deleted recorded (or none were recorded): not deleted (F1).
CHANGED = "changed"


@dataclass(frozen=True)
class Rule:
    """Sessions that ended at least ``older_than_days`` ago are candidates. A rule with no age keeps everything."""

    older_than_days: float | None = None
    workspace_id: str | None = None


@dataclass
class Verdict:
    session_id: str
    keep: bool
    reason: str  # recent, deleting, not_in_blob_store, has_dependents, unresolved, shared_key, changed, deletable,
    # deleted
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
    retractions: list[dict[str, Any]] = field(default_factory=list)  # export retractions retried (or pending)
    lease_files_removed: list[str] = field(default_factory=list)  # lease files of runs that are over (CHI-999)

    @property
    def still_readable(self) -> list[dict[str, Any]]:
        """Exports that had to be retracted but are still readable (the CLI exits 3, as export does)."""
        return [r for r in self.retractions if r.get("state") == "still readable"]

    @property
    def deletable(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.reason in ("deletable", "deleted")]

    def to_dict(self) -> dict[str, Any]:
        return {"dry_run": not self.applied, "older_than_days": self.rule.older_than_days,
                "sessions": [v.to_dict() for v in self.verdicts],
                "deletable": [v.session_id for v in self.verdicts if v.reason == "deletable"],
                "deleted": [v.session_id for v in self.verdicts if v.reason == "deleted"],
                "recovered": [v.to_dict() for v in self.recovered],
                "retractions": self.retractions, "lease_files_removed": self.lease_files_removed,
                "stale_partial_exports": self.partials}

    def render(self) -> str:
        head = ("retention: applied" if self.applied else "retention: dry run (nothing deleted; pass --apply)")
        lines = [head]
        for v in self.recovered:
            lines.append(f"  {v.session_id}  interrupted delete: {v.reason}"
                         + (f"  ({v.detail})" if v.detail else ""))
        for r in self.retractions:
            lines.append(f"  export {r['export_id']}  {r['state']}: {r['path']}"
                         + (f"  ({r['detail']})" if r.get("detail") else ""))
        for v in self.verdicts:
            dep = "; ".join(f"{k} {', '.join(ids[:3])}" + (f" +{len(ids) - 3}" if len(ids) > 3 else "")
                            for k, ids in v.dependents.items())
            lines.append(f"  {v.session_id}  {v.reason}" + (f"  kept by {dep}" if dep else "")
                         + (f"  ({v.detail})" if v.detail else ""))
        lines += [f"  stale partial export, safe to remove: {p}" for p in self.partials]
        lines += [f"  removed the lease file of a run that is over: {p}" for p in self.lease_files_removed]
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
    for ev in [*ds.meta.find(Event, type=EXPORT_EVENT), *ds.meta.find(Event, type=RETRACTION_FAILED)]:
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
            label = "export" if ev is not None and ev.type in (EXPORT_EVENT, RETRACTION_FAILED) else "event"
        else:
            label = _NAMED.get(kind, kind)
        out[sid].setdefault(label, set()).add(rid)
    for fs in ds.meta.find(FeatureStatus):  # nested proofs: scanned directly, not only through the link rows
        for ref in _ids_in(fs.model_dump(mode="json")):
            if ref in owner:
                out[owner[ref]].setdefault("feature_status", set()).add(fs.id)
    from rplat.store.sync import sync_holds  # B07: a station's session not yet on its server is kept

    for sid, why in sync_holds(ds.home, {s: sessions[s] for s in want if s in sessions}).items():
        out[sid].setdefault("unsynced", set()).update(why)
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
    return sorted(str(p) for parent in export_parents(ds) for p in stale_partials(parent))


#: Set while ``apply`` plans: it re-checked the exports already, so the plan leaves them out (the plan's signature
#: stays as it is: tests wrap ``plan`` to run another apply inside it).
_IN_APPLY: contextvars.ContextVar[bool] = contextvars.ContextVar("rplat_retention_in_apply", default=False)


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
    busy = {e.session_id: e for e in ds.meta.find(Event, type=DELETING)}
    for sid in sorted(sessions):
        s = sessions[sid]
        keys = _keys(s)
        if sid not in old:
            verdicts[sid] = Verdict(sid, True, "recent", keys)
        elif sid in busy and _unreadable(busy[sid]):
            verdicts[sid] = Verdict(sid, True, "deleting", keys,
                                    detail=f"marker {busy[sid].id} names a lease that cannot be read, so no apply can "
                                           "tell whether its run is over and it stays fenced: once you know that run "
                                           f"is over, rplat retention resolve {busy[sid].id} --run-is-over")
        elif sid in busy:
            run = (lease_of(busy[sid]) or {}).get("run", "a run that names no lease")
            verdicts[sid] = Verdict(sid, True, "deleting", keys,
                                    detail=f"retention run {run} is deleting it, or died doing so: an apply resolves "
                                           "it once that run's lease is provably gone")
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
    return Plan(rule, False, [verdicts[s] for s in sorted(verdicts)], _partials(ds),
                retractions=[] if _IN_APPLY.get() else [*pending_retractions(ds), *recheck_exports(ds, apply=False)])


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


def _mark(ds: Datasets, ses: Session, keys: tuple[str, ...], rule: Rule, group: set[str], lease: Lease) -> Event:
    mark = Event(workspace_id=ses.workspace_id, type=DELETING, session_id=ses.id, severity="warn",
                 data={"keys": list(keys), "older_than_days": rule.older_than_days,
                       "fenced": _fenced_ids(ds, ses.id), "group": sorted(group - {ses.id}),
                       "lease": lease.for_marker(ses.workspace_id)})
    ds.meta.put(mark)  # the fence: from its commit on, no record that depends on the session can be written
    return mark


def _shared_by_others(group: set[str], keys: Iterable[str], holders: dict[str, set[str]]) -> str | None:
    for k in sorted(set(keys)):
        other = sorted(holders.get(k, set()) - group)
        if other:
            return f"blob key {k} is also session {other[0]}'s, which is not being deleted"
    return None


def _recorded(ds: Datasets, s: Session, key: str) -> set[str]:
    """The sha256 ``s`` recorded for the bytes under ``key``: ``raw_sha256`` for its raw key, the recovery's
    ``recovered_sha256`` for its recovered key."""
    out: set[str] = set()
    if key == s.raw_log_key and s.raw_sha256:
        out.add(s.raw_sha256)
    if key == s.recovered_log_key and s.recovery_derivation_id:
        d = ds.meta.try_get(Derivation, s.recovery_derivation_id)
        sha = d.params.get("recovered_sha256") if d is not None else None
        if isinstance(sha, str) and sha:
            out.add(sha)
    return out


def _delete_keys(ds: Datasets, keys: Iterable[str], deciders: Iterable[Session], lease: Lease
                 ) -> tuple[list[str], str | None]:
    """Delete each key, bound to the bytes it was decided on (F1): right before each delete (after the lease is
    renewed), the bytes under the key are hashed and must be bytes a deciding session recorded for that key. A key
    with no recorded hash, or other bytes now, is not deleted and the loop stops there. Returns the keys deleted and
    why it stopped (None: all done). A key already gone is skipped."""
    deciders = list(deciders)
    done: list[str] = []
    for k in keys:
        lease.check()
        want = set().union(*(_recorded(ds, s, k) for s in deciders if k in _keys(s)))
        got = blob_sha256(ds, k)
        if got is None and not _in_blob(ds, (k,)):
            continue  # already gone: nothing to delete
        if not want:
            return done, f"blob key {k}: no session being deleted recorded a hash for it, so what it holds is unbound"
        if got not in want:
            return done, (f"blob key {k} holds other bytes than the session being deleted recorded (sha256 "
                          f"{str(got)[:12]}, recorded {', '.join(sorted(w[:12] for w in want))}): left as is")
        ds.blob.delete(k)
        done.append(k)
    return done, None


RETIRING = ".retiring-"  # a working copy claimed for removal: ``.<file>.retiring-<delete token>-<32 hex>``, next to it


def claim_token(marker_ids: Iterable[str]) -> str:
    """The token of one group's delete, derived from its deleting markers (the smallest id), so a run that finishes
    a stopped delete names the same claims the stopped run made, and no other file."""
    return hashlib.sha256(min(marker_ids).encode()).hexdigest()[:32]


def _drop_working_copies(ds: Datasets, keys: Iterable[str], deciders: Iterable[Session], token: str) -> list[str]:
    """Once every blob key of a group is deleted: the working copy of each key in the home (``<home>/<key>``, where
    a station run writes its session file and stores the same bytes under the same key, CHI-980) is removed too,
    bound the same way as the blob delete (F1): only while its bytes are bytes a deciding session recorded for that
    key. Each copy is first claimed: renamed (atomic, same folder) to ``.<file>.retiring-<token>-<32 hex>``
    (``token``: this delete's, ``claim_token``), then hashed from one open handle. A claim is removed only when its
    own bytes are recorded bytes and it is unchanged since it was hashed (``check_unchanged``), never for any other
    reason, so a file put at the key or written to the claim meanwhile is never removed. A copy this call claimed
    with other bytes (or that cannot be read) is put back at its name by a hard link, never over a file there by
    then; its claimed name stays as a second link, named. A claim of this delete a stopped run left is removed on
    recorded bytes and otherwise never moved, only named. A file named like a claim but not this delete's is left
    alone and named. Returns one line per copy or file left."""
    import os
    import re
    import uuid

    from rplat.data.session import SessionError, check_unchanged, sha256_and_state

    if ds.home is None:
        return []
    deciders = list(deciders)
    left: list[str] = []
    for k in keys:
        p = ds.home / k
        want = set().union(*(_recorded(ds, s, k) for s in deciders if k in _keys(s)))
        ours = re.compile(re.escape(f".{p.name}{RETIRING}{token}-") + "[0-9a-f]{32}")
        try:  # the blob is deleted already: a copy that cannot be read or removed is named, never a stuck delete
            found = sorted(p.parent.glob(f".{p.name}{RETIRING}*")) if p.parent.is_dir() else []
            claims = [c for c in found if ours.fullmatch(c.name)]
            left += [f"{c} is named like a claim but is not this delete's: left alone" for c in found if c not in claims]
            mine = None
            # a copy put back by a stopped run is the same file as its kept claim: left at its name, not claimed
            # again (a file put at the name meanwhile is claimed next time; nothing is removed for this check)
            if p.is_file() and not any(os.path.samefile(c, p) for c in claims):
                mine = p.with_name(f".{p.name}{RETIRING}{token}-{uuid.uuid4().hex}")
                os.rename(p, mine)  # from here on nothing written at the key can be this file
                claims.append(mine)
            for claim in claims:
                try:
                    got, state = sha256_and_state(claim)
                except OSError as e:
                    got, why = None, f"cannot be read ({type(e).__name__}: {e})"
                else:
                    if got in want:
                        try:
                            check_unchanged(claim, state)
                        except SessionError:
                            left.append(f"claimed working copy {claim} changed after it was hashed: kept as is")
                            continue
                        claim.unlink()  # its own bytes are the deleted session's, unchanged: the only removal
                        continue
                    why = f"holds other bytes than the deleted session recorded (sha256 {got[:12]})"
                if claim != mine:  # a stopped run's claim: where it came from is not known, it is never moved
                    left.append(f"claimed working copy {claim} {why}: kept as is")
                    continue
                try:
                    os.link(claim, p)  # put back, never over a file that is at the key now
                except FileExistsError:
                    left.append(f"working copy {p} {why}, and a new file is at its name: kept as {claim.name}")
                    continue
                left.append(f"working copy {p} {why}: put back at its name ({claim.name} is a second link to it, "
                            "kept)")
        except OSError as e:
            left.append(f"working copy {p} not removed: {type(e).__name__}: {e}")
    return left


def _delete_group(ds: Datasets, rule: Rule, group: list[Verdict], sessions: dict[str, Session],
                  lease: Lease) -> None:
    """Fence, recheck, delete, record, for one key group (see the module doc). Verdicts are updated in place. The
    lease is renewed right before each blob delete: a run whose lease was taken over stops there (``LeaseLost``)."""
    sids = {v.session_id for v in group}
    marks = {v.session_id: _mark(ds, sessions[v.session_id], v.keys, rule, sids, lease) for v in group}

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

    mine = {m.id for m in marks.values()}
    for sid in sorted(sids):  # another run deleting (or done deleting) any of them: leave it to that run
        theirs = [e for e in ds.meta.find(Event, session_id=sid) if e.type in DELETING_EVENTS and e.id not in mine]
        if theirs:
            run = (lease_of(theirs[0]) or {}).get("run", "a run that names no lease")
            cancel("deleting", f"another retention run ({run}) is deleting session {sid} or has deleted it "
                               f"({theirs[0].type}): this run leaves it to that one")
            return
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
    deleted, why = _delete_keys(ds, keys, (sessions[s] for s in sids), lease)
    if why is not None and not deleted:  # nothing deleted: lift the fence, keep them, the next apply decides again
        cancel(CHANGED, why)
        return
    if why is not None:  # some keys gone: the markers stay, and recovery aborts or finishes once this run is over
        for v in group:
            v.keep, v.reason = True, CHANGED
            v.detail = f"{why}; deleted {', '.join(deleted)}; still marked deleting, resolved by a later apply"
        return
    left = _drop_working_copies(ds, keys, (sessions[s] for s in sids), claim_token(m.id for m in marks.values()))
    for v in group:
        ds.meta.update(Event, marks[v.session_id].id, type=DELETED, severity="info")
        v.reason = "deleted"
        v.detail = "; ".join(x for x in (v.detail, *left) if x)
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


def recover(ds: Datasets, *, now_ns: int | None = None, lease: Lease | None = None) -> list[Verdict]:
    """Resolve the markers of runs whose lease is provably gone (see the module doc). Returns a verdict per session
    it resolved, or found gone but left as is (``unresolved``). A marker whose run may be live is not returned and
    not touched. ``now_ns`` is accepted for symmetry with ``apply``; leases keep real time."""
    del now_ns
    if lease is None:
        with Lease(ds) as own:
            return recover(ds, lease=own)
    return _recover(ds, lease)[0]


def _recover(ds: Datasets, lease: Lease, declared_over: frozenset[str] = frozenset()
             ) -> tuple[list[Verdict], dict[str, str]]:
    """``recover``, plus why each group it left alone was left (session id -> reason). ``declared_over``: marker
    ids whose lease cannot be read and whose run a person has declared over (``resolve_unreadable``); every other
    marker of their group still needs its own proof."""
    markers: dict[str, list[Event]] = {}  # a session can hold markers of two runs (one cancels its own)
    for e in ds.meta.find(Event, type=DELETING):
        if e.session_id:
            markers.setdefault(e.session_id, []).append(e)
    if not markers:
        return [], {}
    sessions = _sessions(ds)
    holders = _holders(sessions)
    out: list[Verdict] = []
    left: dict[str, str] = {}
    done: set[str] = set()
    proofs: dict[str, Gone] = {}  # run -> proof it is over, held until every group is done
    try:
        for sid in sorted(markers):
            if sid in done:
                continue
            group = _group([sid], sessions, holders)
            done |= group
            mine = {s: markers[s] for s in sorted(group) if s in markers}
            for ev in (e for evs in mine.values() for e in evs):
                if ev.id in declared_over and _unreadable(ev):
                    continue  # its run was declared over by a person (CHI-995)
                run = (lease_of(ev) or {}).get("run", "")
                if run not in proofs:
                    proof, why = prove_gone(ds, ev, lease)
                    if proof is None:  # one live (or unprovable) run in the group: nothing in it is touched
                        left.update({s: f"marker {ev.id}: {why}" for s in mine})
                        break
                    proofs[proof.run] = proof
            else:
                got = _resolve(ds, group, mine, sessions, lease, declared_over)
                if not got:
                    left.update({s: "another run changed its marker first: that run is on it" for s in mine})
                out += got
    finally:
        for p in proofs.values():
            p.release()
    return out, left


def _unreadable(marker: Event) -> bool:
    """A marker that names a lease this cannot read (so no proof can say whether its run is over)."""
    return "lease" in marker.data and lease_of(marker) is None


def resolve_unreadable(ds: Datasets, marker_id: str) -> list[Verdict]:
    """CHI-995: the named way out for a ``raw_session_deleting`` marker whose lease cannot be read. No proof can
    say whether such a run is over, so recovery leaves the marker (and its fence) for good. The person who knows the
    run is over (``rplat retention resolve <marker> --run-is-over``) declares it: the marker is then resolved like a
    marker of a gone run, under this call's own lease (aborted, session kept, if anything depends on it now; else
    the delete is finished). Every other marker of its key group still needs its own proof. Raises ``ValueError``
    naming why when the marker is not such a marker, and ``LookupError`` when its group was left as is."""
    ev = ds.meta.try_get(Event, marker_id)
    if ev is None:
        raise ValueError(f"no event {marker_id}")
    if ev.type != DELETING:
        raise ValueError(f"event {marker_id} is a {ev.type}, not a {DELETING} marker: nothing to resolve")
    if not _unreadable(ev):
        run = (lease_of(ev) or {}).get("run", "no lease")
        raise ValueError(f"marker {marker_id} names a readable lease ({run}): `rplat retention run --apply` resolves "
                         "it once that run's lease is provably gone, so it is never declared over by hand")
    with Lease(ds) as lease:
        out, left = _recover(ds, lease, frozenset({marker_id}))
    mine = [v for v in out if v.session_id == ev.session_id]
    if not mine:
        why = left.get(ev.session_id or "", "its marker changed meanwhile")
        raise LookupError(f"marker {marker_id} left as is, still fenced: {why}")
    if mine[0].reason == UNRESOLVED:
        raise LookupError(f"marker {marker_id}: {mine[0].detail}")
    return out


def _adopt(ds: Datasets, mine: dict[str, list[Event]], lease: Lease,
           declared_over: frozenset[str] = frozenset()) -> dict[str, list[Event]] | None:
    """Take each marker over for this run (compare-and-set), so it is under this run's live lease while it is acted
    on. None when another run changed one first (it is on it)."""
    from rplat.data.retention_lease import _with_data
    from rplat.store.integrity import StaleVersion

    out: dict[str, list[Event]] = {}
    for s, evs in mine.items():
        for ev in evs:
            cur, ver = ds.meta.get_versioned(Event, ev.id)
            if cur.type != DELETING or cur.data.get("lease") != ev.data.get("lease"):
                return None
            extra: dict[str, Any] = {"taken_from": (lease_of(ev) or {}).get("run")}
            if ev.id in declared_over and _unreadable(ev):
                extra["declared_over"] = {"lease_was": repr(ev.data.get("lease"))[:500],
                                          "by": "rplat retention resolve --run-is-over"}
            try:
                out.setdefault(s, []).append(ds.meta.put_expecting(
                    _with_data(cur, lease=lease.for_marker(cur.workspace_id), **extra), ver))
            except StaleVersion:
                return None
    return out


def _resolve(ds: Datasets, group: set[str], mine: dict[str, list[Event]], sessions: dict[str, Session],
             lease: Lease, declared_over: frozenset[str] = frozenset()) -> list[Verdict]:
    """One key group whose markers' runs are all provably gone: abort or finish it (see the module doc)."""
    keys = sorted({k for s in group if s in sessions for k in _keys(sessions[s])})

    def keys_of(s: str) -> tuple[str, ...]:
        return _keys(sessions[s]) if s in sessions else ()

    try:
        deps = {s: d for s, d in dependents(ds, group).items() if d}
    except LookupError as e:  # keep everything, change nothing: the marker and its fence stay
        return [Verdict(s, True, UNRESOLVED, keys_of(s), detail=f"interrupted delete left as is, still fenced: {e}")
                for s in mine]
    reason, why = "", ""
    unmarked = sorted(group - set(deleting_sessions(ds, group)))
    if unmarked:
        reason, why = "shared_key", f"blob key held by session {unmarked[0]}, which is not being deleted"
    elif deps:
        reason, why = "has_dependents", f"depended on by {', '.join(sorted(deps))}"
    adopted = _adopt(ds, mine, lease, declared_over)
    if adopted is None:
        return []
    present = [k for k in keys if _in_blob(ds, (k,))]
    deleted: list[str] = []
    if not reason:  # finish: each key bound to the bytes the sessions recorded (F1)
        deleted, stop = _delete_keys(ds, present, (sessions[s] for s in group if s in sessions), lease)
        if stop is not None and deleted:  # stopped part way: the markers stay for the next apply
            return [Verdict(s, True, CHANGED, keys_of(s), detail=f"interrupted delete left as is, still fenced: "
                                                                 f"{stop}; deleted {', '.join(deleted)}")
                    for s in adopted]
        if stop is not None:
            reason, why = CHANGED, stop
    out: list[Verdict] = []
    if reason and present:
        for s, evs in adopted.items():
            for ev in evs:
                ds.meta.update(Event, ev.id, type=ABORTED, data={
                    **ev.data, "aborted": reason, "detail": why, "missing_keys": sorted(set(keys) - set(present))})
            out.append(Verdict(s, True, "has_dependents" if s in deps else reason, keys_of(s), deps.get(s, {}),
                               detail=f"interrupted delete aborted ({reason}: {why})"))
        return out
    if reason:
        for s, evs in adopted.items():  # every byte is already gone: say so, with what depends on it
            for ev in evs:
                ds.meta.update(Event, ev.id, type=DELETED, severity="info")
            ev = evs[0]
            v = Verdict(s, False, "deleted", keys_of(s),
                        detail=f"interrupted delete: the bytes were already gone ({reason}: {why})")
            if deps.get(s):
                v.late_dependents = deps[s]
                ds.meta.put(Event(workspace_id=ev.workspace_id, type=LATE, session_id=s, severity="error",
                                  data={"dependents": deps[s]}))
            out.append(v)
        return out
    left = _drop_working_copies(ds, keys, (sessions[s] for s in group if s in sessions),
                                claim_token(ev.id for evs in adopted.values() for ev in evs))
    for s, evs in adopted.items():
        for ev in evs:
            ds.meta.update(Event, ev.id, type=DELETED, severity="info")
        out.append(Verdict(s, False, "deleted", keys_of(s), detail="; ".join(["interrupted delete finished", *left])))
    _late(ds, out, {s: evs[0].workspace_id for s, evs in adopted.items()}, keys)
    return out


def apply(ds: Datasets, rule: Rule, *, now_ns: int | None = None) -> Plan:
    """Resolve interrupted deletes, then delete what ``plan`` marks deletable, through the blob store, one key group
    at a time under the protocol in the module doc, holding a lease for the whole run. Any error listing the
    stores deletes nothing. ``LeaseLost`` means another run took this one's lease over: it stopped before deleting
    more, and that run resolves what this one left."""
    with Lease(ds) as lease:
        return _apply(ds, rule, lease, now_ns)


def _apply(ds: Datasets, rule: Rule, lease: Lease, now_ns: int | None) -> Plan:
    retractions = [*retry_retractions(ds), *recheck_exports(ds, apply=True)]
    recovered = recover(ds, lease=lease)
    swept = sweep_files(ds, lease)
    token = _IN_APPLY.set(True)
    try:
        first = plan(ds, rule, now_ns=now_ns)
    finally:
        _IN_APPLY.reset(token)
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
        _delete_group(ds, rule, group, sessions, lease)
    first.applied = True
    first.recovered = recovered
    first.retractions = retractions
    first.lease_files_removed = swept
    return first
