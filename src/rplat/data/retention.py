"""Retention: which raw sessions may be deleted, and only those nothing references.

A raw session is the one thing that cannot be remade (ADR 0007). A retention rule only ever says which sessions
are *old enough to be candidates*. Whether one may go is decided by its dependents, never by the rule:

- a **revision** (any dataset revision with an episode of the session, or derived from one of it, in any split)
- a **derivation** (one that names the session, or an episode of it, as a source or output; a recovered copy's
  ``recover_unsealed`` derivation counts, and so does a stored derived episode of the session)
- a **held-out set** (an episode of the session is held out, so the whole session is)
- a **stats artifact** (``NormStats`` over an episode of the session)
- an **export** (a ``dataset_exported`` event naming the session)

A session with any dependent is kept and reported with each dependent named. Fail closed: if the stores cannot be
listed, or a session cannot be tied to its episodes, nothing is deleted.

``plan`` never deletes. ``apply`` deletes only the sessions ``plan`` marks deletable, re-checks each one's
dependents right before its delete, and removes the file through the blob store API (``BlobStore.delete``): a
session whose file is not a key in the blob store is reported as ``not_in_blob_store`` and left alone. Each delete
is recorded as a ``raw_session_deleted`` event. The default everywhere is the dry run.
"""
from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from rplat.data.export.base import EXPORT_EVENT
from rplat.data.revision import Datasets
from rplat.schema import (
    DatasetRevision,
    Derivation,
    Episode,
    Event,
    HeldOutSet,
    NormStats,
    Session,
)

DELETE_EVENT = "raw_session_deleted"
KINDS = ("revision", "derivation", "held_out_set", "stats", "export")


@dataclass(frozen=True)
class Rule:
    """Sessions that ended at least ``older_than_days`` ago are candidates. A rule with no age keeps everything."""

    older_than_days: float | None = None
    workspace_id: str | None = None


@dataclass
class Verdict:
    session_id: str
    keep: bool
    reason: str  # "recent", "not_in_blob_store", "has_dependents", "deletable", "deleted"
    keys: tuple[str, ...] = ()
    dependents: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "keep": self.keep, "reason": self.reason, "keys": list(self.keys),
                "dependents": self.dependents}


@dataclass
class Plan:
    rule: Rule
    applied: bool
    verdicts: list[Verdict]

    @property
    def deletable(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.reason in ("deletable", "deleted")]

    def to_dict(self) -> dict[str, Any]:
        return {"dry_run": not self.applied, "older_than_days": self.rule.older_than_days,
                "sessions": [v.to_dict() for v in self.verdicts],
                "deletable": [v.session_id for v in self.verdicts if v.reason == "deletable"],
                "deleted": [v.session_id for v in self.verdicts if v.reason == "deleted"]}

    def render(self) -> str:
        head = ("retention: applied" if self.applied else "retention: dry run (nothing deleted; pass --apply)")
        lines = [head]
        for v in self.verdicts:
            dep = "; ".join(f"{k} {', '.join(ids[:3])}" + (f" +{len(ids) - 3}" if len(ids) > 3 else "")
                            for k, ids in v.dependents.items())
            lines.append(f"  {v.session_id}  {v.reason}" + (f"  kept by {dep}" if dep else ""))
        return "\n".join(lines)


def _sessions(ds: Datasets) -> dict[str, Session]:
    found: dict[str, Session] = {s.id: s for s in ds.meta.find(Session)}
    if ds.index is not None:
        found.update({s.id: s for s in ds.index.sessions()})  # the index is the newer view
    return found


def _episode_sessions(ds: Datasets) -> dict[str, str]:
    """Episode id -> its session, from the index and every episode in the meta store, derived ones included."""
    out = {e.id: e.session_id for e in ds.meta.find(Episode)}
    if ds.index is not None:
        out.update({e.id: e.session_id for e in ds.index.episodes()})
    return out


def dependents(ds: Datasets, session_ids: Iterable[str] | None = None) -> dict[str, dict[str, list[str]]]:
    """For each session, what still references it: kind -> ids. Read fresh from the stores. A session with an
    empty mapping has no dependent."""
    ds.refresh()
    ep_session = _episode_sessions(ds)
    want = set(session_ids) if session_ids is not None else set(_sessions(ds))
    out: dict[str, dict[str, set[str]]] = {s: {} for s in want}

    def add(session: str | None, kind: str, ident: str) -> None:
        if session in out:
            out[session].setdefault(kind, set()).add(ident)

    def of_ref(ref: str) -> str | None:
        return ref if ref in out else ep_session.get(ref)

    derived = {e.id for e in ds.meta.find(Episode) if e.derived_from is not None}
    for eid in derived:  # a stored derived episode keeps its source's session
        add(ep_session.get(eid), "derivation", eid)
    for rev in ds.meta.find(DatasetRevision):
        for eid in rev.episode_ids:
            if eid not in ep_session:
                raise LookupError(f"revision {rev.id} lists episode {eid}, which is in no store: cannot tell "
                                  "which session it needs")
            add(ep_session[eid], "revision", rev.id)
    for d in ds.meta.find(Derivation):
        for ref in (*d.source_ids, d.output_id):
            add(of_ref(ref), "derivation", d.id)
    for h in ds.meta.find(HeldOutSet):
        for eid in h.episode_ids:
            if eid not in ep_session:
                raise LookupError(f"held-out set {h.id} lists episode {eid}, which is in no store: cannot tell "
                                  "which session it holds out")
            add(ep_session[eid], "held_out_set", h.id)
    for ns in ds.meta.find(NormStats):
        for eid in ns.episode_ids:
            add(ep_session.get(eid), "stats", ns.id)
    for ev in ds.meta.find(Event, type=EXPORT_EVENT):
        for sid in ev.data.get("session_ids", ()):
            add(sid, "export", ev.id)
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


def plan(ds: Datasets, rule: Rule, *, now_ns: int | None = None) -> Plan:
    """What the rule would do. Deletes nothing."""
    now = _now() if now_ns is None else now_ns
    sessions = {sid: s for sid, s in _sessions(ds).items()
                if rule.workspace_id is None or s.workspace_id == rule.workspace_id}
    deps = dependents(ds, set(sessions))
    verdicts = []
    for sid in sorted(sessions):
        s = sessions[sid]
        keys = _keys(s)
        ended = _ended_ns(s)
        if rule.older_than_days is None or ended is None or now - ended < rule.older_than_days * 86400e9:
            verdicts.append(Verdict(sid, True, "recent", keys))
        elif deps[sid]:
            verdicts.append(Verdict(sid, True, "has_dependents", keys, deps[sid]))
        elif not _in_blob(ds, keys):
            verdicts.append(Verdict(sid, True, "not_in_blob_store", keys))
        else:
            verdicts.append(Verdict(sid, False, "deletable", keys))
    return Plan(rule, False, verdicts)


def apply(ds: Datasets, rule: Rule, *, now_ns: int | None = None) -> Plan:
    """Delete what ``plan`` marks deletable, through the blob store, after checking each session's dependents
    again. Any error listing the stores deletes nothing."""
    first = plan(ds, rule, now_ns=now_ns)
    for v in first.verdicts:
        if v.reason != "deletable":
            continue
        again = dependents(ds, {v.session_id})[v.session_id]  # fresh: a revision made since the plan counts
        if again:
            v.keep, v.reason, v.dependents = True, "has_dependents", again
            continue
        ses = _sessions(ds)[v.session_id]
        for k in v.keys:
            ds.blob.delete(k)
        ds.meta.put(Event(workspace_id=ses.workspace_id, type=DELETE_EVENT, session_id=v.session_id,
                          data={"keys": list(v.keys), "older_than_days": rule.older_than_days}))
        v.reason = "deleted"
    first.applied = True
    return first
