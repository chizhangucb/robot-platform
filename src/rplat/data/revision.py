"""Dataset revisions: write-once, hashed, checked before they train, walkable back to raw sessions.

- A ``DatasetRevision`` never changes. Its ``digest`` covers its content: each episode's session and window, the raw
  file hashes behind them, the splits and mix, the parent's digest, a content hash of its derivation (operation,
  parameters, source digests) and the held-out episodes. Random record ids are left out, so the same recipe on the
  same data gives the same digest, and an episode whose window was edited gives a different one.
- The unit of separation is the raw session. Train and eval never share a session, and a held-out episode holds
  out its whole session.
- ``check_revision`` is the gate before any training job (it reads flags and files fresh, every time): the digest
  holds, no episode is held out under any task of the workspace (the episode, its session, ancestors, descendants,
  siblings), train and eval share no session or origin, no episode anywhere in its derivation chain is flagged
  invalid, test only or forced handoff, every captured origin passes the A02 integrity gate (or an exception covers
  it), every episode is the revision's task and workspace, and every train source has a mix weight.
- A refusal at the point of change (adding an episode, building a revision) is also written to the meta store as
  a ``dataset_refused`` event, so it shows in the log and not only in the exit code.
- ``lock_held_out`` makes a held-out set that always contains every earlier one for its task: a session once held
  out never trains, in this revision or any later one.
- ``lineage`` walks a revision back through its derivations to the raw sessions and the hash of each file.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rplat.schema import (
    DatasetRevision,
    Derivation,
    Episode,
    Event,
    HeldOutSet,
    Session,
    Split,
    assert_disjoint,
    new_id,
)

#: validity flags that keep an episode out of every training view and every eval split
REFUSED_FLAGS = ("invalid", "test_only", "forced_handoff")
REFUSAL_EVENT = "dataset_refused"


class RevisionRefused(ValueError):
    """A revision, or a change to one, that must not be used. ``reasons`` names each problem."""

    def __init__(self, reasons: Sequence[str]):
        self.reasons = tuple(reasons)
        super().__init__("; ".join(self.reasons))


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def rplat_version() -> str:
    try:
        from importlib import metadata

        return metadata.version("rplat")
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------- where episodes and files come from


@dataclass
class Datasets:
    """What dataset code reads: the meta store (revisions, derived episodes, held-out sets, stats), the blob store
    (stats artifacts), and optionally the index (captured episodes with the labels people have put on them since).

    A captured episode is read from the index when there is one, so a flag added after a revision was made
    still counts at use. Raw files are found by ``paths`` first, then ``raw_dir``, then the session's key under
    ``home``."""

    meta: Any
    blob: Any = None
    index: Any = None
    raw_dir: Path | None = None
    home: Path | None = None
    paths: dict[str, Path] = field(default_factory=dict)
    _captured: dict[str, Episode] | None = field(default=None, repr=False)
    _gates: dict[tuple, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_platform(cls, platform: Any, *, index: Any = None, raw_dir: Path | None = None) -> "Datasets":
        return cls(meta=platform.meta, blob=platform.blob, index=index, raw_dir=raw_dir, home=platform.home)

    def captured(self) -> dict[str, Episode]:
        if self._captured is None:
            self._captured = {e.id: e for e in self.index.episodes()} if self.index is not None else {}
        return self._captured

    def refresh(self) -> None:
        self._captured = None

    def episode(self, episode_id: str) -> Episode:
        got = self.captured().get(episode_id)
        if got is not None:
            return got
        try:
            return self.meta.get(Episode, episode_id)
        except KeyError:
            raise KeyError(f"no episode {episode_id} in the index or the meta store") from None

    def session(self, session_id: str) -> Session:
        if self.index is not None:
            try:
                return self.index.session(session_id)
            except KeyError:
                pass
        try:
            return self.meta.get(Session, session_id)
        except KeyError:
            raise KeyError(f"no session {session_id} in the index or the meta store") from None

    def session_path(self, session_id: str) -> Path:
        if session_id in self.paths:
            return Path(self.paths[session_id])
        ses = self.session(session_id)
        key = ses.recovered_log_key or ses.raw_log_key or ""
        if key and Path(key).is_absolute() and Path(key).is_file():
            return Path(key)
        for base in ([self.raw_dir / Path(key).name] if self.raw_dir else []) + ([self.home / key] if self.home else []):
            if base.is_file():
                return base
        raise FileNotFoundError(f"raw file for session {session_id} ({key or 'no key'}) not found: give its path")

    def gate(self, session_id: str) -> Any:
        """The A02 gate report of a session's current raw file, with the recorded exceptions applied. One report
        per file state (size, mtime) and set of exceptions, so a replaced file is gated again."""
        from rplat.data.gate import gate_session
        from rplat.schema import CheckException

        path = self.session_path(session_id)
        st = path.stat()
        ses = self.session(session_id)
        excs = [e for k, v in (("session_id", session_id), ("station_id", ses.station_id))
                for e in self.meta.find(CheckException, **{k: v}) if e.workspace_id == ses.workspace_id]
        key = (session_id, str(path), st.st_size, st.st_mtime_ns, tuple(sorted(e.id for e in excs)))
        if key not in self._gates:
            self._gates[key] = gate_session(path, exceptions=excs)
        return self._gates[key]

    def gate_problem(self, root: Episode) -> str | None:
        """Why a captured episode may not be used, from the gate: the failed checks that no exception covers."""
        from rplat.data.gate import open_findings
        from rplat.data.session import SessionError

        try:
            report = self.gate(root.session_id)
        except (KeyError, OSError, ValueError, SessionError) as e:
            return f"no raw file to check: {e}"
        bad = report.failed_for(root.id)
        if not bad:
            return None
        return "; ".join(f"{c.name} ({f.stream or 'session'}: {f.message})" for c in bad
                         for f in open_findings(c, root.id)[:1])

    def mirror(self, episodes: Iterable[Episode]) -> None:
        """Copy captured episodes and their sessions into the meta store, so lineage reads from one place."""
        seen: set[str] = set()
        for e in episodes:
            if e.session_id not in seen:
                seen.add(e.session_id)
                try:
                    self.meta.put(self.session(e.session_id))
                except KeyError:
                    pass
            self.meta.put(e)


def root_of(ds: Datasets, episode_id: str) -> str:
    """The captured episode a derived one traces back to."""
    seen = set()
    cur = episode_id
    while True:
        ep = ds.episode(cur)
        if ep.derived_from is None:
            return cur
        if cur in seen:
            raise ValueError(f"episode {episode_id} has a derived_from cycle")
        seen.add(cur)
        cur = ep.derived_from


def chain_of(ds: Datasets, episode_id: str) -> list[Episode]:
    """The episode and every ancestor, nearest first."""
    out, seen, cur = [], set(), episode_id
    while cur is not None:
        if cur in seen:
            raise ValueError(f"episode {episode_id} has a derived_from cycle")
        seen.add(cur)
        ep = ds.episode(cur)
        out.append(ep)
        cur = ep.derived_from
    return out


def lineage_map(ds: Datasets, episode_ids: Iterable[str]) -> dict[str, str | None]:
    """Episode id -> derived_from for every episode and ancestor, the mapping ``assert_disjoint`` reads."""
    out: dict[str, str | None] = {}
    for i in episode_ids:
        for e in chain_of(ds, i):
            out[e.id] = e.derived_from
    return out


# ---------------------------------------------------------------- digest, build, verify


def derivation_digest(d: Derivation) -> str:
    """A hash of what a derivation did, without its random id: operation, parameters, the digests it read."""
    dump = d.model_dump(mode="json")
    return hashlib.sha256(canonical({"operation": d.operation, "params": dump["params"],
                                     "sources": sorted(dump["source_digests"].values())}).encode()).hexdigest()


def _content(ds: Datasets, episode_ids: Sequence[str]) -> dict[str, Any]:
    eps, sessions = [], {}
    for i in episode_ids:
        e = ds.episode(i)
        eps.append([e.id, e.session_id, e.start_time_ns, e.end_time_ns, e.num_frames, e.derived_from, e.source])
        if e.session_id not in sessions:
            try:
                sessions[e.session_id] = ds.session(e.session_id).raw_sha256 or ""
            except KeyError:
                sessions[e.session_id] = ""
    return {"episodes": eps, "raw": dict(sorted(sessions.items()))}


def _parts(ds: Datasets, *, parent_id: str | None, derivation: Derivation | None, held_out_set_id: str | None,
           episode_ids: Sequence[str]) -> dict[str, Any]:
    parent = ds.meta.get(DatasetRevision, parent_id).digest if parent_id else None
    held = sorted(ds.meta.get(HeldOutSet, held_out_set_id).episode_ids) if held_out_set_id else None
    return {"parent": parent, "derivation": derivation_digest(derivation) if derivation else None,
            "held_out": held, **_content(ds, episode_ids)}


def revision_digest(ds: Datasets, *, name: str, task_id: str, task_version: int | None, parent_id: str | None,
                    derivation: Derivation | None, episode_ids: Sequence[str], splits: Sequence[Split],
                    mix: Mapping[str, float], held_out_set_id: str | None, workspace_id: str) -> str:
    body = {"name": name, "workspace": workspace_id, "task": task_id, "task_version": task_version,
            "splits": [[s.name, s.role, list(s.episode_ids)] for s in splits], "mix": dict(sorted(mix.items())),
            **_parts(ds, parent_id=parent_id, derivation=derivation, held_out_set_id=held_out_set_id,
                     episode_ids=episode_ids)}
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def verify_revision(ds: Datasets, rev: DatasetRevision, derivation: Derivation | None = None) -> None:
    """Raise ``RevisionRefused`` unless the digest still matches what the revision holds and reads now.
    ``derivation`` is the one not stored yet, when a revision is checked before it is recorded."""
    try:
        d = derivation or (ds.meta.get(Derivation, rev.derivation_id) if rev.derivation_id else None)
        want = revision_digest(ds, name=rev.name, task_id=rev.task_id, task_version=rev.task_version,
                               parent_id=rev.parent_id, derivation=d, episode_ids=rev.episode_ids,
                               splits=rev.splits, mix=rev.mix, held_out_set_id=rev.held_out_set_id,
                               workspace_id=rev.workspace_id)
    except KeyError as e:
        raise RevisionRefused([f"revision {rev.id}: cannot rebuild its digest, {e.args[0]}"]) from None
    if rev.digest != want:
        raise RevisionRefused([f"revision {rev.id} does not match its digest: it, its episodes' windows, its "
                               "derivation or its raw files changed after it was made"])


def new_revision(ds: Datasets, *, revision_id: str, workspace_id: str, name: str, task_id: str,
                 task_version: int | None, episode_ids: Sequence[str], splits: Sequence[Split] = (),
                 mix: Mapping[str, float] | None = None, parent_id: str | None = None,
                 derivation: Derivation | None = None, held_out_set_id: str | None = None) -> DatasetRevision:
    mix = dict(mix or {})
    digest = revision_digest(ds, name=name, task_id=task_id, task_version=task_version, parent_id=parent_id,
                             derivation=derivation, episode_ids=episode_ids, splits=splits, mix=mix,
                             held_out_set_id=held_out_set_id, workspace_id=workspace_id)
    return DatasetRevision(id=revision_id, workspace_id=workspace_id, name=name, task_id=task_id,
                           task_version=task_version, parent_id=parent_id,
                           derivation_id=derivation.id if derivation else None, episode_ids=tuple(episode_ids),
                           splits=tuple(splits), mix=mix, held_out_set_id=held_out_set_id, digest=digest)


def train_episode_ids(rev: DatasetRevision) -> tuple[str, ...]:
    """Episodes that train: the ``train`` splits, or every episode of a revision that has no splits yet."""
    if not rev.splits:
        return rev.episode_ids
    return rev.episodes_in("train")


# ---------------------------------------------------------------- held-out sets


def held_out_sets(ds: Datasets, workspace_id: str, task_id: str | None = None) -> list[HeldOutSet]:
    """Held-out sets of the workspace, oldest first. Without ``task_id``, every task's: an episode held out under
    any task never trains under another."""
    found = [h for h in ds.meta.find(HeldOutSet) if h.workspace_id == workspace_id]
    if task_id is not None:
        found = [h for h in found if h.task_id == task_id]
    return sorted(found, key=lambda h: h.created_at)


def held_out_ids(ds: Datasets, workspace_id: str) -> set[str]:
    return {e for h in held_out_sets(ds, workspace_id) for e in h.episode_ids}


def held_out_sessions(ds: Datasets, workspace_id: str) -> set[str]:
    """The sessions of every held-out episode: the whole session is held out."""
    return {ds.episode(e).session_id for e in held_out_ids(ds, workspace_id)}


def _unit(seed: int, key: str) -> float:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 2**32


def lock_held_out(ds: Datasets, *, workspace_id: str, task_id: str, member_id: str,
                  episode_ids: Iterable[str] = (), fraction: float = 0.0, seed: int = 0,
                  candidates: Iterable[str] = ()) -> HeldOutSet | None:
    """Lock sessions away from training for ``task_id``. The unit is the raw session: the new set holds every
    captured episode of the sessions of the named ``episode_ids`` and of the ``candidates`` sessions a seeded hash
    puts under ``fraction``, plus every episode of the earlier sets of this task. With nothing new it returns the
    latest set unchanged, or None when nothing was ever locked."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction is between 0 and 1")
    prior = held_out_sets(ds, workspace_id, task_id)
    have = {ds.episode(e).session_id for h in prior for e in h.episode_ids} | held_out_sessions(ds, workspace_id)
    new: set[str] = set()
    for e in episode_ids:
        new.add(ds.episode(root_of(ds, e)).session_id)
    for e in candidates:
        sid = ds.episode(root_of(ds, e)).session_id
        if sid not in have and _unit(seed, sid) < fraction:
            new.add(sid)
    new -= have
    if not new:
        return prior[-1] if prior else None
    ids = {e for h in prior for e in h.episode_ids}
    ids |= {i for i, e in ds.captured().items() if e.session_id in new}
    ids |= {root_of(ds, e) for e in episode_ids}  # an episode not in the index (mirrored only)
    eps = [ds.episode(i) for i in sorted(ids)]
    ds.mirror(e for e in eps if e.derived_from is None)
    hs = HeldOutSet(workspace_id=workspace_id, name=f"{task_id}-held-out-{len(prior) + 1}", task_id=task_id,
                    episode_ids=tuple(sorted(ids)), initial_conditions=tuple(e.initial_condition for e in eps),
                    locked_by=member_id)
    ds.meta.put(hs)
    return hs


# ---------------------------------------------------------------- the checks


def check_revision(ds: Datasets, rev: DatasetRevision, derivation: Derivation | None = None) -> None:
    """Refuse a revision that must not train. Everything is read fresh: flags in the index, raw files, windows."""
    ds.refresh()
    reasons: list[str] = []
    try:
        verify_revision(ds, rev, derivation)
    except RevisionRefused as e:
        reasons.extend(e.reasons)
    scoring = set(rev.episodes_in("eval"))
    gate_seen: dict[str, str | None] = {}
    sessions: dict[str, str] = {}
    for eid in rev.episode_ids:
        try:
            chain = chain_of(ds, eid)
        except KeyError as e:
            reasons.append(str(e.args[0]))
            continue
        head, root = chain[0], chain[-1]
        sessions[eid] = head.session_id
        if head.workspace_id != rev.workspace_id:
            reasons.append(f"episode {eid} is in another workspace")
        if head.task_id is not None and head.task_id != rev.task_id:
            reasons.append(f"episode {eid} is for task {head.task_id}, the revision is for {rev.task_id}")
        for e in chain:
            bad = [f for f in REFUSED_FLAGS if f in e.validity_flags]
            if bad:
                where = "" if e.id == eid else f" (its source {e.id})"
                reasons.append(f"episode {eid}{where} is flagged {', '.join(bad)}"
                               + (": it never trains or scores" if eid not in scoring else ""))
                break
        if root.id not in gate_seen:
            gate_seen[root.id] = ds.gate_problem(root)
        if gate_seen[root.id]:
            reasons.append(f"episode {eid} (captured {root.id}) fails the integrity gate: {gate_seen[root.id]}")
    reasons.extend(_held_out_leaks(ds, rev, sessions))
    reasons.extend(_separation(ds, rev, sessions))
    if rev.mix:
        for eid in train_episode_ids(rev):
            if eid in sessions and ds.episode(eid).source not in rev.mix:
                reasons.append(f"episode {eid} has source {ds.episode(eid).source}, which the mix has no weight for")
                break
    if reasons:
        raise RevisionRefused(list(dict.fromkeys(reasons)))


def _separation(ds: Datasets, rev: DatasetRevision, sessions: Mapping[str, str]) -> list[str]:
    """Train and eval never share a raw session, so never an origin either."""
    if not rev.splits:
        return []
    train, ev = rev.episodes_in("train"), rev.episodes_in("eval")
    ts = {sessions[e]: e for e in train if e in sessions}
    es = {sessions[e]: e for e in ev if e in sessions}
    return [f"train and eval share session {s}: episode {ts[s]} trains, episode {es[s]} scores" for s in sorted(ts.keys() & es.keys())]


def _held_out_leaks(ds: Datasets, rev: DatasetRevision, sessions: Mapping[str, str]) -> list[str]:
    sets = held_out_sets(ds, rev.workspace_id)
    if rev.held_out_set_id is not None and rev.held_out_set_id not in {h.id for h in sets}:
        try:
            sets.append(ds.meta.get(HeldOutSet, rev.held_out_set_id))
        except KeyError:
            return [f"held-out set {rev.held_out_set_id} named by the revision is not stored"]
    if not sets:
        return []
    try:
        lin = lineage_map(ds, [*rev.episode_ids, *(e for h in sets for e in h.episode_ids)])
    except KeyError as e:
        return [str(e.args[0])]
    out = []
    unpinned = DatasetRevision.model_validate({**rev.model_dump(), "held_out_set_id": None})
    for h in sets:
        try:
            assert_disjoint(unpinned, h, lin)
        except ValueError as e:
            out.append(str(e))
    held_sessions = {ds.episode(e).session_id: e for h in sets for e in h.episode_ids}
    scoring = set(rev.episodes_in("eval"))
    for eid, sid in sessions.items():
        if sid in held_sessions and eid not in scoring:
            out.append(f"held-out session {sid} (episode {held_sessions[sid]}): episode {eid} of it cannot train")
    return out


def log_refusal(ds: Datasets, workspace_id: str, reason: str, **data: Any) -> Event:
    ev = Event(workspace_id=workspace_id, type=REFUSAL_EVENT, severity="warn", data={"reason": reason, **data})
    ds.meta.put(ev)
    return ev


# ---------------------------------------------------------------- recording a revision


def record_revision(ds: Datasets, rev: DatasetRevision, derivation: Derivation) -> DatasetRevision:
    """Store the derivation, then the revision (so a stored revision always has its derivation)."""
    if derivation.output_id != rev.id or rev.derivation_id != derivation.id:
        raise ValueError("the derivation and the revision do not name each other")
    ds.meta.put(derivation)
    ds.meta.put(rev)
    return rev


def make_derivation(*, workspace_id: str, operation: str, params: Mapping[str, Any], source_ids: Sequence[str],
                    source_digests: Mapping[str, str], output_id: str, derivation_id: str | None = None) -> Derivation:
    return Derivation(id=derivation_id or new_id("drv"), workspace_id=workspace_id, operation=operation,
                      params=dict(params), source_ids=tuple(source_ids), source_digests=dict(source_digests),
                      output_id=output_id, rplat_version=rplat_version())


def add_episodes(ds: Datasets, rev: DatasetRevision, episode_ids: Sequence[str], *, split: str = "train",
                 role: str = "train") -> DatasetRevision:
    """A new revision that is ``rev`` plus ``episode_ids``. Refused (and logged) when the result would train on a
    held-out session, hold a flagged episode, mix tasks, fail the gate, or put an eval episode, a trim of one, or
    anything from an eval session into train. An episode never moves between splits: a revision that already has
    it in another split refuses. ``rev`` itself is never touched."""
    try:
        check_revision(ds, rev)
        wanted = list(dict.fromkeys(episode_ids))
        for e in wanted:
            ds.episode(e)  # a missing episode is a KeyError, not a revision
        held_sess = held_out_sessions(ds, rev.workspace_id)
        for e in wanted:
            if ds.episode(e).session_id in held_sess:
                raise RevisionRefused([f"episode {e} is in a held-out session: it is scored only and never "
                                       "trains, itself or any trim of it"])
        where = {e: s.name for s in rev.splits for e in s.episode_ids}
        for e in wanted:
            if e in where and where[e] != split:
                raise RevisionRefused([f"episode {e} is already in split {where[e]!r}: an episode does not move "
                                       f"between splits (asked for {split!r})"])
        if role == "train" and rev.splits:
            eval_sessions = {ds.episode(e).session_id for e in rev.episodes_in("eval")}
            eval_roots = {root_of(ds, e) for e in rev.episodes_in("eval")}
            for e in wanted:
                if root_of(ds, e) in eval_roots or ds.episode(e).session_id in eval_sessions:
                    raise RevisionRefused([f"episode {e} shares an origin or a session with the eval split: "
                                           "eval episodes and their sessions never train"])
        drv_id, rid = new_id("drv"), new_id("ds")
        have = set(rev.episode_ids)
        extra = [e for e in wanted if e not in have]
        splits = [Split(name=s.name, role=s.role, episode_ids=s.episode_ids) for s in rev.splits]
        if rev.splits or split != "train" or role != "train":
            for i, s in enumerate(splits):
                if s.name == split:
                    if s.role != role:
                        raise RevisionRefused([f"split {split!r} has role {s.role}, not {role}"])
                    splits[i] = Split(name=s.name, role=s.role, episode_ids=(*s.episode_ids, *extra))
                    break
            else:
                splits.append(Split(name=split, role=role, episode_ids=tuple(extra)))
        drv = make_derivation(workspace_id=rev.workspace_id, operation="add_episodes",
                              params={"episode_ids": list(extra), "split": split, "role": role},
                              source_ids=[rev.id], source_digests={rev.id: rev.digest}, output_id=rid,
                              derivation_id=drv_id)
        new = new_revision(ds, revision_id=rid, workspace_id=rev.workspace_id, name=rev.name, task_id=rev.task_id,
                           task_version=rev.task_version, episode_ids=[*rev.episode_ids, *extra], splits=splits,
                           mix=rev.mix, parent_id=rev.id, derivation=drv, held_out_set_id=rev.held_out_set_id)
        check_revision(ds, new, drv)
    except RevisionRefused as e:
        log_refusal(ds, rev.workspace_id, str(e), revision_id=rev.id, episode_ids=list(episode_ids),
                    operation="add_episodes")
        raise
    ds.mirror(e for e in (ds.episode(i) for i in extra) if e.derived_from is None)
    return record_revision(ds, new, drv)


# ---------------------------------------------------------------- lineage


def lineage(ds: Datasets, revision_id: str) -> dict[str, Any]:
    """The revision, its chain of derivations back to the raw sessions, and each raw file's recorded hash.

    ``chain`` lists the revision first, then each parent: its derivation (operation, params, source digests) and
    whether those digests still match what is stored now. ``sessions`` lists every raw session behind the
    revision's episodes with the raw file hash the index recorded."""
    chain = []
    cur: str | None = revision_id
    seen: set[str] = set()
    final: DatasetRevision | None = None
    while cur is not None:
        if cur in seen:
            raise ValueError(f"revision {cur} is its own ancestor")
        seen.add(cur)
        rev = ds.meta.get(DatasetRevision, cur)
        final = final or rev
        node: dict[str, Any] = {"revision_id": rev.id, "name": rev.name, "digest": rev.digest,
                                "digest_ok": True, "episodes": len(rev.episode_ids),
                                "held_out_set_id": rev.held_out_set_id, "derivation": None}
        try:
            verify_revision(ds, rev)
        except RevisionRefused:
            node["digest_ok"] = False
        if rev.derivation_id is not None:
            d = ds.meta.try_get(Derivation, rev.derivation_id)
            if d is None:
                node["derivation"] = {"id": rev.derivation_id, "missing": True}
            else:
                dump = d.model_dump(mode="json")
                node["derivation"] = {"id": d.id, "operation": d.operation, "params": dump["params"],
                                      "source_ids": list(d.source_ids), "source_digests": dump["source_digests"],
                                      "digests_ok": _digests_ok(ds, d), "rplat_version": d.rplat_version}
        chain.append(node)
        cur = rev.parent_id
    assert final is not None
    sessions: dict[str, dict[str, Any]] = {}
    for eid in final.episode_ids:
        for e in chain_of(ds, eid):
            if e.derived_from is None:
                s = ds.meta.try_get(Session, e.session_id) or ds.session(e.session_id)
                sessions.setdefault(e.session_id, {"session_id": s.id, "raw_log_key": s.raw_log_key,
                                                   "raw_sha256": s.raw_sha256, "sealed": s.sealed,
                                                   "episodes": []})["episodes"].append(e.id)
    return {"revision_id": final.id, "name": final.name, "chain": chain, "sessions": list(sessions.values())}


def _digests_ok(ds: Datasets, d: Derivation) -> bool:
    for sid, want in d.source_digests.items():
        if sid.startswith("ds_"):
            r = ds.meta.try_get(DatasetRevision, sid)
            if r is None or r.digest != want:
                return False
        elif sid.startswith("ses_"):
            try:
                if ds.session(sid).raw_sha256 != want:
                    return False
            except KeyError:
                return False
    return True


def render_lineage(info: Mapping[str, Any]) -> str:
    lines = [f"{info['revision_id']}  {info['name']}"]
    for depth, n in enumerate(info["chain"]):
        pad = "  " * (depth + 1)
        flag = "" if n["digest_ok"] else "  DIGEST MISMATCH"
        lines.append(f"{pad}revision {n['revision_id']} {n['name']}  {n['episodes']} episodes  "
                     f"digest {n['digest'][:12]}{flag}")
        d = n["derivation"]
        if d is None:
            continue
        if d.get("missing"):
            lines.append(f"{pad}  derivation {d['id']}  (not stored)")
            continue
        ok = "" if d["digests_ok"] else "  SOURCE CHANGED"
        lines.append(f"{pad}  {d['operation']}  derivation {d['id']}  from {', '.join(d['source_ids'][:4])}"
                     + (f" and {len(d['source_ids']) - 4} more" if len(d["source_ids"]) > 4 else "") + ok)
    lines.append("raw sessions:")
    for s in info["sessions"]:
        lines.append(f"  {s['session_id']}  {s['raw_log_key']}  sha256 {(s['raw_sha256'] or 'unknown')[:16]}  "
                     f"{len(s['episodes'])} episodes")
    return "\n".join(lines)
