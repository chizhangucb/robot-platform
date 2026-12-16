"""Dataset revisions: write-once, hashed, checked before they train, walkable back to raw sessions.

- A ``DatasetRevision`` never changes. Its ``digest`` is built by one function, ``digest_input``, from the stored,
  normalized records: every field a training view reads (``VIEW_FIELDS``: each episode's session, window, arms and
  source, the splits and mix weights, the raw file hashes) plus lineage (parent digest, a content hash of the
  derivation with its parameters, the held-out episodes). Random record ids are left out, so the same recipe on the
  same data gives the same digest, and an edit to anything the view reads gives a different one.
- The bytes a view reads are the bytes the digest names: each raw file is hashed (again whenever its size, mtime,
  ctime, inode or device moved) and must equal the hash the index recorded, at every check and every read.
- The unit of separation is the raw session. Train and eval never share a session, and a held-out episode holds
  out its whole session.
- ``check_revision`` is the gate before any training job (it reads flags and files fresh, every time): the digest
  holds, each raw file is the one the index hashed, a derived episode reads only inside its source's window, no
  episode is held out under any task of the workspace (the episode, its session, ancestors, descendants,
  siblings), train and eval share no session or origin, no generated episode scores (in an eval split or a
  held-out session: ``generated_scoring``; generated is any stored marker, ``generated_reason``), no episode anywhere in its derivation chain is flagged
  invalid, test only or forced handoff, every captured origin passes the A02 integrity gate (or an exception covers
  it), every episode is the revision's task and workspace, and every train source has a mix weight.
- A refusal at the point of change (adding an episode, building a revision) is also written to the meta store as
  a ``dataset_refused`` event, so it shows in the log and not only in the exit code.
- ``lock_held_out`` makes a held-out set that always contains every earlier one for its task: a session once held
  out never trains, in this revision or any later one.
- Retention fences a raw session before it deletes it (``rplat.store.integrity``): the meta store refuses any
  record that would depend on it, so a revision, derivation, derived episode, held-out set or stats record
  naming it is refused (``store_dependent``: logged, ``RevisionRefused``). A revision stored before the fence that
  reads a session retention is deleting or has deleted is refused by ``check_revision`` and ``use_problem``, so
  by every reader (training view, stats, export).
- ``lineage`` walks a revision back through its derivations to the raw sessions and the hash of each file.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rplat.data.loader import FileKey, file_key
from rplat.store.integrity import FENCE_EVENTS, Fenced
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
    _hashed: dict[str, tuple[FileKey, str]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_platform(cls, platform: Any, *, index: Any = None, raw_dir: Path | None = None) -> "Datasets":
        """The platform's stores with ``index``. On a plain local home, the first open runs the one upgrade of
        licence rows older writers left (``rplat.api.local_owner.upgrade_older_licence_rows``), and finishes any
        ``twin generate`` run that stopped (``rplat.data.generate_journal``), its derivation included."""
        if index is not None:
            from rplat.api.local_owner import upgrade_older_licence_rows

            upgrade_older_licence_rows(index, platform.meta)
            if hasattr(index, "finish_generates"):
                index.finish_generates(platform.meta)  # a twin generate run that stopped: its derivation goes too
        return cls(meta=platform.meta, blob=platform.blob, index=index, raw_dir=raw_dir, home=platform.home)

    def captured(self) -> dict[str, Episode]:
        if self._captured is None:
            self._captured = {e.id: e for e in self.index.episodes()} if self.index is not None else {}
            grants: dict[str, list[dict[str, Any]]] = {}
            if self._captured:
                for r in self.index.rows("label"):
                    if r["episode_id"] in self._captured:
                        grants.setdefault(r["episode_id"], []).append(r)
            for eid, rows in grants.items():
                self._captured[eid] = self._counted_exports(self._captured[eid], rows)
        return self._captured

    def _counted_exports(self, e: Episode, rows: Sequence[Mapping[str, Any]] | None = None) -> Episode:
        """``e`` with only the allowed exports the export counts (R2 round 2): a format the index's grant rows allow
        with no record behind them in this meta store (``index.unbacked_grant_problem``) is dropped, so no copy a
        revise writes (the meta store's, a derived one) allows what the export of the index copy would refuse."""
        if self.index is None or not e.allowed_exports:
            return e
        from rplat.data.index import recorded_export_decisions, unbacked_grant_problem

        if rows is None:
            rows = [r for r in self.index.rows("label") if r["episode_id"] == e.id]
        if not any(r["key"] == "allowed_export" for r in rows):
            return e
        recs, _ = recorded_export_decisions(self.meta, e.id)
        drop = {f for f in e.allowed_exports if unbacked_grant_problem(rows, recs, f)}
        return e.model_copy(update={"allowed_exports": tuple(f for f in e.allowed_exports if f not in drop)}) \
            if drop else e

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

    def raw_bytes(self, session_id: str) -> tuple[Path, FileKey, str]:
        """The session's raw file as it is now: path, ``file_key`` and the sha256 of its bytes. Hashed again only
        when the key moved since the last hash (in this process, or as ``remember_raw`` was told)."""
        from rplat.data import session as session_mod

        path = self.session_path(session_id)
        for _ in range(3):
            key = file_key(path)
            hit = self._hashed.get(str(path))
            if hit is not None and hit[0] == key:
                return path, key, hit[1]
            sha = session_mod.sha256_file(path)
            if file_key(path) == key:  # unchanged while hashed: the hash is of the bytes with this key
                self._hashed[str(path)] = (key, sha)
                return path, key, sha
        raise OSError(f"raw file {path} keeps changing: cannot hash it")

    def remember_raw(self, session_id: str, key: Sequence[int], sha: str) -> None:
        """Spare a hash: trust that the session's file still holds the bytes the index recorded while its
        ``file_key`` is ``key``, as a record whose own bytes were checked (a stats artifact) says it was when they
        were hashed. Only a claim of the recorded hash is taken, never over a hash this process made for the
        same key, and never when the file's key is another one now."""
        try:
            if sha != self.expected_sha256(session_id):
                return
            path = self.session_path(session_id)
            now = file_key(path)
            hit = self._hashed.get(str(path))
            if now == tuple(key) and (hit is None or hit[0] != now):
                self._hashed[str(path)] = (now, sha)
        except (KeyError, OSError):
            pass

    def recovered_sha256(self, session_id: str) -> str | None:
        """The recorded sha256 of a recovered session's recovered copy (the file its episodes were read from): the
        index row, else the ``recover_unsealed`` derivation the session names. None for a session not recovered."""
        if self.index is not None and hasattr(self.index, "recovered_sha256"):
            try:
                got = self.index.recovered_sha256(session_id)
            except KeyError:
                got = None
            if got:
                return got
        ses = self.session(session_id)
        if ses.recovery_derivation_id:
            try:
                d = self.meta.get(Derivation, ses.recovery_derivation_id)
            except KeyError:
                d = None
            if d is not None and d.operation == "recover_unsealed" and session_id in d.source_ids:
                return d.params.get("recovered_sha256")
        return None

    def expected_sha256(self, session_id: str) -> str | None:
        """The hash the bytes a view reads for this session must have: the recovered copy's for a recovered
        session, else the raw file's. None when nothing was recorded (then nothing is read)."""
        return self.recovered_sha256(session_id) or self.session(session_id).raw_sha256

    def raw_problem(self, session_id: str) -> str | None:
        """Why the raw file a view would read for this session is not the bytes the index recorded, or None. A
        recovered session reads its recovered copy, checked against the copy's own recorded hash."""
        try:
            ses = self.session(session_id)
            rec = self.recovered_sha256(session_id)
            path, _, sha = self.raw_bytes(session_id)
        except (KeyError, OSError, ValueError) as e:
            return f"no raw file to read: {e}"
        want = rec or ses.raw_sha256
        if not want:
            return f"the index recorded no hash for the raw file of session {session_id}"
        if sha == want:
            return None
        what = "recovered copy" if rec else "raw file"
        hint = "" if rec or not ses.recovered_log_key else " (a recovered session with no recorded hash for its copy)"
        return (f"the {what} of session {session_id} on disk ({path.name}, sha256 {sha[:12]}) is not the one the "
                f"index recorded (sha256 {want[:12]}){hint}")

    def gate(self, session_id: str) -> Any:
        """The A02 gate report of a session's current raw file, with the recorded exceptions applied. One report
        per file state (``file_key``) and set of exceptions, so a replaced or edited file is gated again."""
        from rplat.data.gate import gate_session
        from rplat.schema import CheckException

        path = self.session_path(session_id)
        ses = self.session(session_id)
        excs = [e for k, v in (("session_id", session_id), ("station_id", ses.station_id))
                for e in self.meta.find(CheckException, **{k: v}) if e.workspace_id == ses.workspace_id]
        key = (session_id, str(path), file_key(path), tuple(sorted(e.id for e in excs)))
        if key not in self._gates:
            self._gates[key] = gate_session(path, exceptions=excs)
        return self._gates[key]

    def gate_problem(self, root: Episode) -> str | None:
        """Why a captured episode may not be used, from the gate: the failed checks that no exception covers."""
        from rplat.data.gate import open_findings

        try:
            report = self.gate(root.session_id)
        except Exception as e:  # noqa: BLE001 - a missing or corrupt file (any reader error) is a refusal, not a crash
            return f"no readable raw file to check: {type(e).__name__}: {e}"
        bad = report.failed_for(root.id)
        if not bad:
            return None
        return "; ".join(f"{c.name} ({f.stream or 'session'}: {f.message})" for c in bad
                         for f in open_findings(c, root.id)[:1])

    def mirror(self, episodes: Iterable[Episode]) -> None:
        """Copy captured episodes and their sessions into the meta store, so lineage reads from one place. A copy
        never erases a generated marker (``generated_reason``): when the meta store's copy says generated, or says
        another source than the one copied, the copy keeps source ``generated``."""
        seen: set[str] = set()
        for e in episodes:
            if e.session_id not in seen:
                seen.add(e.session_id)
                try:
                    self.meta.put(self.session(e.session_id))
                except KeyError:
                    pass
            if (self._captured or {}).get(e.id) is not e:  # captured() counted it already
                e = self._counted_exports(e)  # never a format the export would not count (R2 round 2)
            old = self.meta.try_get(Episode, e.id)
            if old is not None and old.source != e.source:
                e = e.model_copy(update={"source": "generated"})
            self.meta.put(e)


def blob_sha256(ds: Datasets, key: str) -> str | None:
    """The sha256 of the bytes the blob store holds under ``key`` now, or None when it holds none (no blob store,
    no such key, or ``key`` is not a key of the blob store, such as an absolute path). A store with local paths is
    hashed in blocks; any other is read whole."""
    if ds.blob is None:
        return None
    try:
        if not ds.blob.exists(key):
            return None
    except ValueError:  # not a key of the blob store
        return None
    try:
        local = Path(ds.blob.path(key))
    except (AttributeError, NotImplementedError):  # no local path capability (Unsupported)
        local = None
    try:
        if local is not None:
            h = hashlib.sha256()
            with open(local, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            return h.hexdigest()
        return hashlib.sha256(ds.blob.get(key)).hexdigest()
    except (FileNotFoundError, KeyError):
        return None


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


DIGEST_VERSION = 3

#: Every field a training view reads, per record. The view (``TrainingView``, ``FrameSource``, ``compute``) reads
#: nothing else: ``tests/data/test_dataset_digest_fields.py`` spies on what it reads and mutates every field of every
#: record, so a field added to the view without being added here fails that test.
VIEW_FIELDS: Mapping[str, tuple[str, ...]] = {
    # which episodes train and how much each counts
    "DatasetRevision": ("episode_ids", "splits", "mix"),
    # the id each frame carries, which session, which arms, which time window, and the mix weight's key
    "Episode": ("id", "session_id", "arms", "start_time_ns", "end_time_ns", "source"),
    # the bytes: whichever file is read must hash to the raw file's hash or, for a recovered session, to the
    # recovered copy's hash, found through its recovery derivation or the index row (``Datasets.raw_problem``)
    "Session": ("raw_sha256", "recovery_derivation_id"),
}
#: Where a session's file is found. Read by the view but not hashed: a file found anywhere is refused unless its
#: bytes hash to the digest's ``raw_sha256``, so moving a file never changes frames and needs no new revision.
RAW_LOCATION_FIELDS = ("raw_log_key", "recovered_log_key")
#: Fields the digest also covers though the view does not read them: what the revision is (name, task,
#: workspace), and lineage an edit must not repoint (an episode's origin and place in its session).
LINEAGE_FIELDS: Mapping[str, tuple[str, ...]] = {
    "DatasetRevision": ("name", "workspace_id", "task_id", "task_version"),
    "Episode": ("workspace_id", "station_id", "index", "task_id", "task_version", "derived_from", "num_frames"),
}


def derivation_digest(d: Derivation) -> str:
    """A hash of what a derivation did, without its random id: operation, parameters (every filter and setting a
    step ran with), the digests of what it read. From the normalized record, so a stored and a fresh one agree."""
    dump = d.model_dump(mode="json")
    return hashlib.sha256(canonical({"operation": dump["operation"], "params": dump["params"],
                                     "sources": sorted(dump["source_digests"].values())}).encode()).hexdigest()


def _pick(record: Any, kind: str) -> dict[str, Any]:
    dump = record.model_dump(mode="json")
    return {k: dump[k] for k in (*VIEW_FIELDS.get(kind, ()), *LINEAGE_FIELDS.get(kind, ()))}


def digest_input(ds: Datasets, rev: DatasetRevision, derivation: Derivation | None = None) -> dict[str, Any]:
    """What a revision's digest is a hash of: the one place it is built. Everything comes from validated records
    (``rev`` itself, the stored episodes, sessions, parent, derivation and held-out set), dumped as JSON, so a value
    the schema normalizes (an integer mix weight becomes a float) hashes the same before and after it is stored.
    ``derivation`` is the one not stored yet, when a revision is checked before it is recorded."""
    d = derivation or (ds.meta.get(Derivation, rev.derivation_id) if rev.derivation_id else None)
    episodes, raw = [], {}
    for i in rev.episode_ids:
        e = ds.episode(i)
        episodes.append(_pick(e, "Episode"))
        if e.session_id not in raw:
            try:
                raw[e.session_id] = {**_pick(ds.session(e.session_id), "Session"),
                                     "recovered_sha256": ds.recovered_sha256(e.session_id)}
            except KeyError:
                raw[e.session_id] = None
    return {
        "v": DIGEST_VERSION,
        "revision": _pick(rev, "DatasetRevision"),
        "episodes": episodes,
        "sessions": dict(sorted(raw.items())),
        "parent": ds.meta.get(DatasetRevision, rev.parent_id).digest if rev.parent_id else None,
        "derivation": derivation_digest(d) if d is not None else None,
        "held_out": sorted(ds.meta.get(HeldOutSet, rev.held_out_set_id).episode_ids) if rev.held_out_set_id else None,
    }


def revision_digest(ds: Datasets, rev: DatasetRevision, derivation: Derivation | None = None) -> str:
    return hashlib.sha256(canonical(digest_input(ds, rev, derivation)).encode()).hexdigest()


def verify_revision(ds: Datasets, rev: DatasetRevision, derivation: Derivation | None = None) -> None:
    """Raise ``RevisionRefused`` unless the digest still matches what the revision holds and reads now.
    ``derivation`` is the one not stored yet, when a revision is checked before it is recorded."""
    try:
        want = revision_digest(ds, rev, derivation)
    except KeyError as e:
        raise RevisionRefused([f"revision {rev.id}: cannot rebuild its digest, {e.args[0]}"]) from None
    if rev.digest != want:
        raise RevisionRefused([f"revision {rev.id} does not match its digest: it, an episode's window, arms or "
                               "source, its derivation or a raw file hash changed after it was made"])


def new_revision(ds: Datasets, *, revision_id: str, workspace_id: str, name: str, task_id: str,
                 task_version: int | None, episode_ids: Sequence[str], splits: Sequence[Split] = (),
                 mix: Mapping[str, float] | None = None, parent_id: str | None = None,
                 derivation: Derivation | None = None, held_out_set_id: str | None = None) -> DatasetRevision:
    """A revision with its digest. The record is validated first and the digest taken from it, never from the
    arguments, so what is hashed is what is stored."""
    draft = DatasetRevision(id=revision_id, workspace_id=workspace_id, name=name, task_id=task_id,
                            task_version=task_version, parent_id=parent_id,
                            derivation_id=derivation.id if derivation else None, episode_ids=tuple(episode_ids),
                            splits=tuple(splits), mix=dict(mix or {}), held_out_set_id=held_out_set_id)
    return DatasetRevision.model_validate({**draft.model_dump(), "digest": revision_digest(ds, draft, derivation)})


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


def _stored_copies(ds: Datasets, episode_id: str) -> list[tuple[str, Episode]]:
    """Every stored copy of an episode, with the store that holds it: the index (as ``ds`` reads it) and the meta
    store. Empty when neither holds it."""
    out: list[tuple[str, Episode]] = []
    got = ds.captured().get(episode_id)
    if got is not None:
        out.append(("index", got))
    mine = ds.meta.try_get(Episode, episode_id)
    if mine is not None:
        out.append(("meta store", mine))
    return out


def _session_generated(ds: Datasets, session_id: str) -> str | None:
    """Why raw session ``session_id`` is generated data, or None: an episode the index or the meta store lists in
    it has source ``generated``, or a ``twin_generate`` derivation made it. Any one marker is enough."""
    for e in ds.captured().values():
        if e.session_id == session_id and e.source == "generated":
            return f"session {session_id} holds generated episode {e.id}"
    for e in ds.meta.find(Episode, session_id=session_id):
        if e.source == "generated":
            return f"session {session_id} holds generated episode {e.id} (the meta store's copy)"
    for d in ds.meta.find(Derivation, output_id=session_id):
        if d.operation in SESSION_OPERATIONS:
            return f"session {session_id} was made by {d.operation} (derivation {d.id})"
    return None


def generated_reason(ds: Datasets, episode_id: str, seen: dict[str, str | None] | None = None) -> str | None:
    """Why ``episode_id`` is generated data (``rplat twin generate``), or None. Generated is true when any stored
    marker says so: the source of any stored copy (index or meta store) of the episode or of any episode it was
    derived from (the derived-from links of every copy count), any session one of those copies names
    (``_session_generated``: its episodes in either store, a ``twin_generate`` derivation that made it). Copies that
    disagree on the source count as generated too: nothing says which one is right.

    This is the one test for generated data. Every path that assigns or audits a split role (``generated_scoring``,
    ``lock_held_out``, ``revise`` and the split step through it) and every reader of an episode's source
    (``episode_source``: training views, the demo check of ``twin generate``, exports, lineage) goes through it.
    ``seen`` caches the session answer across calls. An episode in no store is a KeyError."""
    cache = seen if seen is not None else {}
    todo, done, sessions = [episode_id], set(), []
    while todo:
        cur = todo.pop(0)
        if cur in done:
            continue
        done.add(cur)
        copies = _stored_copies(ds, cur)
        if not copies:
            raise KeyError(f"no episode {cur} in the index or the meta store")
        whose = "" if cur == episode_id else f" (the source of {episode_id})"
        for where, e in copies:
            if e.source == "generated":
                return (f"episode {cur} has source generated{whose}"
                        + ("" if where == "index" else f", as the {where} holds it"))
        said = {where: e.source for where, e in copies}
        if len(set(said.values())) > 1:
            return (f"the stored copies of episode {cur}{whose} disagree on its source ("
                    + ", ".join(f"{w} {s}" for w, s in said.items()) + "), and a disagreement counts as generated")
        for _, e in copies:
            sessions.append(e.session_id)
            if e.derived_from is not None:
                todo.append(e.derived_from)
    for sid in dict.fromkeys(sessions):
        if sid not in cache:
            cache[sid] = _session_generated(ds, sid)
        if cache[sid]:
            return cache[sid]
    return None


def episode_source(ds: Datasets, episode_id: str, seen: dict[str, str | None] | None = None) -> str:
    """The source every reader uses for ``episode_id``: ``generated`` when ``generated_reason`` finds any marker,
    else the source its record states (real or sim). A missing episode is a KeyError."""
    if generated_reason(ds, episode_id, seen):
        return "generated"
    return ds.episode(episode_id).source


def generated_scoring(ds: Datasets, rev: DatasetRevision, sessions: Mapping[str, str] | None = None) -> list[str]:
    """Every episode of ``rev`` that is generated data and would score: in a split with role ``eval``, or in a
    held-out session of the workspace. Generated data trains, never scores, so each one is a reason to refuse."""
    scoring = set(rev.episodes_in("eval"))
    try:
        held = held_out_sessions(ds, rev.workspace_id)
    except KeyError:
        held = set()  # a held-out episode in no store is named by ``_held_out_leaks``
    seen: dict[str, str | None] = {}
    out = []
    for eid in rev.episode_ids:
        try:
            sid = sessions[eid] if sessions and eid in sessions else ds.episode(eid).session_id
            where = ("is in the eval split" if eid in scoring else
                     f"is in held-out session {sid}" if sid in held else None)
            why = generated_reason(ds, eid, seen) if where else None
        except (KeyError, ValueError):
            continue  # an episode that cannot be traced is named by the revision's own checks
        if why:
            out.append(f"episode {eid} {where}, but it is generated data ({why}): generated data trains, never "
                       "scores")
    return out


def lock_held_out(ds: Datasets, *, workspace_id: str, task_id: str, member_id: str,
                  episode_ids: Iterable[str] = (), fraction: float = 0.0, seed: int = 0,
                  candidates: Iterable[str] = ()) -> HeldOutSet | None:
    """Lock sessions away from training for ``task_id``. The unit is the raw session: the new set holds every
    captured episode of the sessions of the named ``episode_ids`` and of the ``candidates`` sessions a seeded hash
    puts under ``fraction``, plus every episode of the earlier sets of this task. With nothing new it returns the
    latest set unchanged, or None when nothing was ever locked. Generated data is never held out (it never
    scores, ``generated_reason``): a named generated episode is refused, and a session holding one is never
    drawn."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction is between 0 and 1")
    prior = held_out_sets(ds, workspace_id, task_id)
    have = {ds.episode(e).session_id for h in prior for e in h.episode_ids} | held_out_sessions(ds, workspace_id)
    seen: dict[str, str | None] = {}
    new: set[str] = set()
    for e in episode_ids:
        why = generated_reason(ds, e, seen)
        if why:
            raise ValueError(f"episode {e} is generated data, which never scores ({why}): it is not held out")
        new.add(ds.episode(root_of(ds, e)).session_id)
    for e in candidates:
        sid = ds.episode(root_of(ds, e)).session_id
        if sid not in have and _unit(seed, sid) < fraction and not generated_reason(ds, e, seen):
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
    store_dependent(ds, hs, f"held-out set {hs.id}")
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
    raw_seen: dict[str, str | None] = {}
    sessions: dict[str, str] = {}
    for eid in rev.episode_ids:
        try:
            chain = chain_of(ds, eid)
        except KeyError as e:
            reasons.append(str(e.args[0]))
            continue
        head, root = chain[0], chain[-1]
        sessions[eid] = head.session_id
        if head.session_id not in raw_seen:
            raw_seen[head.session_id] = ds.raw_problem(head.session_id)
            if raw_seen[head.session_id]:
                reasons.append(f"episode {eid}: {raw_seen[head.session_id]}")
        reasons.extend(_outside_source(eid, chain))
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
        if root.id not in gate_seen:  # bytes already refused above are not worth gating
            gate_seen[root.id] = None if raw_seen.get(root.session_id) else ds.gate_problem(root)
        if gate_seen[root.id]:
            reasons.append(f"episode {eid} (captured {root.id}) fails the integrity gate: {gate_seen[root.id]}")
    gone = set(deleting_sessions(ds, sessions.values()))
    for eid, sid in sessions.items():
        if sid in gone:
            reasons.append(f"episode {eid}: {_deleting_reason(sid)}")
    reasons.extend(_held_out_leaks(ds, rev, sessions))
    reasons.extend(generated_scoring(ds, rev, sessions))
    reasons.extend(_separation(ds, rev, sessions))
    if rev.mix:
        seen: dict[str, str | None] = {}
        for eid in train_episode_ids(rev):
            if eid not in sessions:
                continue
            src = episode_source(ds, eid, seen)  # the source the training view weighs it by
            if src not in rev.mix:
                reasons.append(f"episode {eid} has source {src}, which the mix has no weight for")
                break
    if reasons:
        raise RevisionRefused(list(dict.fromkeys(reasons)))


def use_problem(ds: Datasets, rev: DatasetRevision, episode_id: str) -> str | None:
    """Why ``episode_id`` must not be read for training now, or None: a refusing flag on it or any source of it,
    a licence nobody has decided (``rplat.data.rights.licence_problem``, the check export runs too), or a held-out
    lock on it, its origin or its session. Read fresh from the index and the meta store on every
    call (no cache), so a flag or a lock written anywhere binds the next call. The episodes and the licence check
    share one read of the stores for the call (``rplat.data.rights.RightsRead``, CHI-1008)."""
    from rplat.data.rights import RightsRead, licence_problem

    read = RightsRead(ds)
    try:
        chain, todo, seen = [], [episode_id], set()
        while todo:  # every copy's source counts: the union of the index's and the meta store's links
            cur = todo.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            versions = read.versions(cur)  # index (with its labels), then meta; the refusing flags of both
            flags = tuple(dict.fromkeys(f for _, e in versions for f in e.validity_flags))
            chain.append(versions[0][1].model_copy(update={"validity_flags": flags}))
            todo += [s for s in sorted({e.derived_from for _, e in versions if e.derived_from is not None})
                     if s not in seen]
    except KeyError as e:
        return str(e.args[0])
    for e in chain:
        bad = [f for f in REFUSED_FLAGS if f in e.validity_flags]
        if bad:
            where = "" if e.id == episode_id else f" (its source {e.id})"
            return f"episode {episode_id}{where} is flagged {', '.join(bad)} now: it never trains"
    for sid in deleting_sessions(ds, {e.session_id for e in chain}):
        return f"episode {episode_id}: {_deleting_reason(sid)}"
    why = licence_problem(ds, episode_id, read)  # training is a use, like export (ADR 0016): the same check
    if why:
        return licence_refusal(why)
    held = {e for h in held_out_sets(ds, rev.workspace_id) for e in h.episode_ids}
    if not held:
        return None
    ours = {e.id for e in chain}
    for h in sorted(held):
        if h in ours:
            return f"episode {episode_id} is held out now (episode {h}): it never trains"
    sessions = {e.session_id for e in chain}
    for h in sorted(held):
        try:
            sid = read.versions(h)[0][1].session_id
        except KeyError:
            return f"held-out episode {h} is in no store: cannot tell whether episode {episode_id} is held out"
        if sid in sessions:
            return f"episode {episode_id} is in a session held out now ({sid}, episode {h}): it never trains"
    return None


def licence_refusal(why: str) -> str:
    """A use refused for its licence: ``why`` and what to do. A refusal that already names ``rplat data revise`` (a
    revision's copy written before a recorded decision, CHI-1011) is not told to decide again: the decision stands."""
    from rplat.data.rights import REVISE_FIX

    if REVISE_FIX in why:
        return f"{why}: no training or export from this copy until then"
    return f"{why}: no training or export until a workspace admin decides the licence (rplat data license)"


def training_licence_problems(ds: Datasets, rev: DatasetRevision) -> list[str]:
    """Every train episode of ``rev`` whose licence is not decided (ADR 0016), each named. Building a revision is
    not refused for it (the decision may come later, and every read checks again); using it to train is. One read
    of the stores for every episode (``RightsRead``, CHI-1008)."""
    from rplat.data.rights import RightsRead, licence_problem

    out = []
    read = RightsRead(ds)
    for eid in train_episode_ids(rev):
        why = licence_problem(ds, eid, read)
        if why:
            out.append(licence_refusal(why))
    return out


def _outside_source(eid: str, chain: Sequence[Episode]) -> list[str]:
    """A derived episode reads only what its source holds: the same session, a window inside the source's
    window, arms among the source's. Otherwise a step (any adapter) could widen a trim over the reset between
    episodes or over a flagged or held-out sibling, and the view would hand those frames out under a clean id."""
    out = []
    for child, src in zip(chain, chain[1:]):
        if child.session_id != src.session_id:
            out.append(f"episode {eid}: {child.id} is in session {child.session_id}, its source {src.id} in "
                       f"{src.session_id}")
        if src.start_time_ns is not None and src.end_time_ns is not None and not (
                child.start_time_ns is not None and child.end_time_ns is not None
                and src.start_time_ns <= child.start_time_ns <= child.end_time_ns <= src.end_time_ns):
            out.append(f"episode {eid}: the window of {child.id} is not inside the window of its source {src.id}")
        if src.arms and not (child.arms and set(child.arms) <= set(src.arms)):
            out.append(f"episode {eid}: {child.id} reads arms its source {src.id} does not hold")
    return out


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


#: Retention writes the first before it deletes a raw session's bytes and turns it into the second when done
#: (``rplat.data.retention``). Both fence the session in the meta store (``rplat.store.integrity``).
DELETING_EVENTS = tuple(sorted(FENCE_EVENTS))


def deleting_sessions(ds: Datasets, session_ids: Iterable[str]) -> list[str]:
    """Which of ``session_ids`` retention is deleting or has deleted. Read fresh from the meta store."""
    out = []
    for sid in sorted(set(session_ids)):
        if any(e.type in DELETING_EVENTS for e in ds.meta.find(Event, session_id=sid)):
            out.append(sid)
    return out


def _deleting_reason(session_id: str) -> str:
    return (f"raw session {session_id} is being deleted by retention, or is deleted: nothing may read it or "
            "depend on it")


def store_dependent(ds: Datasets, record: Any, what: str) -> Any:
    """Store a record that depends on raw sessions. The meta store refuses it (``Fenced``) when it names a session
    retention is deleting or has deleted, in the same transaction as the write: logged and raised as
    ``RevisionRefused``, nothing stored."""
    try:
        return ds.meta.put(record)
    except Fenced as e:
        why = f"{what}: {e}"
        log_refusal(ds, record.workspace_id, why, operation="session_deleting", fenced=list(e.ids))
        raise RevisionRefused([why]) from None


def record_revision(ds: Datasets, rev: DatasetRevision, derivation: Derivation) -> DatasetRevision:
    """Store the derivation, then the revision (so a stored revision always has its derivation). Either is refused
    by the meta store when it names a raw session retention is deleting (``store_dependent``)."""
    if derivation.output_id != rev.id or rev.derivation_id != derivation.id:
        raise ValueError("the derivation and the revision do not name each other")
    store_dependent(ds, derivation, f"derivation {derivation.id} of revision {rev.id}")
    store_dependent(ds, rev, f"revision {rev.id}")
    return rev


def make_derivation(*, workspace_id: str, operation: str, params: Mapping[str, Any], source_ids: Sequence[str],
                    source_digests: Mapping[str, str], output_id: str, derivation_id: str | None = None) -> Derivation:
    return Derivation(id=derivation_id or new_id("drv"), workspace_id=workspace_id, operation=operation,
                      params=dict(params), source_ids=tuple(source_ids), source_digests=dict(source_digests),
                      output_id=output_id, rplat_version=rplat_version())


def add_episodes(ds: Datasets, rev: DatasetRevision, episode_ids: Sequence[str], *, split: str = "train",
                 role: str = "train") -> DatasetRevision:
    """A new revision that is ``rev`` plus ``episode_ids``. Refused (and logged) when the result would train on a
    held-out session, hold a flagged episode, mix tasks, fail the gate, put a generated episode in an eval split
    (``check_revision``: generated data never scores), or put an eval episode, a trim of one, or anything from an
    eval session into train. A held-out episode may join an eval split: that is what it is for.
    An episode never moves between splits: a revision that already has it in another split refuses. Adding a split
    to a revision that had none first gives its episodes the ``train`` split they trained in implicitly, so the
    parent's training episodes still train. ``rev`` itself is never touched."""
    try:
        check_revision(ds, rev)
        wanted = list(dict.fromkeys(episode_ids))
        for e in wanted:
            ds.episode(e)  # a missing episode is a KeyError, not a revision
        held_sess = held_out_sessions(ds, rev.workspace_id)
        for e in wanted:
            if role != "eval" and ds.episode(e).session_id in held_sess:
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
        if not rev.splits and (split != "train" or role != "train") and rev.episode_ids:
            splits = [Split(name="train", role="train", episode_ids=rev.episode_ids)]  # what trained implicitly
        if splits or split != "train" or role != "train":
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
    revision's episodes with the raw file hash the index recorded, and for a session that was made rather than
    captured (``rplat twin generate``) the derivation that made it (``made_by``), and ``generated``: why its
    episodes are generated data (``generated_reason``), or None."""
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
    seen_generated: dict[str, str | None] = {}
    for eid in final.episode_ids:
        why = generated_reason(ds, eid, seen_generated)
        for e in chain_of(ds, eid):
            if e.derived_from is None:
                s = ds.meta.try_get(Session, e.session_id) or ds.session(e.session_id)
                if e.session_id not in sessions:
                    sessions[e.session_id] = {"session_id": s.id, "raw_log_key": s.raw_log_key,
                                              "raw_sha256": s.raw_sha256, "sealed": s.sealed, "episodes": [],
                                              "made_by": made_by(ds, final.workspace_id, s.id), "generated": None}
                sessions[e.session_id]["episodes"].append(e.id)
                sessions[e.session_id]["generated"] = sessions[e.session_id]["generated"] or why
    return {"revision_id": final.id, "name": final.name, "chain": chain, "sessions": list(sessions.values()),
            "exports": export_permissions(ds, final)}


#: derivations whose output is a raw session (one made, not captured), shown with that session in lineage
SESSION_OPERATIONS = ("twin_generate",)


def made_by(ds: Datasets, workspace_id: str, session_id: str) -> list[dict[str, Any]]:
    """The derivations that made raw session ``session_id`` (``SESSION_OPERATIONS``), each with its sources, the
    generator's own record (twin, demos, settings) and whether the sources' digests still match."""
    out = []
    for d in ds.meta.find(Derivation, output_id=session_id):
        if d.workspace_id != workspace_id or d.operation not in SESSION_OPERATIONS:
            continue
        p = d.model_dump(mode="json")["params"]
        out.append({"id": d.id, "operation": d.operation, "source_ids": list(d.source_ids),
                    "twin_id": p.get("twin_id"), "demo_revision": p.get("demo_revision"),
                    "settings_digest": p.get("settings_digest"), "scene_digest": p.get("scene_digest"),
                    "digests_ok": _digests_ok(ds, d), "rplat_version": d.rplat_version})
    return out


def export_permissions(ds: Datasets, rev: DatasetRevision) -> list[dict[str, Any]]:
    """Every export grant and withdrawal recorded for the captured episodes behind ``rev``, oldest first, with who
    made it (``rplat data allow-export``): the index's label rows, and the meta store's ``export_decided`` records the
    index has no row for (CHI-1031, CHI-1028). The export reads both, so the audit does too:

    - a withdrawal record with no row (a withdrawal killed after its record, before its row) refuses the export, so
      it is listed as a withdrawal, ``recorded`` ``meta store only``;
    - a grant record with no row allows nothing, and is listed as ``recorded`` ``meta store only, allows nothing``;
    - a record that does not check out refuses every format of its episode: listed with action ``unclear``.

    A row the index has is ``recorded`` ``index`` when the store holds its record; a row with none says what the
    export makes of it (``counted_export_rows``): a member's grant with no record allows nothing, a pre-R2 grant
    with no member counts only while no decision is recorded (R2 round 1). With no index, only the records. A grant
    record for an episode the index read does not hold says that it allows a copy outside the index that lists the
    format, while it is the latest decision (``index.copy_grant_problem``, CHI-1135)."""
    from rplat.data.index import EXPORT_WITHDRAWN, recorded_export_decisions

    roots: list[str] = []
    for eid in rev.episode_ids:
        try:
            roots.append(root_of(ds, eid))
        except (KeyError, ValueError):
            continue  # an episode that cannot be traced is named by the revision's own checks
    roots = list(dict.fromkeys(roots))
    found = {eid: recorded_export_decisions(ds.meta, eid) for eid in roots}

    def where(r: Mapping[str, Any]) -> str:  # what the export makes of an index row (R2 round 1)
        recs = [x for x in found[r["episode_id"]][0] if x["value"] == r["format"]]
        key = "allowed_export" if r["action"] == "allowed" else EXPORT_WITHDRAWN
        if r["member_id"] and (key, r["member_id"], r["time_ns"]) in {(x["key"], x["member_id"], x["time_ns"])
                                                                        for x in recs}:
            return "index"
        if r["member_id"]:
            return "index only, no record in this meta store: " + ("allows nothing" if key == "allowed_export"
                                                                   else "still refuses")
        if key != "allowed_export":
            return "index only, no member or record: still refuses"
        return ("index only, no member or record (pre-R2): a recorded decision outranks it" if recs else
                "index only, no member or record (pre-R2): counts while no decision is recorded")

    rows = [{**r, "recorded": where(r)} for r in ds.index.export_history(roots)] if ds.index is not None else []
    have = {(r["episode_id"], r["format"], r["action"], r["member_id"], r["time_ns"]) for r in rows}
    held = ds.captured()
    for eid in roots:
        recs, bad = found[eid]
        last = {}  # format -> its latest record, a withdrawal winning a tie (``copy_grant_problem``)
        for r in sorted(recs, key=lambda r: (r["time_ns"], r["key"] == EXPORT_WITHDRAWN)):
            last[r["value"]] = r
        for r in recs:
            # the index read does not hold the episode: its copy outside the index allows on the latest record
            loose = ("meta store only, allows nothing" if eid in held else
                     "meta store only, the index read does not hold the episode: allows a copy listing the format, "
                     "the latest decision" if last[r["value"]] is r else
                     "meta store only, the index read does not hold the episode: outranked by a later record")
            action = "withdrawn" if r["key"] == EXPORT_WITHDRAWN else "allowed"
            if (eid, r["value"], action, r["member_id"], r["time_ns"]) in have:
                continue
            rows.append({"episode_id": eid, "format": r["value"], "action": action, "member_id": r["member_id"],
                         "time_ns": r["time_ns"], "recorded": "meta store only" if action == "withdrawn"
                         else loose})
        rows += [{"episode_id": eid, "format": None, "action": "unclear", "member_id": None, "time_ns": None,
                  "recorded": f"record {b} does not check out: every format refused"} for b in bad]
    return sorted(rows, key=lambda r: (r["time_ns"] is None, r["time_ns"] or 0))


def render_exports(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """``export permissions:`` and one line per grant or withdrawal, for lineage and audit."""
    if not rows:
        return ["export permissions: none recorded"]
    from datetime import datetime, timezone

    out = ["export permissions:"]
    for r in rows:
        if r["action"] == "unclear":
            out.append(f"  {r['episode_id']}  every format refused: {r['recorded']}")
            continue
        when = datetime.fromtimestamp(r["time_ns"] / 1e9, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        where = "" if r.get("recorded", "index") == "index" else f" ({r['recorded']})"
        out.append(f"  {r['episode_id']}  {r['format']} export {r['action']} by {r['member_id'] or 'no member'} "
                   f"at {when}{where}")
    return out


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
        for d in s.get("made_by") or []:
            ok = "" if d["digests_ok"] else "  SOURCE CHANGED"
            lines.append(f"    made by {d['operation']}  derivation {d['id']}  twin {d['twin_id']}  demos "
                         f"{d['demo_revision']}  from {', '.join(d['source_ids'][:4])}"
                         + (f" and {len(d['source_ids']) - 4} more" if len(d["source_ids"]) > 4 else "") + ok)
        if s.get("generated"):
            lines.append(f"    generated data, trains only: {s['generated']}")
    lines += render_exports(info.get("exports", []))
    return "\n".join(lines)
