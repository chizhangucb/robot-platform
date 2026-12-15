"""Normalization stats as a versioned artifact, verified at use.

Stats are computed from the pinned training episodes of one dataset revision (state and commanded action, every
frame that may train) and stored two ways: the numbers as a JSON artifact in the blob store, and a ``NormStats``
record naming the revision, the episodes, the column names and the sha256 of the artifact bytes. A checkpoint
points at the record's id, so a new revision or a recomputation is a new id and the old one stays what it was.

The artifact records, per raw session, the sha256 of the bytes the numbers were computed from (``sources``) and the
``file_key`` of the file then (``files``). Stats are refused when those bytes are not the ones the index recorded
(for a recovered session, its recovered copy's recorded hash): a file replaced before the stats were computed gives
no stats at all.

``verify_stats`` is what a trainer or a policy loader calls before it normalizes anything. It refuses stats that
are stale: made for another revision, over other episodes than the revision trains on now, over an episode that
is held out, whose artifact bytes no longer match the digest, or computed from bytes other than the raw file the
index recorded and that is on disk now (hashed again whenever its size, mtime, ctime, inode or device moved).
With ``recompute`` it runs the computation again from the pinned episodes and compares the digest.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from rplat.data.loader import FrameSource
from rplat.data.revision import (
    Datasets,
    RevisionRefused,
    canonical,
    check_revision,
    held_out_ids,
    store_dependent,
    root_of,
    train_episode_ids,
    training_licence_problems,
)
from rplat.schema import DatasetRevision, Episode, NormStats, new_id

STATS_VERSION = 1


class StaleStats(ValueError):
    """Stats that must not be used with this revision. ``reasons`` names each problem."""

    def __init__(self, reasons: Sequence[str]):
        self.reasons = tuple(reasons)
        super().__init__("; ".join(self.reasons))


def stats_key(workspace_id: str, stats_id: str) -> str:
    return f"norm_stats/{workspace_id}/{stats_id}.json"


def compute(source: FrameSource, episodes: Sequence[Episode]) -> dict[str, Any]:
    """The stats artifact for ``episodes``: per column count, mean, std (population), min and max over every frame
    that may train. Columns are ``state/<arm>/<joint>`` and ``action/<arm>/<component>``, arms in name order."""
    cols: dict[str, list[np.ndarray]] = {}
    names: dict[str, tuple[str, ...]] = {}
    for ep in sorted(episodes, key=lambda e: e.id):
        for role, (arm, lo, hi, ok) in source.arrays(ep).items():
            rows = np.nonzero(ok)[0] + lo
            if not len(rows):
                continue
            for kind, arr, nm in (("state", arm.state, arm.joint_names), ("action", arm.action, arm.action_names)):
                key = f"{kind}/{role}"
                if names.setdefault(key, tuple(nm)) != tuple(nm):
                    raise ValueError(f"{key} of episode {ep.id} has columns {list(nm)}, other episodes "
                                     f"{list(names[key])}: one stats column would mix joints")
                cols.setdefault(key, []).append(arr[rows])
    out_names: list[str] = []
    count: list[int] = []
    mean: list[float] = []
    std: list[float] = []
    lo_: list[float] = []
    hi_: list[float] = []
    for key in sorted(cols):
        data = np.concatenate(cols[key], axis=0)
        for j, nm in enumerate(names[key]):
            col = data[:, j]
            out_names.append(f"{key}/{nm}")
            count.append(int(len(col)))
            mean.append(float(col.mean()))
            std.append(float(col.std()))
            lo_.append(float(col.min()))
            hi_.append(float(col.max()))
    return {"version": STATS_VERSION, "names": out_names, "count": count, "mean": mean, "std": std,
            "min": lo_, "max": hi_}


RawState = tuple[tuple[int, ...], str]  # file_key, sha256 of the bytes with that key


def _raw_state(ds: Datasets, sids: Sequence[str]) -> dict[str, RawState]:
    """Each session's raw file now: key and the hash of its bytes, refused unless that is the hash the index
    recorded."""
    out, bad = {}, []
    for sid in sids:
        problem = ds.raw_problem(sid)
        if problem:
            bad.append(problem)
            continue
        _, key, sha = ds.raw_bytes(sid)
        out[sid] = (tuple(key), sha)
    if bad:
        raise StaleStats([f"no stats from bytes the index did not record: {b}" for b in bad])
    return out


def store_stats(ds: Datasets, revision: DatasetRevision, stats: Mapping[str, Any] | None = None,
                *, read_at: Mapping[str, Sequence[Any]] | None = None) -> NormStats:
    """Compute (unless ``stats`` is given) and store the stats of ``revision``'s training episodes. Returns the
    ``NormStats`` record. Refused unless the revision passes ``check_revision`` and every raw file read is the one
    the index hashed. Given ``stats`` come with ``read_at``: each session's (file_key, sha256) from just before
    they were computed, and the file must still be exactly that."""
    if ds.blob is None:
        raise ValueError("storing stats needs a blob store")
    if stats is not None and read_at is None:
        raise ValueError("stats computed elsewhere need read_at: the raw file state they were computed from")
    check_revision(ds, revision)
    undecided = training_licence_problems(ds, revision)  # stats are read from training data: a use (ADR 0016)
    if undecided:
        raise RevisionRefused(undecided)
    ids = sorted(train_episode_ids(revision))
    if not ids:
        raise ValueError(f"revision {revision.id} has no training episodes to compute stats from")
    eps = [ds.episode(i) for i in ids]
    sids = sorted({e.session_id for e in eps})
    before = _raw_state(ds, sids)
    if stats is not None:
        given = {sid: (tuple(v[0]), v[1]) for sid, v in (read_at or {}).items()}
        if any(given.get(sid) != before[sid] for sid in sids):
            raise StaleStats([f"the raw files of revision {revision.id} changed between computing its stats and "
                              "storing them"])
        body = dict(stats)
    else:
        src = FrameSource({sid: ds.session_path(sid) for sid in sids}, expect={sid: before[sid][1] for sid in sids})
        body = compute(src, eps)  # from bytes hashed as they were read: exactly the recorded ones
    if _raw_state(ds, sids) != before:
        raise StaleStats([f"the raw files of revision {revision.id} changed while its stats were computed"])
    if not body.get("names"):
        raise ValueError(f"no trainable frame in the training episodes of revision {revision.id}: no stats")
    art = {**body, "revision_id": revision.id, "revision_digest": revision.digest, "episode_ids": ids,
           "sources": {sid: before[sid][1] for sid in sids}, "files": {sid: list(before[sid][0]) for sid in sids}}
    data = canonical(art).encode()
    digest = hashlib.sha256(data).hexdigest()
    ns_id = new_id("ns")
    key = stats_key(revision.workspace_id, ns_id)
    ds.blob.put(key, data)
    rec = NormStats(id=ns_id, workspace_id=revision.workspace_id, dataset_revision_id=revision.id,
                    episode_ids=tuple(ids), names=tuple(art["names"]), artifact_key=key, digest=digest)
    store_dependent(ds, rec, f"stats {rec.id}")
    return rec


def stats_for(ds: Datasets, revision: DatasetRevision) -> NormStats | None:
    """The newest stats record of ``revision``, or None."""
    found = [n for n in ds.meta.find(NormStats, dataset_revision_id=revision.id)
             if n.workspace_id == revision.workspace_id]
    return max(found, key=lambda n: n.created_at) if found else None


def load_artifact(ds: Datasets, ns: NormStats) -> dict[str, Any]:
    """The numbers of ``ns``, read from the blob store, refusing bytes that do not match the record's digest."""
    if ns.artifact_key is None:
        raise StaleStats([f"stats {ns.id} have no artifact"])
    try:
        data = ds.blob.get(ns.artifact_key)
    except KeyError:
        raise StaleStats([f"stats {ns.id}: artifact {ns.artifact_key} is missing"]) from None
    if hashlib.sha256(data).hexdigest() != ns.digest:
        raise StaleStats([f"stats {ns.id}: artifact bytes do not match the recorded digest"])
    return json.loads(data)


def verify_stats(ds: Datasets, ns: NormStats, revision: DatasetRevision, *, recompute: bool = False) -> dict[str, Any]:
    """Return the stats numbers if they are fresh for ``revision``, else raise ``StaleStats``."""
    reasons: list[str] = []
    if ns.workspace_id != revision.workspace_id:
        raise StaleStats([f"stats {ns.id} are in another workspace"])
    if ns.dataset_revision_id != revision.id:
        raise StaleStats([f"stats {ns.id} were made for revision {ns.dataset_revision_id}, not {revision.id}"])
    art = load_artifact(ds, ns)
    sources, files = dict(art.get("sources") or {}), dict(art.get("files") or {})
    for sid, sha in sources.items():  # the artifact's bytes are checked: its file keys spare a hash
        if sid in files:
            ds.remember_raw(sid, files[sid], sha)
    try:
        check_revision(ds, revision)  # every raw file is the one the index recorded, hashed if its key moved
    except RevisionRefused as e:
        raise StaleStats([f"revision {revision.id} is refused: {e}"]) from None
    train = set(train_episode_ids(revision))
    pinned = set(ns.episode_ids)
    if pinned != train:
        gone, new = sorted(pinned - train), sorted(train - pinned)
        reasons.append(f"stats {ns.id} pin other episodes than revision {revision.id} trains on"
                       + (f" (not trained on now: {gone[:3]})" if gone else "")
                       + (f" (not in the stats: {new[:3]})" if new else ""))
    held = {root_of(ds, e) for e in held_out_ids(ds, revision.workspace_id)}
    leaked = sorted(e for e in pinned if root_of(ds, e) in held and e not in set(revision.episodes_in("eval")))
    if leaked:
        reasons.append(f"stats {ns.id} include held-out episodes {leaked[:3]}")
    if reasons:
        raise StaleStats(reasons)
    if art.get("revision_digest") != revision.digest:
        reasons.append(f"stats {ns.id} were computed for another state of revision {revision.id}")
    if tuple(art.get("names", ())) != tuple(ns.names) or sorted(art.get("episode_ids", ())) != sorted(pinned):
        reasons.append(f"stats {ns.id}: the artifact does not match its record")
    sids = sorted({ds.episode(i).session_id for i in pinned})
    if sorted(sources) != sids:
        reasons.append(f"stats {ns.id} do not record the raw bytes of every session they were computed from")
    for sid in sids:
        try:
            have = ds.expected_sha256(sid) or ""  # a recovered session's copy has its own recorded hash
            _, _, now = ds.raw_bytes(sid)
        except (KeyError, OSError) as e:
            reasons.append(f"stats {ns.id}: the raw file of session {sid} cannot be read now: {e}")
            continue
        if sources.get(sid) != have:
            reasons.append(f"stats {ns.id}: computed from bytes of session {sid} other than the raw file the index "
                           "recorded")
        elif now != have:
            reasons.append(f"stats {ns.id}: the raw file of session {sid} on disk is not the one they were "
                           "computed from")
    if reasons:
        raise StaleStats(reasons)
    if recompute:
        eps = [ds.episode(i) for i in sorted(pinned)]
        state = _raw_state(ds, sids)
        src = FrameSource({sid: ds.session_path(sid) for sid in sids}, expect={sid: state[sid][1] for sid in sids})
        again = {**compute(src, eps), "revision_id": revision.id, "revision_digest": revision.digest,
                 "episode_ids": sorted(pinned), "sources": art.get("sources"), "files": art.get("files")}
        if hashlib.sha256(canonical(again).encode()).hexdigest() != ns.digest:
            raise StaleStats([f"stats {ns.id}: recomputing from the pinned episodes gives different numbers"])
    return art
