"""Normalization stats as a versioned artifact, verified at use.

Stats are computed from the pinned training episodes of one dataset revision (state and commanded action, every
frame that may train) and stored two ways: the numbers as a JSON artifact in the blob store, and a ``NormStats``
record naming the revision, the episodes, the column names and the sha256 of the artifact bytes. A checkpoint
points at the record's id, so a new revision or a recomputation is a new id and the old one stays what it was.

``verify_stats`` is what a trainer or a policy loader calls before it normalizes anything. It refuses stats that
are stale: made for another revision, over other episodes than the revision trains on now, over an episode that
is held out, whose artifact bytes no longer match the digest, or computed from a raw file that has changed since.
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
    root_of,
    train_episode_ids,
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
                cols.setdefault(key, []).append(arr[rows])
                names[key] = tuple(nm)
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


def _sources(ds: Datasets, episodes: Sequence[Episode]) -> dict[str, str]:
    out = {}
    for sid in sorted({e.session_id for e in episodes}):
        out[sid] = ds.session(sid).raw_sha256 or ""
    return out


def _files(ds: Datasets, episodes: Sequence[Episode]) -> dict[str, list[int]]:
    """Size and mtime of each raw file when the stats were computed: a file that still has both is not read again."""
    out = {}
    for sid in sorted({e.session_id for e in episodes}):
        st = ds.session_path(sid).stat()
        out[sid] = [st.st_size, st.st_mtime_ns]
    return out


def store_stats(ds: Datasets, revision: DatasetRevision, stats: Mapping[str, Any] | None = None,
                *, source: FrameSource | None = None) -> NormStats:
    """Compute (unless ``stats`` is given) and store the stats of ``revision``'s training episodes. Returns the
    ``NormStats`` record. Run on a revision that passes ``check_revision``."""
    if ds.blob is None:
        raise ValueError("storing stats needs a blob store")
    check_revision(ds, revision)
    ids = sorted(train_episode_ids(revision))
    if not ids:
        raise ValueError(f"revision {revision.id} has no training episodes to compute stats from")
    eps = [ds.episode(i) for i in ids]
    src = source or FrameSource({e.session_id: ds.session_path(e.session_id) for e in eps})
    body = dict(stats) if stats is not None else compute(src, eps)
    if not body.get("names"):
        raise ValueError(f"no trainable frame in the training episodes of revision {revision.id}: no stats")
    art = {**body, "revision_id": revision.id, "revision_digest": revision.digest, "episode_ids": ids,
           "sources": _sources(ds, eps), "files": _files(ds, eps)}
    data = canonical(art).encode()
    digest = hashlib.sha256(data).hexdigest()
    ns_id = new_id("ns")
    key = stats_key(revision.workspace_id, ns_id)
    ds.blob.put(key, data)
    rec = NormStats(id=ns_id, workspace_id=revision.workspace_id, dataset_revision_id=revision.id,
                    episode_ids=tuple(ids), names=tuple(art["names"]), artifact_key=key, digest=digest)
    ds.meta.put(rec)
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


def _file_problem(ds: Datasets, ns: NormStats, sid: str, want: str, seen: Sequence[int] | None) -> list[str]:
    """The raw file as it is now against the hash the stats were computed from. Hashed only when its size or
    mtime moved since then."""
    from rplat.data.session import sha256_file

    try:
        path = ds.session_path(sid)
        st = path.stat()
    except (KeyError, OSError) as e:
        return [f"stats {ns.id}: the raw file of session {sid} cannot be read now: {e}"]
    if seen is not None and list(seen) == [st.st_size, st.st_mtime_ns]:
        return []
    if sha256_file(path) != want:
        return [f"stats {ns.id}: the raw file of session {sid} on disk is not the one they were computed from"]
    return []


def verify_stats(ds: Datasets, ns: NormStats, revision: DatasetRevision, *, recompute: bool = False) -> dict[str, Any]:
    """Return the stats numbers if they are fresh for ``revision``, else raise ``StaleStats``."""
    reasons: list[str] = []
    if ns.workspace_id != revision.workspace_id:
        raise StaleStats([f"stats {ns.id} are in another workspace"])
    if ns.dataset_revision_id != revision.id:
        raise StaleStats([f"stats {ns.id} were made for revision {ns.dataset_revision_id}, not {revision.id}"])
    try:
        check_revision(ds, revision)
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
    art = load_artifact(ds, ns)
    if art.get("revision_digest") != revision.digest:
        reasons.append(f"stats {ns.id} were computed for another state of revision {revision.id}")
    if tuple(art.get("names", ())) != tuple(ns.names) or sorted(art.get("episode_ids", ())) != sorted(pinned):
        reasons.append(f"stats {ns.id}: the artifact does not match its record")
    for sid, want in (art.get("sources") or {}).items():
        try:
            have = ds.session(sid).raw_sha256 or ""
        except KeyError:
            reasons.append(f"stats {ns.id}: session {sid} is gone")
            continue
        if have != want:
            reasons.append(f"stats {ns.id}: the raw file of session {sid} changed since they were computed")
            continue
        reasons.extend(_file_problem(ds, ns, sid, want, (art.get("files") or {}).get(sid)))
    if reasons:
        raise StaleStats(reasons)
    if recompute:
        eps = [ds.episode(i) for i in sorted(pinned)]
        src = FrameSource({e.session_id: ds.session_path(e.session_id) for e in eps})
        again = {**compute(src, eps), "revision_id": revision.id, "revision_digest": revision.digest,
                 "episode_ids": sorted(pinned), "sources": art.get("sources"), "files": art.get("files")}
        if hashlib.sha256(canonical(again).encode()).hexdigest() != ns.digest:
            raise StaleStats([f"stats {ns.id}: recomputing from the pinned episodes gives different numbers"])
    return art
