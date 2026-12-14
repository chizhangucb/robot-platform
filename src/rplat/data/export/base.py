"""Exports as derived views of one dataset revision.

An export is never a second copy of the truth. It is a view of exactly one revision digest, written in another
format, and it carries what it was made from: the digest, the exporter version and the allowed-exports decision
for every episode (``rplat_export.json``, plus a ``dataset_exported`` event in the meta store, which is how
retention knows the raw sessions behind it are still referenced).

Rules, all fail closed:

- Frames come only from A03's checked path, ``TrainingView`` (``training_view`` with its checks switched on, always): whatever the
  training view refuses (held-out, gate-failed, invalid, test_only and forced_handoff episodes, raw files whose
  hash is not the indexed one) is refused here. Nothing here reads a raw file itself, and the view's unchecked
  form is never used. An export holds the revision's train split, which is what the view serves.
- The whole job is refused if any episode may not be exported in this format. There is no partial export: no
  episode is silently dropped, and a refusal names each episode and the reason. An episode may be exported only if
  every version of it and of each source it was derived from lists the format in ``allowed_exports`` (empty means
  none), its rights are not unknown, and no restriction forbids exports (``no_export`` or ``no_export:<format>``).
- The allowed-exports decision is read again before each episode is read, and every refusal that lands while the
  job runs (a flag, a held-out lock, a rights change, a changed revision) discards the whole export.
- The output appears in one rename: it is written beside its target and moved into place when complete.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.data.loader import TrainingView, training_view
from rplat.data.revision import (
    Datasets,
    RevisionRefused,
    log_refusal,
    rplat_version,
    use_problem,
    verify_revision,
)
from rplat.schema import DatasetRevision, Episode, Event, Task

#: Bumped when what an export holds or how it is laid out changes.
EXPORTER_VERSION = "1"
MANIFEST = "rplat_export.json"
EXPORT_EVENT = "dataset_exported"
#: Rights values that mean nobody decided: not exportable.
UNKNOWN = frozenset({"unknown", "unspecified", "undecided"})
#: Frame rate tolerance: frames are not resampled, so a recording whose rate is further from the export fps than
#: this is refused (resampling is a derivation of its own, ADR 0008).
FPS_TOLERANCE = 0.05
#: The ADR 0008 flag: a frame is an intervention when a person was driving that arm.
INTERVENTION_SOURCE = "human"


class ExportRefused(RevisionRefused):
    """An export that must not be made. ``reasons`` names each episode and why."""


# ---------------------------------------------------------------- the allowed-exports decision


def _versions(ds: Datasets, episode_id: str) -> list[Episode]:
    """Every stored version of an episode as the stores hold it now, nothing cached: the index (with its labels)
    first, then the meta store."""
    found: list[Episode] = []
    if ds.index is not None:
        try:
            found.append(ds.index.episode(episode_id))
        except KeyError:
            pass
    got = ds.meta.try_get(Episode, episode_id)
    if got is not None:
        found.append(got)
    if not found:
        raise KeyError(f"no episode {episode_id} in the index or the meta store")
    return found


def _rights_problem(versions: Sequence[Episode], fmt: str) -> str | None:
    for e in versions:
        r = e.rights
        for name in ("provenance", "owner", "license", "consent"):
            v = getattr(r, name)
            if isinstance(v, str) and v.strip().lower() in UNKNOWN:
                return f"rights are unknown ({name} is {v!r})"
        for res in r.restrictions:
            if res in ("no_export", f"no_export:{fmt}"):
                return f"rights restrict exports ({res})"
    return None


def export_decision(ds: Datasets, episode_id: str, fmt: str) -> dict[str, Any]:
    """Whether ``episode_id`` may be exported as ``fmt``, read fresh from the stores. Returns the decision as
    plain data (it is written into the manifest): ``allowed``, ``reason`` when not, and each episode of the
    derivation chain with the exports it allows. Missing or unknown rights mean not allowed."""
    chain: list[dict[str, Any]] = []
    reason: str | None = None
    cur, seen = episode_id, set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        try:
            versions = _versions(ds, cur)
        except KeyError as e:
            return {"episode_id": episode_id, "format": fmt, "allowed": False, "reason": str(e.args[0]),
                    "chain": chain}
        primary = versions[0]  # the index version carries the labels people added since capture
        chain.append({"episode_id": cur, "allowed_exports": sorted(primary.allowed_exports)})
        where = "" if cur == episode_id else f" (its source {cur})"
        if reason is None and fmt not in primary.allowed_exports:
            reason = (f"episode {episode_id}{where} does not allow a {fmt} export "
                      f"(allowed exports: {sorted(primary.allowed_exports) or 'none'})")
        if reason is None:
            why = _rights_problem(versions, fmt)
            if why:
                reason = f"episode {episode_id}{where}: {why}"
        cur = primary.derived_from
    return {"episode_id": episode_id, "format": fmt, "allowed": reason is None, "reason": reason, "chain": chain}


# ---------------------------------------------------------------- what is gathered for a writer


@dataclass
class EpisodeData:
    """One episode as arrays, one row per control step, every arm side by side (arms in sorted role order)."""

    episode_id: str
    session_id: str
    task: str
    time_ns: np.ndarray  # int64 (n,)
    state: np.ndarray  # float32 (n, S): the arms' measured joints, concatenated
    action: np.ndarray  # float32 (n, A): the arms' commanded actions, concatenated
    intervention: np.ndarray  # bool (n, arms)
    phase: np.ndarray  # object (n, arms): the takeover phase per arm
    source: np.ndarray  # object (n, arms): the control source per arm
    step: np.ndarray  # int64 (n, arms)

    def __len__(self) -> int:
        return len(self.time_ns)


@dataclass
class ExportData:
    revision: DatasetRevision
    fmt: str
    fps: int
    arms: tuple[str, ...]
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    episodes: list[EpisodeData] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    robot_type: str = "rplat"

    @property
    def frames(self) -> int:
        return sum(len(e) for e in self.episodes)

    @property
    def tasks(self) -> list[str]:
        return list(dict.fromkeys(e.task for e in self.episodes))


def _task_text(ds: Datasets, revision: DatasetRevision) -> str:
    """The sentence a language-conditioned reader sees for the revision's task: the task's instruction, else its
    name, else the id."""
    t = ds.meta.try_get(Task, revision.task_id)
    if t is None:
        return revision.task_id
    return t.instruction or t.name


def _episode_data(view: TrainingView, ep: Any, task: str, arms: tuple[str, ...],
                  names: dict[str, tuple[tuple[str, ...], tuple[str, ...]]]) -> EpisodeData:
    """One episode read through the view (``episode_frames``: refusal check first), arms aligned by time stamp."""
    frames = view.episode_frames(ep)
    per_arm: dict[str, dict[int, Any]] = {a: {} for a in arms}
    for f in frames:
        if f.arm not in per_arm:
            raise ExportRefused([f"episode {ep.id}: arm {f.arm} is not one of the export's arms {list(arms)}"])
        per_arm[f.arm][f.time_ns] = f
    times = sorted(per_arm[arms[0]])
    for a in arms:
        if sorted(per_arm[a]) != times:
            raise ExportRefused([f"episode {ep.id}: the arms do not share their control steps ({a} has "
                                 f"{len(per_arm[a])} trainable frames, {arms[0]} {len(times)}), so one row would "
                                 "mix steps"])
    n = len(times)
    state = np.empty((n, sum(len(names[a][0]) for a in arms)), dtype=np.float32)
    action = np.empty((n, sum(len(names[a][1]) for a in arms)), dtype=np.float32)
    interv = np.zeros((n, len(arms)), dtype=bool)
    phase = np.empty((n, len(arms)), dtype=object)
    source = np.empty((n, len(arms)), dtype=object)
    step = np.zeros((n, len(arms)), dtype=np.int64)
    for i, t in enumerate(times):
        s_row, a_row = [], []
        for j, a in enumerate(arms):
            f = per_arm[a][t]
            s_row.extend(f.state)
            a_row.extend(f.action)
            interv[i, j] = f.control_source == INTERVENTION_SOURCE
            phase[i, j], source[i, j], step[i, j] = f.takeover_phase, f.control_source, f.step
        state[i], action[i] = s_row, a_row
    return EpisodeData(ep.id, ep.session_id, task, np.array(times, dtype=np.int64), state, action, interv, phase,
                       source, step)


def _infer_fps(episodes: Sequence[EpisodeData], fps: int | None) -> int:
    rates = []
    for e in episodes:
        if len(e) > 1:
            dt = float(np.median(np.diff(e.time_ns)))
            if dt > 0:
                rates.append(1e9 / dt)
    if not rates:
        raise ExportRefused(["no episode has two trainable frames, so there is no frame rate to export"])
    want = fps or max(1, round(float(np.median(rates))))
    bad = [r for r in rates if abs(r - want) / want > FPS_TOLERANCE]
    if bad:
        raise ExportRefused([f"{len(bad)} episode(s) were recorded at {min(bad):.1f} to {max(bad):.1f} Hz, not "
                             f"{want} Hz: frames are not resampled on export (that is a derivation of its own, "
                             "ADR 0008), so pass the recorded rate"])
    return int(want)


def gather(ds: Datasets, revision: DatasetRevision, fmt: str, *, fps: int | None = None,
           on_episode: Callable[[str], None] | None = None) -> ExportData:
    """Read the revision's train view into arrays. Everything is checked first and again as it is read; any
    refusal is an ``ExportRefused`` for the whole job."""
    ds.refresh()
    try:
        view = training_view(ds, revision)  # check_revision runs here, always
    except RevisionRefused as e:
        raise ExportRefused(e.reasons) from None
    decisions = [export_decision(ds, e.id, fmt) for e in view.episodes]
    refused = [d["reason"] for d in decisions if not d["allowed"]]
    if refused:
        raise ExportRefused(refused)
    if not view.episodes:
        raise ExportRefused([f"revision {revision.id} has no training episodes to export"])
    task = _task_text(ds, revision)
    names: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    arms: tuple[str, ...] | None = None
    for ep in view.episodes:  # the column layout, from the pinned raw files the view already hashed
        tr = view.source.tracks(ep.session_id)
        these = tuple(sorted(r for r in tr.arms if not ep.arms or r in ep.arms))
        if not these:
            raise ExportRefused([f"episode {ep.id} has no arm to export"])
        if arms is None:
            arms = these
        elif these != arms:
            raise ExportRefused([f"episode {ep.id} has arms {list(these)}, the others {list(arms)}: one table "
                                 "cannot hold both"])
        for a in these:
            cols = (tr.arms[a].joint_names, tr.arms[a].action_names)
            if names.setdefault(a, cols) != cols:
                raise ExportRefused([f"episode {ep.id}: arm {a} has joints {list(cols[0])}, other episodes "
                                     f"{list(names[a][0])}: one column would mix joints"])
    assert arms is not None
    data: list[EpisodeData] = []
    for ep in view.episodes:
        again = export_decision(ds, ep.id, fmt)  # rights are read again right before the episode is
        if not again["allowed"]:
            raise ExportRefused([again["reason"]])
        if on_episode:
            on_episode(ep.id)
        data.append(_episode_data(view, ep, task, arms, names))
    multi = len(arms) > 1
    sn = tuple(f"{a}/{n}" if multi else n for a in arms for n in names[a][0])
    an = tuple(f"{a}/{n}" if multi else n for a in arms for n in names[a][1])
    return ExportData(revision, fmt, _infer_fps(data, fps), arms, sn, an, data, decisions)


def settle(ds: Datasets, data: ExportData) -> None:
    """After everything is read: the revision must still match its digest and no episode may have become
    refused (a flag, a held-out lock) or not exportable while it was read. Otherwise the whole export is void."""
    ds.refresh()
    reasons: list[str] = []
    try:
        verify_revision(ds, data.revision)
    except RevisionRefused as e:
        reasons.extend(e.reasons)
    for e in data.episodes:
        why = use_problem(ds, data.revision, e.episode_id)
        if why:
            reasons.append(why)
        d = export_decision(ds, e.episode_id, data.fmt)
        if not d["allowed"]:
            reasons.append(d["reason"])
    if reasons:
        raise ExportRefused(list(dict.fromkeys(reasons)))


# ---------------------------------------------------------------- writing, manifest, record


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Exported:
    export_id: str
    format: str
    path: Path
    revision_id: str
    revision_digest: str
    exporter_version: str
    episodes: int
    frames: int
    fps: int
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {"export_id": self.export_id, "format": self.format, "path": str(self.path),
                "revision_id": self.revision_id, "revision_digest": self.revision_digest,
                "exporter_version": self.exporter_version, "episodes": self.episodes, "frames": self.frames,
                "fps": self.fps, "seconds": round(self.seconds, 3)}

    def render(self) -> str:
        return (f"export {self.export_id}: {self.format} of revision {self.revision_id} "
                f"(digest {self.revision_digest[:12]}), {self.episodes} episodes, {self.frames} frames at "
                f"{self.fps} fps, {self.seconds:.2f} s -> {self.path}")


Writer = Callable[[ExportData, Path], dict[str, Any]]


def run_export(ds: Datasets, revision: DatasetRevision, fmt: str, out: str | Path, writer: Writer, *,
               fps: int | None = None) -> Exported:
    """Gather (checked), write beside ``out``, settle, write the manifest, move into place, record the event.
    A refusal anywhere is logged as a ``dataset_refused`` event and raised as ``ExportRefused``; nothing is left
    at ``out`` and no event says an export exists."""
    out = Path(out)
    t0 = time.perf_counter()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ExportRefused([f"{out} exists and is not an empty directory: an export never overwrites"])
    tmp = out.with_name(f".{out.name}.partial-{os.getpid()}-{time.monotonic_ns()}")
    try:
        data = gather(ds, revision, fmt, fps=fps)
        tmp.mkdir(parents=True)
        info = writer(data, tmp)
        settle(ds, data)
        export_id = Event(workspace_id=revision.workspace_id, type=EXPORT_EVENT).id
        sessions = sorted({e.session_id for e in data.episodes})
        manifest = {
            "export_id": export_id, "format": fmt, "exporter_version": EXPORTER_VERSION,
            "rplat_version": rplat_version(), "revision_id": revision.id, "revision_digest": revision.digest,
            "workspace_id": revision.workspace_id, "task_id": revision.task_id, "split": "train", "fps": data.fps,
            "arms": list(data.arms), "state_names": list(data.state_names), "action_names": list(data.action_names),
            "action_source": "commanded", "images": False,
            "intervention": f"true where control_source is {INTERVENTION_SOURCE!r}, per arm",
            "episodes": [{"episode_id": e.episode_id, "session_id": e.session_id, "frames": len(e)}
                         for e in data.episodes],
            "sessions": sessions, "frames": data.frames,
            "allowed_exports_decision": data.decisions, "writer": info,
            "files": {p.relative_to(tmp).as_posix(): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()},
        }
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if out.exists():
            out.rmdir()
        out.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, out)
    except ExportRefused as e:
        shutil.rmtree(tmp, ignore_errors=True)
        log_refusal(ds, revision.workspace_id, "; ".join(e.reasons), operation="export", format=fmt,
                    revision=revision.id)
        raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    ds.meta.put(Event(id=export_id, workspace_id=revision.workspace_id, type=EXPORT_EVENT, data={
        "export_id": export_id, "format": fmt, "path": str(out.resolve()), "revision_id": revision.id,
        "revision_digest": revision.digest, "exporter_version": EXPORTER_VERSION,
        "episode_ids": [e.episode_id for e in data.episodes], "session_ids": sessions, "frames": data.frames}))
    return Exported(export_id, fmt, out, revision.id, revision.digest, EXPORTER_VERSION, len(data.episodes),
                    data.frames, data.fps, time.perf_counter() - t0)
