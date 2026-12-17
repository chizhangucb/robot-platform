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
  none), its rights are not unknown, and no restriction forbids exports (``no_export`` or ``no_export:<formats>`` in
  any spelling, and any other restriction about exports that rplat cannot read; ``rplat.data.rights.copy_export_checks``,
  which the grant runs on the same copies).
  B12's ``license_unknown`` and ``license_conflict`` marks (ADR 0016) mean unknown, named, whatever licence sits
  beside them, until a recorded licence decision names that licence (CHI-1030). A withdrawal (``rplat data allow-export --withdraw``) refuses too, read from the index's label rows
  and from the meta store's ``export_decided`` records, so it holds whatever index the export reads (CHI-1017).
- The allowed-exports decision is read again before each episode is read, and every refusal that lands while the
  job runs (a flag, a held-out lock, a rights change, a changed revision) discards the whole export.
- The output appears in one rename: it is written beside its target and moved into place when complete, and its
  ``dataset_exported`` event is written first, so there is never an export without an event. If the rename fails
  the event is marked cancelled. Stale ``.partial-*`` directories of dead processes are swept at the next start.
- The manifest binds the permission snapshot the export was made under: for every episode and each source it was
  derived from, the license, restrictions and allowed exports of each copy (index and meta). After the export is
  visible, the permissions are read again from both copies (with every other check of ``settle``). If anything
  changed or now refuses, the export is retracted and ``ExportRefused`` is raised (the CLI exits non-zero). So a
  permission narrowed at any moment of the job, the last write included, never leaves an export that is both
  readable and recorded as fine.
- Retraction never claims what is not so. It first renames the export out of its published name to a hidden
  ``.<name>.retracting-<export id>``, then marks the event ``dataset_export_cancelled`` (only once the published
  name is gone), then deletes the hidden copy. If the rename fails, the export is still readable: its event becomes
  ``dataset_export_retraction_failed`` with the error, ``RetractionFailed`` is raised naming the path (the CLI exits
  3). A retraction that failed or was cut short (a hidden copy left, an event not yet cancelled) is retried at the
  next export start and by ``rplat retention run --apply``, and reported by both (``retry_retractions``), whether
  the export start then exports or is refused (``ExportRefused.retractions``).
- Once the read after the export became visible passes, an ``export_checked`` event says so. Every standing export
  is read again by ``rplat retention run --apply`` (``recheck_exports``) as that read would have: retracted if it
  may not stand now or its bound permission snapshot changed. One with no such event (the process was killed
  between the rename and that read, CHI-999) is recorded as checked when it passes; one checked before is read
  again all the same, so a permission changed at any time after its check voids it (F3).
- A retraction is bound to the export it checked (F1): the export id its manifest names, the sha256 of the
  manifest bytes and the directory's inode, read when it is decided on and compared again under an ``flock`` on
  the parent directory, held across the compare and the rename out of place. Publishing holds the same lock. If the
  path holds anything else by then (another export published there meanwhile), nothing is moved, deleted or
  marked: it is reported ``changed`` and checked again next time. Every directory an export cleanup deletes (a
  hidden copy, a stale partial, a discarded export) is deleted the same way (round 2, G1): what it is (inode,
  manifest export id and sha256) is read when it is decided on, then compared and deleted in one step under the
  same parent lock, so a directory published at that name after the decision is never deleted.
- The meta store refuses the export event if retention is deleting a session it names (a fence, see
  ``rplat.store.integrity``): refused, nothing visible.
- The action is the **applied** action (ADR 0008), read through the view. A step with no applied action refuses
  its episode (named, with the reason) and so the job. The applied-action spec (names, space, reference) is in
  the manifest. One stand-in (CHI-1006): an episode none of whose steps has an applied action, in a session whose
  own ``source_import`` event says a LeRobot import wrote it (``COMMANDED_STAND_IN``), exports its commanded action,
  never silently: ``action_source`` is ``commanded`` in the manifest (top level and per episode) and in each
  format's own metadata, and the spec says so. Data captured here, its copies and any other import still need
  the applied action, and one export never mixes the two (refused by name).
- An export has one rate (``--fps``, else the revision's stated rate), and frames are not resampled. An episode's
  rate is what its control-step streams state (``nominal_hz``, every arm states one and they agree; none means
  refused), never measured from its stamps: before anything is written, every episode not stated at the export
  rate is refused by name with both rates, and a revision that mixes rates says so. Without this, a 30 Hz episode
  in a 50 Hz export had a "gap" at every step and came out as one-frame episodes. The rate chosen without
  ``--fps`` is exact. A rate given by ``--fps`` also takes a stated rate within ``RATE_TOLERANCE`` (0.2 percent,
  CHI-1025: 29.97 Hz at ``--fps 30``), and the export records every episode's stated rate (``recorded_hz`` per
  episode, ``recorded_rates_hz`` overall). Whether the stamps keep the export rate is judged only as below (gaps
  and drift), as before: a near rate drifts a period after ``1 / (relative difference)`` frames (about 1000 for
  29.97 at 30) and a longer piece is refused by that rule.
- Time is never squashed. Frames the view drops (pause, sync, blend, rewind) leave real gaps. An episode is
  **split at every gap longer than 1.5 periods into separate exported episodes**, each starting at frame 0, and the
  mapping (source episode, segment, time range) is recorded in the manifest and in the side table. A recording
  whose own rate is not the export rate is refused, and so is a piece in which any frame lies more than one period
  from ``t0 + i * period`` (every frame is checked, not only the ends, so slow steps followed by fast ones do not
  cancel out): the refusal names the episode, the step and the drift, the rate the piece was really recorded at
  and after how many frames it slips a period, and the way out (shorter pieces, or recording at the declared rate;
  resampling is not built). GR00T and RLDS also keep the real capture time of every frame.
- ``intervention`` is true only on frames of a takeover (phases takeover_start, correcting, handback). A pure
  teleop demonstration is not an intervention. ``control_source`` is exported as its own field.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.data.loader import TrainingView, stated_hz, training_view
from rplat.data.index import copy_grant_problem, export_row_problem, export_withdrawal_problem
from rplat.data import rights
from rplat.data.revision import (
    Datasets,
    RevisionRefused,
    log_refusal,
    root_of,
    rplat_version,
    use_problem,
    verify_revision,
)
from rplat.schema import DatasetRevision, Episode, Event, Task
from rplat.store.integrity import Fenced

#: Bumped when what an export holds or how it is laid out changes.
EXPORTER_VERSION = "1"
MANIFEST = "rplat_export.json"
EXPORT_EVENT = "dataset_exported"
CANCELLED_EVENT = "dataset_export_cancelled"
#: An export that had to be retracted but is still readable at its path (the rename out of place failed).
RETRACTION_FAILED = "dataset_export_retraction_failed"
RETRACTING = ".retracting-"
#: Written once an export's permissions were read again after it became visible and still allow it. An export event
#: with none was cut short in between (a crash, a kill): ``recheck_exports`` (retention apply) checks it then.
CHECKED_EVENT = "export_checked"
#: The takeover phases (glossary): a frame is an intervention only when it sits in one. Autonomous frames are not,
#: whoever drove them, and pause, sync, blend and rewind frames never reach a view.
TAKEOVER_PHASES = frozenset({"takeover_start", "correcting", "handback"})
#: A gap longer than this many periods between two frames of an episode splits it.
GAP_PERIODS = 1.5
#: What an export's ``action`` holds (CHI-1006): the applied action, or the commanded one as a stated stand-in.
APPLIED, COMMANDED = "applied", "commanded"
#: The importers (a session's ``source_import`` event names one) whose sessions may export the commanded action as a
#: stated stand-in for the applied one: a LeRobot dataset records the action sent, never what a safety layer passed on.
#: Data captured here, and copies of it (rollout, watch), still need the applied action.
COMMANDED_STAND_IN = frozenset({"lerobot_import"})
#: How far a stated recording rate may sit from a rate given by ``--fps`` and still be exported at it (CHI-1025):
#: 0.2 percent of the export rate, which takes the NTSC rates (29.97 for 30, 59.94 for 60, 23.976 for 24, all
#: 1000/1001 of it) and nothing a person would call another rate. Only a rate the caller gives; recorded per episode.
RATE_TOLERANCE = 0.002


class ExportRefused(RevisionRefused):
    """An export that must not be made. ``reasons`` names each episode and why. ``retractions``: the earlier
    retractions this export start retried, reported whether the export was made or refused (CHI-995)."""

    def __init__(self, reasons: Sequence[str], *, retractions: Sequence[dict[str, Any]] = ()):
        super().__init__(reasons)
        self.retractions: tuple[dict[str, Any], ...] = tuple(retractions)


class PathChanged(Exception):
    """A retraction found its export's path holding something other than the export it checked: nothing was moved,
    deleted or marked (F1). The message says what is there."""


class RetractionFailed(ExportRefused):
    """An export that had to be retracted is still readable at ``path``: it could not be moved out of its published
    name. Its event is ``dataset_export_retraction_failed``; the next export start or retention apply retries it."""

    def __init__(self, reasons: Sequence[str], path: Path):
        super().__init__(reasons)
        self.path = path


# ---------------------------------------------------------------- the allowed-exports decision


def _rights_of(e: Episode) -> dict[str, Any]:
    r = e.rights
    return {"license": r.license, "restrictions": sorted(r.restrictions), "allowed_exports": sorted(e.allowed_exports),
            "provenance": r.provenance, "owner": r.owner, "consent": r.consent}


def _who(ds: Datasets, episode_id: str) -> str:
    """How a refusal names an episode: the captured episode a person labels, and the derived id the revision
    holds when it is not that one."""
    try:
        root = root_of(ds, episode_id)
    except (KeyError, ValueError):
        return f"episode {episode_id}"
    return f"episode {episode_id}" if root == episode_id else f"captured episode {root} (as derived episode {episode_id})"


def export_decision(ds: Datasets, episode_id: str, fmt: str, read: rights.RightsRead | None = None) -> dict[str, Any]:
    """Whether ``episode_id`` may be exported as ``fmt``, read fresh from the stores. Returns the decision as
    plain data (it is written into the manifest): ``allowed``, ``reason`` when not, and each episode of the
    derivation chain with the permissions each store holds for it (``permissions``: store -> license,
    restrictions, allowed exports; ``allowed_exports`` repeats the last). Every version, in the index and in the
    meta store, must allow the format and have known rights: the most restrictive wins. Missing or unknown rights
    (a license that is None, empty or blank included) mean not allowed. A refusal names the captured episode a
    person labels, and the derived id too when it is not that one. The licence check is ``rplat.data.rights``,
    the one training runs too, and the grant runs the same rights checks on the same copies
    (``rplat.data.rights.copy_export_checks``). The rights of the whole chain are read once for the call, or through
    ``read`` when the caller decides many episodes in one pass (``rplat.data.rights.RightsRead``, CHI-1008). An
    allow stands only at the index generation it was read at, fresh reads included (``rplat.data.rights.settled``:
    any row written meanwhile and it decides again, and refuses if the rights never hold still)."""
    return rights.settled(ds, read, lambda r: _export_decision(ds, episode_id, fmt, r), lambda d: d["allowed"],
                          lambda: {"episode_id": episode_id, "format": fmt, "allowed": False,
                                   "reason": rights.unsettled(episode_id), "chain": []})


def _export_decision(ds: Datasets, episode_id: str, fmt: str, read: rights.RightsRead) -> dict[str, Any]:
    """``export_decision`` read once, through ``read``."""
    chain: list[dict[str, Any]] = []
    reason: str | None = None
    who: str | None = None
    try:
        root: str | None = root_of(ds, episode_id)
    except (KeyError, ValueError):
        root = None
    todo, seen = [episode_id], set()
    while todo:  # every copy's source is a source: the union of the derivation links of the index and the meta
        cur = todo.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        # the captured episode is named by ``who`` already: say "its source" only for one in between
        where = "" if cur == episode_id or cur == root else f" (its source {cur})"
        withdrawn = export_withdrawal_problem(ds.index, ds.meta, cur, fmt, read) if reason is None else None
        if withdrawn:
            # read from the label rows and the meta store's records alone: a withdrawal holds when the index lost the
            # episode's own row, and whatever index the export was pointed at
            who = who or _who(ds, episode_id)
            reason = f"{who}{where}: {withdrawn}"
        try:
            versions = read.versions(cur)  # this decision's one read of the index (CHI-1031)
        except KeyError as e:
            return {"episode_id": episode_id, "format": fmt, "allowed": False, "reason": reason or str(e.args[0]),
                    "chain": chain}
        chain.append({"episode_id": cur,
                      "allowed_exports": {store: sorted(e.allowed_exports) for store, e in versions},
                      "permissions": {store: _rights_of(e) for store, e in versions}})
        for store, e in versions:
            # every rights check, the one list the grant runs too (rights.export_problem): whether the licence is
            # decided (the check training runs) named before allowed exports, the copy's own rights after
            undecided, own = rights.copy_export_checks(ds, store, e, fmt, read) if reason is None else (None, None)
            if undecided:
                who = who or _who(ds, episode_id)
                reason = f"{who}{where}: {undecided} in the {store}"
            if reason is None and fmt not in e.allowed_exports:
                who = who or _who(ds, episode_id)
                how = ("a workspace admin allows one with rplat data allow-export" if store == "index" else
                       "this copy keeps what was allowed when the latest rplat data revise that holds the episode "
                       f"ran: allow it with rplat data allow-export, then {rights.revise_step(read, e)}")
                reason = (f"{who}{where} does not allow a {fmt} export in the {store} "
                          f"(allowed exports: {sorted(e.allowed_exports) or 'none'}; {how})")
            if reason is None and own:
                who = who or _who(ds, episode_id)
                reason = f"{who}{where}: {own} in the {store}"
        if reason is None and (loose := export_row_problem(ds.index, ds.meta, cur, fmt, read)):
            reason = f"{who or _who(ds, episode_id)}{where}: {loose}"  # a grant row with no record (R2 round 1)
        if reason is None and all(store != "index" and e.derived_from is None for store, e in versions) and (
                loose := copy_grant_problem(ds.meta, cur, fmt)):
            # a captured episode the index read does not hold: its copy outside it allows only on a record (CHI-1135)
            reason = f"{who or _who(ds, episode_id)}{where}: {loose}"
        todo += sorted({e.derived_from for _, e in versions if e.derived_from is not None})
    return {"episode_id": episode_id, "format": fmt, "allowed": reason is None, "reason": reason, "chain": chain}


# ---------------------------------------------------------------- what is gathered for a writer


@dataclass
class EpisodeData:
    """One exported episode as arrays, one row per control step, every arm side by side (arms in sorted role
    order). It is a whole source episode or one gap-free piece of it (``segment``)."""

    episode_id: str  # the revision's episode this was read from (several segments can share it)
    session_id: str
    task: str
    time_ns: np.ndarray  # int64 (n,): the real capture time of every frame
    state: np.ndarray  # float32 (n, S): the arms' measured joints, concatenated
    action: np.ndarray  # float32 (n, A): the arms' APPLIED action, concatenated
    commanded: np.ndarray  # float32 (n, A): what was commanded, kept for the side table
    intervention: np.ndarray  # bool (n, arms): a takeover frame
    phase: np.ndarray  # object (n, arms): the takeover phase per arm
    source: np.ndarray  # object (n, arms): the control source per arm
    step: np.ndarray  # int64 (n, arms)
    segment: int = 0
    #: what ``action`` holds: ``applied`` (System 0's output, ADR 0008), or ``commanded`` as a stated stand-in for an
    #: episode of a LeRobot import, which carries no applied action (CHI-1006)
    action_source: str = APPLIED
    stated_hz: float | None = None  # the rate the episode's control steps state (``nominal_hz``), set by ``gather``

    def __len__(self) -> int:
        return len(self.time_ns)

    def piece(self, lo: int, hi: int, segment: int) -> "EpisodeData":
        return EpisodeData(self.episode_id, self.session_id, self.task, self.time_ns[lo:hi], self.state[lo:hi],
                           self.action[lo:hi], self.commanded[lo:hi], self.intervention[lo:hi], self.phase[lo:hi],
                           self.source[lo:hi], self.step[lo:hi], segment, self.action_source, self.stated_hz)


@dataclass
class ExportData:
    revision: DatasetRevision
    fmt: str
    fps: int
    arms: tuple[str, ...]
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    action_spec: dict[str, Any] = field(default_factory=dict)
    episodes: list[EpisodeData] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[dict[str, Any]] = field(default_factory=list)
    robot_type: str = "rplat"
    action_source: str = APPLIED  # what every episode's ``action`` holds (one export holds one, CHI-1006)

    @property
    def recorded_rates(self) -> list[float]:
        """Every rate the exported episodes state, sorted: ``[fps]`` unless ``--fps`` took a near rate (CHI-1025)."""
        return sorted({e.stated_hz for e in self.episodes if e.stated_hz is not None})

    @property
    def frames(self) -> int:
        return sum(len(e) for e in self.episodes)

    @property
    def tasks(self) -> list[str]:
        return list(dict.fromkeys(e.task for e in self.episodes))

    @property
    def source_episodes(self) -> list[str]:
        return list(dict.fromkeys(e.episode_id for e in self.episodes))


def _task_text(ds: Datasets, revision: DatasetRevision) -> str:
    """The sentence a language-conditioned reader sees for the revision's task: the task's instruction, else its
    name, else the id."""
    t = ds.meta.try_get(Task, revision.task_id)
    if t is None:
        return revision.task_id
    return t.instruction or t.name


def _episode_data(view: TrainingView, ep: Any, task: str, arms: tuple[str, ...],
                  names: dict[str, tuple[tuple[str, ...], tuple[str, ...]]], importer: str | None = None,
                  applied_steps: int = 0) -> EpisodeData:
    """One episode read through the view (``episode_frames``: refusal check first), arms aligned by time stamp.
    A step with no applied action refuses the episode, unless no step of it has one and its session states it was
    imported by an importer of ``COMMANDED_STAND_IN`` (``importer``, from the session's own ``source_import`` event):
    then the commanded action is written, labelled ``commanded`` (CHI-1006). "No step" is every step of the
    episode, before any filtering: ``applied_steps`` counts the steps with an applied action over the whole window,
    pause and other filtered frames included (``applied_steps_in``), so one applied action on a frame the view drops
    still refuses the stand-in."""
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
    missing = {a: [f.step for f in per_arm[a].values() if f.applied is None] for a in arms}
    total = sum(len(per_arm[a]) for a in arms)
    stand_in = (importer in COMMANDED_STAND_IN and total > 0 and applied_steps == 0
                and sum(len(m) for m in missing.values()) == total)
    for a in arms:
        if missing[a] and not stand_in:
            why = (f"it was imported by {importer}, but {applied_steps} step(s) do have one (counted over every step "
                   "of the episode, filtered ones included), so the commanded action cannot stand in for all of them"
                   if importer in COMMANDED_STAND_IN else
                   f"its session was imported by {importer}, whose data may not use the commanded action in its "
                   "place" if importer else "an export writes the applied action (ADR 0008); only a LeRobot import, "
                   "which records no applied action, exports the commanded one in its place, labelled")
            raise ExportRefused([f"episode {ep.id}: {len(missing[a])} step(s) of arm {a} have no applied action "
                                 f"(first: step {min(missing[a])}): {why}"])
    n = len(times)
    state = np.empty((n, sum(len(names[a][0]) for a in arms)), dtype=np.float32)
    action = np.empty((n, sum(len(names[a][1]) for a in arms)), dtype=np.float32)
    cmd = np.empty_like(action)
    interv = np.zeros((n, len(arms)), dtype=bool)
    phase = np.empty((n, len(arms)), dtype=object)
    source = np.empty((n, len(arms)), dtype=object)
    step = np.zeros((n, len(arms)), dtype=np.int64)
    for i, t in enumerate(times):
        s_row, a_row, c_row = [], [], []
        for j, a in enumerate(arms):
            f = per_arm[a][t]
            s_row.extend(f.state)
            a_row.extend(f.action if stand_in else f.applied)
            c_row.extend(f.action)
            interv[i, j] = f.takeover_phase in TAKEOVER_PHASES
            phase[i, j], source[i, j], step[i, j] = f.takeover_phase, f.control_source, f.step
        state[i], action[i], cmd[i] = s_row, a_row, c_row
    return EpisodeData(ep.id, ep.session_id, task, np.array(times, dtype=np.int64), state, action, cmd, interv,
                       phase, source, step, action_source=COMMANDED if stand_in else APPLIED)


def applied_steps_in(ep: Any, tracks: Any, start_ns: int, end_ns: int) -> int:
    """How many steps of ``ep``'s arms, inside its whole window [start, end], carry an applied action (any value of
    it), before any filtering: pause, sync, blend, rewind and every other dropped frame count too. The stand-in
    (CHI-1006) is for an episode none of whose steps has one; a check over the training frames alone would miss one
    on a dropped frame and write the commanded action for a partly applied episode."""
    n = 0
    for role, arm in tracks.arms.items():
        if (ep.arms and role not in ep.arms) or arm.applied is None:
            continue
        lo, hi = arm.window(start_ns, end_ns)
        n += int(np.isfinite(arm.applied[lo:hi]).any(axis=1).sum())
    return n


def _check_fps(fps: Any) -> None:
    """A rate given by the caller must be a whole number above 0 (``0`` never means "the recorded rate")."""
    if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, np.integer)) or fps < 1):
        raise ExportRefused([f"export rate {fps!r} is not a whole number of frames per second above 0"])


@dataclass(frozen=True)
class RecordedRate:
    """What an episode says about its rate: the rates its arms' control-step streams state (``nominal_hz``), the
    arms that state none, and how many control steps its window holds."""

    episode_id: str
    stated: tuple[float, ...]
    unstated: tuple[str, ...]
    steps: int = 0


def recorded_rate(ep: Any, tracks: Any, start_ns: int, end_ns: int) -> RecordedRate:
    """``ep``'s rate facts from its session's tracks (the arms the episode holds, as ``FrameSource.arrays`` reads
    them), read while the pinned tracks are at hand."""
    stated: set[float] = set()
    unstated: list[str] = []
    steps = 0
    for role, arm in sorted(tracks.arms.items()):
        if ep.arms and role not in ep.arms:
            continue
        lo, hi = arm.window(start_ns, end_ns)
        steps = max(steps, hi - lo)
        hz = stated_hz(arm.nominal_hz)
        if hz is None:
            unstated.append(role)
            continue
        stated.add(hz)
    return RecordedRate(ep.id, tuple(sorted(stated)), tuple(unstated), steps)


def export_rate(rates: Sequence[RecordedRate], fps: int | None) -> float | None:
    """The export rate: ``fps`` when given, else the rate the most control steps of the revision state (ties: the
    higher). None when no episode states one rate. Chosen here it is exact: an episode stated at any other rate is
    not the export's, however near. Only a rate the caller gives takes a near one (``RATE_TOLERANCE``)."""
    if fps is not None:
        return float(fps)
    held: dict[float, int] = {}
    for r in rates:
        if not r.unstated and len(r.stated) == 1:
            held[r.stated[0]] = held.get(r.stated[0], 0) + r.steps
    return max(held, key=lambda h: (held[h], h)) if held else None


def near_rate(hz: float, fps: float) -> bool:
    """Whether a stated rate ``hz`` is within ``RATE_TOLERANCE`` of a whole export rate ``fps`` given by the caller,
    the edge included: 49.9 Hz at 50 is 0.2 percent off, though ``50 - 49.9`` reads ``0.10000000000000142`` in
    floating point (Grok pass), so the comparison allows one part in 10^9 of rounding."""
    return abs(hz - fps) <= RATE_TOLERANCE * fps * (1 + 1e-9)


def rate_problems(ds: Datasets, rates: Sequence[RecordedRate], want: float | None, *, declared: bool) -> list[str]:
    """Every episode not recorded at the export rate ``want``, by name with both rates. An episode's recorded rate is
    what its control-step streams state (every arm states one and they agree). Frames are not resampled, so an
    episode at another rate cannot be one of the export's: at a higher export rate every one of its steps is a gap
    and it would be cut into one-frame episodes. An export rate is a whole number of frames per second. ``declared``:
    ``want`` came from ``--fps``, and then a stated rate within ``RATE_TOLERANCE`` of it is the export's too
    (CHI-1025: 29.97 Hz at ``--fps 30``); the export records each episode's stated rate, and the drift check still
    judges every frame's time against ``want``. Chosen here, the rate is exact, and a refusal of a near rate names
    the ``--fps`` that would take it."""
    out: list[str] = []
    seen: dict[float, int] = {}
    near: set[int] = set()
    how = "given by --fps" if declared else "the rate most of the revision's control steps state"
    whole = want is not None and float(want).is_integer()
    for r in rates:
        who = _who(ds, r.episode_id)
        if r.unstated:
            out.append(f"{who}: arm {r.unstated[0]} states no recording rate (its control steps have no nominal_hz), "
                       "so whether it was recorded at the export rate cannot be told")
            continue
        if len(r.stated) != 1:
            out.append(f"{who}: its arms state different rates ({', '.join(f'{h:g} Hz' for h in r.stated)})"
                       if r.stated else f"{who} has no arm to read a recording rate from")
            continue
        hz = r.stated[0]
        seen[hz] = seen.get(hz, 0) + 1
        if declared and whole and hz != want and near_rate(hz, float(want)):
            continue  # taken at the given rate, and recorded as stated (CHI-1025)
        if hz != round(hz) and round(hz) >= 1 and near_rate(hz, float(round(hz))):
            near.add(round(hz))  # a near rate (29.97): the refusal names the --fps that takes it
        if not whole:
            out.append(f"{who} was recorded at {hz:g} Hz, and an export rate is a whole number of frames per second")
        elif hz != want:
            out.append(f"{who} was recorded at {hz:g} Hz, the export rate is {int(want)} Hz ({how})")
    if out and len(seen) > 1:
        mix = "; ".join(f"{h:g} Hz: {n} episode{'s' if n != 1 else ''}" for h, n in sorted(seen.items()))
        out.insert(0, f"revision mixes recording rates ({mix}) and an export has one rate")
    if out:
        out.append("frames are not resampled on export (a derivation of its own, ADR 0008): derive a revision whose "
                   "episodes were all recorded at one rate, and export it at that rate")
        for fps in sorted(near - ({int(want)} if declared and whole else set())):
            out.append(f"a rate within {RATE_TOLERANCE:.1%} of {fps} Hz is exported at {fps} Hz only when asked for: "
                       f"pass --fps {fps}, and each episode's stated rate is recorded in the export (each frame's "
                       f"time is still checked against {fps} Hz)")
    return out


def _drift_cause(piece: EpisodeData, fps: int, declared: bool) -> str:
    """Why a piece drifts, from its measured rate: a recording at another rate, or frame times that wander."""
    period = 1e9 / fps
    n = len(piece) - 1
    mean = float(piece.time_ns[-1] - piece.time_ns[0]) / n
    rate = 1e9 / mean
    slip = abs(mean - period)  # ns gained or lost per frame
    said = f"declared {fps} Hz" if declared else f"exported at {fps} Hz (its stated rate)"
    if slip * n > period / 2:  # the rate alone accounts for most of a period over the piece
        after = max(1, int(period // slip))
        return (f"recorded at {rate:.3f} Hz, {said}, it drifts one period after {after} frames. Way out: derive a "
                f"revision whose episodes are shorter than {after} frames (trim_idle lead_frames / trail_frames), or "
                "record at the declared rate. Resampling on export is not built (a derivation of its own, ADR 0008)")
    return (f"recorded at {rate:.3f} Hz on average ({said}), but its frame times wander (slow steps, then fast "
            "ones). Way out: trim the episode around that stretch (trim_idle lead_frames / trail_frames) or record "
            "with a steadier clock. Resampling on export is not built (a derivation of its own, ADR 0008)")


def split_at_gaps(e: EpisodeData, fps: int, gaps: list[dict[str, Any]], who: str | None = None, *,
                  declared: bool = False) -> list[EpisodeData]:
    """Cut ``e`` wherever two frames are more than ``GAP_PERIODS`` periods apart (the view dropped the frames
    between, such as a pause). Each piece is gap free; the cuts are appended to ``gaps``. Every frame of a piece
    must lie within one period of ``t0 + i * period``, or the piece is not at the export rate and is refused, named
    by episode, step and drift (the ends alone would let slow steps and fast ones cancel out), with the piece's
    measured rate and the way out. ``declared``: ``fps`` was given by the caller (``--fps``)."""
    period = 1e9 / fps
    dt = np.diff(e.time_ns)
    cuts = [int(i) + 1 for i in np.nonzero(dt > GAP_PERIODS * period)[0]]
    bounds = [0, *cuts, len(e)]
    out = []
    for k, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        piece = e.piece(lo, hi, k)
        if len(piece) > 1:
            drift = (piece.time_ns - piece.time_ns[0]).astype(np.float64) - np.arange(len(piece)) * period
            i = int(np.argmax(np.abs(drift)))
            if abs(drift[i]) > period:
                raise ExportRefused([f"{who or f'episode {e.episode_id}'}: step {int(piece.step[i, 0])} (frame {i} "
                                     f"of segment {k}) drifts {drift[i] / 1e6:+.1f} ms from t0 + {i} x {period / 1e6:.2f} "
                                     f"ms at {fps} Hz, more than one period, so frame_index / fps would not be its "
                                     f"time: {_drift_cause(piece, fps, declared)}"])
        out.append(piece)
    for i in cuts:
        gaps.append({"episode_id": e.episode_id, "after_time_ns": int(e.time_ns[i - 1]),
                     "before_time_ns": int(e.time_ns[i]), "gap_ns": int(e.time_ns[i] - e.time_ns[i - 1])})
    return out


def gather(ds: Datasets, revision: DatasetRevision, fmt: str, *, fps: int | None = None,
           on_episode: Callable[[str], None] | None = None) -> ExportData:
    """Read the revision's train view into arrays. Everything is checked first and again as it is read; any
    refusal is an ``ExportRefused`` for the whole job."""
    _check_fps(fps)
    ds.refresh()
    try:
        view = training_view(ds, revision)  # check_revision runs here, always
    except RevisionRefused as e:
        raise ExportRefused(e.reasons) from None
    first = rights.RightsRead(ds)  # one read of the rights for this pass over every episode (CHI-1008)
    decisions = [export_decision(ds, e.id, fmt, first) for e in view.episodes]
    refused = [d["reason"] for d in decisions if not d["allowed"]]
    if refused:
        raise ExportRefused(refused)
    if not view.episodes:
        raise ExportRefused([f"revision {revision.id} has no training episodes to export"])
    task = _task_text(ds, revision)
    names: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    spaces: dict[str, str] = {}
    arms: tuple[str, ...] | None = None
    rates: list[RecordedRate] = []
    importers: dict[str, str | None] = {}  # what each episode's session states imported it (CHI-1006)
    applied: dict[str, int] = {}  # steps with an applied action in each episode's whole window, before filtering
    cspaces: dict[str, set[str | None]] = {}  # each arm's commanded action spaces across the export
    for ep in view.episodes:  # the column layout, from the pinned raw files the view already hashed
        tr = view.source.tracks(ep.session_id)
        rates.append(recorded_rate(ep, tr, *view.source.window(ep)))
        importers[ep.id] = tr.importer
        applied[ep.id] = applied_steps_in(ep, tr, *view.source.window(ep))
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
            cspaces.setdefault(a, set()).add(tr.arms[a].commanded_space)
            if spaces.setdefault(a, tr.arms[a].applied_space) != tr.arms[a].applied_space:
                raise ExportRefused([f"episode {ep.id}: arm {a} applies {tr.arms[a].applied_space}, other "
                                     f"episodes {spaces[a]}"])
    assert arms is not None
    whole: list[EpisodeData] = []
    for ep in view.episodes:
        again = export_decision(ds, ep.id, fmt)  # rights are read again right before the episode is
        if not again["allowed"]:
            raise ExportRefused([again["reason"]])
        if on_episode:
            on_episode(ep.id)
        whole.append(_episode_data(view, ep, task, arms, names, importers[ep.id], applied[ep.id]))
    want = export_rate(rates, fps)
    problems = rate_problems(ds, rates, want, declared=fps is not None)
    if problems:  # one stated rate per export: else an episode is cut at every step (CHI-1014)
        raise ExportRefused(problems)
    if not any(len(e) > 1 for e in whole):
        raise ExportRefused(["no episode has two trainable frames, so there is no frame rate to export"])
    assert want is not None
    rate = int(want)
    stated = {r.episode_id: r.stated[0] for r in rates}  # one each: rate_problems refused every other episode
    for e in whole:
        e.stated_hz = stated[e.episode_id]
    action_source = _one_action_source(ds, whole)
    gaps: list[dict[str, Any]] = []
    data = [piece for e in whole for piece in split_at_gaps(e, rate, gaps, _who(ds, e.episode_id),
                                                            declared=fps is not None)]
    multi = len(arms) > 1
    sn = tuple(f"{a}/{n}" if multi else n for a in arms for n in names[a][0])
    an = tuple(f"{a}/{n}" if multi else n for a in arms for n in names[a][1])
    if action_source == COMMANDED:  # the commanded action's own space, the one it was recorded in
        odd = [a for a, sp in cspaces.items() if len(sp) != 1 or None in sp]
        if odd:
            raise ExportRefused([f"arm {odd[0]}: its commanded action is not in one space across the export "
                                 f"({sorted(str(x) for x in cspaces[odd[0]])}), so one action column would mix them"])
        spec = {"source": "commanded action as recorded in the session file, a stated stand-in for the applied "
                          "action: the episodes are a LeRobot import, which records no applied action (CHI-1006)",
                "reference": "absolute", "arms": {a: {"space": next(iter(cspaces[a])), "names": list(names[a][1])}
                                                   for a in arms}}
    else:
        spec = {"source": "applied action as recorded in the session file (System 0's output)",
                "reference": "absolute", "arms": {a: {"space": spaces[a], "names": list(names[a][1])} for a in arms}}
    return ExportData(revision, fmt, rate, arms, sn, an, spec, data, decisions, gaps, action_source=action_source)


def _one_action_source(ds: Datasets, episodes: Sequence[EpisodeData]) -> str:
    """The one action source of every episode, or ``ExportRefused`` naming the episodes of each: one action column
    holds either the applied action or the commanded one, never both (CHI-1006)."""
    by: dict[str, list[str]] = {}
    for e in episodes:
        by.setdefault(e.action_source, []).append(e.episode_id)
    if len(by) == 1:
        return next(iter(by))
    listed = "; ".join(f"{src}: {', '.join(_who(ds, x) for x in ids[:3])}{' and more' if len(ids) > 3 else ''}"
                       for src, ids in sorted(by.items()))
    raise ExportRefused([f"the revision mixes episodes whose action is the applied one with LeRobot imports, which "
                         f"export the commanded action in its place ({listed}): one action column holds one of them. "
                         "Derive a revision of either kind and export each on its own"])


def settle(ds: Datasets, data: ExportData, bound: Sequence[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """After everything is read: the revision must still match its digest and no episode may have become
    refused (a flag, a held-out lock, a session retention is deleting) or not exportable while it was read.
    Otherwise the whole export is void. Returns the decisions read now (their chains are the permission snapshot).
    With ``bound`` (the snapshot a manifest holds), any change to it, narrowing or not, also voids the export:
    the manifest would no longer say what the permissions are."""
    ds.refresh()
    reasons, decisions = _settle_problems(ds, data.revision, data.fmt, data.source_episodes)
    if bound is not None:
        reasons += _bound_changes(ds, decisions, bound)
    if reasons:
        raise ExportRefused(list(dict.fromkeys(reasons)))
    return decisions


def _bound_changes(ds: Datasets, decisions: Sequence[dict[str, Any]], bound: Sequence[dict[str, Any]]) -> list[str]:
    """Each allowed episode whose permission chain differs from the one the manifest bound."""
    was = {d.get("episode_id"): d.get("chain") for d in bound if isinstance(d, dict)}
    return [f"{_who(ds, d['episode_id'])}: its permissions changed while the export was made "
            f"(bound {was.get(d['episode_id'])}, now {d['chain']})"
            for d in decisions if d["allowed"] and was.get(d["episode_id"]) != d["chain"]]


def _settle_problems(ds: Datasets, revision: DatasetRevision, fmt: str,
                     source_episodes: Sequence[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """Why an export of ``source_episodes`` of ``revision`` as ``fmt`` may not stand now (empty: it may), and the
    decisions read: the revision must match its digest, and each episode must be usable and allowed."""
    reasons: list[str] = []
    try:
        verify_revision(ds, revision)
    except RevisionRefused as e:
        reasons.extend(e.reasons)
    decisions = []
    last = rights.RightsRead(ds)  # one read of the rights for this pass (CHI-1008)
    for eid in source_episodes:
        why = use_problem(ds, revision, eid)
        if why:
            reasons.append(why)
        d = export_decision(ds, eid, fmt, last)
        decisions.append(d)
        if not d["allowed"]:
            reasons.append(d["reason"])
    return reasons, decisions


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
    source_episodes: int = 0
    retractions: tuple[dict[str, Any], ...] = ()  # earlier retractions retried at this start

    def to_dict(self) -> dict[str, Any]:
        return {"export_id": self.export_id, "format": self.format, "path": str(self.path),
                "revision_id": self.revision_id, "revision_digest": self.revision_digest,
                "exporter_version": self.exporter_version, "episodes": self.episodes,
                "source_episodes": self.source_episodes, "frames": self.frames,
                "fps": self.fps, "seconds": round(self.seconds, 3), "retractions": list(self.retractions)}

    def render(self) -> str:
        head = (f"export {self.export_id}: {self.format} of revision {self.revision_id} "
                f"(digest {self.revision_digest[:12]}), {self.episodes} episodes from {self.source_episodes}, "
                f"{self.frames} frames at {self.fps} fps, {self.seconds:.2f} s -> {self.path}")
        return "\n".join([head, *(render_retraction(r) for r in self.retractions)])


Writer = Callable[[ExportData, Path], dict[str, Any]]
PARTIAL = ".partial-"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stale(parent: Path) -> list[tuple[Path, Held]]:
    """``.partial-*`` directories under ``parent`` whose writing process is gone, each with what it was when that
    was decided (read before the process check, so a sweep removes only the directory it decided on)."""
    out: list[tuple[Path, Held]] = []
    if not parent.is_dir():
        return out
    for p in sorted(parent.iterdir()):
        if p.name.startswith(".") and PARTIAL in p.name:
            seen = _held(p)
            tail = p.name.rsplit(PARTIAL, 1)[1].split("-")
            if seen is not None and tail[0].isdigit() and not _alive(int(tail[0])):
                out.append((p, seen))
    return out


def stale_partials(parent: Path) -> list[Path]:
    """``.partial-*`` directories under ``parent`` whose writing process is gone."""
    return [p for p, _ in _stale(parent)]


def sweep_partials(parent: Path) -> list[Path]:
    """Remove the stale partials of ``parent``, each only while it is still the directory found stale (round 2)."""
    swept = []
    for p, seen in _stale(parent):
        try:
            if _remove(p, seen, best_effort=True) == REMOVED:
                swept.append(p)
        except OSError:
            pass  # still there: the next sweep finds it
    return swept


def _episode_manifest(ds: Datasets, index: int, episode: EpisodeData) -> dict[str, Any]:
    """One exported episode, including the data source (real, sim, generated) and its provenance, so a reader of
    the manifest can tell generated data from captured data without the index. The source is ``episode_source``:
    generated when any stored marker says so (``generated_reason``), the test the LeRobot episodes table and
    ``info.json`` use too."""
    from rplat.data.revision import episode_source

    try:
        rec = ds.episode(episode.episode_id)
        source = episode_source(ds, episode.episode_id)
    except KeyError as e:
        raise ExportRefused([f"episode {episode.episode_id} is not in the index or the meta store"]) from e
    return {"episode_index": index, "episode_id": episode.episode_id, "segment": episode.segment,
            "session_id": episode.session_id, "frames": len(episode), "start_time_ns": int(episode.time_ns[0]),
            "end_time_ns": int(episode.time_ns[-1]), "episode_source": source,
            "provenance": rec.rights.provenance, "action_source": episode.action_source,
            "recorded_hz": episode.stated_hz}


def run_export(ds: Datasets, revision: DatasetRevision, fmt: str, out: str | Path, writer: Writer, *,
               fps: int | None = None) -> Exported:
    """Gather (checked), write beside ``out``, settle, write the manifest, record the event, move into place.
    A refusal anywhere is logged as a ``dataset_refused`` event and raised as ``ExportRefused``; nothing is left
    at ``out``. The event is written before the export is visible, and cancelled if it never becomes visible. An
    export that became visible and must go is retracted (see the module doc); ``RetractionFailed`` if it is still
    readable. Earlier retractions that failed or were cut short are retried first and reported."""
    out = Path(out)
    t0 = time.perf_counter()
    sweep_partials(out.parent)
    retried = retry_retractions(ds, extra=(out.parent,))
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ExportRefused([f"{out} exists and is not an empty directory: an export never overwrites"],
                            retractions=retried)
    tmp = out.with_name(f".{out.name}{PARTIAL}{os.getpid()}-{time.monotonic_ns()}")
    event: Event | None = None
    visible = False
    published: Ident | None = None
    try:
        data = gather(ds, revision, fmt, fps=fps)
        tmp.mkdir(parents=True)
        info = writer(data, tmp)
        snapshot = settle(ds, data)  # the permissions read last before the manifest: bound into it
        sessions = sorted({e.session_id for e in data.episodes})
        export_id = Event(workspace_id=revision.workspace_id, type=EXPORT_EVENT).id
        source_ids = data.source_episodes
        manifest = {
            "export_id": export_id, "format": fmt, "exporter_version": EXPORTER_VERSION,
            "rplat_version": rplat_version(), "revision_id": revision.id, "revision_digest": revision.digest,
            "workspace_id": revision.workspace_id, "task_id": revision.task_id, "split": "train", "fps": data.fps,
            "arms": list(data.arms), "state_names": list(data.state_names), "action_names": list(data.action_names),
            "action": data.action_source, "action_source": data.action_source,
            "applied_action_spec": data.action_spec, "images": False,
            "recorded_rates_hz": data.recorded_rates,
            "rate": (f"every episode states {data.fps} Hz" if data.recorded_rates == [float(data.fps)] else
                     f"exported at {data.fps} Hz as asked (--fps); the episodes state {data.recorded_rates} Hz, each "
                     f"within {RATE_TOLERANCE:.1%} (CHI-1025): each episode's stated rate is its recorded_hz"),
            "intervention": f"true on takeover frames only (phases {sorted(TAKEOVER_PHASES)}), per arm",
            "control_source": "its own field, per arm, next to the takeover phase",
            "timing": f"frames are not resampled; an episode is split at gaps over {GAP_PERIODS} periods; "
                      "capture time of every frame is kept (time_ns)",
            "episodes": [_episode_manifest(ds, k, e) for k, e in enumerate(data.episodes)],
            "gaps": data.gaps, "source_episodes": source_ids,
            "sessions": sessions, "frames": data.frames,
            "allowed_exports_decision": snapshot, "permission_snapshot": {
                "what": "per episode and each source: license, restrictions, allowed exports, per store (index, "
                        "meta), read after the frames were written; read again after the export became visible",
                "episodes": {d["episode_id"]: d["chain"] for d in snapshot}},
            "writer": info,
            "files": {p.relative_to(tmp).as_posix(): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()},
        }
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        event = Event(id=export_id, workspace_id=revision.workspace_id, type=EXPORT_EVENT, data={
            "export_id": export_id, "format": fmt, "path": str(out.resolve()), "revision_id": revision.id,
            "revision_digest": revision.digest, "exporter_version": EXPORTER_VERSION,
            "episode_ids": source_ids, "session_ids": sessions, "frames": data.frames})
        try:
            ds.meta.put(event)  # the record comes first: there is never an export without it
        except Fenced as e:  # retention is deleting a session it names: nothing is written
            event = None
            raise ExportRefused([f"export {export_id}: {e}"]) from None
        out.parent.mkdir(parents=True, exist_ok=True)
        with _ParentLock(out):  # put in place and read what was put there in one step (F1)
            if out.exists():
                out.rmdir()
            os.replace(tmp, out)
            visible = True
            published = _identity(out)
        settle(ds, data, bound=snapshot)  # read again now that it is visible: any change retracts it
        ds.meta.put(Event(workspace_id=revision.workspace_id, type=CHECKED_EVENT,
                          data={"export_id": export_id, "path": str(out.resolve()), "how": "at export"}))
    except BaseException as e:
        refused = isinstance(e, RevisionRefused)
        reason = "; ".join(e.reasons) if refused else f"{type(e).__name__}: {e}"
        notes: list[str] = []
        if visible:
            assert event is not None  # visible only after the event is stored
            try:
                if published is not None:
                    notes = _retract(ds, out, event, reason, published)
                elif out.exists():  # what was put in place cannot be read back: never moved blind
                    _still_readable(ds, out, event, reason, f"its manifest {out / MANIFEST} cannot be read back")
                else:  # taken away before it could be read back: nothing is readable there
                    notes = _finish_retraction(ds, _hidden(out, event.id), event.id, reason)
            except PathChanged as pc:
                notes = [str(pc)]
            except RetractionFailed as rf:
                log_refusal(ds, revision.workspace_id, "; ".join(rf.reasons), operation="export", format=fmt,
                            revision=revision.id)
                rf.retractions = tuple(retried)  # CHI-995: a refused export reports what it retried too
                raise rf from (None if refused else e)
        else:
            _discard(ds, tmp, event, reason)
        if not refused:
            raise
        reasons = [*e.reasons, *notes]
        log_refusal(ds, revision.workspace_id, "; ".join(reasons), operation="export", format=fmt,
                    revision=revision.id)
        raise ExportRefused(reasons, retractions=retried) from None
    return Exported(export_id, fmt, out, revision.id, revision.digest, EXPORTER_VERSION, len(data.episodes),
                    data.frames, data.fps, time.perf_counter() - t0, len(source_ids), tuple(retried))


def _discard(ds: Datasets, tmp: Path, event: Event | None, reason: str) -> None:
    """Roll back an export that never became visible: the directory goes, and the event is marked cancelled with
    the reason. ``tmp`` is this live process's own name, removed through the same locked compare as every other
    export cleanup (round 2)."""
    seen = _held(tmp)
    if seen is not None:
        try:
            _remove(tmp, seen, best_effort=True)
        except OSError:
            pass  # a ``.partial`` of this process: swept once it is gone
    if event is not None:
        try:
            ds.meta.update(Event, event.id, type=CANCELLED_EVENT, data={**event.data, "cancelled": reason})
        except Exception:  # noqa: BLE001 - nothing was visible; the event names a path that never existed
            pass


# ---------------------------------------------------------------- retraction of a visible export


def _hidden(path: Path, export_id: str) -> Path:
    return path.with_name(f".{path.name}{RETRACTING}{export_id}")


@dataclass(frozen=True)
class Ident:
    """What one published export directory is: the export id its manifest names, the sha256 of the manifest bytes
    and the directory's device and inode. A retraction decides on one and moves the path out of place only while
    the path still is that one (F1)."""

    export_id: str
    manifest_sha256: str
    dev: int
    ino: int
    manifest: dict[str, Any] = field(compare=False, hash=False, repr=False)


def _identity(path: Path) -> Ident | None:
    """The identity of the export directory at ``path`` (the manifest read once), or None when there is none or it
    cannot be read: then nobody can say which export it is."""
    try:
        st = path.stat()
        raw = (path / MANIFEST).read_bytes()
        got = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(got, dict) or not isinstance(got.get("export_id"), str):
        return None
    return Ident(got["export_id"], hashlib.sha256(raw).hexdigest(), st.st_dev, st.st_ino, got)


class _ParentLock:
    """An exclusive ``flock`` on the directory an export is published in. Every step that puts a directory at an
    export's path or moves one out of it (publish, retract, retry) holds it, so the identity compared under it is
    the one moved (F1). A directory lock needs no extra file and works in a read-only parent."""

    def __init__(self, path: Path):
        self.parent = path.parent
        self.fd: int | None = None

    def __enter__(self) -> "_ParentLock":
        import fcntl

        self.fd = os.open(self.parent, os.O_RDONLY)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.fd is not None:
            os.close(self.fd)  # drops the flock
            self.fd = None


MOVED, GONE, CHANGED, REMOVED = "moved", "gone", "changed", "removed"


@dataclass(frozen=True)
class Held:
    """What one directory beside the exports is, read once: its device and inode, and the export id and sha256 of
    the manifest in it (None when it has none that can be read, such as a partial or a copy cut short). Every
    cleanup that deletes a directory (a hidden copy, a stale partial, a discarded export) decides on one and deletes
    the path only while it still is that one (round 2, G1)."""

    dev: int
    ino: int
    export_id: str | None
    manifest_sha256: str | None


def _held(path: Path) -> Held | None:
    """What directory is at ``path`` now, or None when no directory is (a symlink is not followed)."""
    try:
        st = path.lstat()
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    try:
        raw = (path / MANIFEST).read_bytes()
        got = json.loads(raw)
    except (OSError, ValueError):
        return Held(st.st_dev, st.st_ino, None, None)
    eid = got.get("export_id") if isinstance(got, dict) and isinstance(got.get("export_id"), str) else None
    return Held(st.st_dev, st.st_ino, eid, hashlib.sha256(raw).hexdigest())


def _remove(path: Path, seen: Held, *, best_effort: bool = False) -> str:
    """Delete the directory at ``path`` only while it still is ``seen`` (round 2, G1): under the parent's lock, the
    one every publish and retraction holds, what is there is compared with ``seen`` and deleted in the same locked
    step, so nothing published at the name after the decision is ever deleted. ``REMOVED``; ``GONE`` when nothing
    is there (another process removed it); ``CHANGED`` when something else is (nothing deleted). ``OSError`` when
    the delete fails, unless ``best_effort`` (then as much as can go goes)."""
    if not path.parent.is_dir():
        return GONE
    with _ParentLock(path):
        cur = _held(path)
        if cur is None:
            return GONE
        if cur != seen:
            return CHANGED
        try:
            shutil.rmtree(path, ignore_errors=best_effort)
        except FileNotFoundError:
            if path.exists():
                raise
    return REMOVED


def _move_out(out: Path, hidden: Path, expect: Ident) -> tuple[str, Ident | None]:
    """Under the parent's lock: move ``out`` to ``hidden`` only if it still is ``expect``. ``(MOVED, expect)``;
    ``(GONE, None)`` when nothing is at ``out`` (another process took it first); ``(CHANGED, what is there)`` when
    something else is (another export, or this one changed): nothing is moved. ``OSError`` when the rename fails."""
    if not out.parent.is_dir():
        return GONE, None
    with _ParentLock(out):
        cur = _identity(out)
        if cur is None and not out.exists():
            return GONE, None
        if cur != expect:
            return CHANGED, cur
        os.replace(out, hidden)
    return MOVED, expect


def _changed_note(export_id: str, out: Path, cur: Ident | None) -> str:
    what = (f"export {cur.export_id}" if cur is not None and cur.export_id != export_id
            else "this export changed since it was checked" if cur is not None
            else "a directory whose manifest cannot be read")
    return (f"export {export_id}: its path {out} no longer holds what was checked ({what}): left as is, nothing "
            "moved or deleted; the next retention apply checks it again")


def _retract(ds: Datasets, out: Path, event: Event, reason: str, expect: Ident) -> list[str]:
    """Take a visible export away (see the module doc): rename out of the published name, then mark the event
    cancelled, then delete the hidden copy. Returns notes on what is left to retry. ``RetractionFailed`` when the
    rename fails: the export is still readable, and its event says so. Only the export ``expect`` names is moved:
    when the path holds anything else now, nothing is moved, deleted or marked (F1)."""
    hidden = _hidden(out, event.id)
    try:
        state, cur = _move_out(out, hidden, expect)
    except FileNotFoundError:
        if out.exists():
            raise
        state, cur = GONE, None
    except OSError as e:
        _still_readable(ds, out, event, reason, f"{type(e).__name__}: {e}")
    if state == CHANGED:
        raise PathChanged(_changed_note(event.id, out, cur))
    # MOVED, or GONE: another process (a retention re-check, CHI-999) took it out of place first, so nothing is
    # readable at the published name and it is never reported "still readable"
    return _finish_retraction(ds, hidden, event.id, reason)


def _still_readable(ds: Datasets, out: Path, event: Event, reason: str, err: str) -> None:
    """Mark ``event`` retraction failed and raise ``RetractionFailed``: what is at ``out`` could not be moved."""
    marked = ""
    try:
        ds.meta.update(Event, event.id, type=RETRACTION_FAILED, severity="error",
                       data={**event.data, "retraction_failed": err, "reason": reason})
    except Exception as e2:  # noqa: BLE001 - said in the refusal: the event still says dataset_exported
        marked = f"; its event could not be marked either ({type(e2).__name__}: {e2})"
    raise RetractionFailed([reason, f"export {event.id} is STILL READABLE at {out}: it could not be moved out "
                                    f"of place ({err}){marked}. The next export start or `rplat retention run "
                                    "--apply` retries it; remove it by hand if that keeps failing"], out) from None


def _finish_retraction(ds: Datasets, hidden: Path, export_id: str, reason: str) -> list[str]:
    """The published name is gone: mark the event cancelled (unless it is), then delete the hidden copy. A step
    that fails leaves the hidden copy, which a retry finds."""
    notes = []
    try:
        cur = ds.meta.try_get(Event, export_id)
        if cur is not None and cur.type != CANCELLED_EVENT:
            ds.meta.update(Event, export_id, type=CANCELLED_EVENT, severity="info",
                           data={**cur.data, "cancelled": reason})
    except Exception as e:  # noqa: BLE001 - the hidden copy stays as the record of what is left to do
        return [f"export {export_id} was moved out of place to {hidden}, but its event could not be marked "
                f"cancelled ({type(e).__name__}: {e}): the next export start or retention apply finishes it"]
    seen = _holder(hidden)  # what is decided on; deleted only while the name still holds it (round 2, G1)
    if seen is None:
        if os.path.lexists(hidden):
            return [f"export {export_id} is retracted (not readable at its path, event cancelled), but {hidden} is "
                    "not a directory: left as is, nothing deleted"]
        return notes
    if seen.export_id is not None and seen.export_id != export_id:  # filled only with its own export (F1)
        return [f"export {export_id} is retracted (not readable at its path, event cancelled), but its hidden copy "
                f"{hidden} holds export {seen.export_id}: left as is, nothing deleted"]
    try:
        if _remove(hidden, seen) == CHANGED:
            now = _held(hidden)
            what = f"export {now.export_id}" if now is not None and now.export_id else "another directory"
            return [f"export {export_id} is retracted (not readable at its path, event cancelled), but its hidden "
                    f"copy {hidden} changed after it was read (it now holds {what}): left as is, nothing deleted; "
                    "the next export start or retention apply checks it again"]
    except OSError as e:
        notes.append(f"export {export_id} is retracted (not readable at its path, event cancelled), but its hidden "
                     f"copy {hidden} could not be removed ({type(e).__name__}: {e}): the next export start or "
                     "retention apply retries")
    return notes


def export_parents(ds: Datasets, extra: Sequence[Path] = ()) -> list[Path]:
    """Every directory an export of this platform was written into: ``<home>/exports``, each export event's
    parent directory, and ``extra``."""
    parents: set[Path] = {Path(p) for p in extra}
    if ds.home is not None:
        parents.add(Path(ds.home) / "exports")
    for t in (EXPORT_EVENT, RETRACTION_FAILED, CANCELLED_EVENT):
        for ev in ds.meta.find(Event, type=t):
            if isinstance(ev.data.get("path"), str) and ev.data["path"]:
                parents.add(Path(ev.data["path"]).parent)
    return sorted(parents)


def _hidden_copies(parents: Sequence[Path]) -> list[tuple[Path, str]]:
    out = []
    for parent in parents:
        if parent.is_dir():
            for p in sorted(parent.iterdir()):
                if p.name.startswith(".") and RETRACTING in p.name:
                    out.append((p, p.name.rsplit(RETRACTING, 1)[1]))
    return out


def _holder(path: Path) -> Held | None:
    """The read a hidden copy's cleanup decides on: what is at ``path`` (``Held``; its ``export_id`` is None when
    the manifest cannot be read, then nobody can say whose it is), or None when nothing is."""
    return _held(path)


def pending_retractions(ds: Datasets, extra: Sequence[Path] = ()) -> list[dict[str, Any]]:
    """Retractions waiting, without touching anything: events marked retraction failed, and hidden copies."""
    out = [{"export_id": ev.id, "path": ev.data.get("path"), "state": "pending (still readable)",
            "detail": ev.data.get("retraction_failed", "")} for ev in ds.meta.find(Event, type=RETRACTION_FAILED)]
    seen = {r["export_id"] for r in out}
    out += [{"export_id": eid, "path": str(p), "state": "pending (hidden copy left)", "detail": ""}
            for p, eid in _hidden_copies(export_parents(ds, extra)) if eid not in seen]
    return out


def retry_retractions(ds: Datasets, extra: Sequence[Path] = ()) -> list[dict[str, Any]]:
    """Retry every retraction that failed or was cut short, and report each: ``retracted``, ``still readable``
    (the rename failed again) or ``unfinished`` (a step after the rename failed again)."""
    out: list[dict[str, Any]] = []
    done: set[str] = set()
    for ev in ds.meta.find(Event, type=RETRACTION_FAILED):
        done.add(ev.id)
        reason = str(ev.data.get("reason") or "retraction retried")
        path = Path(str(ev.data.get("path") or ""))
        if ev.data.get("path") and path.exists():
            ident = _identity(path)
            if ident is None and path.exists():  # cannot tell whose it is: neither moved nor called retracted
                out.append({"export_id": ev.id, "path": str(path), "state": "still readable",
                            "detail": f"its manifest {path / MANIFEST} cannot be read, so whether the directory "
                                      "is this export cannot be told: left as is, retried next time"})
                continue
            if ident is not None and ident.export_id == ev.id:
                try:  # moved only while the path still is what was just read (F1)
                    state, cur = _move_out(path, _hidden(path, ev.id), ident)
                except OSError as e:
                    if not (isinstance(e, FileNotFoundError) and not path.exists()):
                        out.append({"export_id": ev.id, "path": str(path), "state": "still readable",
                                    "detail": f"{type(e).__name__}: {e}"})
                        continue
                    state, cur = GONE, None  # another run took it out of place meanwhile: finish below
                if state == CHANGED:  # this export, changed meanwhile, is still readable; anything else is left
                    mine = cur is not None and cur.export_id == ev.id
                    out.append({"export_id": ev.id, "path": str(path), "state": "still readable" if mine else "changed",
                                "detail": _changed_note(ev.id, path, cur)})
                    continue
            elif ident is not None:
                reason += f" (its path now holds export {ident.export_id}, left alone: {path})"
        hidden = _hidden(path, ev.id)
        notes = _finish_retraction(ds, hidden, ev.id, reason)
        out.append({"export_id": ev.id, "path": str(path), "state": "unfinished" if notes else "retracted",
                    "detail": "; ".join(notes)})
    for hidden, eid in _hidden_copies(export_parents(ds, extra)):
        if eid in done:
            continue
        done.add(eid)
        notes = _finish_retraction(ds, hidden, eid, "retraction finished by a later run")
        out.append({"export_id": eid, "path": str(hidden), "state": "unfinished" if notes else "retracted",
                    "detail": "; ".join(notes)})
    return out


def _standing(ds: Datasets) -> list[tuple[Event, bool]]:
    """Every export event still standing (``dataset_exported``), and whether an ``export_checked`` event says its
    read after it became visible finished (none: cut short, or made before that event existed)."""
    checked = {e.data.get("export_id") for e in ds.meta.find(Event, type=CHECKED_EVENT)}
    return [(ev, ev.id in checked) for ev in ds.meta.find(Event, type=EXPORT_EVENT)]


def _readable_as(ev: Event) -> tuple[Ident | None, str]:
    """``(identity, "")`` when ``ev``'s export is readable at its path, ``(None, "")`` when nothing is (never
    visible, removed, or another export's directory now), ``(None, why)`` when whether it is this export cannot be
    told."""
    if not isinstance(ev.data.get("path"), str) or not ev.data["path"]:
        return None, ""
    path = Path(ev.data["path"])
    if not path.exists():
        return None, ""
    ident = _identity(path)
    if ident is None:
        return None, (f"its manifest {path / MANIFEST} cannot be read, so whether the directory is this export "
                      "cannot be told: left as is")
    return (ident, "") if ident.export_id == ev.id else (None, "")


def _recheck_problems(ds: Datasets, ev: Event, path: Path, *, manifest: dict[str, Any] | None = None) -> list[str]:
    """Why ``ev``'s export at ``path`` may not stand now (empty: it may): the read its export process made (or never
    made), ``settle`` with the snapshot its manifest binds, so any permission change voids it, narrowing or not (the
    manifest would no longer say what the permissions are). ``manifest``: the manifest already read with the
    export's identity (read from ``path`` when not given). Anything it cannot read is a reason (fail closed)."""
    from rplat.schema import DatasetRevision

    if manifest is None:
        try:
            manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
    bound = manifest.get("allowed_exports_decision") if isinstance(manifest, dict) else None
    if not isinstance(bound, list) or not bound:
        return [f"export {ev.id}: its manifest binds no permission snapshot, so it cannot be re-checked"]

    fmt, eps, rid = ev.data.get("format"), ev.data.get("episode_ids"), ev.data.get("revision_id")
    if (not isinstance(fmt, str) or not isinstance(eps, (list, tuple)) or not eps
            or not all(isinstance(x, str) for x in eps)):
        return [f"export {ev.id}: its event names no format or no source episodes, so it cannot be re-checked"]
    rev = ds.meta.try_get(DatasetRevision, rid) if isinstance(rid, str) else None
    if rev is None:
        return [f"export {ev.id}: its revision {rid} is in no store, so its permissions cannot be re-checked"]
    if rev.digest != ev.data.get("revision_digest"):
        return [f"export {ev.id}: revision {rid} no longer has the digest the export was made from"]
    reasons, decisions = _settle_problems(ds, rev, fmt, eps)
    return reasons + _bound_changes(ds, decisions, bound)


def recheck_exports(ds: Datasets, *, apply: bool) -> list[dict[str, Any]]:
    """Read again the permissions of every published export (``settle`` against the snapshot its manifest binds),
    run by ``retention run``. CHI-999: one whose check after it became visible never finished (the export process
    was killed between the rename and that check) gets the read it missed. F3: one checked before is read again
    too, so a permission changed at any time after its check voids it at the next apply. With ``apply``, an export
    that may not stand now is retracted (as ``run_export`` would have), one never checked that may is recorded as
    checked; a dry run only lists them. Each is reported: ``rechecked``, ``retracted``, ``unfinished``, ``still
    readable`` (the retraction's rename failed), ``changed`` (its path no longer holds what was checked: left as
    is, checked again next time), ``unchecked`` (whether its directory is this export cannot be told) or ``pending
    (...)``. A checked export that may still stand is not listed."""
    out: list[dict[str, Any]] = []
    todo = _standing(ds)
    if todo and apply:
        ds.refresh()  # every permission read fresh
    for ev, checked in todo:
        ident, why = _readable_as(ev)
        if ident is None:
            if why:
                out.append({"export_id": ev.id, "path": ev.data.get("path"), "state": "unchecked", "detail": why})
            continue
        path = Path(ev.data["path"])
        if not apply and not checked:
            out.append({"export_id": ev.id, "path": str(path), "detail": "",
                        "state": "pending (not re-checked since it became visible)"})
            continue
        problems = _recheck_problems(ds, ev, path, manifest=ident.manifest)
        if not problems:
            if apply and not checked:
                ds.meta.put(Event(workspace_id=ev.workspace_id, type=CHECKED_EVENT,
                                  data={"export_id": ev.id, "path": str(path), "how": "retention re-check"}))
                out.append({"export_id": ev.id, "path": str(path), "state": "rechecked", "detail": "still allowed"})
            continue
        reason = ("re-checked after it became visible: " if not checked else "re-checked after its check: ") \
            + "; ".join(dict.fromkeys(problems))
        if not apply:
            out.append({"export_id": ev.id, "path": str(path), "detail": reason,
                        "state": "pending (its permissions changed since its check)"})
            continue
        try:
            notes = _retract(ds, path, ev, reason, ident)
        except PathChanged as pc:
            out.append({"export_id": ev.id, "path": str(path), "state": "changed", "detail": str(pc)})
            continue
        except RetractionFailed as rf:
            out.append({"export_id": ev.id, "path": str(path), "state": "still readable",
                        "detail": "; ".join(rf.reasons)})
            continue
        out.append({"export_id": ev.id, "path": str(path), "state": "unfinished" if notes else "retracted",
                    "detail": "; ".join([reason, *notes])})
    return out


def render_retraction(r: dict[str, Any]) -> str:
    return (f"earlier export {r['export_id']}: {r['state']} ({r['path']})"
            + (f": {r['detail']}" if r.get("detail") else ""))
