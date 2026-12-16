"""Trained checkpoints: made from one dataset revision by one local job, stored write-once, verified at start.

Training (``train_checkpoint``, ``rplat train``):

1. The revision's newest norm stats are verified for it (``verify_stats``, A03), the model-free audit passes
   (``audit_view``), and every training episode's rights are read from both copies (index and meta store): any
   restriction training does not understand refuses the run. Each read also takes every copy's write marker (the
   meta row version, the count of index label rows), so a rights record written and put back is still seen.
   Rights are read again, from every copy, after the frames are read, after the export is written and right
   before the job is submitted (any change refuses the run), and after the job finishes. The checkpoint record is
   stored in one step under the locks rights writes take (``_record_checkpoint``): a last full read, then a check
   that no episode's meta row version moved since the first read, in the same transaction as the insert. Any
   write found fails the job, with no record. No lock is held while the job runs.
2. Frames are read only through the revision's ``TrainingView`` with its use checks, so held-out and eval
   episodes never reach training. The station facts the frames were recorded under (control rate, the arm's joints
   and command space) come from each session's snapshot record and must agree across sessions.
3. The frames are written as a training dataset directory and the trainer runs as a ``compute`` job (a
   subprocess with a time cap, ``rplat.adapters.compute.local``). Its exit status is recorded on the
   ``TrainingJob``. A job that fails, crashes or times out yields no checkpoint and no artifact: its staging
   directory is removed and nothing is put in the blob store.
4. The artifact is staged under the job's own key (its staging directory, ``training/<job id>/``), checked against
   what was asked (revision digest, stats, arm, joints, horizon, rate), then committed in one atomic step: one
   ``put`` of the whole bytes to its content-addressed key (``checkpoints/<workspace>/<sha256>.bcmlp``, written
   once: an existing key must hold the same bytes). The commit and the record are one step under the artifact lock
   (``artifact_lock``), the lock the cleanup below takes, so a cleanup never sees a committed artifact whose record
   is still on its way. The ``Checkpoint`` record is made with an id derived from the artifact digest and its
   execution settings, so the same training gives the same checkpoint.
5. Cleanup after a failure removes only the job's own staging directory. It never deletes a committed,
   content-addressed blob: another job may hold the same bytes and commit its checkpoint at any moment. A failure
   between the commit and the record can leave an unreferenced artifact blob; nothing names it, so nothing opens
   it, and a training of the same bytes reuses it.
6. ``collect_artifacts`` (``rplat checkpoint gc``) removes such blobs. A dry run by default. It holds, in this
   order and each within ``GC_LOCK_TIMEOUT_S`` (else it refuses, naming which): the station's sync lock, the blob
   directory's list of users, the artifact lock, and a hold on every writer of the meta store (one SQLite
   ``BEGIN EXCLUSIVE`` transaction, ``hold_writes``). Under all of them it lists the artifacts, reads every record,
   and deletes only artifacts nothing names, so no record can be committed between the read and a delete. A record
   names an artifact when its sha256 appears anywhere in it in any letter case (any field, any depth, free text
   too): every spelling of the artifact's path holds its file name. It keeps (each with its reason) a named key,
   any key a station's outbox has not synced yet, any key younger than ``GC_MIN_AGE_S`` or whose age cannot be
   read, and any key not named like an artifact. It refuses to run, deleting nothing: on a blob store other hosts
   write to (``REMOTE``) or with no local path; unless the blob directory's users (``LocalBlobStore.users``) are
   known and are this home's meta store alone (another home's records are not read here); on a meta store that
   cannot hold its writers off (Postgres); and whenever a record cannot be read or is of a kind this build does
   not know. It also removes partial-write files (``.rplat-tmp``) a killed ``put`` left (SIGKILL, SIGTERM), once
   older than the minimum age and only if the process named in the file's name is gone.

The checkpoint's frozen execution settings (ADR 0008) hold the action and observation specs, horizon, steps per
call, ``dt`` and the norm stats id; ``extra`` adds the control rate, the arm, its joints, the station's joint order,
the command space, the artifact sha256, the revision digest, the recipe and its digest, and the seed.

At start (``open_checkpoint``, ``open_for_station``, and the control loop's ``start_problems``) a checkpoint runs
only if: its artifact is in the blob store with exactly the recorded sha256; the artifact agrees with the record;
its norm stats record and artifact exist and match what the artifact was trained with; the station runs it at the
same control rate, arm, joints, joint order, command space and steps per call; and it has a latency result for
this host and this artifact within half the control period (``rplat.improve.latency``). Each refusal names why.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rplat import yamlfile
from rplat.station.executor import LoadRefused

ARTIFACT_PREFIX = "checkpoints"
ARTIFACT_SUFFIX = ".bcmlp"
POLICY = "bc_mlp"
TRAINER = "bc"
COMPUTE = "local"
#: the smallest scale a column is divided by (joint units): a joint that barely moved in training (a gripper held
#: shut) is scaled by this, so a tiny std cannot blow its inputs or targets up
STD_FLOOR = 0.01
RECIPE_KEYS = frozenset({"name", "trainer", "policy", "compute", "max_seconds", "execution", "train"})
EXECUTION_KEYS = frozenset({"horizon", "steps_per_call"})
TRAIN_KEYS = frozenset({"seed", "steps", "batch_size", "lr", "hidden"})
#: the methods a recipe may train with, each a module ``rplat.adapters.trainer.<name>`` (its ``check_recipe``,
#: ``JOB_CODE`` and, past bc, ``TRAIN_KEYS``), each writing a ``bc_mlp`` artifact (C04)
TRAINERS = ("bc", "dagger_weighted", "recap_lite", "residual_rl", "distill")
#: the methods that start from a base checkpoint (residual's base, distill's teacher): they need one, the others
#: refuse one
BASE_TRAINERS = frozenset({"residual_rl", "distill"})
#: a checkpoint artifact's key, ``checkpoints/<workspace>/<sha256>.bcmlp`` (``artifact_key``), anywhere in a string
ARTIFACT_KEY_RE = re.compile(rf"{ARTIFACT_PREFIX}/[A-Za-z0-9_.-]+/[0-9a-f]{{64}}{re.escape(ARTIFACT_SUFFIX)}")
#: an unreferenced artifact younger than this is kept: a writer this host's lock does not cover (a station's sync)
#: has this long to store the record that names it
GC_MIN_AGE_S = 3600.0
#: how long the cleanup waits for each lock it takes before it refuses: it never waits for ever
GC_LOCK_TIMEOUT_S = 5.0
#: a ``LocalBlobStore.put`` partial-write file: ``.<name>.<pid>.<8 hex>.rplat-tmp``
_TEMP_RE = re.compile(r"\.(\d+)\.[0-9a-f]{8}\.rplat-tmp")
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}


class CheckpointRefused(LoadRefused):
    """A checkpoint that must not load or run here. The message names every reason."""

    def __init__(self, reasons: Sequence[str]):
        self.reasons = tuple(reasons)
        super().__init__("; ".join(self.reasons))


class TrainingRefused(ValueError):
    """Training did not start: the revision, its stats, its rights or the recipe were refused. ``reasons`` names
    each."""

    def __init__(self, reasons: str | Sequence[str]):
        self.reasons = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        super().__init__("; ".join(self.reasons))


class TrainingFailed(RuntimeError):
    """The training job ran and did not produce a checkpoint. ``job_id`` names its ``TrainingJob`` record."""

    def __init__(self, message: str, job_id: str | None = None):
        super().__init__(message)
        self.job_id = job_id


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def artifact_key(workspace_id: str, sha: str) -> str:
    return f"{ARTIFACT_PREFIX}/{workspace_id}/{sha}{ARTIFACT_SUFFIX}"


def trainer_module(name: str) -> Any:
    """The module of training method ``name`` (one of ``TRAINERS``). Anything else is refused by name."""
    import importlib

    if name not in TRAINERS:
        raise ValueError(f"trainer {name!r} is not one of {list(TRAINERS)}")
    return importlib.import_module(f"rplat.adapters.trainer.{name}")


def train_keys_of(trainer: str) -> frozenset[str]:
    return TRAIN_KEYS if trainer == TRAINER else trainer_module(trainer).TRAIN_KEYS


# ---------------------------------------------------------------- recipe


@dataclass(frozen=True)
class TrainRecipe:
    """A training recipe (``bc.yaml``)::

        name: bc-sim6
        trainer: bc
        policy: bc_mlp
        compute: local
        max_seconds: 120          # the job's time cap
        execution: {horizon: 10, steps_per_call: 5}
        train: {seed: 0, steps: 2000, batch_size: 256, lr: 0.001, hidden: [64, 64]}

    Every key is required: nothing that changes the checkpoint is left to a default. ``trainer`` is one of
    ``TRAINERS``; an upper rung's ``train`` also states its own keys (its module's ``TRAIN_KEYS``).
    """

    name: str
    max_seconds: float
    horizon: int
    steps_per_call: int
    train: Mapping[str, Any]
    trainer: str = TRAINER
    policy: str = POLICY
    compute: str = COMPUTE

    @classmethod
    def from_dict(cls, d: Any) -> "TrainRecipe":
        if not isinstance(d, Mapping):
            raise ValueError("a recipe is a mapping")
        missing, extra = sorted(RECIPE_KEYS - set(d)), sorted(set(d) - RECIPE_KEYS)
        if missing or extra:
            raise ValueError(f"recipe keys: missing {missing}, unknown {extra}; a recipe has exactly "
                             f"{sorted(RECIPE_KEYS)}")
        if not isinstance(d["trainer"], str) or d["trainer"] not in TRAINERS or d["policy"] != POLICY \
                or d["compute"] != COMPUTE:
            raise ValueError(f"trainer must be one of {list(TRAINERS)}, policy {POLICY} and compute {COMPUTE} (the "
                             f"only ones today), got {d['trainer']}, {d['policy']}, {d['compute']}")
        trainer = d["trainer"]
        check_recipe = trainer_module(trainer).check_recipe
        keys = train_keys_of(trainer)
        if not isinstance(d["name"], str) or not d["name"].strip():
            raise ValueError("name must be a non-empty string")
        ms = d["max_seconds"]
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not (math.isfinite(ms) and 0 < ms <= 86400):
            raise ValueError(f"max_seconds must be a number in (0, 86400], got {ms!r}")
        ex = d["execution"]
        if not isinstance(ex, Mapping) or set(ex) != EXECUTION_KEYS:
            raise ValueError(f"execution must have exactly {sorted(EXECUTION_KEYS)}")
        h, spc = ex["horizon"], ex["steps_per_call"]
        for what, v in (("horizon", h), ("steps_per_call", spc)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"execution.{what} must be a whole number >= 1, got {v!r}")
        if spc + 1 > h:
            raise ValueError(f"horizon {h} cannot cover {spc} steps per call while the next call runs: it needs "
                             "steps_per_call + 1 rows")
        tr = d["train"]
        if not isinstance(tr, Mapping) or set(tr) != keys:
            got = set(tr) if isinstance(tr, Mapping) else set()
            raise ValueError(f"train must have exactly {sorted(keys)} for trainer {trainer}: missing "
                             f"{sorted(keys - got)}, unknown {sorted(got - keys)}")
        checked = check_recipe({**dict(tr), "horizon": h})
        return cls(name=d["name"], max_seconds=float(ms), horizon=h, steps_per_call=spc,
                   train={k: checked[k] for k in sorted(keys)}, trainer=trainer)

    @classmethod
    def load(cls, path: str | Path) -> "TrainRecipe":
        try:
            d = yamlfile.load(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as e:
            raise ValueError(f"{path}: cannot read the recipe: {' '.join(str(e).split())}") from None
        return cls.from_dict(d)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "trainer": self.trainer, "policy": self.policy, "compute": self.compute,
                "max_seconds": self.max_seconds,
                "execution": {"horizon": self.horizon, "steps_per_call": self.steps_per_call},
                "train": dict(self.train)}

    def digest(self) -> str:
        return sha256_hex(canonical(self.to_dict()).encode())

    def trainer_recipe(self) -> dict[str, Any]:
        return {**dict(self.train), "horizon": self.horizon}


# ---------------------------------------------------------------- norm stats


def norm_from_stats(art: Mapping[str, Any], arm: str, joints: Sequence[str]) -> dict[str, list[float]]:
    """The state mean and std, the action std and the action range (min, max) per joint, from a stats artifact
    (A03). A missing column is refused; a std below ``STD_FLOOR`` (a joint that barely moved) is raised to it.
    The policy never commands past the action range the expert used in training."""
    names = list(art.get("names") or [])
    pos = {n: i for i, n in enumerate(names)}
    fields = {"state": (("state_mean", "mean"), ("state_std", "std")),
              "action": (("action_std", "std"), ("action_min", "min"), ("action_max", "max"))}
    out: dict[str, list[float]] = {f: [] for fs in fields.values() for f, _ in fs}
    missing = []
    for j in joints:
        for kind, fs in fields.items():
            col = f"{kind}/{arm}/{j}"
            if col not in pos:
                missing.append(col)
                continue
            i = pos[col]
            for f, src in fs:
                try:
                    v = float(art[src][i])
                except (KeyError, IndexError, TypeError, ValueError):
                    raise ValueError(f"the norm stats have no {src} for column {col}") from None
                if not math.isfinite(v):
                    raise ValueError(f"stats column {col} has a non-finite {f}")
                out[f].append(max(v, STD_FLOOR) if src == "std" else v)
    if missing:
        raise ValueError(f"the norm stats have no column {missing[:4]}")
    return out


def _stats_artifact(blob: Any, ns: Any) -> dict[str, Any]:
    """The stats numbers of ``ns``, refusing a missing artifact or bytes that do not match its digest."""
    if not ns.artifact_key:
        raise ValueError(f"norm stats {ns.id} have no artifact")
    try:
        data = blob.get(ns.artifact_key)
    except (KeyError, FileNotFoundError):
        raise ValueError(f"norm stats {ns.id}: artifact {ns.artifact_key} is missing") from None
    if sha256_hex(data) != ns.digest:
        raise ValueError(f"norm stats {ns.id}: artifact bytes do not match the recorded digest")
    return json.loads(data)


# ---------------------------------------------------------------- reading the training view


@dataclass
class ExportedView:
    info: dict[str, Any]
    episodes: list[str]
    frames: int
    snapshot_ids: list[str]
    provenance: list[str]
    #: every copy's rights, per episode and source, as read before the first frame: training is decided on them.
    #: Read again after the frames, before the job is submitted and before its checkpoint is recorded: any change
    #: refuses
    rights: dict[str, str] = field(default_factory=dict)
    #: the meta row version of every episode and source in ``rights``, read with it (``None``: not in the meta
    #: store). The checkpoint record is stored only if none moved (``_record_checkpoint``)
    versions: dict[str, int | None] = field(default_factory=dict)
    #: every episode whose rights the training rests on: the trained ones and those a base checkpoint was trained on
    #: (C04: a residual or a distilled student carries its base's data). Every rights read covers all of them
    rights_episodes: list[str] = field(default_factory=list)


def _arm_binding(meta: Any, ds: Any, session_id: str, arm: str) -> tuple[float, Any, Any]:
    """(control rate, the arm's device binding, the snapshot) a session was recorded under, from its snapshot
    record. Missing or mismatched: refused."""
    from rplat.schema import StationSnapshot

    ses = ds.session(session_id)
    try:
        snap = meta.get(StationSnapshot, ses.snapshot_id)
    except KeyError:
        raise TrainingRefused(f"session {session_id}: its snapshot {ses.snapshot_id} is not in the store, so its "
                              "control rate and joints are unknown") from None
    if snap.digest != ses.snapshot_digest:
        raise TrainingRefused(f"session {session_id}: snapshot {snap.id} does not have the digest the session "
                              "recorded")
    arms = [d for d in snap.devices if d.kind == "arm" and d.role == arm]
    if len(arms) != 1:
        raise TrainingRefused(f"session {session_id}: snapshot {snap.id} has no arm {arm!r}")
    return float(snap.control_hz), arms[0], snap


def _rights_problems(ds: Any, episode_id: str, read: dict[str, Any] | None = None,
                     labels: Sequence[Mapping[str, Any]] = (), versions: dict[str, int | None] | None = None
                     ) -> list[str]:
    """Restrictions on an episode or any episode it was derived from, read from every copy (index and meta store).
    Training understands no restriction words yet, so any restriction refuses it. ``read`` collects the rights of
    every copy as read, per episode, with each copy's write marker: the meta row's version (every write bumps it)
    and the number of index label rows (append-only), both read before the rights themselves. A later read that
    finds any marker moved knows a rights record was written in between, even one put back as it was.
    ``versions`` collects the meta row versions, for the check made with the checkpoint record
    (``_record_checkpoint``). ``labels`` is the index's label table, read before any episode."""
    from rplat.schema import Episode

    out, cur, seen = [], episode_id, set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        copies, stores = [], []
        index_writes = None
        if ds.index is not None:
            index_writes = sum(1 for r in labels if r["episode_id"] == cur)
            try:
                copies.append(ds.index.episode(cur))
                stores.append("index")
            except KeyError:
                pass
        try:
            got, version = ds.meta.get_versioned(Episode, cur)
        except KeyError:
            got, version = None, None
        if got is not None:
            copies.append(got)
            stores.append("meta")
        if versions is not None:
            versions[cur] = version
        if read is not None:
            read[cur] = canonical({"copies": [[s, e.rights.model_dump(mode="json"), e.derived_from]
                                              for s, e in zip(stores, copies)],
                                   "writes": {"meta": version, "index": index_writes}})
        if not copies:
            out.append(f"episode {cur} is in no store: its rights cannot be read")
            break
        restr = sorted({r for e in copies for r in e.rights.restrictions})
        if restr:
            out.append(f"episode {cur} carries rights restrictions {restr}: training does not understand them, so "
                       "it does not use the episode")
        nxt = {e.derived_from for e in copies}
        if len(nxt) > 1:
            out.append(f"episode {cur}: the index and the meta store disagree on its source")
            break
        cur = nxt.pop()
    return out


def _rights_read(ds: Any, episode_ids: Sequence[str], versions: dict[str, int | None] | None = None
                 ) -> tuple[list[str], dict[str, str]]:
    """(problems, what was read) for every episode and its sources, from every copy. A meta store that cannot tell
    whether a record was written since it was read (no row versions) refuses: training could not tell either."""
    missing = [m for m in ("get_versioned", "put_if_unmoved") if not callable(getattr(ds.meta, m, None))]
    if missing:
        raise TrainingRefused(f"meta store {type(ds.meta).__name__} has no {missing}: it cannot tell whether "
                              "rights were written while training ran, so training does not start")
    labels = ds.index.rows("label") if ds.index is not None else ()
    read: dict[str, str] = {}
    return [p for e in episode_ids for p in _rights_problems(ds, e, read, labels, versions)], read


def _rights_again(ds: Any, episode_ids: Sequence[str], decided: Mapping[str, str], when: str) -> list[str]:
    """Rights read again ``when``: any restriction, or any change in any copy since the rights training was decided
    on (``decided``, from ``_rights_read`` before the first frame was read), is a problem named with its episode."""
    problems, now = _rights_read(ds, episode_ids)
    changed = sorted(e for e in set(now) | set(decided) if now.get(e) != decided.get(e))
    if changed:
        problems.append(f"the rights of episode {', '.join(changed)} were written since training was decided")
    return [f"{when}: {p}" for p in problems]


def _rate_problem(ep: Any, role: str, track: Any, snapshot_hz: float) -> str | None:
    """The episode's rate by the rule every exporter uses (CHI-1014): its control steps state a rate (``nominal_hz``,
    exact, never measured), and it is exactly the snapshot's control rate, the rate the checkpoint is labelled with.
    None when it is."""
    from rplat.data.loader import stated_hz

    hz = stated_hz(track.nominal_hz)
    if hz is None:
        return (f"episode {ep.id}: arm {role}'s control steps state no recording rate (no nominal_hz), so whether "
                f"it was recorded at its snapshot's {snapshot_hz:g} Hz cannot be told")
    if hz != snapshot_hz:
        return (f"episode {ep.id}: arm {role}'s control steps state {hz:g} Hz, its station snapshot says "
                f"{snapshot_hz:g} Hz: the checkpoint's rate would not be the rate its frames were recorded at")
    return None


def _outcome(ds: Any, episode_id: str) -> str:
    """The episode's outcome as every copy (index and meta store) states it. Copies that disagree, or a word that is not
    an outcome, give ``unknown``: a rung that weighs by outcome refuses it, the others never read it."""
    from rplat.adapters.trainer.bc import LABELS
    from rplat.schema import Episode

    said = set()
    if ds.index is not None:
        try:
            said.add(ds.index.episode(episode_id).outcome)
        except KeyError:
            pass
    got = ds.meta.try_get(Episode, episode_id)
    if got is not None:
        said.add(got.outcome)
    return said.pop() if len(said) == 1 and next(iter(said)) in LABELS["outcome"] else "unknown"


def _base_use_problems(ds: Any, revision: Any, base_episodes: Sequence[str], trained: set[str]) -> list[str]:
    """The use check the training view runs on every episode it reads (``use_problem``: refusing flags on it or any
    source, a licence nobody decided, a deleting session, a held-out lock), run over every episode a base checkpoint
    rests on that this revision does not train (the view checks those). A residual or a distilled student carries
    its base's data, so that data must be usable now, like data read for training. Each problem names its episode."""
    from rplat.data.revision import use_problem

    out = []
    for e in base_episodes:
        if e in trained:
            continue
        why = use_problem(ds, revision, e)
        if why:
            out.append(f"the base checkpoint was trained on episode {e}, which may not be used now: {why}")
    return out


def export_view(ds: Any, revision: Any, ns: Any, stats_art: Mapping[str, Any], dest: Path,
                base_episodes: Sequence[str] = (), labeled: bool = False) -> ExportedView:
    """Write the revision's training view as a dataset directory for the trainer. ``labeled`` (the upper rungs, C04):
    a labeled dataset (``bc.LABELED_VERSION``: each frame's control source, takeover phase and episode outcome);
    otherwise (bc, and every caller from before C04) the v1 dataset bc has always read (``bc.DATASET_VERSION``), byte
    for byte, so rung 1 and 2 checkpoints keep their ids. Everything is read through the ``TrainingView``, each episode checked for use as it is read.
    ``base_episodes`` (a base checkpoint's training episodes) get the same use check (``_base_use_problems``) and
    have their rights read with the trained ones: any restriction or use problem refuses, any later rights change
    fails the job."""
    import numpy as np

    from rplat.adapters.trainer.bc import DATASET_FORMAT, DATASET_VERSION, LABELED_VERSION, LABELS, write_dataset
    from rplat.data.loader import training_view

    view = training_view(ds, revision)  # check=True: a changed, held-out or flagged revision is refused here
    eval_ids = set(revision.episodes_in("eval"))
    if not view.episodes:
        raise TrainingRefused(f"revision {revision.id} has no training episodes")
    versions: dict[str, int | None] = {}
    trained = {ep.id for ep in view.episodes}
    watched = list(dict.fromkeys([*(ep.id for ep in view.episodes), *base_episodes]))
    problems, rights = _rights_read(ds, watched, versions)
    problems += _base_use_problems(ds, revision, base_episodes, trained)
    if problems:
        raise TrainingRefused(problems)
    base_provenance: set[str] = set()  # data only a base saw: its provenance from every copy, as the rights read it
    for e in base_episodes:
        for _store, r, _src in json.loads(rights[e])["copies"]:
            if isinstance(r.get("provenance"), str) and r["provenance"]:
                base_provenance.add(r["provenance"])
    states, actions, eps, steps, weights = [], [], [], [], []
    sources, phases, outcomes = [], [], []
    arm = joints = None
    rate = None
    command_space = None
    snaps: list[str] = []
    order: list[str] = []
    provenance: set[str] = set(base_provenance)
    for k, ep in enumerate(view.episodes):
        if ep.id in eval_ids:  # never: the view serves the train split only. Checked again, fail closed
            raise TrainingRefused([f"eval episode {ep.id} reached the training view"])
        frames = view.episode_frames(ep)
        if not frames:
            raise TrainingRefused([f"episode {ep.id} has no trainable frame"])
        roles = {f.arm for f in frames}
        if len(roles) != 1:
            raise TrainingRefused([f"episode {ep.id} has frames of arms {sorted(roles)}: bc trains one arm"])
        role = roles.pop()
        track = view.source.tracks(ep.session_id).arms[role]
        hz, binding, snap = _arm_binding(ds.meta, ds, ep.session_id, role)
        problem = _rate_problem(ep, role, track, hz)
        if problem:
            raise TrainingRefused([problem])
        names = tuple(binding.joint_names)
        if tuple(track.joint_names) != names or tuple(track.action_names) != names:
            raise TrainingRefused([f"episode {ep.id}: recorded joints {list(track.joint_names)} and actions "
                                   f"{list(track.action_names)} are not the snapshot's joints {list(names)}"])
        if binding.command_space != "joint_position":
            raise TrainingRefused([f"episode {ep.id}: arm {role} is commanded in {binding.command_space}; bc trains "
                                   "absolute joint positions only"])
        if arm is None:
            arm, joints, rate, command_space = role, names, hz, binding.command_space
            order = list(snap.safety_profile.get("joint_order") or [])
        elif (role, names, hz, binding.command_space) != (arm, joints, rate, command_space):
            raise TrainingRefused([f"episode {ep.id} was recorded at {hz:g} Hz on arm {role} with joints "
                                   f"{list(names)}; earlier episodes at {rate:g} Hz on {arm} with {list(joints)}: "
                                   "one checkpoint has one set of execution settings"])
        elif list(snap.safety_profile.get("joint_order") or []) != order:
            raise TrainingRefused([f"episode {ep.id}: the station's joint order differs from earlier episodes"])
        if snap.id not in snaps:
            snaps.append(snap.id)
        provenance |= {view.ds.episode(ep.id).rights.provenance}
        outcome = _outcome(ds, ep.id) if labeled else None
        for f in frames:
            if labeled and (f.control_source not in LABELS["source"] or f.takeover_phase not in LABELS["phase"]):
                raise TrainingRefused([f"episode {ep.id} step {f.step}: control source {f.control_source!r} or "
                                       f"takeover phase {f.takeover_phase!r} is not a known word"])
            states.append(f.state)
            actions.append(f.action)
            eps.append(k)
            steps.append(f.step)
            weights.append(f.weight)
            if labeled:
                sources.append(LABELS["source"].index(f.control_source))
                phases.append(LABELS["phase"].index(f.takeover_phase))
                outcomes.append(LABELS["outcome"].index(outcome))
    # rights again, after every frame was read and before any is written: a restriction or any other rights change
    # stored while the frames were read refuses the export (validity flags are checked at each read by the view
    # itself, and for data only a base saw by the use check again here). ``train_checkpoint`` reads them again
    # once the bytes are final
    problems = _rights_again(ds, watched, rights, "after the frames were read")
    problems += [f"after the frames were read: {p}" for p in _base_use_problems(ds, revision, base_episodes, trained)]
    if problems:
        raise TrainingRefused(problems)
    if not order or [o for o in order if o.startswith(f"{arm}/")] != [f"{arm}/{j}" for j in joints]:
        raise TrainingRefused([f"the snapshot's joint order {order} does not list arm {arm}'s joints in order"])
    try:
        norm = norm_from_stats(stats_art, arm, joints)
    except ValueError as e:
        raise TrainingRefused([str(e)]) from None
    info = {"format": DATASET_FORMAT, "version": LABELED_VERSION if labeled else DATASET_VERSION,
            "revision_id": revision.id, "revision_digest": revision.digest,
            "norm": {"stats_id": ns.id, "stats_digest": ns.digest, **norm},
            "arm": arm, "joints": list(joints), "units": "rad", "rate_hz": rate,
            "episodes": [e.id for e in view.episodes], "frames": len(states)}
    arrays = {"state": np.asarray(states, dtype=np.float64), "action": np.asarray(actions, dtype=np.float64),
              "episode": np.asarray(eps, dtype=np.int64), "step": np.asarray(steps, dtype=np.int64),
              "weight": np.asarray(weights, dtype=np.float64)}
    if labeled:
        info["labels"] = LABELS
        arrays |= {"source": np.asarray(sources, dtype=np.int64), "phase": np.asarray(phases, dtype=np.int64),
                   "outcome": np.asarray(outcomes, dtype=np.int64)}
    write_dataset(dest, info, arrays)
    full = {**info, "joint_order": order, "command_space": command_space}
    return ExportedView(full, [e.id for e in view.episodes], len(states), snaps, sorted(provenance), rights,
                        versions, watched)


# ---------------------------------------------------------------- training


@dataclass
class TrainOutcome:
    checkpoint: Any
    job: Any
    artifact_sha256: str
    metrics: dict[str, float]
    seconds: float
    frames: int
    episodes: int
    reused: bool = False  # the same training was done before: same artifact, same checkpoint
    log: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"checkpoint_id": self.checkpoint.id, "training_job_id": self.job.id,
                "artifact_sha256": self.artifact_sha256, "artifact_key": self.checkpoint.artifact_key,
                "metrics": self.metrics, "seconds": round(self.seconds, 3), "frames": self.frames,
                "episodes": self.episodes, "reused": self.reused,
                "dataset_revision_id": self.checkpoint.dataset_revision_id,
                "norm_stats_id": self.checkpoint.execution.norm_stats_id}


def _execution(policy: Any, recipe: TrainRecipe, exported: ExportedView, sha: str, revision: Any, ns: Any,
               base: "BaseCheckpoint | None" = None) -> Any:
    from rplat.schema import ExecutionSettings

    spec = policy.action_spec()
    info = exported.info
    provenance = sorted(set(exported.provenance) | set(base.provenance if base is not None else ()))
    extra = {"rate_hz": float(info["rate_hz"]), "arm": info["arm"], "joints": list(info["joints"]),
             "joint_order": list(info["joint_order"]), "command_space": info["command_space"],
             "artifact_sha256": sha, "artifact_format": "rplat.bc_mlp/1", "revision_digest": revision.digest,
             "norm_stats_digest": ns.digest, "recipe": recipe.to_dict(), "recipe_sha256": recipe.digest(),
             "seed": recipe.train["seed"], "data_provenance": provenance}
    if base is not None:  # absent for a run with no base, so rung 1 and 2 checkpoints keep their ids
        extra |= {"base_checkpoint_id": base.checkpoint.id, "base_artifact_sha256": base.sha}
    return ExecutionSettings(action_spec=spec, action_spec_sha256=spec.sha256(),
                             observation_spec=policy.observation_spec(), horizon=recipe.horizon,
                             steps_per_call=recipe.steps_per_call, dt=1.0 / float(info["rate_hz"]),
                             norm_stats_id=ns.id, key_map={}, extra=extra)


def checkpoint_id_for(workspace_id: str, task_id: str, revision_id: str, execution: Any) -> str:
    """Content-addressed: the same artifact under the same settings, from the same revision, is the same id."""
    from rplat.schema import derived_id

    return derived_id("ck", workspace_id, task_id, revision_id, POLICY, canonical(execution.model_dump(mode="json")))


def _commit_artifact(blob: Any, key: str, data: bytes, sha: str) -> None:
    """Commit the staged artifact to its content-addressed key in one atomic ``put`` of the whole bytes. Write-once:
    an existing blob must hold exactly these bytes, or the commit is refused. The check and the put are two steps
    (the blob slot has no put-if-absent): other bytes landing between them are overwritten by the bytes the key's
    sha256 names. Such bytes can only be corruption, never another valid artifact, and every reader checks the
    sha256 (``open_checkpoint``). Never deleted on a later failure (see the module doc)."""
    if blob.exists(key):
        if sha256_hex(blob.get(key)) != sha:
            raise TrainingFailed(f"blob {key} exists with other bytes than its name says: refusing to overwrite")
        return
    blob.put(key, data)
    if sha256_hex(blob.get(key)) != sha:
        raise TrainingFailed(f"blob {key} does not read back as written")


@contextlib.contextmanager
def artifact_lock(blob: Any, timeout_s: float | None = None) -> Iterator[bool]:
    """The artifact lock: an exclusive ``flock`` on the blob store's ``checkpoints`` directory, so every process on
    this host that uses the same blob directory (any home) takes the same lock. Training holds it from the artifact's
    commit to its record; ``collect_artifacts`` holds it from its first list to its last delete; every blob put under
    ``checkpoints/`` holds it for the write (``rplat.adapters.blob.local``), so a sync push or pull never lands
    between the cleanup's look and its delete. Yields True once held. With ``timeout_s``, ``TimeoutError`` if it is
    not free within that long (the cleanup never waits for ever; training waits, the cleanup is short). A blob store
    with no local path has no directory to lock: yields False (training goes on; the cleanup refuses to run on such a
    store)."""
    from rplat.adapters.blob.local import artifact_lock as dir_lock

    if not blob.has("local_path"):
        yield False
        return
    with dir_lock(blob.path(ARTIFACT_PREFIX), timeout_s):
        yield True


def _record_checkpoint(ds: Any, ck: Any, exported: ExportedView, cid: str, job_id: str, *, blob: Any = None,
                       data: bytes | None = None, sha: str | None = None) -> Any:
    """Store the checkpoint record ``ck`` only if no rights record of any trained episode or source, in either copy,
    was written since training was decided on it. Returns the checkpoint already stored under ``ck``'s id (an equal
    training made it: nothing new is stored, the same check still decides the job), else ``None``.

    One step under the locks rights writes take. The index's lock file is held around all of it: the lookup of an
    existing checkpoint, then a full rights read of both copies, then the meta store's write. That write is one
    transaction under the database's write lock: it checks every episode's meta row version against the one read
    before the first frame, then inserts the record. So a write landing anywhere after the first read, the lookup
    included, is found by the full read or the version check, and none can land between that check and the
    insert. A write found refuses
    (``TrainingFailed``, the episode named), with no record. Held for reads and one insert, never while the job
    runs.

    With ``blob``, ``data`` and ``sha`` the artifact is committed here too (``_commit_artifact``), after the rights
    read and before the insert, all under the artifact lock (``artifact_lock``): a cleanup never runs between the
    commit and the record."""
    from rplat.schema import Checkpoint, Episode
    from rplat.store.integrity import StaleVersion

    when = "when the checkpoint was recorded"
    with ds.index._locked() if ds.index is not None else contextlib.nullcontext(), \
            artifact_lock(blob) if blob is not None else contextlib.nullcontext():
        existing = ds.meta.try_get(Checkpoint, ck.id)
        problems = _rights_again(ds, exported.rights_episodes, exported.rights, when)
        if problems:
            raise TrainingFailed(f"training job {cid}: " + "; ".join(problems), job_id)
        if blob is not None:
            _commit_artifact(blob, ck.artifact_key, data, sha)
        expect = {(Episode.record_kind(), e): v for e, v in exported.versions.items()}
        try:
            ds.meta.put_if_unmoved(ck if existing is None else None, expect)
            return existing
        except StaleVersion as e:
            raise TrainingFailed(f"training job {cid}: {when}: the rights records of episodes were {e}", job_id) \
                from None


def _record_success(meta: Any, job_id: str, ck_id: str, log: str, attempts: int = 3) -> Any:
    """Mark the job succeeded with its checkpoint, trying again on a store error (the checkpoint is already
    stored, so the job record should say so)."""
    from rplat.schema import TrainingJob

    for i in range(attempts):
        try:
            return meta.update(TrainingJob, job_id, status="succeeded", output_checkpoint_id=ck_id, log=log)
        except Exception:
            if i == attempts - 1:
                raise
    raise AssertionError("unreachable")


def argument_problems(*, revision_id: Any, recipe: Any, member_id: Any, raw_dir: Any = None,
                      wait_slack_s: Any = 60.0, base_checkpoint_id: Any = None) -> list[str]:
    """What is wrong with ``train_checkpoint``'s arguments, each named. Checked before anything is read, exported or
    started."""
    from rplat.schema import is_id

    out = []
    if not is_id(revision_id, "ds"):
        out.append(f"revision {revision_id!r} is not a dataset revision id (ds_...)")
    if not is_id(member_id, "mem"):
        out.append(f"member {member_id!r} is not a member id (mem_...)")
    if not isinstance(recipe, TrainRecipe):
        out.append(f"recipe {type(recipe).__name__} is not a TrainRecipe (load it with TrainRecipe.load)")
    elif recipe.trainer in BASE_TRAINERS and base_checkpoint_id is None:
        out.append(f"trainer {recipe.trainer} starts from a base checkpoint and none was given (a round passes the "
                   "station's promoted checkpoint)")
    elif recipe.trainer not in BASE_TRAINERS and base_checkpoint_id is not None:
        out.append(f"trainer {recipe.trainer} trains from scratch: a base checkpoint would be ignored, so it is "
                   "refused")
    if base_checkpoint_id is not None and not is_id(base_checkpoint_id, "ck"):
        out.append(f"base checkpoint {base_checkpoint_id!r} is not a checkpoint id (ck_...)")
    if raw_dir is not None and not Path(raw_dir).is_dir():
        out.append(f"raw dir {raw_dir} is not a directory")
    w = wait_slack_s
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not (math.isfinite(w) and w >= 0):
        out.append(f"wait_slack_s must be a finite number >= 0, got {w!r}")
    return out


@dataclass(frozen=True)
class BaseCheckpoint:
    """The checkpoint an upper rung starts from (residual's base, distill's teacher), as verified for this run."""

    checkpoint: Any
    data: bytes  # the artifact bytes read once from the blob store; ``sha`` is of these
    sha: str
    episodes: tuple[str, ...]  # every episode it rests on: its revision's training episodes, and its bases', down
    provenance: tuple[str, ...]  # its data provenance, carried into the new checkpoint


def base_checkpoint(platform: Any, checkpoint_id: str, revision: Any) -> BaseCheckpoint:
    """Open ``checkpoint_id`` as a base for training on ``revision``: it opens and verifies (``open_checkpoint``:
    artifact sha256, norm stats), it is in the revision's workspace and for its task, and its artifact bytes are read
    once and hashed. Its training episodes and those of every checkpoint below it (``parent_id``) are listed, so
    their rights are read with the trained ones. Anything missing or unreadable is ``TrainingRefused``, named."""
    from rplat.data.revision import train_episode_ids
    from rplat.schema import Checkpoint, DatasetRevision

    meta = platform.meta
    try:
        op = open_checkpoint(meta, platform.blob, checkpoint_id)
    except CheckpointRefused as e:
        raise TrainingRefused([f"base checkpoint {checkpoint_id}: {r}" for r in e.reasons]) from None
    ck = op.checkpoint
    if ck.workspace_id != revision.workspace_id or ck.task_id != revision.task_id:
        raise TrainingRefused(f"base checkpoint {ck.id} is not for revision {revision.id}'s workspace and task")
    data = platform.blob.get(ck.artifact_key)
    sha = sha256_hex(data)
    if sha != ck.execution.extra.get("artifact_sha256"):
        raise TrainingRefused(f"base checkpoint {ck.id}: its artifact bytes are not the ones it records")
    episodes: list[str] = []
    cur, seen = ck, set()
    while cur is not None:
        if cur.id in seen:
            raise TrainingRefused(f"base checkpoint {ck.id}: its parents loop back to {cur.id}")
        seen.add(cur.id)
        if cur.dataset_revision_id is None:
            raise TrainingRefused(f"base checkpoint {ck.id}: {cur.id} names no dataset revision, so the data it "
                                  "rests on (and its rights) cannot be read")
        rev = meta.try_get(DatasetRevision, cur.dataset_revision_id)
        if rev is None:
            raise TrainingRefused(f"base checkpoint {ck.id}: {cur.id}'s revision {cur.dataset_revision_id} is not "
                                  "stored, so the rights of its data cannot be read")
        episodes += train_episode_ids(rev)
        if cur.parent_id is None:
            break
        nxt = meta.try_get(Checkpoint, cur.parent_id)
        if nxt is None:
            raise TrainingRefused(f"base checkpoint {ck.id}: its parent {cur.parent_id} is not stored")
        cur = nxt
    prov = ck.execution.extra.get("data_provenance")
    if not isinstance(prov, (list, tuple)) or not prov or not all(isinstance(p, str) and p for p in prov):
        raise TrainingRefused(f"base checkpoint {ck.id} records no data provenance to carry (got {prov!r})")
    return BaseCheckpoint(ck, data, sha, tuple(dict.fromkeys(episodes)), tuple(prov))


def train_checkpoint(platform: Any, *, revision_id: str, recipe: TrainRecipe, member_id: str, compute: Any = None,
                     index: Any = None, raw_dir: Path | None = None, wait_slack_s: float = 60.0,
                     base_checkpoint_id: str | None = None) -> TrainOutcome:
    """Train ``recipe`` on revision ``revision_id`` as a local job and store the checkpoint. See the module doc.
    Every argument is checked first (``argument_problems``): a bad one is ``TrainingRefused`` before any read.
    ``base_checkpoint_id`` is the checkpoint a ``BASE_TRAINERS`` method starts from (``base_checkpoint``); the new
    checkpoint names it as its parent and carries its data provenance."""
    import time

    bad = argument_problems(revision_id=revision_id, recipe=recipe, member_id=member_id, raw_dir=raw_dir,
                            wait_slack_s=wait_slack_s, base_checkpoint_id=base_checkpoint_id)
    if bad:
        raise TrainingRefused(bad)

    from rplat import slots
    from rplat.data.index import Index
    from rplat.data.loader import audit_view
    from rplat.data.revision import Datasets, RevisionRefused
    from rplat.data.stats import StaleStats, stats_for, verify_stats
    from rplat.schema import Checkpoint, DatasetRevision, TrainingJob, new_id
    from rplat.slots import JobSpec

    t_start = time.perf_counter()
    meta, blob = platform.meta, platform.blob
    ds = Datasets.from_platform(platform, index=index or Index(platform.home / "index"), raw_dir=raw_dir)
    try:
        rev = meta.get(DatasetRevision, revision_id)
    except KeyError:
        raise TrainingRefused(f"no dataset revision {revision_id}") from None
    ns = stats_for(ds, rev)
    if ns is None:
        raise TrainingRefused(f"revision {rev.id} has no norm stats: build it with a stats step")
    try:
        stats_art = verify_stats(ds, ns, rev)
    except StaleStats as e:
        raise TrainingRefused(f"norm stats {ns.id} are not fresh for revision {rev.id}: {e}") from None
    rep = audit_view(ds, rev, stats=ns)
    if not rep.ok:
        raise TrainingRefused("the loader audit did not pass: " + "; ".join(
            f"{f.check}: {f.message}" + (f" [{f.episode_id}]" if f.episode_id else "") for f in rep.findings[:5]))
    base = base_checkpoint(platform, base_checkpoint_id, rev) if base_checkpoint_id is not None else None
    job_code = trainer_module(recipe.trainer).JOB_CODE

    job_id = new_id("job")
    stage = platform.workdir("training", job_id)
    data_dir, out_dir = stage / "data", stage / "out"
    job = None
    committed = None  # the checkpoint, once its record is stored: from then on the job made it
    try:
        try:
            exported = export_view(ds, rev, ns, stats_art, data_dir, base.episodes if base is not None else (),
                                   labeled=recipe.trainer != TRAINER)  # bc reads the v1 dataset, as on main
        except RevisionRefused as e:
            raise TrainingRefused(str(e)) from None
        job = meta.put(TrainingJob(id=job_id, workspace_id=rev.workspace_id, task_id=rev.task_id,
                                   trainer=recipe.trainer, compute=COMPUTE, recipe=recipe.to_dict(),
                                   dataset_revision_id=rev.id, status="running", requested_by=member_id,
                                   base_checkpoint_id=base.checkpoint.id if base is not None else None,
                                   log=f"training {exported.frames} frames of {len(exported.episodes)} episodes"))
        rfile = stage / "recipe.json"
        rfile.write_text(canonical(recipe.trainer_recipe()))
        base_args: tuple[str, ...] = ()
        if base is not None:
            bfile = stage / "base" / f"model{ARTIFACT_SUFFIX}"
            bfile.parent.mkdir()
            bfile.write_bytes(base.data)
            base_args = ("--base", str(bfile))
        compute = compute or slots.create("compute", COMPUTE, root=platform.workdir("jobs"))
        spec = JobSpec(name=f"train {recipe.name} on {rev.id}", max_cost_usd=0.0, max_seconds=recipe.max_seconds,
                       command=(sys.executable, "-c", job_code, "--recipe", str(rfile),
                                "--data", str(data_dir), "--out", str(out_dir), *base_args),
                       env=dict(THREAD_ENV), workdir=str(stage))
        # the export's bytes are final: the decision to train rests on rights read now, right before the job starts
        problems = _rights_again(ds, exported.rights_episodes, exported.rights, "before the job was submitted")
        if problems:
            raise TrainingRefused(problems)
        cid = compute.submit(spec)
        try:
            st = compute.wait(cid, timeout=recipe.max_seconds + wait_slack_s)
        except BaseException:
            compute.cancel(cid)  # interrupted or the cap did not hold: stop it, nothing it wrote is used
            raise
        logs = compute.logs(cid)
        tail = " | ".join(logs.strip().splitlines()[-5:])
        if st.state != "succeeded":
            raise TrainingFailed(f"training job {cid} {st.state}: {st.detail}" + (f"; log: {tail}" if tail else ""),
                                 job_id)
        art = out_dir / "model.bcmlp"
        if not art.is_file():
            raise TrainingFailed(f"training job {cid} exited 0 but wrote no artifact ({st.detail})", job_id)
        data = art.read_bytes()
        sha = sha256_hex(data)
        policy = slots.create("policy", POLICY)
        try:
            policy.load_bytes(data)
        except ValueError as e:
            raise TrainingFailed(f"training job {cid} wrote an artifact that does not load: {e}", job_id) from None
        h = policy.header
        want = {"arm": exported.info["arm"], "joints": exported.info["joints"], "horizon": recipe.horizon,
                "stats_id": ns.id, "stats_digest": ns.digest, "revision_digest": rev.digest,
                "rate_hz": float(exported.info["rate_hz"]), "seed": recipe.train["seed"],
                "trainer": recipe.trainer, "base_artifact_sha256": base.sha if base is not None else None}
        got = {"arm": h["arm"], "joints": h["joints"], "horizon": h["horizon"], "stats_id": h["norm"]["stats_id"],
               "stats_digest": h["norm"]["stats_digest"], "revision_digest": h["meta"].get("revision_digest"),
               "rate_hz": h["meta"].get("rate_hz"), "seed": h["meta"].get("seed"), "trainer": h["meta"].get("trainer"),
               "base_artifact_sha256": h["meta"].get("base_artifact_sha256")}
        if got != want:
            bad = sorted(k for k in want if want[k] != got[k])
            raise TrainingFailed(f"training job {cid} wrote an artifact that does not match what was asked: {bad}",
                                 job_id)
        result = json.loads((out_dir / "result.json").read_text())
        metrics = {k: float(v) for k, v in result["metrics"].items()}
        ex = _execution(policy, recipe, exported, sha, rev, ns, base)
        ck_id = checkpoint_id_for(rev.workspace_id, rev.task_id, rev.id, ex)
        key = artifact_key(rev.workspace_id, sha)
        # a restriction (or any rights write) that landed while the job ran: the job fails, and no artifact is
        # committed. Read without a lock, to name it early; ``_record_checkpoint`` makes the check that decides,
        # under the locks, and commits the artifact there, right before the record
        problems = _rights_again(ds, exported.rights_episodes, exported.rights, "after the job finished")
        if problems:
            raise TrainingFailed(f"training job {cid}: " + "; ".join(problems), job_id)
        ck = Checkpoint(id=ck_id, workspace_id=rev.workspace_id, task_id=rev.task_id, policy_adapter=POLICY,
                        execution=ex, dataset_revision_id=rev.id, training_job_id=job_id, artifact_key=key,
                        parent_id=base.checkpoint.id if base is not None else None,
                        metrics={f"train/{k}": v for k, v in metrics.items()})
        try:
            existing = _record_checkpoint(ds, ck, exported, cid, job_id, blob=blob, data=data, sha=sha)
        except ValueError:
            existing = meta.try_get(Checkpoint, ck_id)  # made by a twin job at the same moment
            if existing is None:
                raise
        reused = existing is not None
        if reused:
            ck = existing
            if ck.execution != ex or ck.dataset_revision_id != rev.id or ck.artifact_key != key:
                raise TrainingFailed(f"checkpoint {ck_id} exists with other settings or another artifact", job_id)
        committed = ck
        if not blob.exists(key) or sha256_hex(blob.get(key)) != sha:
            # nothing in training deletes a committed blob; if it is gone or changed anyway, put the bytes back
            blob.put(key, data)
            if sha256_hex(blob.get(key)) != sha:
                raise TrainingFailed(f"blob {key} does not read back as written", job_id)
        job = _record_success(meta, job_id, ck.id, f"{st.detail}; {result.get('log', '')}"[:4000])
        return TrainOutcome(checkpoint=ck, job=job, artifact_sha256=sha, metrics=metrics,
                            seconds=time.perf_counter() - t_start, frames=exported.frames,
                            episodes=len(exported.episodes), reused=reused, log=logs)
    except BaseException as e:
        # no blob is deleted here: the job's own staging directory is removed below, and a committed artifact may
        # be held by a twin job's checkpoint (see the module doc)
        if isinstance(e, TrainingFailed) and e.job_id is None:
            e.job_id = job_id if job is not None else None
        if job is not None:
            try:
                if committed is not None:  # the checkpoint exists and opens: say so, never "no output"
                    meta.update(TrainingJob, job_id, status="failed", output_checkpoint_id=committed.id,
                                log=f"checkpoint {committed.id} was stored, then recording the job's success "
                                    f"failed: {type(e).__name__}: {e}"[:4000])
                else:
                    meta.update(TrainingJob, job_id, status="failed", log=f"{type(e).__name__}: {e}"[:4000])
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---------------------------------------------------------------- cleanup of unreferenced artifacts


@dataclass
class ArtifactCleanup:
    """What one ``collect_artifacts`` run found and did. ``refused`` names why it looked at nothing and deleted
    nothing; ``failed`` names a delete that raised (the run stopped there). ``stale_temp`` are partial-write files a
    killed ``put`` left, ``temp_deleted`` those removed."""

    applied: bool
    deletable: list[str] = field(default_factory=list)  # unreferenced: deleted when applied
    deleted: list[str] = field(default_factory=list)
    kept: dict[str, str] = field(default_factory=dict)  # key -> why it stays
    refused: str | None = None
    failed: dict[str, str] = field(default_factory=dict)
    stale_temp: list[str] = field(default_factory=list)  # relative to the blob directory
    temp_deleted: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"applied": self.applied, "refused": self.refused, "deletable": self.deletable,
                "deleted": self.deleted, "kept": self.kept, "failed": self.failed, "stale_temp": self.stale_temp,
                "temp_deleted": self.temp_deleted}


class UnknownRecordKind(ValueError):
    """A stored record of a kind this build does not know: what it names cannot be read, so nothing is deleted."""


def _strings(v: Any) -> Iterator[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, Mapping):
        for k, x in v.items():
            yield from _strings(k)
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)


def _digest(key: str) -> str:
    """The sha256 in an artifact key (``checkpoints/<workspace>/<sha256>.bcmlp``), lower case."""
    return key.rsplit("/", 1)[-1][:-len(ARTIFACT_SUFFIX)].lower()


def artifact_references(rows: Any, digests: set[str]) -> dict[str, str]:
    """Of ``digests`` (artifact sha256s, lower case), each one some stored record names -> the first record that
    names it (record kinds in ``ALL_RECORDS`` order). ``rows`` are ``(kind, id, body)``, every row of the meta
    store. A record names a digest when it appears anywhere in it, in any letter case: in any field at any depth,
    inside free text, in a key spelled with other case or other path parts. Raises ``UnknownRecordKind`` for a kind
    this build does not know and ``ValueError`` for a record that does not read: the caller must not go on as if
    it named nothing."""
    from rplat.schema import ALL_RECORDS

    order = {c.record_kind(): (i, c) for i, c in enumerate(ALL_RECORDS)}
    known = []
    for kind, id_, body in rows:
        if kind not in order:
            raise UnknownRecordKind(f"record {kind} {id_} is of a kind this build does not know: what it names "
                                    "cannot be read")
        known.append((order[kind][0], kind, id_, body))
    refs: dict[str, str] = {}
    for _, kind, id_, body in sorted(known):
        try:
            order[kind][1].model_validate_json(body)
            text = "\n".join([body, *_strings(json.loads(body))]).lower()
        except ValueError as e:
            raise ValueError(f"record {kind} {id_} does not read ({type(e).__name__}: {e})") from None
        for d in digests - refs.keys():
            if d in text:
                refs[d] = f"{kind} {id_}"
    return refs


@contextlib.contextmanager
def _outbox_holds(home: Path | None) -> Iterator[list[tuple[str, str]]]:
    """Holds the station's sync lock (``BufferBusy`` at once while a sync runs) and yields every blob key its outbox
    has not synced, with why. A station's sync sends every blob of its store, unreferenced ones included: one it has
    queued and not sent stays, or the sync would wait on it for ever. No outbox (not a syncing station): nothing
    held, nothing yielded."""
    from rplat.station.buffer import BLOB, SYNCED, Outbox, outbox_path

    if home is None or not outbox_path(home).exists():
        yield []
        return
    box = Outbox(outbox_path(home))
    try:
        with box.lock():
            holds: list[tuple[str, str]] = []
            for server in box.servers():
                for row in box.rows(server):
                    if row.item.kind == BLOB and row.state != SYNCED:
                        holds.append((row.item.ref, f"queued for sync to {server} ({row.state})"))
            yield holds
    finally:
        box.close()


def _pid_alive(pid: int) -> bool:
    """False only when no process has this pid. Anything else (alive, another user's, a number no pid can be, an
    error) is True: the file it names is kept."""
    if not 0 < pid < 2**31:
        return True  # not a pid ``put`` could have written: not known to be gone
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError, ValueError):  # alive and another user's, or cannot be told
        return True
    return True


def _stale_temp(root: Path, now: float, min_age_s: float) -> list[Path]:
    """Partial-write files under the blob directory (``.rplat-tmp``) whose ``put`` is surely over: the process in the
    file's name is gone and it was last written at least ``min_age_s`` ago. Anything else (a live or unreadable pid,
    an unreadable age, a link) stays."""
    out = []
    for p in root.rglob("*.rplat-tmp"):
        m = _TEMP_RE.search(p.name)
        if m is None or not p.name.endswith(m.group(0)):
            continue
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode) or _pid_alive(int(m.group(1))):
            continue
        age = now - st.st_mtime
        if math.isfinite(age) and age >= min_age_s:
            out.append(p)
    return sorted(out)


def collect_artifacts(platform: Any, *, apply: bool = False, min_age_s: float = GC_MIN_AGE_S,
                      now: float | None = None, lock_timeout_s: float = GC_LOCK_TIMEOUT_S) -> ArtifactCleanup:
    """Find, and with ``apply`` delete, checkpoint artifacts nothing references. See the module doc (6).

    The list, the reference reads and the deletes are one step under every lock a writer that could name an
    artifact takes: the station's sync lock, the blob directory's users (no home joins meanwhile), the artifact lock
    (training, from an artifact's commit to its record) and a hold on every writer of the meta store (no record is
    committed meanwhile). Each is taken within ``lock_timeout_s`` or the run refuses. Anything that cannot be told
    keeps the key, and anything that cannot be read refuses the whole run (``refused``), deleting nothing."""
    out = ArtifactCleanup(applied=bool(apply))
    for name, v in (("min_age_s", min_age_s), ("lock_timeout_s", lock_timeout_s)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v >= 0):
            out.refused = f"{name} must be a finite number >= 0, got {v!r}"
            return out
    meta, blob = platform.meta, platform.blob
    raw = getattr(blob, "_inner", blob)
    if getattr(raw, "REMOTE", False):
        out.refused = (f"blob store {type(raw).__name__} is shared: training and station syncs on other hosts write "
                       "artifacts into it without this host's lock, so whether one is about to be referenced "
                       "cannot be told here")
        return out
    if not blob.has("local_path"):
        out.refused = (f"blob store {type(raw).__name__} has no local path: there is no artifact lock to hold and "
                       "no age to read")
        return out
    users_of = getattr(raw, "users", None)
    me = getattr(meta, "store_key", None)
    hold = getattr(meta, "hold_writes", None)
    if users_of is None:
        out.refused = (f"blob store {type(raw).__name__} does not record which homes use it: records of another "
                       "home may name its artifacts")
        return out
    if not isinstance(me, str) or not me or hold is None:
        out.refused = (f"meta store {type(meta).__name__} cannot name itself or hold its writers off: a record could "
                       "be committed between the read and a delete")
        return out
    root = Path(blob.path(ARTIFACT_PREFIX)).parent
    stage = "this station's sync outbox cannot be read"
    try:
        with _outbox_holds(getattr(platform, "home", None)) as holds:
            stage = f"the list of homes that use the blob directory {root} cannot be read"
            with users_of(lock_timeout_s) as users:
                if users.unknown:
                    out.refused = (f"the homes that use the blob directory {root} are not known ({users.unknown}): "
                                   "another home's records may name an artifact there")
                    return out
                if users.stores - {me}:
                    out.refused = (f"the blob directory {root} is also used by {sorted(users.stores - {me})}: their "
                                   "records are not read here and may name an artifact there")
                    return out
                if me not in users.stores:
                    out.refused = (f"this home's meta store {me} is not recorded as a user of the blob directory "
                                   f"{root}: who uses it is not known")
                    return out
                stage = "the artifact lock cannot be taken"
                with artifact_lock(blob, timeout_s=lock_timeout_s) as held:
                    if not held:  # never: has("local_path") was checked above. Fail closed anyway
                        out.refused = "the artifact lock could not be taken"
                        return out
                    t = time.time() if now is None else now
                    try:
                        # listed before the hold: an artifact committed after this is not looked at (so not
                        # deleted); a record committed before the hold is read under it
                        keys = raw.list(ARTIFACT_PREFIX + "/")
                    except Exception as e:  # noqa: BLE001
                        out.refused = f"the artifacts cannot be listed ({type(e).__name__}: {e})"
                        return out
                    stage = "the meta store's writers cannot be held off"
                    try:
                        with hold(lock_timeout_s) as rows:
                            _collect_held(out, raw, keys, rows, holds, apply=apply, min_age_s=min_age_s, now=t)
                    finally:
                        # the storage cap's ledger lives in the meta store, so its release waits for the hold
                        release = getattr(blob, "release_deleted", None)
                        for key in out.deleted if release is not None else ():
                            release(key)
                    if out.refused is None and not out.failed:
                        try:
                            _sweep_temp(out, root, apply=apply, min_age_s=min_age_s, now=t)
                        except Exception as e:  # noqa: BLE001  (after the artifact deletes: never "refused")
                            out.failed["partial-write files"] = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001  (BufferBusy: a sync runs now; a lock not free in time)
        if out.deleted or out.failed or out.temp_deleted:
            raise
        out.refused = f"{stage} ({type(e).__name__}: {e})"
    return out


def _collect_held(out: ArtifactCleanup, blob: Any, keys: list[str], rows: Any, holds: list[tuple[str, str]], *,
                  apply: bool, min_age_s: float, now: float) -> None:
    """The cleanup's work on ``keys``, run while ``collect_artifacts`` holds every lock, the meta store's writers
    included. ``blob`` is the store itself, not the storage cap's wrapper: the wrapper's ledger writes to the meta
    store, which is held here."""
    try:
        named = [k for k in keys if ARTIFACT_KEY_RE.fullmatch(k) is not None]
        refs = artifact_references(rows(), {_digest(k) for k in named})
    except Exception as e:  # noqa: BLE001
        out.refused = f"the artifacts or the records that name them cannot be read ({type(e).__name__}: {e})"
        return
    for key in keys:
        d = _digest(key)
        held = [why for ref, why in holds if d in ref.lower()]
        if ARTIFACT_KEY_RE.fullmatch(key) is None:
            out.kept[key] = "not named like a checkpoint artifact (checkpoints/<workspace>/<sha256>.bcmlp)"
        elif d in refs:
            out.kept[key] = f"referenced by {refs[d]}"
        elif held:
            out.kept[key] = held[0]
        else:
            try:
                age = now - os.stat(blob.path(key)).st_mtime
            except (OSError, ValueError) as e:
                out.kept[key] = f"its age cannot be read ({type(e).__name__}: {e})"
                continue
            if not (math.isfinite(age) and age >= min_age_s):
                out.kept[key] = f"written {age:.0f} s ago, under the {min_age_s:g} s minimum age"
            else:
                out.deletable.append(key)
    if not apply:
        return
    for key in out.deletable:
        try:
            blob.delete(key)
        except Exception as e:  # noqa: BLE001
            out.failed[key] = f"{type(e).__name__}: {e}"
            return
        out.deleted.append(key)


def _sweep_temp(out: ArtifactCleanup, root: Path, *, apply: bool, min_age_s: float, now: float) -> None:
    """Partial-write files a killed ``put`` left (``_stale_temp``): listed, and removed when applied. No record names
    one, so the meta store is not held for this."""
    out.stale_temp = [p.relative_to(root).as_posix() for p in _stale_temp(root, now, min_age_s)]
    if not apply:
        return
    for rel in out.stale_temp:
        try:
            (root / rel).unlink(missing_ok=True)
        except OSError as e:
            out.failed[rel] = f"{type(e).__name__}: {e}"
            return
        out.temp_deleted.append(rel)


# ---------------------------------------------------------------- loading and starting


@dataclass
class Opened:
    checkpoint: Any
    policy: Any
    stats: Any
    problems: list[str] = field(default_factory=list)


def is_trained(ck: Any, policy: Any = None) -> bool:
    """A checkpoint that holds learned weights: it names an artifact, a revision, a training job or norm stats, or
    the policy given reports a loaded artifact. Such a checkpoint needs every start check, latency included. Any
    one of these marks it: a configured policy (scripted, test policies) has none of them."""
    ex = ck.execution
    return any(x is not None for x in (ck.artifact_key, ck.dataset_revision_id, ck.training_job_id,
                                       ex.norm_stats_id, ex.extra.get("artifact_sha256"),
                                       getattr(policy, "artifact_sha256", None)))


def open_checkpoint(meta: Any, blob: Any, checkpoint_id: str) -> Opened:
    """Load a trained checkpoint's policy, verified: artifact bytes, artifact against record, every execution
    setting against the checkpoint's content-addressed id (an edited setting never starts), norm stats (the record
    against its hashed artifact, the artifact against the checkpoint)."""
    from rplat import slots
    from rplat.schema import Checkpoint, NormStats

    try:
        ck = meta.get(Checkpoint, checkpoint_id)
    except KeyError:
        raise CheckpointRefused([f"no checkpoint {checkpoint_id}"]) from None
    ex = ck.execution
    extra = ex.extra
    if ck.policy_adapter != POLICY:
        raise CheckpointRefused([f"checkpoint {ck.id} is for policy {ck.policy_adapter}: only {POLICY} "
                                 "checkpoints have an artifact loader today"])
    sha = extra.get("artifact_sha256")
    missing = [k for k in ("artifact_sha256", "rate_hz", "arm", "joints", "joint_order", "command_space",
                           "revision_digest", "norm_stats_digest", "seed", "recipe_sha256") if extra.get(k) is None]
    if ck.artifact_key is None:
        missing.append("artifact_key")
    if ck.dataset_revision_id is None:
        missing.append("dataset_revision_id")
    if ex.norm_stats_id is None:
        missing.append("norm_stats_id")
    if missing:
        raise CheckpointRefused([f"checkpoint {ck.id} does not state {missing}: it does not start"])
    try:
        data = blob.get(ck.artifact_key)
    except (KeyError, FileNotFoundError):
        raise CheckpointRefused([f"checkpoint {ck.id}: artifact {ck.artifact_key} is missing"]) from None
    if sha256_hex(data) != sha:
        raise CheckpointRefused([f"checkpoint {ck.id}: the artifact bytes do not have the recorded sha256 {sha[:12]}"])
    policy = slots.create("policy", POLICY)
    try:
        policy.load_bytes(data)
    except ValueError as e:
        raise CheckpointRefused([f"checkpoint {ck.id}: the artifact does not load: {e}"]) from None
    h = policy.header
    problems = []
    if ck.dataset_revision_id is not None and checkpoint_id_for(ck.workspace_id, ck.task_id, ck.dataset_revision_id,
                                                                ex) != ck.id:
        problems.append("its execution settings are not the ones it was recorded with (its id is derived from "
                        "every one of them, steps per call and horizon included): a changed setting never starts")
    if policy.action_spec().sha256() != ex.action_spec_sha256:
        problems.append("the artifact's action spec differs from the checkpoint's")
    if tuple(policy.observation_spec()) != tuple(ex.observation_spec):
        problems.append("the artifact's observation spec differs from the checkpoint's")
    if h["horizon"] != ex.horizon:
        problems.append(f"the artifact's horizon {h['horizon']} is not the checkpoint's {ex.horizon}")
    if not math.isclose(float(h["dt"]), ex.dt, rel_tol=1e-12):
        problems.append(f"the artifact's dt {h['dt']} is not the checkpoint's {ex.dt}")
    if h["arm"] != extra["arm"] or list(h["joints"]) != list(extra["joints"]):
        problems.append("the artifact's arm or joints differ from the checkpoint's")
    m = h["meta"]
    if m.get("revision_digest") != extra["revision_digest"] or m.get("seed") != extra["seed"]:
        problems.append("the artifact was trained on another revision state or seed than the checkpoint records")
    if h["norm"]["stats_id"] != ex.norm_stats_id or h["norm"]["stats_digest"] != extra["norm_stats_digest"]:
        problems.append("the artifact was trained with other norm stats than the checkpoint records")
    ns = meta.try_get(NormStats, ex.norm_stats_id)
    if ns is None:
        problems.append(f"norm stats {ex.norm_stats_id} are missing")
    else:
        if ns.workspace_id != ck.workspace_id or ns.dataset_revision_id != ck.dataset_revision_id:
            problems.append(f"norm stats {ns.id} belong to another workspace or revision")
        if ns.digest != extra["norm_stats_digest"]:
            problems.append(f"norm stats {ns.id} do not have the digest the checkpoint was trained with")
        try:
            art = _stats_artifact(blob, ns)
            stated = {"episode_ids": list(ns.episode_ids), "names": list(ns.names),
                      "revision_id": ns.dataset_revision_id}
            hashed = {k: art.get(k) for k in stated}
            changed = sorted(k for k in stated if stated[k] != hashed[k])
            if changed:
                problems.append(f"norm stats {ns.id}: the record's {changed} differ from its hashed artifact (the "
                                "record was changed after the stats were computed)")
            want = norm_from_stats(art, h["arm"], h["joints"])
            have = {k: list(h["norm"][k]) for k in want}
            if have != want:
                problems.append(f"the artifact's normalization is not the numbers of norm stats {ns.id}")
        except (ValueError, json.JSONDecodeError) as e:
            problems.append(str(e))
    if problems:
        raise CheckpointRefused([f"checkpoint {ck.id}: {p}" for p in problems])
    return Opened(ck, policy, ns)


def station_problems(ck: Any, *, equipment: Any, rate_hz: float, steps_per_call: int,
                     command_space: str | None = None) -> list[str]:
    """Where the station's execution settings differ from the checkpoint's, each named."""
    ex, extra = ck.execution, ck.execution.extra
    out = []
    if isinstance(rate_hz, bool) or not isinstance(rate_hz, (int, float)) or not (math.isfinite(rate_hz) and rate_hz > 0):
        return [f"control rate {rate_hz!r} is not a number > 0"]
    if extra.get("rate_hz") is None or not math.isclose(float(extra["rate_hz"]), float(rate_hz), rel_tol=1e-9):
        out.append(f"control rate: the checkpoint runs at {extra.get('rate_hz')} Hz, the station at {rate_hz:g} Hz")
    if not math.isclose(ex.dt * float(rate_hz), 1.0, rel_tol=1e-9):
        out.append(f"control period: the checkpoint's dt is {ex.dt:.6g} s, the station's period {1 / rate_hz:.6g} s")
    if steps_per_call != ex.steps_per_call:
        out.append(f"chunk execution: the checkpoint runs {ex.steps_per_call} steps per call, the station is set to "
                   f"{steps_per_call}")
    arms = {a.role: a for a in equipment.arms}
    arm = extra.get("arm")
    if arm not in arms:
        out.append(f"arm: the checkpoint drives {arm!r}, the station has {sorted(arms)}")
    else:
        names = [j.name for j in arms[arm].joints]
        if names != list(extra.get("joints") or []):
            out.append(f"joints: the checkpoint's {extra.get('joints')} are not the station's {names}")
        if extra.get("command_space") not in tuple(arms[arm].command_spaces):
            out.append(f"action space: the checkpoint commands {extra.get('command_space')}, arm {arm} takes "
                       f"{list(arms[arm].command_spaces)}")
    if command_space is not None and extra.get("command_space") != command_space:
        out.append(f"action space: the checkpoint commands {extra.get('command_space')}, the station's snapshot "
                   f"{command_space}")
    if list(extra.get("joint_order") or []) != list(equipment.joint_order):
        out.append(f"joint order: the checkpoint's {extra.get('joint_order')} is not the station's "
                   f"{list(equipment.joint_order)}")
    return out


def start_problems(ck: Any, policy: Any, *, equipment: Any, rate_hz: float, steps_per_call: int,
                   host: str | None = None) -> list[str]:
    """The control loop's start check for a trained checkpoint (``is_trained``): the policy holds the
    checkpoint's artifact, the station's settings match, and a latency result exists for this host. A configured
    policy (no artifact, no revision) has nothing here to check and returns no problem."""
    from rplat.improve.latency import latency_problem

    if not is_trained(ck, policy):
        return []
    out = []
    sha = ck.execution.extra.get("artifact_sha256")
    if sha is None or getattr(policy, "artifact_sha256", None) != sha:
        out.append(f"the policy does not hold checkpoint {ck.id}'s artifact ({str(sha)[:12]}): load it with "
                   "open_checkpoint")
    out += station_problems(ck, equipment=equipment, rate_hz=rate_hz, steps_per_call=steps_per_call)
    why = latency_problem(ck, rate_hz=rate_hz, host=host)
    if why:
        out.append(why)
    return out


def open_for_station(meta: Any, blob: Any, checkpoint_id: str, *, equipment: Any, snapshot: Any,
                     workspace_id: str, host: str | None = None) -> Opened:
    """``open_checkpoint`` plus every start check against this station's snapshot (rate, arm, command space,
    joint order, steps per call) and this host's latency result. Refused with every reason named."""
    op = open_checkpoint(meta, blob, checkpoint_id)
    ck = op.checkpoint
    if ck.workspace_id != workspace_id:
        raise CheckpointRefused([f"checkpoint {ck.id} is in another workspace"])
    binding = [d for d in snapshot.devices if d.kind == "arm" and d.role == ck.execution.extra.get("arm")]
    space = binding[0].command_space if binding else None
    problems = station_problems(ck, equipment=equipment, rate_hz=float(snapshot.control_hz),
                                steps_per_call=ck.execution.steps_per_call, command_space=space)
    if binding == []:
        problems.append(f"the station's snapshot has no arm {ck.execution.extra.get('arm')!r}")
    problems += [p for p in start_problems(ck, op.policy, equipment=equipment, rate_hz=float(snapshot.control_hz),
                                           steps_per_call=ck.execution.steps_per_call, host=host)
                 if p not in problems]
    if problems:
        raise CheckpointRefused([f"checkpoint {ck.id}: {p}" for p in problems])
    return op
