"""Canonical records. Every other module reads and writes these.

Ids are short random strings with a type prefix (``st_``, ``ep_``...). Records are
immutable once written except where a field is documented as mutable (status fields).
"""
from __future__ import annotations

import secrets
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def now() -> datetime:
    return datetime.now(timezone.utc)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    created_at: datetime = Field(default_factory=now)

    KIND: str = "record"  # overridden; used by the store as table name

    @classmethod
    def record_kind(cls) -> str:
        return cls.model_fields["KIND"].default


# ---------------------------------------------------------------- fleet

class Site(Record):
    KIND: Literal["site"] = "site"
    name: str
    timezone: str = "UTC"
    notes: str = ""


class DeviceBinding(BaseModel):
    """A device bound by a stable id, never an OS index (lesson 1)."""
    model_config = ConfigDict(extra="forbid")
    role: str                      # "follower", "leader", "cam_top", "cam_wrist", "plc"
    kind: Literal["arm", "camera", "gripper", "sensor", "line_io"]
    adapter: str                   # registry name, e.g. "so101", "sim", "opencv_cam"
    serial: str                    # unique hardware id
    params: dict[str, Any] = {}
    reference_image: str | None = None  # blob key, camera only


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str
    values: dict[str, Any]
    digest: str                    # hash of values; changes are detected (lesson 2)


class StationSnapshot(Record):
    """Versioned, frozen description of a station's hardware and calibration."""
    KIND: Literal["station_snapshot"] = "station_snapshot"
    station_id: str
    site_id: str | None = None
    version: int
    devices: list[DeviceBinding]
    calibrations: list[Calibration] = []
    safety_profile: dict[str, Any] = {}   # see rplat.safety.SafetyLimits
    control_hz: float = 30.0
    digest: str = ""


class Station(Record):
    KIND: Literal["station"] = "station"
    name: str
    site_id: str | None = None
    current_snapshot_id: str | None = None   # mutable
    live_checkpoint_id: str | None = None    # mutable
    status: Literal["setup", "improving", "operating", "paused"] = "setup"  # mutable
    template_id: str | None = None


# ---------------------------------------------------------------- task

class InitialCondition(BaseModel):
    """Where everything starts. Logged per episode, reproducible in a twin."""
    model_config = ConfigDict(extra="forbid")
    objects: dict[str, list[float]] = {}   # name -> pose [x,y,z,qw,qx,qy,qz] or [x,y,z]
    sku: str | None = None
    lighting: str | None = None
    arm_start: list[float] | None = None
    seed: int | None = None
    tags: list[str] = []


class Task(Record):
    KIND: Literal["task"] = "task"
    station_id: str
    name: str
    instruction: str
    success_criteria: str
    variations: list[str] = []      # e.g. SKUs, positions
    eval_set: list[InitialCondition] = []   # frozen; the fence forbids agents editing it
    takt_s: float | None = None


# ---------------------------------------------------------------- data

class FrameSource(str, Enum):
    AUTO = "auto"
    PAUSE = "pause"
    HUMAN = "human"
    CORRECTOR = "corrector"


class Session(Record):
    """One continuous recording run at one station under one snapshot."""
    KIND: Literal["session"] = "session"
    station_id: str
    snapshot_id: str
    task_id: str | None = None
    checkpoint_id: str | None = None
    mode: Literal["teleop", "autonomous", "dagger", "watch", "trial", "sim"] = "teleop"
    operator: str | None = None
    raw_log_key: str | None = None       # MCAP blob key
    ended_at: datetime | None = None     # mutable


class Episode(Record):
    """One attempt at the task inside a session."""
    KIND: Literal["episode"] = "episode"
    session_id: str
    station_id: str
    task_id: str | None = None
    index: int
    num_frames: int = 0
    fps: float = 30.0
    outcome: Literal["success", "failure", "aborted", "unknown"] = "unknown"  # mutable
    failure_label: str | None = None    # mutable
    cycle_time_s: float | None = None
    initial_condition: InitialCondition = Field(default_factory=InitialCondition)
    variation_tags: list[str] = []
    interventions: int = 0
    human_frames: int = 0
    source: Literal["real", "sim", "generated"] = "real"
    status: Literal["pending", "valid", "quarantined", "invalid", "test_only", "review"] = "pending"  # mutable
    quarantine_reasons: list[str] = []   # mutable
    data_key: str | None = None          # blob key of episode arrays (npz)


class DatasetRevision(Record):
    KIND: Literal["dataset_revision"] = "dataset_revision"
    task_id: str
    name: str
    parent_id: str | None = None
    episode_ids: list[str]
    mix: dict[str, float] = {}           # source -> weight, e.g. {"real":0.5,"sim":0.5}
    split: dict[str, list[str]] = {}     # "train"/"val" -> episode ids
    digest: str = ""


# ---------------------------------------------------------------- models

class Checkpoint(Record):
    KIND: Literal["checkpoint"] = "checkpoint"
    task_id: str
    policy_adapter: str                  # registry name
    parent_id: str | None = None
    dataset_revision_id: str | None = None
    recipe: dict[str, Any] = {}
    artifact_key: str | None = None      # blob key
    training_job_id: str | None = None
    metrics: dict[str, float] = {}


class TrainingJob(Record):
    KIND: Literal["training_job"] = "training_job"
    task_id: str
    trainer: str
    recipe: dict[str, Any]
    dataset_revision_id: str
    base_checkpoint_id: str | None = None
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"] = "queued"  # mutable
    cost_estimate_usd: float | None = None
    cost_actual_usd: float | None = None  # mutable
    output_checkpoint_id: str | None = None  # mutable
    log: str = ""                         # mutable
    requested_by: str = "human"           # "human" | "agent:<id>"


# ---------------------------------------------------------------- eval

class TrialSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int
    checkpoint_id: str
    initial_condition: InitialCondition
    pair: int                              # trials in a pair share the initial condition


class TrialPlan(Record):
    KIND: Literal["trial_plan"] = "trial_plan"
    task_id: str
    station_id: str
    snapshot_id: str
    checkpoint_ids: list[str]
    trials: list[TrialSpec]
    frozen: bool = True
    sequential: bool = True                # SPRT-style early stop allowed
    alpha: float = 0.05
    min_effect: float = 0.1


class TrialResult(Record):
    KIND: Literal["trial_result"] = "trial_result"
    plan_id: str
    trial_index: int
    checkpoint_id: str
    episode_id: str | None = None
    success: bool
    cycle_time_s: float | None = None
    interventions: int = 0


class Comparison(Record):
    KIND: Literal["comparison"] = "comparison"
    plan_id: str
    baseline_id: str
    candidate_id: str
    n_baseline: int
    n_candidate: int
    p_baseline: float
    p_candidate: float
    ci_diff: tuple[float, float]
    p_value: float
    decision: Literal["candidate_better", "no_difference", "candidate_worse", "continue"]
    snapshot_digest_ok: bool = True


class Promotion(Record):
    KIND: Literal["promotion"] = "promotion"
    station_id: str
    checkpoint_id: str
    previous_checkpoint_id: str | None = None
    comparison_id: str | None = None
    approved_by: str
    action: Literal["promote", "rollback"] = "promote"


# ---------------------------------------------------------------- improve

class Round(Record):
    """One improvement round: steps then a decision with three exits."""
    KIND: Literal["round"] = "round"
    task_id: str
    station_id: str
    index: int
    rung: str                               # ladder rung name
    state: str = "collect"                  # mutable; see rplat.improve.advisor
    decision: Literal["continue", "climb", "stop", "pause"] | None = None  # mutable
    decision_reason: str = ""               # mutable
    dataset_revision_id: str | None = None  # mutable
    checkpoint_id: str | None = None        # mutable
    comparison_id: str | None = None        # mutable


class Experiment(Record):
    KIND: Literal["experiment"] = "experiment"
    task_id: str
    proposed_by: str                        # "agent:<id>" or person
    hypothesis: str
    recipe: dict[str, Any]
    budget_usd: float
    status: Literal["proposed", "approved", "running", "done", "rejected", "blocked"] = "proposed"  # mutable
    result: dict[str, Any] = {}             # mutable
    fence_violations: list[str] = []


# ---------------------------------------------------------------- ops

class Event(Record):
    """Append-only operational event: alerts, takeovers, e-stops, health failures."""
    KIND: Literal["event"] = "event"
    station_id: str | None = None
    type: str
    severity: Literal["info", "warn", "error", "critical"] = "info"
    data: dict[str, Any] = {}


class StationTemplate(Record):
    KIND: Literal["station_template"] = "station_template"
    name: str
    devices: list[DeviceBinding]
    safety_profile: dict[str, Any] = {}
    task_defaults: dict[str, Any] = {}


class Rollout(Record):
    KIND: Literal["rollout"] = "rollout"
    checkpoint_id: str
    station_ids: list[str]
    stages: list[list[str]]                 # canary first, then waves
    current_stage: int = 0                  # mutable
    status: Literal["planned", "in_progress", "done", "rolled_back", "halted"] = "planned"  # mutable
    guard: dict[str, float] = {}            # e.g. {"max_intervention_rate": 0.1}


ALL_RECORDS: list[type[Record]] = [
    Site, StationSnapshot, Station, Task, Session, Episode, DatasetRevision, Checkpoint,
    TrainingJob, TrialPlan, TrialResult, Comparison, Promotion, Round, Experiment, Event,
    StationTemplate, Rollout,
]

__all__ = [n for n in dir() if not n.startswith("_")]
