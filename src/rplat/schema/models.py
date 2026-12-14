"""Models and improvement: norm stats, checkpoint, recipe, training job, round, promotion, rollout, experiment."""
from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any

from pydantic import Field, model_validator

from rplat.schema.actions import ExecutionSettings
from rplat.schema.base import Name, Record, Ref, Sha256, WriteOnce
from rplat.schema.vocab import ExperimentStatus, JobStatus, PromotionAction, RolloutStatus, RoundDecision


class NormStats(WriteOnce):
    """Normalization stats computed from the pinned training episodes of one revision. Versioned by id."""

    KIND = "norm_stats"
    dataset_revision_id: Ref("ds")
    episode_ids: Annotated[list[Ref("ep")], Field(min_length=1)]
    names: list[Name] = []
    artifact_key: str | None = None
    digest: Sha256


class Checkpoint(Record):
    """One trained policy, stored with its execution settings."""

    KIND = "checkpoint"
    task_id: Ref("task")
    policy_adapter: Name
    execution: ExecutionSettings
    parent_id: Ref("ck") | None = None
    dataset_revision_id: Ref("ds") | None = None
    recipe_id: Ref("rcp") | None = None
    training_job_id: Ref("job") | None = None
    artifact_key: str | None = None
    metrics: dict[str, float] = {}


class Recipe(Record):
    """A named, configured method for turning data into a checkpoint, on one rung of the ladder."""

    KIND = "recipe"
    name: Name
    version: Annotated[int, Field(ge=1)] = 1
    rung: Name
    trainer: Name
    config: dict[str, Any] = {}


class TrainingJob(Record):
    KIND = "training_job"
    task_id: Ref("task")
    trainer: Name
    compute: str = ""
    recipe_id: Ref("rcp") | None = None
    recipe: dict[str, Any] = {}
    dataset_revision_id: Ref("ds")
    base_checkpoint_id: Ref("ck") | None = None
    status: JobStatus = "queued"  # mutable
    output_checkpoint_id: Ref("ck") | None = None  # mutable
    log: str = ""  # mutable
    requested_by: Ref("mem")  # a person or an agent; costs go to CostEntry records


class Round(Record):
    """One pass of collect, check, train, compare and decide for a task on a station."""

    KIND = "round"
    task_id: Ref("task")
    station_id: Ref("sta")
    index: Annotated[int, Field(ge=0)]
    rung: Name
    state: str = "collect"  # mutable
    decision: RoundDecision | None = None  # mutable
    decision_reason: str = ""  # mutable
    dataset_revision_id: Ref("ds") | None = None  # mutable
    checkpoint_id: Ref("ck") | None = None  # mutable
    comparison_id: Ref("cmp") | None = None  # mutable


class Promotion(Record):
    """Making a checkpoint the one a station runs by default, or restoring the previous one."""

    KIND = "promotion"
    station_id: Ref("sta")
    checkpoint_id: Ref("ck")
    previous_checkpoint_id: Ref("ck") | None = None
    comparison_id: Ref("cmp") | None = None
    approved_by: Ref("mem")
    action: PromotionAction = "promote"


class Rollout(Record):
    """Moving a promoted checkpoint across stations in stages. The first stage is the canary, one station."""

    KIND = "rollout"
    checkpoint_id: Ref("ck")
    station_ids: Annotated[list[Ref("sta")], Field(min_length=1)]
    stages: Annotated[list[list[Ref("sta")]], Field(min_length=1)]
    current_stage: Annotated[int, Field(ge=0)] = 0  # mutable
    status: RolloutStatus = "planned"  # mutable
    guard: dict[str, float] = {}  # such as {"max_intervention_rate": 0.1}

    @model_validator(mode="after")
    def _stages(self) -> "Rollout":
        if len(self.stages[0]) != 1:
            raise ValueError("the first stage is the canary: exactly one station")
        staged = [s for stage in self.stages for s in stage]
        if sorted(staged) != sorted(self.station_ids):
            raise ValueError("stages must list every station of the rollout exactly once")
        if self.current_stage >= len(self.stages):
            raise ValueError("current_stage is past the last stage")
        return self

    @property
    def canary(self) -> str:
        return self.stages[0][0]


class Experiment(Record):
    """A round proposed and run by an Experimenter inside the fence."""

    KIND = "experiment"
    task_id: Ref("task")
    proposed_by: Ref("mem")
    hypothesis: Name
    recipe: dict[str, Any] = {}
    budget_usd: Annotated[Decimal, Field(ge=0)]
    status: ExperimentStatus = "proposed"  # mutable
    result: dict[str, Any] = {}  # mutable
    fence_violations: list[str] = []
