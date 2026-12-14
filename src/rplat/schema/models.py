"""Models and improvement: norm stats, checkpoint, recipe, training job, round, promotion, rollout, experiment."""
from __future__ import annotations

from decimal import Decimal
from typing import Annotated

from pydantic import Field, model_validator

from rplat.schema.actions import ExecutionSettings
from rplat.schema.base import FrozenMap, Key, Name, Record, Ref, Sha256, Version, WriteOnce
from rplat.schema.vocab import ExperimentStatus, JobStatus, PromotionAction, RolloutStatus, RoundDecision


class NormStats(WriteOnce):
    """Normalization stats computed from the pinned training episodes of one revision. Versioned by id."""

    KIND = "norm_stats"
    dataset_revision_id: Ref("ds")
    episode_ids: Annotated[tuple[Ref("ep"), ...], Field(min_length=1)]
    names: tuple[Name, ...] = ()
    artifact_key: str | None = None
    digest: Sha256


class Checkpoint(Record):
    """One trained policy, stored with its execution settings."""

    KIND = "checkpoint"
    # what it is and where it came from: fixed when it is made. A changed policy is a new checkpoint.
    task_id: Annotated[Ref("task"), Field(frozen=True)]
    policy_adapter: Annotated[Name, Field(frozen=True)]
    execution: Annotated[ExecutionSettings, Field(frozen=True)]
    parent_id: Annotated[Ref("ck") | None, Field(frozen=True)] = None
    dataset_revision_id: Annotated[Ref("ds") | None, Field(frozen=True)] = None
    recipe_id: Annotated[Ref("rcp") | None, Field(frozen=True)] = None
    training_job_id: Annotated[Ref("job") | None, Field(frozen=True)] = None
    artifact_key: str | None = None  # mutable: set once the artifact is uploaded
    metrics: FrozenMap(float) = {}  # finite only: a diverged run is a TrainingJob status, not a NaN

    @model_validator(mode="after")
    def _trained_needs_stats(self) -> "Checkpoint":
        if self.dataset_revision_id is not None and self.execution.norm_stats_id is None:
            raise ValueError("a checkpoint trained on a dataset revision states its norm_stats_id (ADR 0008)")
        return self


class PlannerConfig(WriteOnce):
    """One planner set up to run a task: adapter, settings and the skill checkpoints it may call.

    What a trial runs when the planner is what is being compared (C06): switching planner is a new planner config
    plus a comparison, the same as switching checkpoint.
    """

    KIND = "planner_config"
    task_id: Ref("task")
    adapter: Name  # planner adapter, such as rule or frontier
    version: str = ""  # adapter or model version it was built for
    config: FrozenMap() = {}
    skill_checkpoint_ids: tuple[Ref("ck"), ...] = ()  # policy-backed skills it may call


class Recipe(WriteOnce):
    """One version of a recipe: a named, configured method for turning data into a checkpoint, on one rung.

    Every version is its own write-once record. ``key`` is stable across versions; ``previous_id`` points at the
    version it replaced.
    """

    KIND = "recipe"
    key: Key
    version: Version = 1
    previous_id: Ref("rcp") | None = None
    name: Name
    rung: Name
    trainer: Name
    config: FrozenMap() = {}

    @model_validator(mode="after")
    def _chain(self) -> "Recipe":
        if (self.version > 1) != (self.previous_id is not None):
            raise ValueError("a recipe version after 1 names its previous_id, version 1 has none")
        if self.previous_id == self.id:
            raise ValueError("a recipe version cannot replace itself: previous_id is its own id")
        return self


class TrainingJob(Record):
    KIND = "training_job"
    task_id: Ref("task")
    trainer: Name
    compute: str = ""
    recipe_id: Ref("rcp") | None = None
    recipe: FrozenMap() = {}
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
    """Moving a promoted checkpoint across stations in stages. The first stage is the canary, one station.

    The checkpoint, stations and stages are fixed when the rollout is made; a new plan is a new rollout.
    """

    KIND = "rollout"
    checkpoint_id: Annotated[Ref("ck"), Field(frozen=True)]
    station_ids: Annotated[tuple[Ref("sta"), ...], Field(min_length=1, frozen=True)]
    stages: Annotated[tuple[tuple[Ref("sta"), ...], ...], Field(min_length=1, frozen=True)]
    current_stage: Annotated[int, Field(ge=0)] = 0  # mutable
    status: RolloutStatus = "planned"  # mutable
    guard: FrozenMap(float) = {}  # such as {"max_intervention_rate": 0.1}

    @model_validator(mode="after")
    def _stages(self) -> "Rollout":
        if len(set(self.station_ids)) != len(self.station_ids):
            raise ValueError("a station is listed twice in the rollout")
        if any(not stage for stage in self.stages):
            raise ValueError("a rollout stage is empty")
        if len(self.stages[0]) != 1:
            raise ValueError("the first stage is the canary: exactly one station")
        staged = [s for stage in self.stages for s in stage]
        if len(set(staged)) != len(staged):
            raise ValueError("a station appears in two stages")
        if set(staged) != set(self.station_ids):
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
    recipe: FrozenMap() = {}
    budget_usd: Annotated[Decimal, Field(ge=0)]
    status: ExperimentStatus = "proposed"  # mutable
    result: FrozenMap() = {}  # mutable
    fence_violations: tuple[str, ...] = ()
