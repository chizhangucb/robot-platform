"""Measuring: judge, trial plan, trial, comparison."""
from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from rplat.schema.base import FrozenMap, Model, Name, Record, Ref, Version, WriteOnce
from rplat.schema.data import InitialCondition
from rplat.schema.vocab import ComparisonDecision, JudgeKind

Probability = Annotated[float, Field(ge=0, le=1)]


class Judge(Record):
    """Whatever decides an episode's outcome. Its verdicts count only once validated against human labels."""

    KIND = "judge"
    name: Name
    kind: JudgeKind
    adapter: str = ""
    config: FrozenMap() = {}
    validated: bool = False
    validation_evidence: str = ""  # comparison against human labels, when validated


Contender = Ref("ck") | Ref("plc")  # what a trial runs and a comparison compares: a checkpoint or a planner config


def _one_contender(owner: str, checkpoint_id: str | None, planner_config_id: str | None) -> str:
    if (checkpoint_id is None) == (planner_config_id is None):
        raise ValueError(f"{owner} runs exactly one of checkpoint_id and planner_config_id")
    return checkpoint_id or planner_config_id  # type: ignore[return-value]


class TrialSpec(Model):
    index: Annotated[int, Field(ge=0)]
    # what the trial runs: exactly one. A planner config names the skill checkpoints it may call.
    checkpoint_id: Ref("ck") | None = None
    planner_config_id: Ref("plc") | None = None
    station_id: Ref("sta")
    pair: Annotated[int, Field(ge=0)]  # trials in a pair share the initial condition
    initial_condition: InitialCondition = Field(default_factory=InitialCondition)

    @model_validator(mode="after")
    def _runs_one(self) -> "TrialSpec":
        _one_contender(f"trial {self.index}", self.checkpoint_id, self.planner_config_id)
        return self

    @property
    def contender(self) -> str:
        """The checkpoint or planner config id this trial runs."""
        return self.checkpoint_id or self.planner_config_id  # type: ignore[return-value]


class TrialPlan(WriteOnce):
    """A frozen list of trials: which checkpoints or planner configs, which initial conditions, on which stations,
    in what order. Switching planner is a planner config plus a comparison, the same as switching checkpoint."""

    KIND = "trial_plan"
    task_id: Ref("task")
    task_version: Version
    checkpoint_ids: tuple[Ref("ck"), ...] = ()
    planner_config_ids: tuple[Ref("plc"), ...] = ()
    trials: Annotated[tuple[TrialSpec, ...], Field(min_length=1)]
    judge_id: Ref("jdg") | None = None
    sequential: bool = True  # early stop allowed
    alpha: Probability = 0.05
    min_effect: float = 0.1

    @model_validator(mode="after")
    def _trials(self) -> "TrialPlan":
        known = set(self.checkpoint_ids) | set(self.planner_config_ids)
        if not known:
            raise ValueError("a trial plan names at least one checkpoint or planner config")
        for t in self.trials:
            if t.contender not in known:
                raise ValueError(f"trial {t.index} runs a checkpoint or planner config not in the plan")
        idx = [t.index for t in self.trials]
        if len(set(idx)) != len(idx):
            raise ValueError("trial indices repeat")
        return self


class Trial(Record):
    """A planned, scored episode that belongs to a trial plan."""

    KIND = "trial"
    # lineage, from its trial plan: fixed when the trial is made, never repointed
    plan_id: Annotated[Ref("tp"), Field(frozen=True)]
    index: Annotated[int, Field(ge=0, frozen=True)]
    checkpoint_id: Annotated[Ref("ck") | None, Field(frozen=True)] = None  # exactly one of these two
    planner_config_id: Annotated[Ref("plc") | None, Field(frozen=True)] = None
    station_id: Annotated[Ref("sta"), Field(frozen=True)]
    episode_id: Ref("ep") | None = None  # set when the trial runs
    initial_condition: InitialCondition = Field(default_factory=InitialCondition)
    in_coverage: bool | None = None  # placement inside training support
    success: bool | None = None  # None until judged
    judge_id: Ref("jdg") | None = None
    cycle_time_s: Annotated[float, Field(ge=0)] | None = None
    interventions: Annotated[int, Field(ge=0)] = 0
    exception_ids: tuple[Ref("exc"), ...] = ()  # a skipped check excludes it from clean comparisons

    @model_validator(mode="after")
    def _runs_one(self) -> "Trial":
        _one_contender(f"trial {self.index}", self.checkpoint_id, self.planner_config_id)
        return self

    @property
    def contender(self) -> str:
        """The checkpoint or planner config id this trial ran."""
        return self.checkpoint_id or self.planner_config_id  # type: ignore[return-value]


class Comparison(Record):
    """A paired, interleaved result between two contenders (checkpoints or planner configs) under one trial plan,
    always with its interval."""

    KIND = "comparison"
    plan_id: Ref("tp")
    baseline_id: Contender
    candidate_id: Contender
    n_baseline: Annotated[int, Field(ge=0)]
    n_candidate: Annotated[int, Field(ge=0)]
    p_baseline: Probability
    p_candidate: Probability
    ci_diff: tuple[float, float]
    ci_level: Probability = 0.95
    p_value: Probability
    decision: ComparisonDecision
    exploratory: bool = False  # under-powered
    snapshot_digest_ok: bool = True
    twin_id: Ref("tw") | None = None  # validity scope of a sim verdict (B08): the twin and so its fidelity level
    excluded_trial_ids: tuple[Ref("tr"), ...] = ()

    @model_validator(mode="after")
    def _interval(self) -> "Comparison":
        if self.ci_diff[0] > self.ci_diff[1]:
            raise ValueError("ci_diff lower bound is above its upper bound")
        return self
