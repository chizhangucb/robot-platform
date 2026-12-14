"""Improvement slots: trainer (the method), compute (where it runs), judge (what counts as success)."""
from __future__ import annotations

import abc
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from rplat.slots.base import Adapter

COST_BASES = ("estimate", "measured")


@dataclass(frozen=True)
class CostEstimate:
    """A cost in US dollars, labeled as a guess or as measured from real throughput."""

    usd: float
    basis: str  # estimate or measured
    detail: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.usd) and self.usd >= 0):
            raise ValueError(f"cost must be finite and >= 0, got {self.usd}")
        if self.basis not in COST_BASES:
            raise ValueError(f"cost basis must be one of {COST_BASES}, got {self.basis!r}")


# ---------------------------------------------------------------- trainer

@dataclass
class TrainResult:
    artifact_path: str
    metrics: dict[str, float]
    cost_usd: float = 0.0
    log: str = ""


class Trainer(Adapter, abc.ABC):
    """A post-training method (bc, DAgger weighted, RECAP-lite, ...). Where it runs is the compute slot."""

    KNOWN_CAPABILITIES = frozenset({"finetune", "gpu"})
    FLAG_ONLY_CAPABILITIES = frozenset({"gpu"})

    @abc.abstractmethod
    def example_dataset(self, workdir: Path) -> str:
        """Write a tiny dataset this trainer accepts under ``workdir``; return its path."""
    @abc.abstractmethod
    def estimate_cost(self, recipe: Mapping[str, Any], num_frames: int) -> CostEstimate: ...
    @abc.abstractmethod
    def train(self, recipe: Mapping[str, Any], dataset_dir: str, out_dir: str,
              base_artifact: str | None = None) -> TrainResult:
        """Write an artifact under ``out_dir``. ``base_artifact`` needs capability ``finetune``."""


# ---------------------------------------------------------------- compute

JOB_STATES = ("queued", "running", "succeeded", "failed", "cancelled")
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})


@dataclass(frozen=True)
class JobSpec:
    name: str
    command: tuple[str, ...]
    max_cost_usd: float  # submit refuses a job whose estimate is above this
    max_seconds: float = 3600.0
    gpu: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    workdir: str | None = None


@dataclass(frozen=True)
class JobStatus:
    id: str
    state: str
    cost_usd: float = 0.0
    detail: str = ""

    @property
    def done(self) -> bool:
        return self.state in TERMINAL_STATES


class OverBudget(ValueError):
    """A job whose estimate is above its cap. Nothing was started."""


class Compute(Adapter, abc.ABC):
    """Where jobs run: local subprocess, a cloud, an on-prem box. Every job is tracked until it ends.

    A job never costs more than its ``max_cost_usd``: ``submit`` refuses an estimate above it, and the adapter
    stops the job before its charge passes it. An adapter that declares ``paid`` never estimates zero.
    """

    KNOWN_CAPABILITIES = frozenset({"gpu", "paid", "fault_injection"})
    FLAG_ONLY_CAPABILITIES = frozenset({"gpu"})
    CAPABILITY_METHODS = {"fault_injection": ("fail_next",)}

    @abc.abstractmethod
    def estimate(self, job: JobSpec) -> CostEstimate: ...
    @abc.abstractmethod
    def submit(self, job: JobSpec) -> str:
        """Start ``job`` and return its id. Over its cap: ``OverBudget`` and nothing starts."""
    @abc.abstractmethod
    def status(self, job_id: str) -> JobStatus:
        """Unknown id: KeyError."""
    @abc.abstractmethod
    def cancel(self, job_id: str) -> JobStatus:
        """Stop the job and anything it pays for. A finished job stays as it ended."""
    @abc.abstractmethod
    def active(self) -> tuple[str, ...]:
        """Ids of every job not yet ended: every paid resource is tracked until it stops."""
    @abc.abstractmethod
    def logs(self, job_id: str) -> str: ...
    def wait(self, job_id: str, timeout: float = 60.0, poll: float = 0.05) -> JobStatus:
        deadline = time.monotonic() + timeout
        while True:
            st = self.status(job_id)
            if st.done:
                return st
            if time.monotonic() > deadline:
                raise TimeoutError(f"job {job_id} still {st.state} after {timeout} s")
            time.sleep(poll)
    def fail_next(self, reason: str) -> None:
        """Make the next submitted job fail with ``reason``. Capability ``fault_injection``."""
        raise self._unsupported("fault_injection")


# ---------------------------------------------------------------- judge

@dataclass(frozen=True)
class Evidence:
    episode_id: str
    task: str
    facts: Mapping[str, Any] = field(default_factory=dict)  # sim state, rule inputs, a person's label
    images: Mapping[str, Any] = field(default_factory=dict)  # role -> HxWx3 uint8


@dataclass(frozen=True)
class Verdict:
    outcome: str  # success, failure, unknown
    reason: str
    confidence: float | None = None  # 0..1, capability ``confidence``


class Judge(Adapter, abc.ABC):
    """Decides an episode's outcome. Without the evidence it needs it says unknown, never guesses."""

    KNOWN_CAPABILITIES = frozenset({"confidence", "images"})
    FLAG_ONLY_CAPABILITIES = frozenset({"images"})
    KIND: ClassVar[str] = ""  # ground_truth, rule, person, model

    @abc.abstractmethod
    def example_evidence(self) -> list[tuple[Evidence, str]]:
        """Evidence with the outcome this judge must give, for its conformance test."""
    @abc.abstractmethod
    def judge(self, evidence: Evidence) -> Verdict: ...
