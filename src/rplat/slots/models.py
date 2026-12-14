"""Model slots: policy (System 1), planner (System 2), skills."""
from __future__ import annotations

import abc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from rplat.slots.base import Adapter

if TYPE_CHECKING:
    from rplat.schema import ActionChunk, ActionSpec, ObservationPart


@dataclass(frozen=True)
class PolicyInput:
    """What one policy call reads: one array per observation spec key, plus the instruction."""

    observations: Mapping[str, Any]  # key -> numpy array of the spec's shape, (history, *shape) above 1 sample
    instruction: str = ""
    time_ns: int = 0  # capture time of the newest observation


def check_input(spec: Sequence["ObservationPart"], inp: PolicyInput) -> None:
    """Refuse an input that does not match the observation spec. Missing evidence fails closed, never guessed."""
    import numpy as np

    for part in spec:
        if part.kind == "language":
            continue
        if part.key not in inp.observations:
            raise ValueError(f"observation {part.key!r} is missing")
        a = np.asarray(inp.observations[part.key])
        lead = (part.history,) if part.history > 1 else ()  # oldest sample first
        want = lead + tuple(part.shape)
        got = tuple(a.shape) if part.shape else tuple(a.shape[:len(lead)])
        if got != want:
            raise ValueError(f"observation {part.key!r} has shape {tuple(a.shape)}, spec says {want}")
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise ValueError(f"observation {part.key!r} holds NaN or infinity")
    extra = set(inp.observations) - {p.key for p in spec}
    if extra:
        raise ValueError(f"observations not in the spec: {sorted(extra)}")


# ---------------------------------------------------------------- policy

class Policy(Adapter, abc.ABC):
    """System 1: maps observations to an action chunk. Declares its observation and action specs (ADR 0008)."""

    #: language: reads the instruction. predicted_futures: chunks carry predicted states or frames. history: some
    #: observation part has ``history`` above 1.
    KNOWN_CAPABILITIES = frozenset({"chunks", "language", "save", "remote", "predicted_futures", "history"})
    FLAG_ONLY_CAPABILITIES = frozenset({"remote"})
    CAPABILITY_METHODS = {"save": ("save",)}

    @abc.abstractmethod
    def observation_spec(self) -> tuple["ObservationPart", ...]: ...
    @abc.abstractmethod
    def action_spec(self) -> "ActionSpec": ...
    @abc.abstractmethod
    def load(self, artifact_path: str | None) -> None:
        """Load a checkpoint artifact; None means the adapter's own defaults (scripted, fakes)."""
    @abc.abstractmethod
    def reset(self) -> None:
        """Clear any state carried between calls. Called at every episode start and handback."""
    @abc.abstractmethod
    def infer(self, inp: PolicyInput) -> "ActionChunk":
        """One call. Columns are ``action_spec().names``. Without ``chunks`` the horizon is 1."""
    def save(self, path: str) -> None:
        """Write a checkpoint artifact that ``load`` reads back. Capability ``save``."""
        raise self._unsupported("save")


# ---------------------------------------------------------------- planner (System 2)

@dataclass
class PlanStep:
    skill: str  # name of a tool or skill from the list the planner was given
    args: dict[str, Any] = field(default_factory=dict)
    note: str = ""


class Planner(Adapter, abc.ABC):
    """System 2 seat. tier: none, rule, local_vlm, frontier."""

    KNOWN_CAPABILITIES = frozenset({"freeform", "vision"})
    FLAG_ONLY_CAPABILITIES = frozenset({"vision"})
    CAPABILITY_METHODS = {"freeform": ("complete",)}
    tier: ClassVar[str] = "none"

    @abc.abstractmethod
    def plan(self, instruction: str, context: dict[str, Any], tools: list[dict[str, Any]]) -> list[PlanStep]:
        """Steps that use only the named ``tools``. No tools, no steps."""
    @abc.abstractmethod
    def check(self, instruction: str, context: dict[str, Any]) -> tuple[bool, str]:
        """Did the last step succeed? Returns (ok, reason)."""
    def complete(self, prompt: str, system: str = "") -> str:
        """Free-form text completion. Capability ``freeform``."""
        raise self._unsupported("freeform")


# ---------------------------------------------------------------- skills

@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    params: tuple[str, ...] = ()  # required argument names


@dataclass(frozen=True)
class SkillStep:
    chunk: "ActionChunk | None"  # what to run next through System 0; None once done
    done: bool
    ok: bool | None = None  # set when done: did the skill reach its postcondition


class Skills(Adapter, abc.ABC):
    """Named motions (scripted moves, a policy as a skill, motion planners). A skill only proposes chunks:
    the station runs them through System 0, so no skill touches the robot."""

    KNOWN_CAPABILITIES = frozenset({"policy_backed"})
    FLAG_ONLY_CAPABILITIES = frozenset({"policy_backed"})

    @abc.abstractmethod
    def skills(self) -> tuple[SkillSpec, ...]: ...
    @abc.abstractmethod
    def observation_spec(self, skill: str) -> tuple["ObservationPart", ...]: ...
    @abc.abstractmethod
    def action_spec(self, skill: str) -> "ActionSpec": ...
    @abc.abstractmethod
    def start(self, skill: str, args: Mapping[str, Any]) -> None:
        """Begin ``skill``. Unknown skill: KeyError. Missing argument: ValueError."""
    @abc.abstractmethod
    def step(self, inp: PolicyInput) -> SkillStep:
        """Next chunk of the running skill. Without a started skill: RuntimeError."""
