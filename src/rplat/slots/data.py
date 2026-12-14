"""Data slots: data source (where episodes come from) and pipeline step (what is done to them)."""
from __future__ import annotations

import abc
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from rplat.slots.base import Adapter

if TYPE_CHECKING:
    from rplat.schema import Episode


# ---------------------------------------------------------------- data source

@dataclass(frozen=True)
class SourceFrame:
    time_ns: int  # capture time on the station clock (ADR 0007)
    observations: Mapping[str, Any]  # key -> numpy array
    control_source: str  # policy, human, scripted_skill, planner, safety_override
    action: tuple[float, ...] | None = None  # one value per ``SourceEpisode.action_names``


@dataclass(frozen=True)
class SourceEpisode:
    source: str  # real, sim, generated
    frames: tuple[SourceFrame, ...]
    action_names: tuple[str, ...] = ()  # <role>/<component> (ADR 0008)
    task: str = ""
    rights: Mapping[str, str] = field(default_factory=dict)  # license, origin, ... (capability ``rights``)


class DataSource(Adapter, abc.ABC):
    """Where episodes come from: teleop, autonomous rollout, sim generator, watch mode, dataset import."""

    KNOWN_CAPABILITIES = frozenset({"actions", "rights"})

    @abc.abstractmethod
    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        """At most ``limit`` episodes. With ``actions`` every frame has one; with ``rights`` every episode
        names its license and origin."""


# ---------------------------------------------------------------- pipeline step

@dataclass(frozen=True)
class StepOutput:
    kept: tuple[str, ...]  # input episode ids that go on, in output order
    dropped: Mapping[str, str]  # input episode id -> why
    derived: tuple["Episode", ...] = ()  # new episodes this step made (capability ``derives``)
    artifacts: Mapping[str, Any] = field(default_factory=dict)  # stats, split, report


class PipelineStep(Adapter, abc.ABC):
    """One step over a dataset (integrity gate, trim idle, curate, mix, stats, split). Pure: the same input
    gives the same output, the input is never changed, and every input episode is either kept or dropped
    with a reason. An episode flagged invalid never goes on."""

    KNOWN_CAPABILITIES = frozenset({"derives"})
    #: recorded with every derivation this step makes; bump VERSION when its output can change
    OPERATION: ClassVar[str] = ""
    VERSION: ClassVar[int] = 1

    def example_params(self) -> Mapping[str, Any]:
        return {}

    @abc.abstractmethod
    def run(self, episodes: Sequence["Episode"], params: Mapping[str, Any]) -> StepOutput: ...
