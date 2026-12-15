"""Autonomous rollout as a data source: episodes a policy drove on its own, from recorded autonomous sessions."""
from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

from rplat.adapters.data_source._recorded import RecordedSessions, write_fixture
from rplat.slots import register


@register("data_source", "rollout")
class RolloutSource(RecordedSessions):
    """Episodes a policy, planner or script ran with no one at the controls, read from autonomous and trial sessions."""

    MODES = frozenset({"autonomous", "trial", "sim"})

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["RolloutSource"]:
        raw, index = write_fixture(workdir, "autonomous")
        yield cls(raw, index)
