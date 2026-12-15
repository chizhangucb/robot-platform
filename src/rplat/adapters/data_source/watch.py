"""Watch mode as a data source: autonomous runs a person watched, from recorded watch sessions."""
from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

from rplat.adapters.data_source._recorded import RecordedSessions, write_fixture
from rplat.slots import register


@register("data_source", "watch")
class WatchSource(RecordedSessions):
    """Episodes a policy ran while a person watched, from watch sessions. An episode where the person stepped in
    is left out (see ``_recorded``): what a takeover taught is the rescue path's, not this source's."""

    MODES = frozenset({"watch"})

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["WatchSource"]:
        raw, index = write_fixture(workdir, "watch")
        yield cls(raw, index)
