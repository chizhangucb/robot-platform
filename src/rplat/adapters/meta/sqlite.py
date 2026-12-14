"""Meta store in a SQLite file: the offline default."""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Iterator

from rplat.adapters.meta._base import SQLBackedStore
from rplat.slots import register


@register("meta", "sqlite")
class SQLiteStore(SQLBackedStore):
    """Records in a SQLite file (or in memory)."""

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._open("sqlite://" if path == ":memory:" else f"sqlite:///{path}")

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["SQLiteStore"]:
        yield cls(str(workdir / "records.sqlite"))

    def reopen(self) -> "SQLiteStore":
        if self.path == ":memory:":
            raise ValueError("an in-memory SQLite store cannot be opened twice; give it a file path")
        return SQLiteStore(self.path)
