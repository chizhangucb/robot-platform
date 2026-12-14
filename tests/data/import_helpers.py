"""Builders for the import tests: a small LeRobot dataset on disk, edited to be bad in one named way."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rplat.adapters.data_source._lerobot_fixture import write_dataset
from rplat.adapters.data_source.lerobot_import import LeRobotImport
from rplat.data.index import Index
from rplat.data.source_ingest import Target, index_and_gate, write_sessions
from rplat.schema import new_id

__all__ = ["write_dataset", "edit_rows", "edit_info", "do_import", "frames_of"]


def edit_rows(root: Path, fn: Callable[[dict[str, list]], None], file: int = 0) -> None:
    """Rewrite one data parquet after ``fn`` changed its columns (a dict of python lists)."""
    path = sorted((root / "data").rglob("*.parquet"))[file]
    cols = pq.read_table(path).to_pydict()
    fn(cols)
    pq.write_table(pa.table(cols), path)


def edit_info(root: Path, fn: Callable[[dict], None]) -> None:
    p = root / "meta" / "info.json"
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def do_import(root: Path, home: Path, *, group: str = "episode", skip_bad: bool = False, **kw):
    """The import the command does, without the command: source, sessions, index, gate. Returns the source, the
    index and each session's gate result."""
    src = LeRobotImport(root, skip_bad=skip_bad, **kw)
    target = Target(new_id("ws"), new_id("sta"), new_id("snap"), "cd" * 32, home / "sessions")
    written = write_sessions(src.episodes(10**6), target, src.provenance(), nominal_hz=src.fps, group=group)
    idx = Index(home / "index")
    return src, idx, [index_and_gate(w, idx) for w in written]


def frames_of(path: Path, role: str = "follower"):
    from rplat.data.session import SessionReader

    return list(SessionReader(path).frames(role))
