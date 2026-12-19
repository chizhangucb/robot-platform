"""A minimal LeRobot dataset v3.0 reader for offline tests: no ``lerobot``, no ``datasets``, no ``torch``, no rplat.

CI installs no extras, so ``LeRobotDataset`` is not there. This reader loads a dataset the way LeRobot 0.7's
``LeRobotDataset`` does and refuses what it would refuse, written from its documented layout and loader
(``meta/info.json``, ``meta/tasks.parquet``, ``meta/episodes/*/*.parquet``, ``data/*/*.parquet``), not from rplat's
writer, so the two can disagree:

- ``info.json``: ``codebase_version`` must be ``v3.0`` (LeRobot refuses another major version), ``fps``,
  ``chunks_size``, ``data_files_size_in_mb`` and ``video_files_size_in_mb`` positive numbers (``fps`` and
  ``chunks_size`` ints), ``features`` present, every feature's dtype and shape one LeRobot maps to a column type;
- ``tasks.parquet``: a frame indexed by the task string with a ``task_index`` column;
- the episodes table: every row's ``dataset_from_index`` to ``dataset_to_index`` range, ``length`` and data file;
- the data files: every parquet under ``data/*/`` (sorted, as LeRobot globs them), each column of exactly the type
  its feature declares (a missing or undeclared column, a wrong dtype or a wrong width is refused, never cast),
  ``index`` equal to the row position, and ``timestamp`` finite and equal to ``frame_index / fps`` within LeRobot's
  default tolerance (``tolerance_s``, 1e-4 s).

``reader[i]`` gives frame ``i`` as LeRobot's ``__getitem__`` does: every data column plus ``task``, the task string
of its ``task_index``. Anything that does not hold raises ``LeRobotFormatError`` naming it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CODEBASE_VERSION = "v3.0"
DTYPES = {
    "float32": pa.float32(),
    "float64": pa.float64(),
    "int64": pa.int64(),
    "int32": pa.int32(),
    "bool": pa.bool_(),
    "string": pa.string(),
}
EPISODE_COLUMNS = (
    "episode_index",
    "tasks",
    "length",
    "dataset_from_index",
    "dataset_to_index",
    "data/chunk_index",
    "data/file_index",
)
DEFAULT_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
TOLERANCE_S = 1e-4  # LeRobot's default ``tolerance_s``
POSITIVE = (
    ("fps", int),
    ("chunks_size", int),
    ("data_files_size_in_mb", (int, float)),
    ("video_files_size_in_mb", (int, float)),
)


class LeRobotFormatError(ValueError):
    """The folder is not a LeRobot v3.0 dataset this reader (and so LeRobot) would load."""


def _arrow_type(key: str, ft: dict[str, Any]) -> pa.DataType:
    dtype, shape = ft.get("dtype"), ft.get("shape")
    if dtype in ("video", "image"):
        raise LeRobotFormatError(f"feature {key}: {dtype} features are not read here (the export has none)")
    if dtype not in DTYPES:
        raise LeRobotFormatError(f"feature {key}: unknown dtype {dtype!r}")
    if not isinstance(shape, list) or len(shape) != 1 or not isinstance(shape[0], int) or shape[0] < 1:
        raise LeRobotFormatError(f"feature {key}: shape {shape!r} is not a 1-D shape")
    return DTYPES[dtype] if shape == [1] else pa.list_(DTYPES[dtype], shape[0])


class LeRobotV3Reader:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise LeRobotFormatError(f"{info_path} is missing")
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        if self.info.get("codebase_version") != CODEBASE_VERSION:
            raise LeRobotFormatError(
                f"codebase_version {self.info.get('codebase_version')!r} is not {CODEBASE_VERSION}"
            )
        for key, kind in POSITIVE:
            v = self.info.get(key)
            if not isinstance(v, kind) or isinstance(v, bool) or not v > 0 or not np.isfinite(v):
                raise LeRobotFormatError(f"{key} {v!r} is not a positive {getattr(kind, '__name__', 'number')}")
        self.fps: int = self.info["fps"]
        self.features: dict[str, dict[str, Any]] = self.info.get("features") or {}
        missing = [k for k in DEFAULT_COLUMNS if k not in self.features]
        if missing:
            raise LeRobotFormatError(f"features missing LeRobot's own columns: {missing}")
        self.schema = pa.schema([(k, _arrow_type(k, ft)) for k, ft in self.features.items()])
        self.tasks = self._tasks()
        self.episodes = self._episodes()
        self.data = self._data()
        self._check()

    # ------------------------------------------------------------------ loading

    def _tasks(self) -> list[str]:
        t = pq.read_table(self.root / "meta" / "tasks.parquet")
        pandas = json.loads((t.schema.metadata or {}).get(b"pandas", b"{}"))
        if pandas.get("index_columns") != ["task"]:
            raise LeRobotFormatError("meta/tasks.parquet is not a frame indexed by the task string")
        rows = sorted(zip(t.column("task_index").to_pylist(), t.column("task").to_pylist()))
        if [i for i, _ in rows] != list(range(len(rows))):
            raise LeRobotFormatError(f"task_index is not 0..{len(rows) - 1}: {[i for i, _ in rows]}")
        return [task for _, task in rows]

    def _episodes(self) -> list[dict[str, Any]]:
        paths = sorted((self.root / "meta" / "episodes").glob("*/*.parquet"))
        if not paths:
            raise LeRobotFormatError("meta/episodes holds no parquet file")
        t = pa.concat_tables([pq.read_table(p) for p in paths])
        missing = [c for c in EPISODE_COLUMNS if c not in t.column_names]
        if missing:
            raise LeRobotFormatError(f"the episodes table lacks {missing}")
        rows = t.to_pylist()
        if [r["episode_index"] for r in rows] != list(range(len(rows))):
            raise LeRobotFormatError("episode_index in the episodes table is not 0..n-1 in order")
        return rows

    def _data(self) -> pa.Table:
        paths = sorted((self.root / "data").glob("*/*.parquet"))
        if not paths:
            raise LeRobotFormatError("data holds no parquet file")
        parts = []
        for p in paths:
            t = pq.read_table(p)
            rel = p.relative_to(self.root)
            missing = [f.name for f in self.schema if f.name not in t.column_names]
            if missing:
                raise LeRobotFormatError(f"{rel}: columns {missing} are missing")
            extra = [c for c in t.column_names if c not in self.schema.names]
            if extra:
                raise LeRobotFormatError(f"{rel}: columns {extra} are not declared in features")
            for f in self.schema:
                got = t.schema.field(f.name).type
                if got != f.type and not (
                    pa.types.is_fixed_size_list(f.type)
                    and pa.types.is_list(got)
                    and got.value_type == f.type.value_type
                ):
                    raise LeRobotFormatError(f"{rel}: {f.name} is {got}, declared {f.type}")
            try:  # a variable-size list of the declared values: its width is checked by the cast
                parts.append(t.select(self.schema.names).cast(self.schema))
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as e:
                raise LeRobotFormatError(f"{rel} does not have the declared features: {e}")
        return pa.concat_tables(parts)

    def _check(self) -> None:
        n = self.data.num_rows
        if self.info.get("total_frames") != n or self.info.get("total_episodes") != len(self.episodes):
            raise LeRobotFormatError(
                f"info.json says {self.info.get('total_episodes')} episodes and "
                f"{self.info.get('total_frames')} frames; the files hold {len(self.episodes)} "
                f"and {n}"
            )
        index = self.data.column("index").to_numpy()
        if not np.array_equal(index, np.arange(n)):
            raise LeRobotFormatError("index is not the row position 0..n-1")
        ep_col = self.data.column("episode_index").to_numpy()
        fi = self.data.column("frame_index").to_numpy()
        ts = self.data.column("timestamp").to_numpy().astype(np.float64)
        if not np.isfinite(ts).all():
            raise LeRobotFormatError(
                f"timestamps are not finite at rows {np.flatnonzero(~np.isfinite(ts))[:5].tolist()}"
            )
        tol = TOLERANCE_S
        start = 0
        for k, ep in enumerate(self.episodes):
            lo, hi = ep["dataset_from_index"], ep["dataset_to_index"]
            if lo != start or hi - lo != ep["length"] or ep["length"] < 1:
                raise LeRobotFormatError(
                    f"episode {k}: rows {lo}..{hi} with length {ep['length']} do not follow "
                    f"the episode before it (next row {start})"
                )
            want = self.info["data_path"].format(chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"])
            if not (self.root / want).is_file():
                raise LeRobotFormatError(f"episode {k}: its data file {want} is missing")
            if not (ep_col[lo:hi] == k).all() or not np.array_equal(fi[lo:hi], np.arange(hi - lo)):
                raise LeRobotFormatError(f"episode {k}: its rows are not frames 0..{hi - lo - 1} of episode {k}")
            off = np.abs(ts[lo:hi] - fi[lo:hi] / self.fps)
            if not (off <= tol).all():
                raise LeRobotFormatError(
                    f"episode {k}: timestamps are off frame_index / fps by up to "
                    f"{off.max():.6f} s (tolerance {tol:.6f} s)"
                )
            start = hi
        if start != n:
            raise LeRobotFormatError(f"the episodes cover {start} rows of {n}")
        ti = self.data.column("task_index").to_numpy()
        if n and (ti.min() < 0 or ti.max() >= len(self.tasks)):
            raise LeRobotFormatError(f"task_index outside 0..{len(self.tasks) - 1}")

    # ------------------------------------------------------------------ reading

    @property
    def num_frames(self) -> int:
        return self.data.num_rows

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, i: int) -> dict[str, Any]:
        if not 0 <= i < self.num_frames:
            raise IndexError(i)
        row = self.data.slice(i, 1).to_pylist()[0]
        out: dict[str, Any] = {k: np.asarray(v) if isinstance(v, list) else v for k, v in row.items()}
        out["task"] = self.tasks[row["task_index"]]
        return out

    def column(self, key: str) -> np.ndarray:
        """Every frame's value of ``key``, as an array (n,) or (n, width)."""
        col = self.data.column(key)
        if pa.types.is_fixed_size_list(col.type):
            return np.asarray(col.to_pylist())
        return col.to_numpy(zero_copy_only=False)
