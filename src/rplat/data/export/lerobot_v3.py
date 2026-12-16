"""LeRobot dataset v3.0 on disk, in plain Python (numpy and pyarrow): no ``lerobot`` import here.

Layout (research note 01, ADR 0008): ``meta/info.json``, ``meta/stats.json``, ``meta/tasks.parquet`` (a pandas
style frame indexed by the task string), ``meta/episodes/chunk-000/file-000.parquet`` (episode boundaries and where
each episode's rows are), ``data/chunk-XXX/file-XXX.parquet`` (many episodes per file, one row group each).

Features: ``action`` (the APPLIED action, arms concatenated, or for a LeRobot import the commanded one as a stated
stand-in: ``info.json`` ``action_source`` says which, CHI-1006), ``observation.state``, the bool ``intervention``
(true on takeover frames only; shape ``(1,)`` for one arm, ``(arms,)`` with the arm roles as names for several),
``control_source`` (its own string field, same shape) and LeRobot's own ``timestamp``, ``frame_index``,
``episode_index``, ``index``, ``task_index``. ``timestamp`` is ``frame_index / fps`` as LeRobot defines it, which
is why an episode with a gap in it is split into gap-free episodes first (``base.split_at_gaps``); the real capture
time (``time_ns``), the source episode, the segment, the takeover phase and the commanded action per arm go in the
side table ``meta/rplat_frames.parquet`` keyed by episode, frame and arm, so stock readers still work. There are
no camera features: the training view carries no images.

Where each episode came from travels with the data, not only in ``rplat_export.json``: the episodes table has
``rplat_episode_id``, ``episode_source`` (real, sim or generated), ``provenance``, ``action_source`` and
``recorded_hz`` (the rate the episode states) per episode, and ``info.json`` states ``source``: the one source of
every episode, or ``mixed``, ``action_source`` and ``recorded_rates_hz`` (every stated rate; only ``fps`` unless
``--fps`` took a near rate, CHI-1025). An importer that reads ``source`` (``rplat import lerobot``) cannot take
generated episodes back in as captured ones.

Loading it needs the optional ``lerobot`` extra, and that import lives in tests, never here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rplat.data.export.base import ExportData, ExportRefused, run_export

CODEBASE_VERSION = "v3.0"
CHUNK_SIZE = 1000  # files per chunk
DATA_FILE_MB = 100
VIDEO_FILE_MB = 200
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
TASKS_PATH = "meta/tasks.parquet"
FRAMES_TABLE = "meta/rplat_frames.parquet"


def vector(a: np.ndarray, dtype: Any) -> pa.Array:
    """A column of fixed length vectors (or scalars when the width is 1) from an (n, w) array."""
    a = np.asarray(a)
    if a.ndim == 1 or a.shape[1] == 1:
        return pa.array(a.reshape(-1), type=dtype)
    return pa.FixedSizeListArray.from_arrays(pa.array(a.reshape(-1), type=dtype), a.shape[1])


def _features(d: ExportData) -> dict[str, dict[str, Any]]:
    one = len(d.arms) == 1
    f: dict[str, dict[str, Any]] = {
        "action": {"dtype": "float32", "shape": [len(d.action_names)], "names": list(d.action_names)},
        "observation.state": {"dtype": "float32", "shape": [len(d.state_names)], "names": list(d.state_names)},
        "intervention": {"dtype": "bool", "shape": [len(d.arms)], "names": None if one else list(d.arms)},
        "control_source": {"dtype": "string", "shape": [len(d.arms)], "names": None if one else list(d.arms)},
    }
    for k, dt in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                  ("index", "int64"), ("task_index", "int64")):
        f[k] = {"dtype": dt, "shape": [1], "names": None}
    return f


def _stat(a: np.ndarray) -> dict[str, list]:
    a = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(), "count": [len(a)]}


def _tasks_table(tasks: list[str]) -> pa.Table:
    """``meta/tasks.parquet`` as pandas writes a frame indexed by the task string, so ``pd.read_parquet`` gives
    the same index, with no pandas needed here."""
    cols = [{"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64",
             "metadata": None},
            {"name": "task", "field_name": "task", "pandas_type": "unicode", "numpy_type": "object",
             "metadata": None}]
    pandas_meta = {"index_columns": ["task"],
                   "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode",
                                       "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}],
                   "columns": cols, "creator": {"library": "pyarrow", "version": pa.__version__},
                   "pandas_version": "2.0.0"}
    t = pa.table({"task_index": pa.array(range(len(tasks)), type=pa.int64()), "task": pa.array(tasks, pa.string())})
    return t.replace_schema_metadata({b"pandas": json.dumps(pandas_meta).encode()})


def write(d: ExportData, out: Path, *, sources: dict[str, tuple[str, str]]) -> dict[str, Any]:
    """Write ``d`` at ``out``. ``sources`` maps each exported episode id to its (source, provenance); an episode
    missing from it is refused, never written as one source or another."""
    missing = sorted({e.episode_id for e in d.episodes} - set(sources))
    if missing:
        raise ExportRefused([f"episode {m}: its source is unknown, so the export cannot say where it came from"
                             for m in missing])
    tasks = d.tasks
    task_index = {t: i for i, t in enumerate(tasks)}
    (out / "meta" / "episodes").mkdir(parents=True)
    pq.write_table(_tasks_table(tasks), out / TASKS_PATH)

    # data files: many episodes each, rolled at the size limit, one row group per episode
    row_bytes = 4 * (len(d.action_names) + len(d.state_names) + 1) + 8 * 4 + 1 * len(d.arms)
    eps_rows, side, writer, file_no, file_bytes = [], [], None, -1, 0
    frame_no = 0
    all_action, all_state, all_int = [], [], []
    for k, e in enumerate(d.episodes):
        n = len(e)
        if writer is None or file_bytes + row_bytes * n >= DATA_FILE_MB * 1024 * 1024:
            if writer is not None:
                writer.close()
            file_no += 1
            file_bytes = 0
            path = out / DATA_PATH.format(chunk_index=file_no // CHUNK_SIZE, file_index=file_no % CHUNK_SIZE)
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(path, _data_schema(d))
        fi = np.arange(n, dtype=np.int64)
        table = pa.table({
            "action": vector(e.action, pa.float32()), "observation.state": vector(e.state, pa.float32()),
            "intervention": vector(e.intervention, pa.bool_()),
            "control_source": vector(e.source.astype(str), pa.string()),
            "timestamp": pa.array((fi / d.fps).astype(np.float32)), "frame_index": pa.array(fi),
            "episode_index": pa.array(np.full(n, k, dtype=np.int64)),
            "index": pa.array(np.arange(frame_no, frame_no + n, dtype=np.int64)),
            "task_index": pa.array(np.full(n, task_index[e.task], dtype=np.int64)),
        }, schema=_data_schema(d))
        writer.write_table(table)
        file_bytes += row_bytes * n
        eps_rows.append({"episode_index": k, "tasks": [e.task], "length": n, "dataset_from_index": frame_no,
                         "dataset_to_index": frame_no + n, "data/chunk_index": file_no // CHUNK_SIZE,
                         "data/file_index": file_no % CHUNK_SIZE, "meta/episodes/chunk_index": 0,
                         "meta/episodes/file_index": 0})
        for j, arm in enumerate(d.arms):
            side.append(pa.table({
                "episode_index": pa.array(np.full(n, k, dtype=np.int64)), "frame_index": pa.array(fi),
                "arm": pa.array([arm] * n, pa.string()), "step": pa.array(e.step[:, j]),
                "time_ns": pa.array(e.time_ns), "segment": pa.array(np.full(n, e.segment, dtype=np.int64)),
                "takeover_phase": pa.array(e.phase[:, j].tolist(), pa.string()),
                "control_source": pa.array(e.source[:, j].tolist(), pa.string()),
                "episode_id": pa.array([e.episode_id] * n, pa.string()),
                "commanded": pa.array([c.tolist() for c in e.commanded[:, _arm_cols(d, j)]], pa.list_(pa.float32()))}))
        frame_no += n
        all_action.append(e.action)
        all_state.append(e.state)
        all_int.append(e.intervention)
    if writer is not None:
        writer.close()
    ep_table = pa.table({
        "episode_index": pa.array([r["episode_index"] for r in eps_rows], pa.int64()),
        "tasks": pa.array([r["tasks"] for r in eps_rows], pa.list_(pa.string())),
        "length": pa.array([r["length"] for r in eps_rows], pa.int64()),
        **{c: pa.array([r[c] for r in eps_rows], pa.int64()) for c in
           ("dataset_from_index", "dataset_to_index", "data/chunk_index", "data/file_index",
            "meta/episodes/chunk_index", "meta/episodes/file_index")},
        "rplat_episode_id": pa.array([e.episode_id for e in d.episodes], pa.string()),
        "episode_source": pa.array([sources[e.episode_id][0] for e in d.episodes], pa.string()),
        "provenance": pa.array([sources[e.episode_id][1] for e in d.episodes], pa.string()),
        "action_source": pa.array([e.action_source for e in d.episodes], pa.string()),
        "recorded_hz": pa.array([e.stated_hz for e in d.episodes], pa.float64())})
    ep_path = out / EPISODES_PATH.format(chunk_index=0, file_index=0)
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(ep_table, ep_path)
    pq.write_table(pa.concat_tables(side), out / FRAMES_TABLE)

    fi_all = np.concatenate([np.arange(len(e), dtype=np.float64) for e in d.episodes])
    ep_all = np.concatenate([np.full(len(e), k, dtype=np.float64) for k, e in enumerate(d.episodes)])
    stats = {"action": _stat(np.concatenate(all_action)), "observation.state": _stat(np.concatenate(all_state)),
             "intervention": _stat(np.concatenate(all_int).astype(np.float64)),
             "timestamp": _stat(fi_all / d.fps), "frame_index": _stat(fi_all), "episode_index": _stat(ep_all),
             "index": _stat(np.arange(frame_no, dtype=np.float64)),
             "task_index": _stat(np.concatenate([np.full(len(e), task_index[e.task], dtype=np.float64)
                                                 for e in d.episodes]))}
    (out / "meta" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    info = {"codebase_version": CODEBASE_VERSION, "robot_type": d.robot_type, "total_episodes": len(d.episodes),
            "total_frames": frame_no, "total_tasks": len(tasks), "chunks_size": CHUNK_SIZE,
            "data_files_size_in_mb": DATA_FILE_MB, "video_files_size_in_mb": VIDEO_FILE_MB, "fps": d.fps,
            "splits": {"train": f"0:{len(d.episodes)}"}, "data_path": DATA_PATH, "video_path": None,
            "features": _features(d), "source": _dataset_source(d, sources), "action_source": d.action_source,
            "recorded_rates_hz": d.recorded_rates}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"codebase_version": CODEBASE_VERSION, "data_files": file_no + 1, "side_table": FRAMES_TABLE,
            "source_episodes": len(d.source_episodes), "split_at_gaps": len(d.gaps)}


def _dataset_source(d: ExportData, sources: dict[str, tuple[str, str]]) -> str:
    """``info.json``'s ``source``: the one source every episode shares, else ``mixed``."""
    found = {sources[e.episode_id][0] for e in d.episodes}
    return found.pop() if len(found) == 1 else "mixed"


def _arm_cols(d: ExportData, j: int) -> slice:
    """The columns of arm ``j`` in the concatenated action."""
    if len(d.arms) == 1:
        return slice(None)
    idx = [i for i, n in enumerate(d.action_names) if n.startswith(f"{d.arms[j]}/")]
    return slice(idx[0], idx[-1] + 1)


def _data_schema(d: ExportData) -> pa.Schema:
    def col(width: int, t: pa.DataType) -> pa.DataType:
        return t if width == 1 else pa.list_(t, width)

    return pa.schema([
        ("action", col(len(d.action_names), pa.float32())),
        ("observation.state", col(len(d.state_names), pa.float32())),
        ("intervention", col(len(d.arms), pa.bool_())),
        ("control_source", col(len(d.arms), pa.string())),
        ("timestamp", pa.float32()), ("frame_index", pa.int64()), ("episode_index", pa.int64()),
        ("index", pa.int64()), ("task_index", pa.int64())])


def export(ds, revision, out, *, fps: int | None = None):
    """Export ``revision`` (its train view) as a LeRobot v3.0 dataset at ``out``. Each episode's provenance is read
    from the same record the manifest reads (``Datasets.episode``), and its source is the manifest's too
    (``episode_source``: generated when any stored marker says so)."""
    from rplat.data.revision import episode_source

    def write_with_sources(d: ExportData, path: Path) -> dict[str, Any]:
        sources = {}
        seen: dict[str, str | None] = {}
        for eid in dict.fromkeys(e.episode_id for e in d.episodes):
            try:
                rec = ds.episode(eid)
                sources[eid] = (episode_source(ds, eid, seen), rec.rights.provenance)
            except KeyError as e:
                raise ExportRefused([f"episode {eid} is not in the index or the meta store"]) from e
        return write(d, path, sources=sources)

    return run_export(ds, revision, "lerobot", out, write_with_sources, fps=fps)
