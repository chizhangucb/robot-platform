"""The offline LeRobot v3.0 reader refuses what LeRobot would (self-check findings on C13): a reader that loads a
broken dataset proves nothing about the export it is meant to check."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lerobot_v3_reader import LeRobotFormatError, LeRobotV3Reader  # noqa: E402

N = 4


def write(root: Path, *, fps=30, ts=None, info=None, extra=None, action=None) -> Path:
    """A one-episode, four-frame dataset in LeRobot v3.0 layout; each keyword spoils one part."""
    features = {
        k: {"dtype": dt, "shape": [1], "names": None}
        for k, dt in (
            ("action", "float32"),
            ("timestamp", "float32"),
            ("frame_index", "int64"),
            ("episode_index", "int64"),
            ("index", "int64"),
            ("task_index", "int64"),
        )
    }
    meta = {
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": 1,
        "total_frames": N,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": features,
        **(info or {}),
    }
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(meta))
    tasks = pa.table({"task_index": pa.array([0], pa.int64()), "task": pa.array(["pick"])})
    pandas = {"index_columns": ["task"], "columns": [], "column_indexes": [], "pandas_version": "2.0.0"}
    pq.write_table(
        tasks.replace_schema_metadata({b"pandas": json.dumps(pandas).encode()}), root / "meta" / "tasks.parquet"
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "tasks": [["pick"]],
                "length": [N],
                "dataset_from_index": [0],
                "dataset_to_index": [N],
                "data/chunk_index": [0],
                "data/file_index": [0],
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    fi = np.arange(N, dtype=np.int64)
    cols = {
        "action": action if action is not None else pa.array(np.zeros(N, np.float32)),
        "timestamp": pa.array(np.asarray(fi / fps if ts is None else ts, dtype=np.float32)),
        "frame_index": pa.array(fi),
        "episode_index": pa.array(np.zeros(N, np.int64)),
        "index": pa.array(fi),
        "task_index": pa.array(np.zeros(N, np.int64)),
        **(extra or {}),
    }
    pq.write_table(pa.table(cols), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def test_a_well_formed_dataset_loads(tmp_path):
    r = LeRobotV3Reader(write(tmp_path))
    assert (r.num_episodes, r.num_frames, r[1]["task"]) == (1, N, "pick")


def test_exact_timestamps_load_at_any_fps(tmp_path):
    assert LeRobotV3Reader(write(tmp_path, fps=20000)).num_frames == N


@pytest.mark.parametrize(
    "name,kw,why",
    [
        ("nan timestamp", {"ts": [0.0, float("nan"), 2 / 30, 3 / 30]}, "timestamps are not finite"),
        ("timestamp a frame off", {"ts": [0.0, 2 / 30, 2 / 30, 3 / 30]}, "timestamps are off frame_index / fps"),
        ("chunks_size", {"info": {"chunks_size": -1}}, "chunks_size -1 is not a positive"),
        ("data file size", {"info": {"data_files_size_in_mb": 0}}, "data_files_size_in_mb 0 is not a positive"),
        (
            "video file size",
            {"info": {"video_files_size_in_mb": None}},
            "video_files_size_in_mb None is not a positive",
        ),
        (
            "undeclared column",
            {"extra": {"language_persistent": pa.array(["x"] * N)}},
            r"columns \['language_persistent'\] are not declared",
        ),
        ("wrong dtype", {"action": pa.array(np.ones(N, np.int64))}, "action is int64, declared float"),
    ],
)
def test_what_lerobot_refuses_is_refused_by_name(tmp_path, name, kw, why):
    with pytest.raises(LeRobotFormatError, match=why):
        LeRobotV3Reader(write(tmp_path, **kw))
