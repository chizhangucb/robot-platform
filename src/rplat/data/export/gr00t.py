"""GR00T flavoured LeRobot dataset (v2.1 layout), a minimal writer in plain Python.

NVIDIA GR00T reads a LeRobot v2.1 dataset plus ``meta/modality.json``, which says which slice of
``observation.state`` and ``action`` is which arm. This writes exactly that: ``meta/info.json``,
``meta/episodes.jsonl``, ``meta/tasks.jsonl``, ``meta/modality.json`` and one parquet per episode. No GR00T code
is imported (none is available offline), so ``tests/data/test_export.py`` checks it by reading it back. Timestamps are
the real capture times (``capture_time_ns``, and ``timestamp`` as seconds from the first frame of the piece), the
action is the applied action (or, for a LeRobot import, the commanded one, labelled: ``info.json`` ``action_source``
and ``recorded_rates_hz`` as in the LeRobot writer), and an episode with a gap is split into gap-free episodes (see
``base``). There are
no video streams (the training view carries no images), so ``modality.json`` has an empty ``video`` section.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rplat.data.export.base import ExportData, run_export
from rplat.data.export.lerobot_v3 import vector

CODEBASE_VERSION = "v2.1"
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
CHUNK = 1000
ANNOTATION = "annotation.human.action.task_description"


def _slices(names: tuple[str, ...], arms: tuple[str, ...]) -> dict[str, dict[str, int]]:
    if len(arms) == 1:
        return {arms[0]: {"start": 0, "end": len(names)}}
    out: dict[str, dict[str, int]] = {}
    for a in arms:
        idx = [i for i, n in enumerate(names) if n.startswith(f"{a}/")]
        out[a] = {"start": idx[0], "end": idx[-1] + 1}
    return out


def write(d: ExportData, out: Path) -> dict[str, Any]:
    (out / "meta").mkdir(parents=True)
    tasks = d.tasks
    tix = {t: i for i, t in enumerate(tasks)}
    frame_no = 0
    for k, e in enumerate(d.episodes):
        n = len(e)
        fi = np.arange(n, dtype=np.int64)
        done = np.zeros(n, dtype=bool)
        done[-1] = True
        t = pa.table({
            "observation.state": vector(e.state, pa.float32()), "action": vector(e.action, pa.float32()),
            "intervention": vector(e.intervention, pa.bool_()),
            "control_source": vector(e.source.astype(str), pa.string()),
            "timestamp": pa.array(((e.time_ns - e.time_ns[0]) / 1e9).astype(np.float32)),  # real, not i / fps
            "capture_time_ns": pa.array(e.time_ns), "frame_index": pa.array(fi),
            "episode_index": pa.array(np.full(n, k, dtype=np.int64)),
            "index": pa.array(np.arange(frame_no, frame_no + n, dtype=np.int64)),
            "task_index": pa.array(np.full(n, tix[e.task], dtype=np.int64)),
            ANNOTATION: pa.array(np.full(n, tix[e.task], dtype=np.int64)),
            "next.reward": pa.array(np.zeros(n, dtype=np.float32)), "next.done": pa.array(done)})
        p = out / DATA_PATH.format(episode_chunk=k // CHUNK, episode_index=k)
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, p)
        frame_no += n
    (out / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": k, "tasks": [e.task], "length": len(e), "episode_id": e.episode_id,
                            "segment": e.segment, "action_source": e.action_source, "recorded_hz": e.stated_hz})
                + "\n" for k, e in enumerate(d.episodes)), encoding="utf-8")
    (out / "meta" / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": i, "task": t}) + "\n" for i, t in enumerate(tasks)), encoding="utf-8")
    modality = {"state": _slices(d.state_names, d.arms), "action": _slices(d.action_names, d.arms), "video": {},
                "annotation": {"human.action.task_description": {}}}
    (out / "meta" / "modality.json").write_text(json.dumps(modality, indent=2), encoding="utf-8")
    vec = lambda names: {"dtype": "float32", "shape": [len(names)], "names": list(names)}  # noqa: E731
    info = {"codebase_version": CODEBASE_VERSION, "robot_type": d.robot_type, "total_episodes": len(d.episodes),
            "total_frames": frame_no, "total_tasks": len(tasks), "total_videos": 0, "total_chunks":
            (len(d.episodes) - 1) // CHUNK + 1, "chunks_size": CHUNK, "fps": d.fps,
            "splits": {"train": f"0:{len(d.episodes)}"}, "data_path": DATA_PATH, "video_path": None,
            "action_source": d.action_source, "recorded_rates_hz": d.recorded_rates,
            "features": {"observation.state": vec(d.state_names), "action": vec(d.action_names),
                         "intervention": {"dtype": "bool", "shape": [len(d.arms)],
                                          "names": None if len(d.arms) == 1 else list(d.arms)},
                         "control_source": {"dtype": "string", "shape": [len(d.arms)],
                                            "names": None if len(d.arms) == 1 else list(d.arms)},
                         "capture_time_ns": {"dtype": "int64", "shape": [1], "names": None},
                         "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                         "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                         "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                         "index": {"dtype": "int64", "shape": [1], "names": None},
                         "task_index": {"dtype": "int64", "shape": [1], "names": None},
                         ANNOTATION: {"dtype": "int64", "shape": [1], "names": None},
                         "next.reward": {"dtype": "float32", "shape": [1], "names": None},
                         "next.done": {"dtype": "bool", "shape": [1], "names": None}}}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"codebase_version": CODEBASE_VERSION, "reader": "minimal writer, checked by reading it back"}


def export(ds, revision, out, *, fps: int | None = None):
    return run_export(ds, revision, "gr00t", out, write, fps=fps)
