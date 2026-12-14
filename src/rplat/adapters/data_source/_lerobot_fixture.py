"""A tiny LeRobot dataset written to disk, for tests and the conformance run. Never used for real data."""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def write_dataset(root: Path, *, episodes: int = 3, frames: int = 10, fps: float = 30.0, layout: str = "v3",
                  license: str | None = "apache-2.0", joints: Sequence[str] = JOINTS, suffix: str = ".pos",
                  task: str = "pick the cube", robot_type: str = "so101_follower", readme: bool = True,
                  state_names: Sequence[str] | None = None, video: bool = True, unit: str | None = "radians",
                  source: str | None = "real", info_license: str | None = None) -> Path:
    """Write ``episodes`` episodes of ``frames`` frames. State swings smoothly within +-1.5 rad; action leads it a little. ``layout``
    is ``v3`` (one parquet for all episodes, tasks.parquet) or ``v2`` (one parquet per episode, tasks.jsonl)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    n = len(joints)
    names = [f"{j}{suffix}" for j in joints]
    snames = list(state_names) if state_names is not None else names
    feats: dict = {
        "action": {"dtype": "float32", "shape": [n], "names": names, "fps": fps},
        "observation.state": {"dtype": "float32", "shape": [n], "names": snames, "fps": fps},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    if unit:  # the dataset states its unit; a test of a dataset that does not passes unit=None
        feats["action"]["unit"] = feats["observation.state"]["unit"] = unit
    if video:
        feats["observation.images.up"] = {"dtype": "video", "shape": [48, 64, 3], "names": ["height", "width", "channels"]}
    info = {"codebase_version": "v3.0" if layout == "v3" else "v2.1", "robot_type": robot_type,
            "total_episodes": episodes, "total_frames": episodes * frames, "total_tasks": 1, "fps": fps,
            "features": feats}
    if source:
        info["source"] = source
    if info_license:
        info["license"] = info_license
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    rows = {"timestamp": [], "frame_index": [], "episode_index": [], "index": [], "task_index": [],
            "observation.state": [], "action": []}
    per_ep = []
    k = 0
    for e in range(episodes):
        one = {key: [] for key in rows}
        for i in range(frames):
            q = np.array([0.6 * (1 + 0.1 * j) * math.sin(2 * math.pi * i / max(frames, 2)) + 0.01 * e
                          for j in range(n)], dtype=np.float32)
            for d in (rows, one):
                d["timestamp"].append(np.float32(i / fps))
                d["frame_index"].append(i)
                d["episode_index"].append(e)
                d["index"].append(k)
                d["task_index"].append(0)
                d["observation.state"].append(q.tolist())
                d["action"].append((q + 0.02).tolist())
            k += 1
        per_ep.append(one)

    def table(d: dict) -> "pa.Table":
        return pa.table({"timestamp": pa.array(d["timestamp"], pa.float32()),
                         "frame_index": pa.array(d["frame_index"], pa.int64()),
                         "episode_index": pa.array(d["episode_index"], pa.int64()),
                         "index": pa.array(d["index"], pa.int64()),
                         "task_index": pa.array(d["task_index"], pa.int64()),
                         "observation.state": pa.array(d["observation.state"], pa.list_(pa.float32())),
                         "action": pa.array(d["action"], pa.list_(pa.float32()))})

    if layout == "v3":
        (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        pq.write_table(table(rows), root / "data" / "chunk-000" / "file-000.parquet")
        pq.write_table(pa.table({"task_index": pa.array([0], pa.int64()), "__index_level_0__": pa.array([task])}),
                       root / "meta" / "tasks.parquet")
    else:
        (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        for e, one in enumerate(per_ep):
            pq.write_table(table(one), root / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
        (root / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n")
    if readme:
        head = f"---\nlicense: {license}\ntags:\n- LeRobot\n---\n" if license else "---\ntags:\n- LeRobot\n---\n"
        (root / "README.md").write_text(head + "\nA fixture dataset.\n")
    return root
