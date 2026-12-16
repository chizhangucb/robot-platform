"""RLDS steps, a minimal writer in plain Python.

RLDS (Reinforcement Learning Datasets) is a TFDS dataset of episodes, each a sequence of steps with
``observation``, ``action``, ``reward``, ``discount``, ``is_first``, ``is_last`` and ``is_terminal``. TensorFlow
and TFDS are not available offline and are never imported here, so this writes the same step schema as one parquet
file per episode under ``steps/`` plus ``rlds_features.json`` that a TFDS builder reads to make real TFRecords.
``tests/data/test_export.py`` checks it by reading it back. The action is the applied action (or, for a LeRobot
import, the commanded one, labelled ``action_source`` in ``rlds_features.json``), steps keep their real capture time, and an episode with a gap is split
into gap-free episodes (see ``base``). The standard intervention flag is carried as the step
field ``is_intervention`` (per arm, a list for several arms).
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


def write(d: ExportData, out: Path) -> dict[str, Any]:
    (out / "steps").mkdir(parents=True)
    for k, e in enumerate(d.episodes):
        n = len(e)
        first = np.zeros(n, dtype=bool)
        first[0] = True
        last = np.zeros(n, dtype=bool)
        last[-1] = True
        t = pa.table({
            "observation.state": vector(e.state, pa.float32()), "action": vector(e.action, pa.float32()),
            "reward": pa.array(np.zeros(n, dtype=np.float32)), "discount": pa.array(np.ones(n, dtype=np.float32)),
            "is_first": pa.array(first), "is_last": pa.array(last), "is_terminal": pa.array(last),
            "is_intervention": vector(e.intervention, pa.bool_()),
            "control_source": vector(e.source.astype(str), pa.string()),
            "capture_time_ns": pa.array(e.time_ns),
            "language_instruction": pa.array([e.task] * n, pa.string())})
        pq.write_table(t, out / "steps" / f"episode_{k:06d}.parquet")
    spec = {"fps": d.fps, "recorded_rates_hz": d.recorded_rates, "action_source": d.action_source, "arms": list(d.arms),
            "steps": {"observation.state": {"dtype": "float32", "shape": [len(d.state_names)],
                                            "names": list(d.state_names)},
                      "action": {"dtype": "float32", "shape": [len(d.action_names)], "names": list(d.action_names)},
                      "reward": "float32", "discount": "float32", "is_first": "bool", "is_last": "bool",
                      "is_terminal": "bool", "is_intervention": {"dtype": "bool", "shape": [len(d.arms)]},
                      "control_source": {"dtype": "string", "shape": [len(d.arms)]}, "capture_time_ns": "int64",
                      "language_instruction": "string"},
            "episodes": [{"file": f"steps/episode_{k:06d}.parquet", "episode_id": e.episode_id, "segment": e.segment,
                          "steps": len(e), "action_source": e.action_source, "recorded_hz": e.stated_hz}
                         for k, e in enumerate(d.episodes)]}
    (out / "rlds_features.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return {"reader": "minimal parquet writer of the RLDS step schema, checked by reading it back"}


def export(ds, revision, out, *, fps: int | None = None):
    return run_export(ds, revision, "rlds", out, write, fps=fps)
