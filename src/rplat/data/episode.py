"""Episode array format: the contract between recording, the integrity gate, training
and export. One ``.npz`` per episode.

Keys (T = frames, J = joints):
  t             (T,)   float64  seconds since episode start
  joints        (T,J)  float32  follower joint positions (observation)
  action        (T,J)  float32  joint target actually sent (after System 0)
  raw_action    (T,J)  float32  what the policy/teleop asked for (before System 0)
  source        (T,)   uint8    FrameSource code: 0 auto, 1 pause, 2 human, 3 corrector
  intervention  (T,)   bool     True when a human drove this frame (LeRobot convention)
  state_extra   (T,K)  float32  optional low-dim state (e.g. object poses in sim), may be (T,0)
  img_<role>    (T,H,W,3) uint8 optional camera frames, small (training thumbnails)

A dataset directory is ``<dir>/episodes/<episode_id>.npz`` plus ``<dir>/meta.json``
({"revision_id", "task_id", "episodes": [{"id","source","weight","split"}], "joint_names"}).
Frames with source pause (1) never train.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SOURCE_CODES = {"auto": 0, "pause": 1, "human": 2, "corrector": 3}
SOURCE_NAMES = {v: k for k, v in SOURCE_CODES.items()}


@dataclass
class EpisodeArrays:
    t: np.ndarray
    joints: np.ndarray
    action: np.ndarray
    raw_action: np.ndarray
    source: np.ndarray
    intervention: np.ndarray
    state_extra: np.ndarray
    images: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.t.shape[0])

    def trainable_mask(self) -> np.ndarray:
        return self.source != SOURCE_CODES["pause"]

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        arrays: dict[str, Any] = dict(
            t=self.t, joints=self.joints.astype(np.float32), action=self.action.astype(np.float32),
            raw_action=self.raw_action.astype(np.float32), source=self.source.astype(np.uint8),
            intervention=self.intervention.astype(bool), state_extra=self.state_extra.astype(np.float32))
        for role, im in self.images.items():
            arrays[f"img_{role}"] = im.astype(np.uint8)
        np.savez_compressed(buf, **arrays)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "EpisodeArrays":
        z = np.load(io.BytesIO(data))
        imgs = {k[4:]: z[k] for k in z.files if k.startswith("img_")}
        return cls(t=z["t"], joints=z["joints"], action=z["action"], raw_action=z["raw_action"],
                   source=z["source"], intervention=z["intervention"], state_extra=z["state_extra"],
                   images=imgs)


class EpisodeBuilder:
    """Accumulates frames during recording."""

    def __init__(self, joint_dim: int, extra_dim: int = 0):
        self.J, self.K = joint_dim, extra_dim
        self.rows: list[tuple] = []
        self.images: dict[str, list[np.ndarray]] = {}

    def add(self, t: float, joints, action, raw_action, source: str, extra=None, images=None) -> None:
        extra = np.zeros(self.K) if extra is None else np.asarray(extra, float)
        self.rows.append((t, np.asarray(joints, float), np.asarray(action, float),
                          np.asarray(raw_action, float), SOURCE_CODES[source], extra))
        for role, im in (images or {}).items():
            self.images.setdefault(role, []).append(im)

    def build(self) -> EpisodeArrays:
        n = len(self.rows)
        if n == 0:
            z = np.zeros((0, self.J), np.float32)
            return EpisodeArrays(np.zeros(0), z, z, z, np.zeros(0, np.uint8), np.zeros(0, bool),
                                 np.zeros((0, self.K), np.float32))
        t, q, a, ra, s, ex = zip(*self.rows)
        src = np.array(s, np.uint8)
        return EpisodeArrays(
            t=np.array(t), joints=np.stack(q), action=np.stack(a), raw_action=np.stack(ra),
            source=src, intervention=np.isin(src, [SOURCE_CODES["human"], SOURCE_CODES["corrector"]]),
            state_extra=np.stack(ex).reshape(n, self.K),
            images={r: np.stack(v) for r, v in self.images.items() if len(v) == n})


def write_dataset_dir(out: str | Path, revision_id: str, task_id: str, joint_names: list[str],
                      episodes: list[tuple[str, str, float, str, bytes]]) -> Path:
    """episodes: (episode_id, source, weight, split, npz_bytes)."""
    out = Path(out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    meta = {"revision_id": revision_id, "task_id": task_id, "joint_names": joint_names, "episodes": []}
    for eid, source, weight, split, data in episodes:
        (out / "episodes" / f"{eid}.npz").write_bytes(data)
        meta["episodes"].append({"id": eid, "source": source, "weight": weight, "split": split})
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def read_dataset_dir(path: str | Path) -> tuple[dict[str, Any], dict[str, EpisodeArrays]]:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    eps = {e["id"]: EpisodeArrays.from_bytes((path / "episodes" / f"{e['id']}.npz").read_bytes())
           for e in meta["episodes"]}
    return meta, eps
