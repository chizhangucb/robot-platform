"""In-memory trainer: counts frames and writes a small JSON artifact."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rplat.slots import CostEstimate, Trainer, TrainResult, register


@register("trainer", "fake")
class FakeTrainer(Trainer):
    """Writes model.json with the frame count. Free. Tests only."""

    CAPABILITIES = frozenset({"finetune"})
    FAKE = True

    def example_dataset(self, workdir: Path) -> str:
        d = Path(workdir) / "dataset"
        d.mkdir(parents=True, exist_ok=True)
        (d / "frames.json").write_text(json.dumps({"frames": 120}))
        return str(d)

    def estimate_cost(self, recipe: Mapping[str, Any], num_frames: int) -> CostEstimate:
        if num_frames < 0:
            raise ValueError("num_frames must be >= 0")
        return CostEstimate(0.0, "estimate", "the fake trainer runs in process and costs nothing")

    def train(self, recipe: Mapping[str, Any], dataset_dir: str, out_dir: str,
              base_artifact: str | None = None) -> TrainResult:
        frames = json.loads((Path(dataset_dir) / "frames.json").read_text())["frames"]
        base = None
        if base_artifact is not None:
            base = json.loads(Path(base_artifact).read_text())
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        art = out / "model.json"
        seen = frames + (base["frames_seen"] if base else 0)
        art.write_text(json.dumps({"kind": "fake_model", "recipe": dict(recipe), "frames_seen": seen,
                                   "base": base_artifact}))
        return TrainResult(artifact_path=str(art), metrics={"loss": 1.0 / (1 + seen), "frames": float(frames)},
                           cost_usd=0.0, log=f"trained on {frames} frames")
