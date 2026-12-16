"""distill: a student network fit to a teacher checkpoint's chunks (rung 6).

The teacher (``base_artifact``, the station's promoted checkpoint in a round) is run on every state of the dataset
the way the station runs it (``_upper.teacher_rows``: its own normalization, clipped to its own action range). The
student, usually smaller, learns ``teacher_weight`` of the teacher's chunk plus the rest of the recorded chunk, in
the dataset's normalization, with the mix weights. The student is a ``bc_mlp`` network like any other checkpoint.

With no teacher the recorded chunk is the only target (plain bc at the student's size); the ladder's rung always
passes one. Deterministic for a fixed seed, dataset and teacher. Free: numpy on this machine.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rplat.adapters.trainer import _upper, bc
from rplat.slots import CostEstimate, Trainer, TrainResult, register

NAME = "distill"
EXTRA: dict[str, Any] = {"teacher_weight": (1.0, _upper._number(0.0, 1.0))}
TRAIN_KEYS = _upper.train_keys(EXTRA)


def check_recipe(recipe: Any) -> dict[str, Any]:
    return _upper.check_recipe(NAME, recipe, EXTRA)


def fit(info: Mapping[str, Any], arrays: Mapping[str, Any], r: Mapping[str, Any],
        teacher: tuple[dict[str, Any], list[Any]] | None) -> tuple[list[Any], dict]:
    import numpy as np

    from rplat.adapters.policy.bc_mlp import forward, init_weights

    x, y, (_, _, asd) = bc.inputs_and_targets(info, arrays, r["horizon"])
    n, H = len(info["joints"]), r["horizon"]
    state = arrays["state"]
    target, yt = y, None
    if teacher is not None:
        rows = _upper.teacher_rows(teacher[0], teacher[1], state)
        yt = ((rows - state[:, None, :]) / asd).reshape(len(state), H * n)
        a = r["teacher_weight"]
        target = a * yt + (1.0 - a) * y
    w = arrays["weight"].astype(np.float64)
    w = w / w.mean()
    params = init_weights([n, *r["hidden"], H * n], r["seed"])
    last = bc.train_mlp(params, x, target, w, seed=r["seed"], steps=r["steps"], batch_size=r["batch_size"],
                        lr=r["lr"])
    out = {"loss": bc.weighted_loss(params, x, target, w), "last_batch_loss": last, "frames": float(len(x)),
           "episodes": float(len(np.unique(arrays["episode"]))), "steps": float(r["steps"]),
           "data_loss": float(np.mean(w[:, None] * (forward(params, x) - y) ** 2))}
    if yt is not None:
        out["teacher_gap"] = float(np.mean(w[:, None] * (forward(params, x) - yt) ** 2))
    return params, out


@register("trainer", NAME)
class DistillTrainer(Trainer):
    """A student bc_mlp network fit to a teacher checkpoint's chunks on the dataset's states. Free."""

    CAPABILITIES = frozenset({"finetune"})

    def example_dataset(self, workdir: Path) -> str:
        return _upper.example_labeled_dataset(workdir, NAME)

    def estimate_cost(self, recipe: Mapping[str, Any], num_frames: int) -> CostEstimate:
        check_recipe(recipe)
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 0:
            raise ValueError("num_frames must be a whole number >= 0")
        return CostEstimate(0.0, "estimate", "numpy on this machine's CPU: no charge")

    def train(self, recipe: Mapping[str, Any], dataset_dir: str, out_dir: str,
              base_artifact: str | None = None) -> TrainResult:
        r = check_recipe(recipe)
        info, arrays, sha = bc.load_dataset(dataset_dir)
        teacher, teacher_sha = None, None
        if base_artifact is not None:
            h, a, teacher_sha = _upper.read_base(base_artifact, info, r["horizon"], "teacher")
            teacher = (h, a)
        t0 = time.perf_counter()
        params, metrics = fit(info, arrays, r, teacher)
        return _upper.write_artifact(NAME, info, r, params, metrics, sha, out_dir, time.perf_counter() - t0,
                                     base_sha=teacher_sha)


def main(argv: list[str] | None = None) -> int:
    return _upper.job_main(DistillTrainer(), argv)


JOB_CODE = "import sys; from rplat.adapters.trainer.distill import main; sys.exit(main(sys.argv[1:]))"
