"""residual_rl: a residual head over a frozen base checkpoint, fit offline with advantage weights (rung 5).

The base (``base_artifact``, the station's promoted checkpoint in a round) stays as it is. Its network is rewritten
into this dataset's normalization (``_upper.fold_norm``, exact), and a head of the same depth learns what the base
gets wrong: the chunk target minus the base's chunk, each frame weighted by its advantage as in ``recap_lite``. The
head's last layer starts at zero, so training starts from the base itself. Base and head are packed as one
``bc_mlp`` network (``_upper.merge``: hidden layers side by side, outputs summed), so the checkpoint runs on the
station like any other.

This is offline RL: the signal is the recorded outcomes, not new rollouts. A trainer reads a dataset directory and
never drives a simulator; fresh experience comes from the round's collect step. With no base the head is the whole
policy (an advantage-weighted bc); the ladder's rung always passes one. Deterministic for a fixed seed, dataset and
base. Free: numpy on this machine.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rplat.adapters.trainer import _upper, bc
from rplat.slots import CostEstimate, Trainer, TrainResult, register

NAME = "residual_rl"
EXTRA: dict[str, Any] = dict(_upper.ADVANTAGE_KEYS)
TRAIN_KEYS = _upper.train_keys(EXTRA)


def check_recipe(recipe: Any) -> dict[str, Any]:
    return _upper.check_recipe(NAME, recipe, EXTRA)


def fit(info: Mapping[str, Any], arrays: Mapping[str, Any], r: Mapping[str, Any],
        base: tuple[dict[str, Any], list[Any]] | None) -> tuple[list[Any], dict]:
    import numpy as np

    from rplat.adapters.policy.bc_mlp import forward, init_weights

    x, y, _ = bc.inputs_and_targets(info, arrays, r["horizon"])
    mix = arrays["weight"].astype(np.float64)
    w, adv = _upper.advantage_weights(info, arrays, x, mix / mix.mean(), r)
    n = len(info["joints"])
    folded = None
    if base is not None:
        folded = _upper.fold_norm(base[0], base[1], info["norm"])
        if len(folded) != 2 * (len(r["hidden"]) + 1):
            raise ValueError(f"the base has {len(folded) // 2 - 1} hidden layers and the recipe's head "
                             f"{len(r['hidden'])}: a residual head has the base's depth")
    base_pred = forward(folded, x) if folded is not None else np.zeros_like(y)
    head = init_weights([n, *r["hidden"], r["horizon"] * n], r["seed"])
    head[-2][:] = 0.0  # start from the base: the head adds nothing until it has learned something
    last = bc.train_mlp(head, x, y - base_pred, w, seed=r["seed"], steps=r["steps"], batch_size=r["batch_size"],
                        lr=r["lr"])
    params = _upper.merge(folded, head) if folded is not None else head
    base_loss = float(np.mean(w[:, None] * (base_pred - y) ** 2))
    return params, {"loss": bc.weighted_loss(params, x, y, w), "base_loss": base_loss, "last_batch_loss": last,
                    "frames": float(len(x)), "episodes": float(len(np.unique(arrays["episode"]))),
                    "steps": float(r["steps"]), **adv}


@register("trainer", NAME)
class ResidualRlTrainer(Trainer):
    """A residual head over a frozen base, advantage weighted, packed with the base as one bc_mlp network. Free."""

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
        base, base_sha = None, None
        if base_artifact is not None:
            h, a, base_sha = _upper.read_base(base_artifact, info, r["horizon"], "base")
            base = (h, a)
        t0 = time.perf_counter()
        params, metrics = fit(info, arrays, r, base)
        return _upper.write_artifact(NAME, info, r, params, metrics, sha, out_dir, time.perf_counter() - t0,
                                     base_sha=base_sha)


def main(argv: list[str] | None = None) -> int:
    return _upper.job_main(ResidualRlTrainer(), argv)


JOB_CODE = "import sys; from rplat.adapters.trainer.residual_rl import main; sys.exit(main(sys.argv[1:]))"
