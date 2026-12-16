"""recap_lite: advantage-weighted behaviour cloning from episode outcomes (rung 4).

RECAP trains a value function on outcomes and conditions the policy on whether an action was better than expected.
``bc_mlp`` has no conditioning input, so the lite version weighs instead: a value network is fit to the discounted
outcome on the normalized state, and each frame weighs ``exp(advantage / beta)``, capped at ``max_weight``, times its
mix weight (``_upper.advantage_weights``). Failed episodes train too: their frames weigh less than expected, never
more. An episode with no known outcome refuses the run. The policy network, targets and optimizer are rung 1's.
Deterministic for a fixed seed and dataset. Free: numpy on this machine.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rplat.adapters.trainer import _upper, bc
from rplat.slots import CostEstimate, Trainer, TrainResult, register

NAME = "recap_lite"
EXTRA: dict[str, Any] = dict(_upper.ADVANTAGE_KEYS)
TRAIN_KEYS = _upper.train_keys(EXTRA)


def check_recipe(recipe: Any) -> dict[str, Any]:
    return _upper.check_recipe(NAME, recipe, EXTRA)


def fit(info: Mapping[str, Any], arrays: Mapping[str, Any], r: Mapping[str, Any]) -> tuple[list[Any], dict]:
    import numpy as np

    from rplat.adapters.policy.bc_mlp import init_weights

    x, y, _ = bc.inputs_and_targets(info, arrays, r["horizon"])
    mix = arrays["weight"].astype(np.float64)
    w, adv = _upper.advantage_weights(info, arrays, x, mix / mix.mean(), r)
    n = len(info["joints"])
    params = init_weights([n, *r["hidden"], r["horizon"] * n], r["seed"])
    last = bc.train_mlp(params, x, y, w, seed=r["seed"], steps=r["steps"], batch_size=r["batch_size"], lr=r["lr"])
    return params, {"loss": bc.weighted_loss(params, x, y, w), "last_batch_loss": last, "frames": float(len(x)),
                    "episodes": float(len(np.unique(arrays["episode"]))), "steps": float(r["steps"]), **adv}


@register("trainer", NAME)
class RecapLiteTrainer(Trainer):
    """bc weighted by each frame's advantage over a value baseline fit to episode outcomes. Free."""

    CAPABILITIES = frozenset()

    def example_dataset(self, workdir: Path) -> str:
        return _upper.example_labeled_dataset(workdir, NAME)

    def estimate_cost(self, recipe: Mapping[str, Any], num_frames: int) -> CostEstimate:
        check_recipe(recipe)
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 0:
            raise ValueError("num_frames must be a whole number >= 0")
        return CostEstimate(0.0, "estimate", "numpy on this machine's CPU: no charge")

    def train(self, recipe: Mapping[str, Any], dataset_dir: str, out_dir: str,
              base_artifact: str | None = None) -> TrainResult:
        if base_artifact is not None:
            raise self._unsupported("finetune")
        r = check_recipe(recipe)
        info, arrays, sha = bc.load_dataset(dataset_dir)
        t0 = time.perf_counter()
        params, metrics = fit(info, arrays, r)
        return _upper.write_artifact(NAME, info, r, params, metrics, sha, out_dir, time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    return _upper.job_main(RecapLiteTrainer(), argv)


JOB_CODE = "import sys; from rplat.adapters.trainer.recap_lite import main; sys.exit(main(sys.argv[1:]))"
