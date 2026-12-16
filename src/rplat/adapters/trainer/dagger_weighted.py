"""dagger_weighted: behaviour cloning on aggregated data where a person's corrections weigh most (rung 3).

The DAgger idea as a weighting on the data a revision already holds (HG-DAgger style): the policy ran, a person
took over where it went wrong, and every such session is aggregated into the revision. Per frame, from its labels
(``bc.LABELED_VERSION``), times its mix weight:

- a person correcting (``human`` in ``takeover_start`` or ``correcting``): ``correction_weight``
- the policy's own frames: ``policy_weight``, and 0 for the ``pre_takeover_steps`` control steps before a takeover
  starts in that episode (the mistakes the person stepped in for never train)
- anything else (a teleop demo, a handback, a scripted skill): 1

A dataset where every frame weighs zero is refused. The network, targets and optimizer are rung 1's (``bc``), so the
artifact is a ``bc_mlp`` checkpoint. Deterministic for a fixed seed and dataset. Free: numpy on this machine.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rplat.adapters.trainer import _upper, bc
from rplat.slots import CostEstimate, Trainer, TrainResult, register

NAME = "dagger_weighted"
EXTRA: dict[str, Any] = {
    "correction_weight": (4.0, _upper._number(1.0, 1000.0)),
    "policy_weight": (0.5, _upper._number(0.0, 1.0)),
    "pre_takeover_steps": (15, _upper.WHOLE0),
}
TRAIN_KEYS = _upper.train_keys(EXTRA)


def check_recipe(recipe: Any) -> dict[str, Any]:
    return _upper.check_recipe(NAME, recipe, EXTRA)


def frame_weights(info: Mapping[str, Any], arrays: Mapping[str, Any], r: Mapping[str, Any]) -> tuple[Any, dict]:
    """The weight of every frame (mean 1) and how many frames each rule touched."""
    import numpy as np

    src = bc.label_of(info, arrays, "source")
    phase = bc.label_of(info, arrays, "phase")
    ep, step = arrays["episode"], arrays["step"]
    w = arrays["weight"].astype(np.float64).copy()
    corr = (src == "human") & np.isin(phase, list(_upper.CORRECTION_PHASES))
    pol = src == "policy"
    w[corr] *= r["correction_weight"]
    w[pol] *= r["policy_weight"]
    before = np.zeros(len(w), dtype=bool)
    if r["pre_takeover_steps"] > 0:
        for e in np.unique(ep[phase == "takeover_start"]):
            m = ep == e
            starts = np.unique(step[m & (phase == "takeover_start")])
            for s in starts:
                before |= m & pol & (step >= s - r["pre_takeover_steps"]) & (step < s)
    w[before] = 0.0
    if not np.any(w > 0):
        raise ValueError("every frame weighs zero (no correction, demo or kept policy frame): nothing to train on")
    return w / w.mean(), {"correction_frames": float(corr.sum()), "policy_frames": float(pol.sum()),
                          "dropped_before_takeover": float(before.sum())}


def fit(info: Mapping[str, Any], arrays: Mapping[str, Any], r: Mapping[str, Any]) -> tuple[list[Any], dict]:
    import numpy as np

    from rplat.adapters.policy.bc_mlp import init_weights

    x, y, _ = bc.inputs_and_targets(info, arrays, r["horizon"])
    w, counts = frame_weights(info, arrays, r)
    n = len(info["joints"])
    params = init_weights([n, *r["hidden"], r["horizon"] * n], r["seed"])
    last = bc.train_mlp(params, x, y, w, seed=r["seed"], steps=r["steps"], batch_size=r["batch_size"], lr=r["lr"])
    return params, {"loss": bc.weighted_loss(params, x, y, w), "last_batch_loss": last, "frames": float(len(x)),
                    "episodes": float(len(np.unique(arrays["episode"]))), "steps": float(r["steps"]), **counts}


@register("trainer", NAME)
class DaggerWeightedTrainer(Trainer):
    """bc with a person's corrections weighted up and the policy's mistakes before a takeover dropped. Free."""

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
    return _upper.job_main(DaggerWeightedTrainer(), argv)


JOB_CODE = "import sys; from rplat.adapters.trainer.dagger_weighted import main; sys.exit(main(sys.argv[1:]))"
