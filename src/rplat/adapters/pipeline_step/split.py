"""Pipeline step: split episodes into train and eval, grouped by where they came from."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PipelineStep, StepOutput, register

DEFAULTS = {"eval_fraction": 0.2, "seed": 0}
#: episodes with any of these never go into a split, train or eval
REFUSED = ("invalid", "test_only", "forced_handoff")


@register("pipeline_step", "split")
class Split(PipelineStep):
    """Divide episodes into a ``train`` and an ``eval`` split.

    Every episode of one capture (a captured episode and each trim of it) falls the same way: a seeded hash of its
    origin, under ``eval_fraction``, decides, so a trim of an eval episode cannot train. An episode from the
    held-out set (``held_out``, supplied by the runner) is dropped here; the runner puts it in the eval split.
    An episode flagged invalid, test only or forced handoff is refused: dropped from both splits, with the flag.
    Artifacts: ``splits`` (name, role, episode ids)."""

    OPERATION = "split"
    VERSION = 1

    def example_params(self) -> Mapping[str, Any]:
        return {"eval_fraction": 0.5, "seed": 1}

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.data.derive import take

        p = take(params, DEFAULTS, injected=("sessions", "roots", "held_out"))
        if not 0.0 <= p["eval_fraction"] <= 1.0:
            raise ValueError("eval_fraction is between 0 and 1")
        roots = params.get("roots", {})
        held = set(params.get("held_out", ()))
        train, ev, dropped = [], [], {}
        for ep in episodes:
            bad = [f for f in REFUSED if f in ep.validity_flags]
            root = roots.get(ep.id, ep.derived_from or ep.id)
            if bad:
                dropped[ep.id] = f"flagged {bad[0]}: refused by the split"
            elif root in held or ep.id in held:
                dropped[ep.id] = "held out: scored only, set aside by the runner"
            else:
                u = int(hashlib.sha256(f"{p['seed']}:{root}".encode()).hexdigest()[:8], 16) / 2**32
                (ev if u < p["eval_fraction"] else train).append(ep.id)
        splits = [{"name": "train", "role": "train", "episode_ids": train},
                  {"name": "eval", "role": "eval", "episode_ids": ev}]
        return StepOutput(kept=tuple(train + ev), dropped=dropped,
                          artifacts={"splits": splits, "train": len(train), "eval": len(ev)})
