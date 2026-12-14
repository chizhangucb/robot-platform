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
    """Divide episodes into a ``train`` and an ``eval`` split, by raw session.

    The unit is the session: every episode of one session (a captured episode and each trim of it included) falls
    on the same side, so train and eval never share a session or an origin. Sessions are ranked by a seeded hash
    and the first ``round(eval_fraction * n)`` (at least one, at most all but one) go to eval. Asking for both
    train and eval from fewer than two sessions is refused with a ValueError. An episode from a held-out session
    (``held_out_sessions``, supplied by the runner) is dropped here; the runner puts it in the eval split. An
    episode flagged invalid, test only or forced handoff is refused: dropped from both splits, with the flag.
    Artifacts: ``splits`` (name, role, episode ids)."""

    OPERATION = "split"
    VERSION = 2

    def example_params(self) -> Mapping[str, Any]:
        return {"eval_fraction": 0.0, "seed": 1}

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.data.derive import take

        p = take(params, DEFAULTS)
        f = p["eval_fraction"]
        if not 0.0 <= f <= 1.0:
            raise ValueError("eval_fraction is between 0 and 1")
        held = set(params.get("held_out", ()))
        held_sessions = set(params.get("held_sessions", ()))
        keep, dropped = [], {}
        for ep in episodes:
            bad = [x for x in REFUSED if x in ep.validity_flags]
            if bad:
                dropped[ep.id] = f"flagged {bad[0]}: refused by the split"
            elif ep.session_id in held_sessions or ep.id in held or ep.derived_from in held:
                dropped[ep.id] = "held out: scored only, set aside by the runner"
            else:
                keep.append(ep)
        sessions = sorted({e.session_id for e in keep})
        if 0.0 < f < 1.0 and len(sessions) < 2:
            raise ValueError(f"cannot split {len(sessions)} session into train and eval: the unit of separation is "
                             "the raw session, so give at least two sessions or set eval_fraction to 0 or 1")
        ranked = sorted(sessions, key=lambda s: hashlib.sha256(f"{p['seed']}:{s}".encode()).hexdigest())
        n_eval = len(sessions) if f >= 1.0 else (0 if f <= 0.0 else min(max(round(f * len(sessions)), 1), len(sessions) - 1))
        eval_sessions = set(ranked[:n_eval])
        train = [e.id for e in keep if e.session_id not in eval_sessions]
        ev = [e.id for e in keep if e.session_id in eval_sessions]
        splits = [{"name": "train", "role": "train", "episode_ids": train},
                  {"name": "eval", "role": "eval", "episode_ids": ev}]
        return StepOutput(kept=tuple(train + ev), dropped=dropped,
                          artifacts={"splits": splits, "train": len(train), "eval": len(ev)})
