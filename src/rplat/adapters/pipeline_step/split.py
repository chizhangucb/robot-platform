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
    on the same side, so train and eval never share a session or an origin. An episode from a held-out session
    (``held_sessions``, supplied by the runner: the held-out sessions of this recipe, whose episodes the runner
    puts in the eval split) or a held-out episode is dropped here. Held-out sessions count as eval sessions: of
    the ``n`` sessions in all, ``round(eval_fraction * n)`` (at least one, at most all but one) are eval, the
    held-out ones first and the rest from the pool, ranked by a seeded hash. At least one pool session trains.
    Asking for both train and eval from fewer than two sessions in all is refused with a ValueError. An episode
    flagged invalid, test only or forced handoff is refused: dropped from both splits, with the flag.

    Generated data trains, never scores: a session holding a generated episode (``rplat twin generate``), or one
    the runner names in ``generated_sessions`` (``rplat.data.revision.generated_reason``, every marker the stores
    hold), goes to train whole and is not counted among the sessions ``eval_fraction`` divides, so eval is drawn
    from captured sessions only. An ``eval_fraction`` above 0 that would leave eval empty (no captured session to
    draw and none held out) is refused by name, never a quiet split with no eval. Artifacts: ``splits`` (name,
    role, episode ids)."""

    OPERATION = "split"
    VERSION = 5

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
        set_aside: set[str] = set(held_sessions)
        for ep in episodes:
            bad = [x for x in REFUSED if x in ep.validity_flags]
            if bad:
                dropped[ep.id] = f"flagged {bad[0]}: refused by the split"
            elif ep.session_id in held_sessions or ep.id in held or ep.derived_from in held:
                dropped[ep.id] = "held out: scored only, set aside by the runner"
                set_aside.add(ep.session_id)
            else:
                keep.append(ep)
        generated = {e.session_id for e in keep if e.source == "generated"}  # these train, whole
        generated |= set(params.get("generated_sessions", ())) & {e.session_id for e in keep}
        sessions = sorted({e.session_id for e in keep} - set_aside - generated)
        total = len(sessions) + len(set_aside)
        if 0.0 < f < 1.0 and (total < 2 or not sessions):
            extra = f", besides {len(generated)} generated, which only train" if generated else ""
            raise ValueError(f"cannot split {total} session{'s' if total != 1 else ''} ({len(sessions)} not held out"
                             f"{extra}) into train and eval: the unit of separation is the raw session, so give at "
                             "least two captured sessions with one not held out, or set eval_fraction to 0 or 1")
        ranked = sorted(sessions, key=lambda s: hashlib.sha256(f"{p['seed']}:{s}".encode()).hexdigest())
        if f >= 1.0:
            n_eval = len(sessions)
        elif f <= 0.0:
            n_eval = 0
        else:  # eval sessions in all, held-out ones included, then the ones still to take from the pool
            want = min(max(round(f * total), 1), total - 1)
            n_eval = min(max(want - len(set_aside), 0), len(sessions) - 1)
        if f > 0.0 and n_eval == 0 and not set_aside:
            extra = f" ({len(generated)} generated, which only train)" if generated else ""
            raise ValueError(f"eval_fraction {f:g} asks for an eval split, but no session can score: "
                             f"{len(sessions)} captured session(s) not held out{extra}. Give captured sessions, or "
                             "set eval_fraction to 0 for a revision with no eval split")
        eval_sessions = set(ranked[:n_eval])
        train = [e.id for e in keep if e.session_id not in eval_sessions]
        ev = [e.id for e in keep if e.session_id in eval_sessions]
        splits = [{"name": "train", "role": "train", "episode_ids": train},
                  {"name": "eval", "role": "eval", "episode_ids": ev}]
        return StepOutput(kept=tuple(train + ev), dropped=dropped,
                          artifacts={"splits": splits, "train": len(train), "eval": len(ev)})
