"""The stage advisor: reads a comparison (A08) and recommends continue, climb or stop. It only recommends.

It never starts a job, a round or a promotion, and it writes nothing: ``advise`` is a pure function of the
comparison, its plan and trials, the rung the candidate came from, and an optional target. A person (or A12's round,
with a person picking) acts on it.

Verdicts:

- **continue**: stay on this rung for another round. The candidate is confirmed better (this rung still pays), or the
  evidence is not in (an exploratory or unfinished comparison): never climb or stop on noise.
- **climb**: this rung has stalled: a finished, powered comparison shows no gain, or a loss. Go to the next rung.
- **stop**: the candidate meets the target success rate on a finished, powered comparison, or this rung stalled and no
  higher rung is built yet.

Guards, each refusing with its reason (``AdviceRefused``): a comparison whose numbers do not recompute from its plan
and trials (A08 ``validate_comparison`` with the settings it was saved with), or that rests on a judge that does not
count now (C09: not validated, or changed since; read from ``meta`` and ``index``), an unknown decision word, a comparison
made across a changed station snapshot, a rung that is not built, a target outside (0, 1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from rplat.improve.ladder import UnknownRung, next_rung, rung

VERDICTS = ("continue", "climb", "stop")


class AdviceRefused(ValueError):
    pass


@dataclass(frozen=True)
class Advice:
    verdict: str
    reasons: tuple[str, ...]
    comparison_id: str
    rung: int
    next_rung: int | None = None
    numbers: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "reasons": list(self.reasons), "comparison_id": self.comparison_id,
                "rung": self.rung, "next_rung": self.next_rung, "numbers": dict(self.numbers),
                "recommendation_only": True}


def advise(comparison: Any, *, rung_of_candidate: Any, plan: Any = None, trials: Any = None,
           settings: dict[str, Any] | None = None, target: float | None = None, meta: Any = None,
           index: Any = None) -> Advice:
    """Recommend continue, climb or stop for ``comparison``. It is first recomputed from its plan and trials and
    refused if it does not match (pass ``settings`` from ``settings_of``), or if a judge that scored them does not
    count now (its standing is read from ``meta`` and ``index``). With no ``plan`` they are the comparison's own,
    read from ``meta`` with the settings it was saved with; with neither, it is refused: a decision is never
    advised on without its judges' standing (C09 round 2)."""
    from rplat.eval.compare import ResultError, validate_comparison
    from rplat.schema.vocab import COMPARISON_DECISIONS

    try:
        r = rung(rung_of_candidate)
    except UnknownRung as e:
        raise AdviceRefused(str(e)) from None
    if target is not None and (isinstance(target, bool) or not isinstance(target, (int, float))
                               or not math.isfinite(target) or not 0 < target <= 1):
        raise AdviceRefused(f"target must be a success rate in (0, 1], got {target!r}")
    c = comparison
    if getattr(c, "decision", None) not in COMPARISON_DECISIONS:
        raise AdviceRefused(f"comparison {getattr(c, 'id', '?')}: unknown decision {getattr(c, 'decision', None)!r}")
    if not c.snapshot_digest_ok:
        raise AdviceRefused(f"comparison {c.id} ran across a changed station snapshot: no verdict on it")
    if plan is None:
        if trials is not None:
            raise AdviceRefused("trials were given without their plan: nothing to check them against")
        if meta is None:
            raise AdviceRefused(f"comparison {c.id}: no plan was given and no store to read its own from: the "
                                "standing of the judges it rests on cannot be checked")
        plan, trials, saved = _stored(meta, c)
        settings = saved if settings is None else settings
    try:
        validate_comparison(c, plan, trials, **(settings or {}), meta=meta, index=index)
    except (ResultError, ValueError) as e:
        raise AdviceRefused(f"comparison {c.id} does not check out against its plan and trials: {e}") from None
    nums = {"p_baseline": c.p_baseline, "p_candidate": c.p_candidate, "ci_diff": list(c.ci_diff),
            "decision": c.decision, "exploratory": c.exploratory, "pairs": c.n_candidate, "target": target}
    up = next_rung(r)
    if c.decision == "continue" or c.exploratory:
        why = "the comparison is not finished" if c.decision == "continue" else "the comparison is exploratory"
        return Advice("continue", (f"{why}: run more trials or another round on rung {r.number} before deciding",),
                      c.id, r.number, None, nums)
    if target is not None and c.p_candidate >= target and c.decision != "candidate_worse":
        return Advice("stop", (f"the candidate's success rate {c.p_candidate:.3f} meets the target {target:g}",),
                      c.id, r.number, None, nums)
    if c.decision == "candidate_better":
        lo, hi = c.ci_diff
        return Advice("continue", (f"rung {r.number} ({r.name}) still pays: the candidate is better, interval "
                                   f"[{lo:+.3f}, {hi:+.3f}]",), c.id, r.number, None, nums)
    stalled = ("no gain" if c.decision == "no_difference" else "a loss") + f" on rung {r.number} ({r.name})"
    if up is None:
        return Advice("stop", (f"{stalled}, and no rung above {r.number} is built yet (B02, C04)",), c.id,
                      r.number, None, nums)
    return Advice("climb", (f"{stalled}: climb to rung {up.number} ({up.name})",), c.id, r.number, up.number, nums)


def advise_stored(meta: Any, comparison_id: str, *, rung_of_candidate: Any, target: float | None = None,
                  index: Any = None) -> Advice:
    """``advise`` on a stored comparison, checked against its stored plan and trials, and the standing now of every
    judge that scored them (``index`` shows their sessions; without it a validated judge's trials are refused)."""
    from rplat.schema import Comparison

    c = meta.try_get(Comparison, comparison_id)
    if c is None:
        raise AdviceRefused(f"no comparison {comparison_id}")
    return advise(c, rung_of_candidate=rung_of_candidate, target=target, meta=meta, index=index)


def _stored(meta: Any, c: Any) -> tuple[Any, list[Any], dict[str, Any]]:
    """The comparison's own stored plan, its trials and the settings it was saved with."""
    from rplat.eval.compare import settings_of
    from rplat.schema import Trial, TrialPlan

    plan = meta.try_get(TrialPlan, c.plan_id)
    if plan is None or plan.workspace_id != c.workspace_id:
        raise AdviceRefused(f"comparison {c.id}: its plan {c.plan_id} is not stored")
    trials = [t for t in meta.find(Trial, plan_id=plan.id) if t.workspace_id == c.workspace_id]
    return plan, trials, settings_of(meta, c.id)
