"""Comparisons: paired results checked against their plan, with an interval, a decision and an honest label.

``compare`` takes the plan and the trials that ran under it. Before it counts anything it checks every trial
against the plan's spec (same plan, same contender, station and initial condition at that index, the plan's judge),
and refuses a result that breaks it. ``validate_comparison`` checks a stored comparison the same way: its sides
against its plan, and its numbers against the trials.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from rplat.eval import plan as _plan
from rplat.eval import sequential, stats
from rplat.schema import Comparison, Trial, TrialPlan

__all__ = ["compare", "validate_comparison", "CompareResult", "ResultError"]


class ResultError(ValueError):
    """A result that breaks its plan's spec."""


@dataclass(frozen=True)
class CompareResult:
    comparison: Comparison
    pairs: stats.Pairs
    pairs_planned: int
    pairs_pending: int  # pairs with no judged result yet
    sequential: sequential.SprtResult | None
    exploratory_reasons: tuple[str, ...]
    by_coverage: dict = field(default_factory=dict)  # "in" | "out" | "untagged" -> {"pairs", "diff"}


def _check_results(plan: TrialPlan, trials: Sequence[Trial]) -> dict[int, Trial]:
    by_index: dict[int, Trial] = {}
    specs = {s.index: s for s in plan.trials}
    for t in trials:
        if t.plan_id != plan.id:
            raise ResultError(f"trial {t.id} belongs to plan {t.plan_id}, not {plan.id}")
        if t.workspace_id != plan.workspace_id:
            raise ResultError(f"trial {t.id} is in another workspace than plan {plan.id}")
        spec = specs.get(t.index)
        if spec is None:
            raise ResultError(f"trial {t.id} has index {t.index}, which the plan does not have")
        if t.index in by_index:
            raise ResultError(f"two results for trial index {t.index}")
        if t.contender != spec.contender:
            raise ResultError(f"trial {t.index} ran {t.contender}, the plan says {spec.contender}")
        if t.station_id != spec.station_id:
            raise ResultError(f"trial {t.index} ran on {t.station_id}, the plan says {spec.station_id}")
        if t.initial_condition != spec.initial_condition:
            raise ResultError(f"trial {t.index} did not start from the plan's initial condition")
        if t.success is not None and plan.judge_id is not None and t.judge_id != plan.judge_id:
            raise ResultError(f"trial {t.index} was judged by {t.judge_id}, the plan says {plan.judge_id}")
        by_index[t.index] = t
    return by_index


def _decide_fixed(pairs: stats.Pairs, lo: float, hi: float) -> str:
    if lo > 0:
        return "candidate_better"
    if hi < 0:
        return "candidate_worse"
    return "no_difference"


def compare(plan: TrialPlan, trials: Sequence[Trial], baseline_id: str, candidate_id: str, *,
            twin_id: str | None = None, discordance: float = sequential.DEFAULT_DISCORDANCE) -> CompareResult:
    """The candidate minus the baseline over every complete, clean pair. Raises ``ValueError`` (a bad spec) or
    ``ResultError`` (results that break it)."""
    planned = _plan.check_spec(plan, baseline_id, candidate_id)
    by_index = _check_results(plan, trials)
    level = 1 - plan.alpha

    ordered: list[tuple[bool, bool]] = []
    excluded: list[str] = []
    pending = 0
    coverage: dict[str, list[tuple[bool, bool]]] = {"in": [], "out": [], "untagged": []}
    for _, specs in _plan.pairs_of(plan, baseline_id, candidate_id):
        got = {s.contender: by_index.get(s.index) for s in specs}
        a, b = got[baseline_id], got[candidate_id]
        present = [t for t in (a, b) if t is not None]
        if any(t.exception_ids for t in present):  # a skipped check leaves the pair out of a clean comparison
            excluded += [t.id for t in present]
            continue
        if a is None or b is None or a.success is None or b.success is None:
            pending += 1
            continue
        if a.in_coverage != b.in_coverage:
            raise ResultError(f"pair {specs[0].pair} is in coverage for one side only")
        pair = (bool(a.success), bool(b.success))
        ordered.append(pair)
        coverage["untagged" if a.in_coverage is None else "in" if a.in_coverage else "out"].append(pair)

    pairs = stats.tally([x for x, _ in ordered], [y for _, y in ordered])
    diff, lo, hi = stats.paired_diff_interval(pairs, level)
    p = stats.mcnemar_p(pairs)

    sprt = None
    reasons: list[str] = []
    done = pairs.n == planned and not pending
    if pairs.n == 0:
        decision = "continue"
        reasons.append("no complete pair yet")
    elif plan.sequential:
        d = sequential.design(plan.alpha, plan.min_effect, discordance)
        sprt = sequential.run(d, ordered)
        decision = sprt.decision
        if decision == "continue" and done:  # ran out of pairs: fall back to the interval, labelled
            decision = _decide_fixed(pairs, lo, hi)
            reasons.append("the sequential test reached no boundary in the planned pairs")
    elif done:
        decision = _decide_fixed(pairs, lo, hi)
    else:
        decision = "continue"
    if not done and decision == "continue":
        reasons.append(f"{pairs.n} of {planned} pairs judged")
    boundary = sprt is not None and sprt.decision != "continue"
    if not boundary and pairs.n:
        need = stats.pairs_needed(plan.min_effect, plan.alpha, discordance=max(pairs.discordance, plan.min_effect))
        if pairs.n < need:
            reasons.append(f"{pairs.n} pairs is under the {need} needed to see a {plan.min_effect:g} difference")
    exploratory = bool(reasons)

    comparison = Comparison(
        workspace_id=plan.workspace_id, plan_id=plan.id, baseline_id=baseline_id, candidate_id=candidate_id,
        n_baseline=pairs.n, n_candidate=pairs.n, p_baseline=pairs.p_baseline, p_candidate=pairs.p_candidate,
        ci_diff=(lo, hi), ci_level=level, p_value=p, decision=decision, exploratory=exploratory, twin_id=twin_id,
        excluded_trial_ids=tuple(excluded))
    split = {}
    for name, prs in coverage.items():
        if prs:
            pc = stats.tally([x for x, _ in prs], [y for _, y in prs])
            split[name] = {"pairs": pc.n, "diff": pc.diff}
    return CompareResult(comparison, pairs, planned, pending, sprt, tuple(reasons), split)


def validate_comparison(comparison: Comparison, plan: TrialPlan, trials: Sequence[Trial] | None = None, *,
                        tol: float = 1e-9) -> None:
    """Refuse a comparison that does not fit its plan: wrong plan, the same id on both sides, a side the plan does
    not run. With ``trials``, also recompute it and refuse numbers that differ."""
    if comparison.plan_id != plan.id:
        raise ResultError(f"comparison {comparison.id} is for plan {comparison.plan_id}, not {plan.id}")
    if comparison.workspace_id != plan.workspace_id:
        raise ResultError(f"comparison {comparison.id} is in another workspace than plan {plan.id}")
    _plan.check_spec(plan, comparison.baseline_id, comparison.candidate_id)
    if trials is None:
        return
    again = compare(plan, trials, comparison.baseline_id, comparison.candidate_id,
                    twin_id=comparison.twin_id).comparison
    for name in ("n_baseline", "n_candidate", "decision", "exploratory", "excluded_trial_ids"):
        if getattr(again, name) != getattr(comparison, name):
            raise ResultError(f"comparison {comparison.id}: {name} is {getattr(comparison, name)!r}, "
                              f"the trials give {getattr(again, name)!r}")
    for name in ("p_baseline", "p_candidate", "p_value", "ci_level"):
        if abs(getattr(again, name) - getattr(comparison, name)) > tol:
            raise ResultError(f"comparison {comparison.id}: {name} does not match the trials")
    if any(abs(x - y) > tol for x, y in zip(again.ci_diff, comparison.ci_diff)):
        raise ResultError(f"comparison {comparison.id}: ci_diff does not match the trials")
