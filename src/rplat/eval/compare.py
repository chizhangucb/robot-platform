"""Comparisons: paired results checked against their plan, with an interval, a decision and an honest label.

``compare`` takes the plan and the trials that ran under it. Before it counts anything it checks every trial
against the plan's spec (same plan, same contender, station and initial condition at that index, the plan's judge),
and refuses a result that breaks it. A judge's verdicts count only after validation (C09): every judge that scored a
trial must count for those trials (``judge_validation.standing``, read from ``meta`` and ``index``), or the result
is refused naming it. Who scored a trial is read from the record of its outcome (``check_judges``,
``rplat.eval.provenance``), not from what the trial says. The simulator's own recorded outcome counts as it is, and
so does a planner refusal the cell recorded (a failure, ADR 0021); the result says so. ``validate_comparison`` checks a stored comparison the same way:
its sides against its plan, its judge's standing, and its numbers against the trials.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from rplat.eval import plan as _plan
from rplat.eval import sequential, stats
from rplat.schema import Comparison, Event, Trial, TrialPlan

__all__ = ["compare", "validate_comparison", "save_comparison", "settings_of", "check_judges", "CompareResult",
           "ResultError", "comparison_standing"]

SETTINGS_EVENT = "comparison_settings"


class ResultError(ValueError):
    """A result that breaks its plan's spec."""


@dataclass(frozen=True)
class CompareResult:
    comparison: Comparison
    pairs: stats.Pairs
    pairs_planned: int
    pairs_pending: int  # pairs with no judged result yet
    pairs_excluded: int  # pairs left out because a check was skipped
    settings: dict  # what the sequential test assumed: discordance, beta
    sequential: sequential.SprtResult | None
    exploratory_reasons: tuple[str, ...]
    by_coverage: dict = field(default_factory=dict)  # "in" | "out" | "untagged" -> {"pairs", "diff"}
    judging: tuple[str, ...] = ()  # who scored the trials: each judge's standing, and trials with no judge
    judges: tuple = ()  # the JudgeStanding of every judge that scored a trial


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


def check_judges(plan: TrialPlan, trials: Sequence[Trial], meta, index) -> tuple[tuple, tuple[str, ...]]:
    """A judge's verdicts count only once validated (C09), on every path. Who scored a trial is decided from the
    record of its outcome, never from what the trial says (C09 round 2): for a trial that names an episode, the
    index's record (``rplat.eval.provenance.outcome_sources``): the trial's outcome must be the one recorded, and

    - a judge's recorded verdict needs that judge's standing, whatever the trial names (a trial naming another judge,
      or the plan's, is refused: the judge's identity would change);
    - a person's label counts only through a person judge the trial names;
    - the simulator's own record counts as it is, or through a ground truth judge the trial names;
    - anything else (not in the index, no recorded outcome, an ambiguous or unbacked record) is refused, by name.

    A judged trial that names no episode has no outcome in the index: one that names a judge stands on that judge
    (only a reference counts without an episode, ``standing``); one that names no judge counts only as a failure the
    cell recorded when the planner refused to plan (``provenance.refusal_problem``, ADR 0021), and is refused
    otherwise. Every judge found, and the
    plan's, must count for the trials it scored by its standing read from ``meta`` and ``index``, else
    ``ResultError`` naming the judge and why. Returns (standings, lines saying who scored)."""
    from rplat.eval.judge_validation import standing
    from rplat.eval.provenance import outcome_sources, refusal_problem, refusal_recorded
    from rplat.schema import Judge

    for t in trials:  # a recorded refusal binds its trial: a failure, no episode, no judge, never left out
        if meta is not None and t.planner_config_id is not None and refusal_recorded(meta, t) and \
                (t.success is not False or t.episode_id is not None or t.judge_id is not None):
            raise ResultError(f"trial {t.index}: its planner's refusal is recorded (a failure with no episode and no "
                              f"judge), and the trial says success {t.success}, episode {t.episode_id}, judge "
                              f"{t.judge_id}: a refused trial counts only as its record says")
    judged = [t for t in trials if t.success is not None]
    linked = [t for t in judged if t.episode_id is not None]
    if linked and index is None:
        raise ResultError(f"trials {[t.index for t in linked][:5]} of plan {plan.id} name episodes, and no index was "
                          "given to read who recorded their outcomes: a verdict counts only from its record")
    if linked and meta is None:
        raise ResultError(f"trials {[t.index for t in linked][:5]} of plan {plan.id} name episodes, and no meta store "
                          "was given to read their judges' verdict records and standing")
    sources = outcome_sources(index, meta, [t.episode_id for t in linked]) if linked else {}

    def kind_of(jid: str) -> str | None:
        rec = meta.try_get(Judge, jid) if meta is not None else None
        return None if rec is None else rec.kind

    by_judge: dict[str, list[Trial]] = {plan.judge_id: []} if plan.judge_id is not None else {}
    own: list[int] = []
    refused: list[int] = []
    for t in judged:
        said = "success" if t.success else "failure"
        if t.episode_id is None:
            if t.judge_id is None:
                why = refusal_problem(meta, t)
                if why is not None:
                    raise ResultError(f"trial {t.index} names no judge and no episode: its outcome has no record "
                                      f"({why}), and without a judge only the simulator's own recorded outcome or "
                                      "a recorded planner refusal counts")
                refused.append(t.index)
                continue
            by_judge.setdefault(t.judge_id, []).append(t)
            continue
        src = sources[t.episode_id]
        if src.kind == "none":
            raise ResultError(f"trial {t.index}: {src.problem}")
        if src.workspace_id != t.workspace_id:
            raise ResultError(f"trial {t.index}'s episode {t.episode_id} is in workspace {src.workspace_id}, the "
                              f"trial in {t.workspace_id}")
        if src.outcome != said:
            raise ResultError(f"trial {t.index} says {said}, but episode {t.episode_id}'s recorded outcome is "
                              f"{src.outcome} ({src.text()}): the trial's outcome has no record")
        if src.kind == "judge":
            if t.judge_id not in (None, src.who):
                raise ResultError(f"trial {t.index} names judge {t.judge_id}, but episode {t.episode_id}'s outcome "
                                  f"was recorded by judge {src.who}")
            by_judge.setdefault(src.who, []).append(t)
        elif src.kind == "person":
            if t.judge_id is None or kind_of(t.judge_id) != "person":
                named = "no judge" if t.judge_id is None else f"judge {t.judge_id}, not a person judge"
                raise ResultError(f"trial {t.index}: episode {t.episode_id}'s outcome is person {src.who}'s label, "
                                  f"and the trial names {named} to count it")
            by_judge.setdefault(t.judge_id, []).append(t)
        elif t.judge_id is None:
            own.append(t.index)
        elif kind_of(t.judge_id) == "ground_truth":
            by_judge.setdefault(t.judge_id, []).append(t)
        else:
            raise ResultError(f"trial {t.index} names judge {t.judge_id}, but episode {t.episode_id}'s recorded "
                              f"outcome is the simulator's own: no verdict of judge {t.judge_id} is recorded "
                              "(record_verdict)")
    lines: list[str] = []
    out = []
    for jid in sorted(by_judge):
        mine = by_judge[jid]
        if meta is None:
            raise ResultError(f"judge {jid} scored trials {[t.index for t in mine][:5]} of plan {plan.id}: its "
                              "verdicts count only after validation, and no meta store was given to read its "
                              "standing")
        st = standing(meta, index, jid, mine)
        if not st.counts:
            raise ResultError(f"judge {jid} does not count: {st.reason}")
        out.append(st)
        lines.append(f"judge {jid}: {st.reason}")
    if own:
        lines.append(f"{len(own)} judged trial(s) name no judge: the simulator's own outcome as the index records it, "
                     "counted as it is")
    if refused:
        lines.append(f"{len(refused)} trial(s) failed because the planner gave no plan the cell would run: a failure, "
                     "from the cell's recorded refusal")
    return tuple(out), tuple(lines)


def compare(plan: TrialPlan, trials: Sequence[Trial], baseline_id: str, candidate_id: str, *,
            twin_id: str | None = None, discordance: float = sequential.DEFAULT_DISCORDANCE,
            beta: float = sequential.DEFAULT_BETA, meta=None, index=None) -> CompareResult:
    """The candidate minus the baseline over every complete, clean pair. Raises ``ValueError`` (a bad spec) or
    ``ResultError`` (results that break it).

    ``meta`` and ``index`` are where every judge that scored a trial is read (``check_judges``): a judge that does
    not count (not stored, not validated, validated below the floor or on a session these trials ran in, changed
    since) is refused. Trials with no judge (the simulator's own outcome) need neither.

    ``discordance`` is the share of pairs the sequential test assumes differ between the two contenders; it turns
    ``plan.min_effect`` into the win share the test looks for. A ``no_difference`` from the sequential test means
    "no difference of ``min_effect`` at that discordance". Its false-alarm rate does not depend on it, but its power
    does: when the true discordance is higher, a difference of ``min_effect`` is a smaller win share, so the test
    detects it less often and accepts "no difference" more readily. Simulated for min_effect 0.1, alpha 0.05, beta
    0.2: power to say better is 0.82 at discordance 0.5 (the default), 0.48 at 0.8 and 0.32 at 1.0, and the test
    says no_difference in 18%, 51% and 67% of runs. At lower discordance power is higher."""
    planned = _plan.check_spec(plan, baseline_id, candidate_id)
    _plan.check_settings(alpha=plan.alpha, min_effect=plan.min_effect, beta=beta, discordance=discordance)
    by_index = _check_results(plan, trials)
    judges, judging = check_judges(plan, trials, meta, index)
    level = 1 - plan.alpha

    ordered: list[tuple[bool, bool]] = []
    excluded: list[str] = []
    pending = excluded_pairs = 0
    coverage: dict[str, list[tuple[bool, bool]]] = {"in": [], "out": [], "untagged": []}
    for _, specs in _plan.pairs_of(plan, baseline_id, candidate_id):
        got = {s.contender: by_index.get(s.index) for s in specs}
        a, b = got[baseline_id], got[candidate_id]
        present = [t for t in (a, b) if t is not None]
        if any(t.exception_ids for t in present):  # a skipped check leaves the pair out of a clean comparison
            excluded += [t.id for t in present]
            excluded_pairs += 1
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
    done = pairs.n + excluded_pairs == planned and not pending  # every planned pair judged or excluded
    if pairs.n == 0:
        decision = "continue"
        reasons.append("no complete pair yet")
    elif plan.sequential:
        d = sequential.design(plan.alpha, plan.min_effect, discordance, beta)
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
    if sprt is not None and sprt.decision == "no_difference":
        note = f"no difference of {plan.min_effect:g} or more, assuming {discordance:g} of pairs differ"
    else:
        note = ""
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
    return CompareResult(comparison, pairs, planned, pending, excluded_pairs,
                         {"discordance": discordance, "beta": beta, "no_difference_means": note}, sprt,
                         tuple(reasons), split, judging, judges)


def save_comparison(meta, result: CompareResult):
    """Write the comparison and, next to it, an event holding what the sequential test assumed (discordance, beta).
    The comparison record has no field for these (the schema is frozen), and ``validate_comparison`` needs them to
    reproduce the decision."""
    c = meta.put(result.comparison)
    meta.put(Event(workspace_id=c.workspace_id, type=SETTINGS_EVENT, data={
        "comparison_id": c.id, "discordance": result.settings["discordance"], "beta": result.settings["beta"]}))
    return c


def settings_of(meta, comparison_id: str) -> dict:
    """The discordance and beta a saved comparison was made with (the defaults if none were saved)."""
    for e in reversed(meta.find(Event, type=SETTINGS_EVENT)):
        if e.data.get("comparison_id") == comparison_id:
            return {"discordance": e.data["discordance"], "beta": e.data["beta"]}
    return {"discordance": sequential.DEFAULT_DISCORDANCE, "beta": sequential.DEFAULT_BETA}


def validate_comparison(comparison: Comparison, plan: TrialPlan, trials: Sequence[Trial] | None = None, *,
                        tol: float = 1e-9, discordance: float = sequential.DEFAULT_DISCORDANCE,
                        beta: float = sequential.DEFAULT_BETA, meta=None, index=None) -> CompareResult | None:
    """Refuse a comparison that does not fit its plan: wrong plan, the same id on both sides, a side the plan does
    not run, a judge that does not count now (read from ``meta`` and ``index``, as ``compare`` does). With
    ``trials``, also recompute it (every judge that scored them must still count) and refuse numbers that differ;
    returns the recomputed result. Without ``trials`` the plan's stored trials are read from ``meta`` and every judge
    that scored them is checked (no store: refused, who judged cannot be checked). Recomputing needs the settings the
    comparison was made with: pass what ``settings_of`` gives (or what you passed to ``compare``)."""
    if comparison.plan_id != plan.id:
        raise ResultError(f"comparison {comparison.id} is for plan {comparison.plan_id}, not {plan.id}")
    if comparison.workspace_id != plan.workspace_id:
        raise ResultError(f"comparison {comparison.id} is in another workspace than plan {plan.id}")
    _plan.check_spec(plan, comparison.baseline_id, comparison.candidate_id)
    if trials is None:
        if meta is None:
            raise ResultError(f"comparison {comparison.id}: no trials were given and no store to read them from: who "
                              "judged them cannot be checked")
        stored = [t for t in meta.find(Trial, plan_id=plan.id) if t.workspace_id == plan.workspace_id]
        check_judges(plan, list(_check_results(plan, stored).values()), meta, index)
        return None
    result = compare(plan, trials, comparison.baseline_id, comparison.candidate_id, twin_id=comparison.twin_id,
                     discordance=discordance, beta=beta, meta=meta, index=index)
    again = result.comparison
    for name in ("n_baseline", "n_candidate", "decision", "exploratory", "excluded_trial_ids"):
        if getattr(again, name) != getattr(comparison, name):
            raise ResultError(f"comparison {comparison.id}: {name} is {getattr(comparison, name)!r}, "
                              f"the trials give {getattr(again, name)!r}")
    for name in ("p_baseline", "p_candidate", "p_value", "ci_level"):
        if abs(getattr(again, name) - getattr(comparison, name)) > tol:
            raise ResultError(f"comparison {comparison.id}: {name} does not match the trials")
    if any(abs(x - y) > tol for x, y in zip(again.ci_diff, comparison.ci_diff)):
        raise ResultError(f"comparison {comparison.id}: ci_diff does not match the trials")
    return result


def comparison_standing(meta, index, comparison: Comparison) -> dict:
    """Whether a stored comparison's decision stands now, for a screen to show next to it: its plan and stored
    trials still recompute it (``validate_comparison`` with the settings it was saved with), and every judge that
    scored them counts now. ``{"counts": bool, "reason": str, "judging": [...]}``; never raises for a comparison
    that does not stand: the reason says why."""
    plan = meta.try_get(TrialPlan, comparison.plan_id)
    if plan is None or plan.workspace_id != comparison.workspace_id:
        return {"counts": False, "reason": f"its plan {comparison.plan_id} is not stored", "judging": []}
    trials = [t for t in meta.find(Trial, plan_id=plan.id) if t.workspace_id == comparison.workspace_id]
    try:
        r = validate_comparison(comparison, plan, trials, **settings_of(meta, comparison.id), meta=meta,
                                index=index)
    except ValueError as e:  # ResultError is one
        return {"counts": False, "reason": str(e), "judging": []}
    judging = list(r.judging) if r is not None else []
    return {"counts": True, "reason": "; ".join(judging) or "no judged trial", "judging": judging}
