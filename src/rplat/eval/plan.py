"""Trial plans: built paired and interleaved, checked, frozen. Placements tagged in or out of coverage.

A ``TrialPlan`` is write-once (the store refuses a changed plan with a known id), so "frozen" means: build it, run
``check_design``, ``freeze`` it into the meta store. After that a plan is only read.

Design, per pair (one initial condition):

- every contender in the plan runs once, on the same initial condition and the same station;
- trials are interleaved: all trials of pair p come before any of pair p + 1 (indices rise with the pair);
- the run order alternates between pairs: an order, then its reverse, so for every two contenders the one that
  goes first changes with each pair (two contenders A, B: A first, then B first, ...). A drift in the scene or
  the station over the run then hits both sides alike.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from rplat.schema import InitialCondition, Trial, TrialPlan

__all__ = ["build_plan", "check_design", "check_spec", "check_settings", "freeze", "Coverage", "tag_plan_coverage", "tag_trials",
           "contenders", "pairs_of"]


def contenders(plan: TrialPlan) -> tuple[str, ...]:
    return (*plan.checkpoint_ids, *plan.planner_config_ids)


def build_plan(*, workspace_id: str, task_id: str, task_version: int, station_id: str,
               initial_conditions: Sequence[InitialCondition], checkpoint_ids: Sequence[str] = (),
               planner_config_ids: Sequence[str] = (), judge_id: str | None = None, sequential: bool = True,
               alpha: float = 0.05, min_effect: float = 0.1) -> TrialPlan:
    """A paired, interleaved plan: one pair per initial condition, the run order reversed on every other pair."""
    check_settings(alpha=alpha, min_effect=min_effect)
    order = [*checkpoint_ids, *planner_config_ids]
    if len(order) < 2:
        raise ValueError("a paired plan needs at least two contenders")
    if len(set(order)) != len(order):
        raise ValueError("a contender is listed twice")
    if not initial_conditions:
        raise ValueError("a plan needs at least one initial condition")
    trials, index = [], 0
    for pair, ic in enumerate(initial_conditions):
        for cid in (order if pair % 2 == 0 else order[::-1]):  # an order, then its reverse: A B, B A, A B, ...
            kind = "checkpoint_id" if cid in checkpoint_ids else "planner_config_id"
            trials.append({"index": index, "station_id": station_id, "pair": pair, "initial_condition": ic,
                           kind: cid})
            index += 1
    plan = TrialPlan(workspace_id=workspace_id, task_id=task_id, task_version=task_version,
                     checkpoint_ids=tuple(checkpoint_ids), planner_config_ids=tuple(planner_config_ids),
                     trials=trials, judge_id=judge_id, sequential=sequential, alpha=alpha, min_effect=min_effect)
    check_design(plan)
    return plan


def pairs_of(plan: TrialPlan, a: str | None = None, b: str | None = None) -> list[tuple]:
    """``(pair number, [specs in run order])`` in pair order. With ``a`` and ``b`` only their trials, and only pairs
    holding both."""
    groups: dict[int, list] = {}
    for t in sorted(plan.trials, key=lambda t: t.index):
        groups.setdefault(t.pair, []).append(t)
    out = []
    for p in sorted(groups):
        specs = groups[p]
        if a is not None and b is not None:
            specs = [s for s in specs if s.contender in (a, b)]
            if {s.contender for s in specs} != {a, b}:
                continue
        out.append((p, specs))
    return out


def check_design(plan: TrialPlan) -> None:
    """Refuse a plan that is not paired and interleaved (ValueError, naming the first fault)."""
    check_settings(alpha=plan.alpha, min_effect=plan.min_effect)
    known = contenders(plan)
    last_index = -1
    for p, specs in pairs_of(plan):
        ids = [s.contender for s in specs]
        if sorted(ids) != sorted(known):
            raise ValueError(f"pair {p} must run every contender in the plan exactly once, got {ids}")
        if len({s.station_id for s in specs}) != 1:
            raise ValueError(f"pair {p} spans more than one station")
        if any(s.initial_condition != specs[0].initial_condition for s in specs):
            raise ValueError(f"pair {p} does not share one initial condition")
        if specs[0].index <= last_index:
            raise ValueError(f"trials are not interleaved: pair {p} starts before an earlier pair ends")
        if [s.index for s in specs] != list(range(specs[0].index, specs[0].index + len(specs))):
            raise ValueError(f"pair {p} is not run back to back")
        last_index = specs[-1].index
    for i, x in enumerate(known):  # so check_spec can never refuse a plan this accepts
        for y in known[i + 1:]:
            _check_alternation(plan, x, y)


def _check_alternation(plan: TrialPlan, a: str, b: str) -> None:
    """Whichever of ``a`` and ``b`` runs first must change from one pair to the next."""
    firsts = []
    for _, specs in pairs_of(plan, a, b):
        firsts.append(specs[0].contender)  # pairs_of keeps only a and b, in run order
    if any(x == y for x, y in zip(firsts, firsts[1:])):
        raise ValueError(f"the order of {a} and {b} must alternate between pairs")


def check_settings(*, alpha: float, min_effect: float, beta: float = 0.2, discordance: float = 0.5) -> None:
    """Refuse statistical settings that make no sense, before any trial runs."""
    for name, v, lo, hi_ok in (("alpha", alpha, 0, False), ("min_effect", min_effect, 0, False),
                               ("beta", beta, 0, False), ("discordance", discordance, 0, True)):
        if not (isinstance(v, (int, float)) and lo < v < 1 or hi_ok and v == 1):
            raise ValueError(f"{name} must be strictly between 0 and 1{' (1 allowed)' if hi_ok else ''}, got {v!r}")
    if beta >= 1 - alpha / 2:  # the sequential test runs each side at alpha / 2: its lines would cross
        raise ValueError(f"beta must be below 1 - alpha/2 = {1 - alpha / 2:g} so the sequential test's lines do not "
                         f"cross, got beta {beta!r} with alpha {alpha!r}")


def check_spec(plan: TrialPlan, baseline_id: str, candidate_id: str) -> int:
    """Check a comparison's sides against its plan, before anything runs. Returns the pairs it will use.

    Refuses the same id on both sides, a side the plan does not run, and a plan that is not paired and interleaved
    for these two."""
    if baseline_id == candidate_id:
        raise ValueError("a comparison needs two different contenders: the same id is on both sides")
    for side, cid in (("baseline", baseline_id), ("candidate", candidate_id)):
        if cid not in contenders(plan):
            raise ValueError(f"the {side} {cid} is not run by plan {plan.id}")
    check_design(plan)  # includes the alternation of every two contenders
    pairs = pairs_of(plan, baseline_id, candidate_id)
    if not pairs:
        raise ValueError("the plan has no pair holding both contenders")
    return len(pairs)


def freeze(meta, plan: TrialPlan) -> TrialPlan:
    """Check the design and write the plan. The store refuses a different plan under a known id."""
    check_design(plan)
    return meta.put(plan)


# ---- coverage: is a placement inside what the policy was trained on?


def _vector(ic: InitialCondition) -> dict[str, float]:
    v: dict[str, float] = {}
    for role, q in ic.arm_start.items():
        for i, x in enumerate(q):
            v[f"arm/{role}/{i}"] = x
    for name, pose in ic.objects.items():
        for i, x in enumerate(pose[:3]):  # position only
            v[f"object/{name}/{i}"] = x
    return v


@dataclass(frozen=True)
class Coverage:
    """Training support as a set of reference placements and a radius. A placement is in coverage when every
    arm joint and object position it names is within ``radius`` (max-norm) of one reference placement, and it names
    the same things. Any other test can stand in: pass a callable to ``Coverage.of``."""

    references: tuple[Mapping[str, float], ...] = ()
    radius: float = 0.0
    test: Callable[[InitialCondition], bool] | None = None  # replaces the reference check when given

    @classmethod
    def from_placements(cls, placements: Sequence[InitialCondition], radius: float) -> "Coverage":
        if radius < 0:
            raise ValueError("radius cannot be negative")
        return cls(tuple(_vector(p) for p in placements), radius)

    def contains(self, ic: InitialCondition) -> bool:
        if self.test is not None:
            return bool(self.test(ic))
        v = _vector(ic)
        for ref in self.references:
            if set(ref) == set(v) and all(abs(ref[k] - v[k]) <= self.radius for k in v):
                return True
        return False

    @staticmethod
    def of(test: Callable[[InitialCondition], bool]) -> "Coverage":
        return Coverage(test=test)


def tag_plan_coverage(plan: TrialPlan, coverage: Coverage) -> dict[int, bool]:
    """Trial index -> in coverage, for every trial in the plan."""
    return {t.index: bool(coverage.contains(t.initial_condition)) for t in plan.trials}


def tag_trials(trials: Sequence[Trial], coverage: Coverage) -> list[Trial]:
    """Each trial with ``in_coverage`` set from its own initial condition."""
    return [t.model_copy(update={"in_coverage": bool(coverage.contains(t.initial_condition))}) for t in trials]
