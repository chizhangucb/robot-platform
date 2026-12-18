"""Compare: every stored comparison, and one comparison with its interval, its plan and its trials pair by pair, as
A08 saved them (``rplat.eval.compare.save_comparison``). A comparison a round set beside its result (C04, the
simpler rung: ``rplat.improve.round.beside_mark``) says so, names its round and never shows as made by hand. Needs
``data:read``.

Next to each stored decision is its standing now (C09 round 2): whether it still recomputes from its plan and trials
and every judge that scored them counts (``rplat.eval.compare.comparison_standing``), or the reason it lost standing.
A stored decision is never shown as if it stood without that check.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import answer, frame, get, store

router = APIRouter()

CLI = {  # command -> the page that shows what it does or records (tests/web/test_cli_routes.py)
    "eval compare": "/web/workspaces/{workspace_id}/comparisons/{comparison_id}",
    "agent compare": "/web/workspaces/{workspace_id}/comparisons/{comparison_id}",
}


def _pos(v: float) -> float:
    """Where a difference in success rate (-1 to +1) sits on a bar 0 to 100 wide, clipped to the bar."""
    return round(min(100.0, max(0.0, (v + 1.0) * 50.0)), 2)


def _summary(c: Any, stations: dict[str, str] | None = None) -> dict[str, Any]:
    diff = c.p_candidate - c.p_baseline
    lo, hi = c.ci_diff
    return {"id": c.id, "plan_id": c.plan_id, "baseline_id": c.baseline_id, "candidate_id": c.candidate_id,
            "n_baseline": c.n_baseline, "n_candidate": c.n_candidate, "p_baseline": c.p_baseline,
            "p_candidate": c.p_candidate, "difference": diff, "ci_low": lo, "ci_high": hi, "ci_level": c.ci_level,
            "p_value": c.p_value, "decision": c.decision, "exploratory": c.exploratory,
            "excludes_zero": lo > 0 or hi < 0, "excluded_trial_ids": list(c.excluded_trial_ids),
            "created_at": c.created_at.isoformat(),
            "bar": {"low": _pos(lo), "width": round(_pos(hi) - _pos(lo), 2), "point": _pos(diff), "zero": 50.0}}


def _index(request: Request) -> Any:
    from rplat.data.index import Index

    return Index(request.app.state.platform.home / "index")


def _standing(st: Any, idx: Any, c: Any) -> dict[str, Any]:
    """The comparison's standing now: ``{"counts", "reason", "judging"}``. A check that fails in an unexpected way
    is shown as no standing, with the reason, never as standing."""
    from rplat.eval.compare import comparison_standing

    try:
        return comparison_standing(st, idx, c)
    except Exception as e:  # noqa: BLE001 (shown as lost standing, named, never as a decision that stands)
        return {"counts": False, "reason": f"its standing could not be checked: {type(e).__name__}: {e}",
                "judging": []}


def _beside(st: Any, c: Any) -> dict[str, Any] | None:
    """What marks ``c`` as a result set beside a round's (its round, the role), or None."""
    from rplat.improve.round import beside_mark

    ev = beside_mark(st, c)
    return None if ev is None else {"round_id": ev.data.get("round_id"), "role": ev.data.get("role"),
                                    "rung": ev.data.get("rung"), "event_id": ev.id}


def comparison_list(request: Request, p: Principal) -> list[dict[str, Any]]:
    from rplat.schema import Comparison

    st, idx = store(request, p), _index(request)
    return [{**_summary(c), "standing": _standing(st, idx, c), "beside": _beside(st, c)}
            for c in sorted(st.find(Comparison), key=lambda c: c.created_at, reverse=True)]


def comparison_view(request: Request, p: Principal, comparison_id: str) -> dict[str, Any]:
    """One comparison: the numbers, the frozen plan it ran, its trials pair by pair (the same initial condition
    for both contenders), the round that made it and any promotion that rests on it."""
    from rplat.eval.plan import pairs_of
    from rplat.schema import Comparison, Promotion, Round, Station, Trial, TrialPlan

    st = store(request, p)
    c = get(st, Comparison, comparison_id, "cmp")
    out = {**_summary(c), "standing": _standing(st, _index(request), c)}
    out["beside"] = _beside(st, c)
    plan = st.try_get(TrialPlan, c.plan_id)
    trials = {t.index: t for t in st.find(Trial, plan_id=c.plan_id)} if plan is not None else {}
    excluded = set(c.excluded_trial_ids)
    stations = {s.id: s.name for s in st.find(Station)}
    pairs = []
    for n, specs in (pairs_of(plan, c.baseline_id, c.candidate_id) if plan is not None else []):
        row: dict[str, Any] = {"pair": n, "seed": specs[0].initial_condition.seed,
                               "station": stations.get(specs[0].station_id, specs[0].station_id),
                               "first": "baseline" if specs[0].contender == c.baseline_id else "candidate"}
        for spec in specs:
            t = trials.get(spec.index)
            side = "baseline" if spec.contender == c.baseline_id else "candidate"
            row[side] = None if t is None else {
                "trial_id": t.id, "episode_id": t.episode_id, "success": t.success, "in_coverage": t.in_coverage,
                "excluded": t.id in excluded}
        if all(row.get(k) is None for k in ("baseline", "candidate")):
            continue  # a pair the comparison stopped before (sequential): never ran
        pairs.append(row)
    out["plan"] = None if plan is None else {
        "id": plan.id, "task_id": plan.task_id, "task_version": plan.task_version, "trials": len(plan.trials),
        "sequential": plan.sequential, "alpha": plan.alpha, "min_effect": plan.min_effect}
    out["pairs"] = pairs
    beside_round = out["beside"]["round_id"] if out["beside"] else None
    out["rounds"] = [{"id": r.id, "index": r.index, "beside": r.id == beside_round} for r in st.find(Round)
                     if r.comparison_id == c.id or r.id == beside_round]
    out["promotions"] = [{"id": x.id, "checkpoint_id": x.checkpoint_id, "station": stations.get(x.station_id, "")}
                         for x in st.find(Promotion) if x.comparison_id == c.id]
    return out


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/comparisons")
def list_comparisons(workspace_id: str, request: Request,
                     p: Principal = Depends(requires("data:read"))) -> list[dict[str, Any]]:
    return answer(lambda: comparison_list(request, p))


@router.get("/workspaces/{workspace_id}/comparisons/{comparison_id}")
def get_comparison(workspace_id: str, comparison_id: str, request: Request,
                   p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: comparison_view(request, p, comparison_id))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/comparisons")
def comparisons_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    rows = answer(lambda: comparison_list(request, p))
    return web.render("comparisons.html", comparisons=rows, **frame(request, p, "compare"))


@router.get("/web/workspaces/{workspace_id}/comparisons/{comparison_id}")
def comparison_page(workspace_id: str, comparison_id: str, request: Request,
                    p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    c = answer(lambda: comparison_view(request, p, comparison_id))
    return web.render("comparison.html", c=c, **frame(request, p, "compare"))
