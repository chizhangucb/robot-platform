"""Rounds: every round of the workspace, and one round step by step with every number it reported, read back from
the records ``rplat round`` and ``rplat demo`` wrote (A12): the ``Round`` record, its ``round_step`` and
``round_stopped`` events, and the records each number names. Needs ``data:read``.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import answer, frame, get, round_outcome, store

router = APIRouter()

CLI = {  # command -> the page that shows what it does or records (tests/web/test_cli_routes.py)
    "round": "/web/workspaces/{workspace_id}/rounds/{round_id}",
    "demo": "/web/workspaces/{workspace_id}/rounds",
}


def _ids(data: dict[str, Any]) -> list[dict[str, str]]:
    """Every record id a step event names, as ``{"name", "id"}``, in a stable order (lists of ids included)."""
    from rplat.schema import is_id

    out = []
    for k in sorted(data):
        v = data[k]
        for x in (v if isinstance(v, list) else [v]):
            if k != "round_id" and isinstance(x, str) and is_id(x):
                out.append({"name": k.removesuffix("_id").removesuffix("_ids").replace("_", " "), "id": x})
    return out


def _summary(st: Any, r: Any, stations: dict[str, str], idx: Any) -> dict[str, Any]:
    from rplat.api.routes.comparisons import _standing
    from rplat.schema import Comparison

    c = st.try_get(Comparison, r.comparison_id)
    return {"id": r.id, "index": r.index, "station_id": r.station_id, "station": stations.get(r.station_id, ""),
            "state": r.state, "outcome": round_outcome(st, r), "decision": r.decision, "decision_reason": r.decision_reason,
            "rung": r.rung, "task_id": r.task_id, "dataset_revision_id": r.dataset_revision_id,
            "checkpoint_id": r.checkpoint_id, "comparison_id": r.comparison_id, "created_at": r.created_at.isoformat(),
            "comparison": None if c is None else {
                "id": c.id, "p_baseline": c.p_baseline, "p_candidate": c.p_candidate,
                "difference": c.p_candidate - c.p_baseline, "ci_low": c.ci_diff[0], "ci_high": c.ci_diff[1],
                "ci_level": c.ci_level, "decision": c.decision, "exploratory": c.exploratory,
                "standing": _standing(st, idx, c)}}


def round_list(request: Request, p: Principal) -> list[dict[str, Any]]:
    from rplat.api.routes.comparisons import _index
    from rplat.schema import Round, Station

    st, idx = store(request, p), _index(request)
    stations = {s.id: s.name for s in st.find(Station)}
    rows = sorted(st.find(Round), key=lambda r: (r.created_at, r.index), reverse=True)
    return [_summary(st, r, stations, idx) for r in rows]


def round_view(request: Request, p: Principal, round_id: str) -> dict[str, Any]:
    """One round: its steps in order (done, where it stopped, or not reached) with the ids each made, and every
    number the round's report gives, each with the record it was read from."""
    from rplat.api.routes.comparisons import _index
    from rplat.improve.round import (STEP_EVENT, STEPS, STOP_EVENT, Number, RoundReport, _numbers_from_records)
    from rplat.schema import Event, Round, Station

    st = store(request, p)
    r = get(st, Round, round_id, "rnd")
    stations = {s.id: s.name for s in st.find(Station)}
    out = _summary(st, r, stations, _index(request))
    events = sorted((e for e in st.find(Event, type=STEP_EVENT, station_id=r.station_id)
                     if e.data.get("round_id") == r.id), key=lambda e: e.created_at)
    stops = [e for e in st.find(Event, type=STOP_EVENT, station_id=r.station_id) if e.data.get("round_id") == r.id]
    done = {e.data.get("step"): e for e in events}
    stopped_at = stops[-1].data.get("step") if stops else None
    steps = []
    for name in STEPS:
        e = done.get(name)
        state = "done" if e is not None else "stopped" if name == stopped_at else "running" if name == r.state \
            else "not reached"
        ids = [] if e is None else ([{"name": "session", "id": e.session_id}] if e.session_id else []) + _ids(e.data)
        steps.append({"name": name, "state": state, "at": e.created_at.isoformat() if e is not None else None,
                      "ids": ids,
                      "reason": stops[-1].data.get("reason") if state == "stopped" else None})
    # the report's numbers, read back the way the round itself reads them (A12 ``_numbers_from_records``)
    rep = RoundReport(r.id, r.index, stations.get(r.station_id, ""), r.station_id, r.workspace_id, 0,
                      session_id=(done.get("collect").session_id if done.get("collect") else None),
                      revision_id=r.dataset_revision_id, checkpoint_id=r.checkpoint_id,
                      comparison_id=r.comparison_id)
    gate = done.get("gate")
    if gate is not None:
        rep.numbers = [Number("gate.passed", len(gate.data.get("passed") or []), gate.session_id),
                       Number("gate.refused", len(gate.data.get("refused") or {}), gate.session_id)]
    _numbers_from_records(st, rep)  # through the workspace's own view: it reads only records the round names
    out.update(steps=steps, stopped_at=stopped_at, numbers=[n.to_dict() for n in rep.numbers],
               gate_refused=dict(gate.data.get("refused") or {}) if gate is not None else {})
    return out


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/rounds")
def list_rounds(workspace_id: str, request: Request,
                p: Principal = Depends(requires("data:read"))) -> list[dict[str, Any]]:
    return answer(lambda: round_list(request, p))


@router.get("/workspaces/{workspace_id}/rounds/{round_id}")
def get_round(workspace_id: str, round_id: str, request: Request,
              p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: round_view(request, p, round_id))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/rounds")
def rounds_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    rows = answer(lambda: round_list(request, p))
    return web.render("rounds.html", rounds=rows, **frame(request, p, "rounds"))


@router.get("/web/workspaces/{workspace_id}/rounds/{round_id}")
def round_page(workspace_id: str, round_id: str, request: Request,
               p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    r = answer(lambda: round_view(request, p, round_id))
    return web.render("round.html", round=r, **frame(request, p, "rounds"))
