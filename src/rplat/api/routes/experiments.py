"""Experiments: every Experimenter run of the workspace and one run's report as its records say (C07,
``rplat experiment show``): the sealed fence, the baseline, each arm's rounds, fence attempts and refused calls, the
re-run of each claim and which arm won. Beside them, the agent channel: every call agents made to a cell's tool
server and its answer (C06, ``rplat agent calls``), and the cell's agent keys (``rplat agent key list``: never the
keys themselves).

Read only: starting or resuming a run has no API operation, and an agent never gets one here (the fence).

Model text. A hypothesis, a tool name, a proposer's stop reason or a call's arguments were written by a model. The
API returns them as recorded, as ``--json`` prints them, but for absolute paths (below); a page shows them only
through the ``model`` filter (``rplat.agent.fence.shown``: one quoted excerpt, escaped, capped at 120 columns) and
the page's HTML escaping, so no model text is ever markup or passes for a line of the page. Every absolute path in a
run's report or refusal is cut to its file name (``scrub``), model text included: the server's folders are not the
reader's business.

Data shape: ``experiment_list`` is ``{"runs": [{"run_id", "station", "started_at", "budget", "finished", "winner",
"problem"}]}`` (a run whose records do not check is listed with ``problem`` and no numbers); ``experiment_view`` is
``build_report``'s dict; ``calls_view`` is ``{"calls": [{"call_id", "at", "tool", "channel", "key_id", "level",
"args", "outcome", "reason", "duration_ms", "session_id", "episode_id"}], "total"}``, newest first, each call with
its end (``outcome`` None while it has none); ``keys_view`` is ``{"keys": [Grant.public()], "problem"}``.

Reads need ``data:read``; the key list needs ``member:read`` (who and what may act here, as the member list).
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import Missing, Refused, answer, file_names_only, frame, scrub, store

router = APIRouter()

CLI = {
    "experiment show": "/web/workspaces/{workspace_id}/experiments/{run_id}",
    "experiment run": "/web/workspaces/{workspace_id}/experiments/{run_id}",
    "experiment resume": "/web/workspaces/{workspace_id}/experiments/{run_id}",
    "agent calls": "/web/workspaces/{workspace_id}/agent/calls",
    "agent key list": "/web/workspaces/{workspace_id}/agent/keys",
    "agent key add": "/web/workspaces/{workspace_id}/agent/keys",
    "agent key revoke": "/web/workspaces/{workspace_id}/agent/keys",
}

CALLS_SHOWN = 200  # the newest this many calls


def _run_event(request: Request, p: Principal, run_id: str) -> Any:
    """The run's start record, in this workspace, or ``Missing`` (also for any other kind of record)."""
    from rplat.agent.experimenter import START_EVENT
    from rplat.schema import Event, is_id

    ev = store(request, p).try_get(Event, run_id) if is_id(run_id, "ev") else None
    if ev is None or ev.type != START_EVENT:
        raise Missing(f"experiment run {run_id} not found")
    return ev


def experiment_list(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.agent.experimenter import START_EVENT, ExperimentRefused, build_report
    from rplat.agent.fence import flat
    from rplat.schema import Event

    platform = request.app.state.platform
    runs = []
    for ev in sorted(store(request, p).find(Event, type=START_EVENT), key=lambda e: e.created_at, reverse=True):
        try:
            r = build_report(platform, ev.id)
        except ExperimentRefused as e:
            runs.append({"run_id": ev.id, "station": None, "started_at": ev.created_at.isoformat(), "budget": None,
                         "finished": False, "winner": None, "problem": file_names_only(flat(e))})
            continue
        w = r.get("winner") or {}
        runs.append({"run_id": ev.id, "station": r["station"], "started_at": r["started_at"], "budget": r["budget"],
                     "finished": r["finished"], "winner": w.get("winner"), "problem": None,
                     "rounds": {arm: a["budget_used"] for arm, a in r["arms"].items()}})
    return {"runs": runs}


def experiment_view(request: Request, p: Principal, run_id: str) -> dict[str, Any]:
    """``rplat experiment show`` as data, every absolute path in it cut to its file name (the config note names the
    operator's config file; where the server keeps it is not the reader's business). A run whose records do not
    check is refused (409) with why, its paths cut the same way."""
    from rplat.agent.experimenter import ExperimentRefused, build_report
    from rplat.agent.fence import flat

    _run_event(request, p, run_id)
    try:
        return scrub(build_report(request.app.state.platform, run_id))
    except ExperimentRefused as e:
        raise Refused(file_names_only(flat(e))) from None


def calls_view(request: Request, p: Principal) -> dict[str, Any]:
    """The agent call log of this workspace, newest first: each call with its end. The server's own detail on a
    refused key (``detail``) is the operator's log, not shown here."""
    from rplat.agent.server import CHANNEL_END_EVENT, CHANNEL_EVENT
    from rplat.schema import Event

    st = store(request, p)
    ends: dict[str, Any] = {}
    for e in st.find(Event, type=CHANNEL_END_EVENT):
        ends.setdefault(e.data.get("call_id"), e)
    starts = sorted(st.find(Event, type=CHANNEL_EVENT), key=lambda e: (e.created_at, e.id), reverse=True)
    rows = []
    for e in starts[:CALLS_SHOWN]:
        d = e.model_dump(mode="json")["data"]
        end = ends.get(d.get("call_id"))
        x = end.model_dump(mode="json")["data"] if end is not None else {}
        rows.append({"call_id": d.get("call_id"), "at": e.created_at.isoformat(), "station_id": e.station_id,
                     "tool": d.get("tool"), "channel": d.get("channel"), "key_id": d.get("key_id"),
                     "key_fingerprint": d.get("key_fingerprint"), "level": d.get("level"), "args": d.get("args"),
                     "outcome": x.get("outcome"), "reason": file_names_only(x.get("reason")),
                     "duration_ms": x.get("duration_ms"), "session_id": x.get("session_id"),
                     "episode_id": x.get("episode_id")})
    return {"calls": rows, "total": len(starts)}


def keys_view(request: Request, p: Principal) -> dict[str, Any]:
    """The agent keys this server's cell key store holds for this workspace: id, level, station, name, when issued
    and revoked. Never a key or its hash. A key store that does not read is said, with no keys shown."""
    from rplat.agent.permissions import KeyStore, Refused as KeyRefused

    try:
        grants = KeyStore(request.app.state.platform.home).list()
    except KeyRefused as e:
        return {"keys": [], "problem": file_names_only(str(e))}  # ``detail`` (the store's path) stays in the operator's own CLI
    return {"keys": [g.public() for g in grants if g.workspace_id == p.workspace_id], "problem": None}


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/experiments")
def list_experiments(workspace_id: str, request: Request,
                     p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: experiment_list(request, p))


@router.get("/workspaces/{workspace_id}/experiments/{run_id}")
def get_experiment(workspace_id: str, run_id: str, request: Request,
                   p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: experiment_view(request, p, run_id))


@router.get("/workspaces/{workspace_id}/agent/calls")
def get_agent_calls(workspace_id: str, request: Request,
                    p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: calls_view(request, p))


@router.get("/workspaces/{workspace_id}/agent/keys")
def get_agent_keys(workspace_id: str, request: Request,
                   p: Principal = Depends(requires("member:read"))) -> dict[str, Any]:
    return answer(lambda: keys_view(request, p))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/experiments")
def experiments_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: experiment_list(request, p))
    return web.screen("experiments/experiments.html", view=view, **frame(request, p, "experiments"))


@router.get("/web/workspaces/{workspace_id}/experiments/{run_id}")
def experiment_page(workspace_id: str, run_id: str, request: Request,
                    p: Principal = Depends(requires("data:read"))) -> Any:
    from fastapi import HTTPException

    from rplat.api import web

    try:
        r, refused = answer(lambda: experiment_view(request, p, run_id)), None
    except HTTPException as e:
        if e.status_code != 409:
            raise
        r, refused = None, e.detail
    return web.screen("experiments/experiment.html", status_code=200 if r is not None else 409, r=r, run_id=run_id,
                      refused=refused, **frame(request, p, "experiments"))


@router.get("/web/workspaces/{workspace_id}/agent/calls")
def agent_calls_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: calls_view(request, p))
    return web.screen("experiments/calls.html", view=view, shown=CALLS_SHOWN, **frame(request, p, "experiments"))


@router.get("/web/workspaces/{workspace_id}/agent/keys")
def agent_keys_page(workspace_id: str, request: Request, p: Principal = Depends(requires("member:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: keys_view(request, p))
    return web.screen("experiments/keys.html", view=view, **frame(request, p, "experiments"))
