"""Fleet: every station of the workspace by site, each checked against its template, with what it runs by default
and where its changeover stands; the templates; every fleet run with its comparison (C01, ``rplat fleet``); every
rollout station by station (C02, ``rplat rollout status``); one station's changeovers (``rplat changeover status``).

Read only. The writes (``fleet create``, ``fleet run``, ``rollout start``, ``changeover done``, ...) have no API
operation yet, so the screen shows what they recorded and offers none of them. Every read goes through the caller's
workspace: an id of another workspace is the same 404 as one that does not exist.

Data shape (``fleet_view``)::

    {"sites": [{"id", "name", "timezone", "stations": [row, ...]}],      # stations with no site last, site None
     "stations": n, "templates": [{"id", "name", "control_hz", "devices", "stations", "matching"}],
     "runs": [{"plan_id", "template", "template_id", "checkpoint_id", "trials", "stations", "at", "ended",
               "seconds", "errors", "refused"}],
     "rollouts": [{"id", "checkpoint_id", "status", "current_stage", "stages", "stations", "created_at",
                   "refused"}]}
    row = {"id", "name", "status", "template", "template_id", "matches", "differences", "default", "changeover"}

``matches`` is None for a station made from no template (nothing to check it against), never True. A changeover
whose record does not read is shown as ``{"problem": why}``, never as no changeover. A fleet run or a rollout is
listed through the same checked read as its own page and the command (``rplat fleet compare``, ``rplat rollout
status ID``): one whose records do not check is listed with ``refused`` (why) and no status, never as ended or
done. Station ``status``, default
checkpoint and changeover are read per station; the page reads nothing the API does not return.

Station reads need ``station:read`` (an Operator at a station sees the fleet); a fleet run's comparison needs
``data:read``, as every comparison does.
"""
from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import UNREADABLE, answer, file_names_only, frame, get, scrub, store, unreadable

router = APIRouter()

#: the CLI commands whose records these screens show (``tests/web/test_cli_routes.py`` walks both tables)
CLI = {
    "fleet show": "/web/workspaces/{workspace_id}/fleet",
    "fleet create": "/web/workspaces/{workspace_id}/fleet",
    "fleet template": "/web/workspaces/{workspace_id}/fleet",
    "fleet run": "/web/workspaces/{workspace_id}/fleet/runs/{plan_id}",
    "fleet compare": "/web/workspaces/{workspace_id}/fleet/runs/{plan_id}",
    "rollout start": "/web/workspaces/{workspace_id}/rollouts/{rollout_id}",
    "rollout status": "/web/workspaces/{workspace_id}/rollouts/{rollout_id}",
    "rollout resume": "/web/workspaces/{workspace_id}/rollouts/{rollout_id}",
    "rollout abort": "/web/workspaces/{workspace_id}/rollouts/{rollout_id}",
    "changeover status": "/web/workspaces/{workspace_id}/stations/{station_id}/changeover",
    "changeover start": "/web/workspaces/{workspace_id}/stations/{station_id}/changeover",
    "changeover done": "/web/workspaces/{workspace_id}/stations/{station_id}/changeover",
    "changeover skip": "/web/workspaces/{workspace_id}/stations/{station_id}/changeover",
    "changeover finish": "/web/workspaces/{workspace_id}/stations/{station_id}/changeover",
    "changeover cancel": "/web/workspaces/{workspace_id}/stations/{station_id}/changeover",
}

RUN_ENDED = "fleet_run_ended"  # what ``rplat fleet run`` records when its stations are done


# ---------------------------------------------------------------- reads (one per screen, shared by API and page)


def _changeover(meta: Any, workspace_id: str, station_id: str) -> dict[str, Any] | None:
    """The station's latest changeover as the fleet lists it, None when it never had one, or the problem."""
    from rplat.fleet import changeover as c

    try:
        co = c.current(meta, workspace_id, station_id)
    except c.ChangeoverRefused as e:
        return {"id": None, "state": None, "to_task_id": None, "blockers": [], "problem": file_names_only(str(e))}
    if co is None:
        return None
    return {"id": co.id, "state": co.state, "to_task_id": co.to_task_id, "blockers": co.blockers()
            if co.state == "open" else [], "problem": None}


def fleet_view(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.api.routes.stations import _default
    from rplat.fleet import compare as fc
    from rplat.fleet import rollout as ro
    from rplat.fleet.template import match
    from rplat.schema import Event, Site, Station, StationSnapshot, Template, derived_id

    st = store(request, p)
    meta = request.app.state.platform.meta
    templates = {t.id: t for t in st.find(Template)}
    snaps: dict[str, Any] = {}
    rows_by_site: dict[str | None, list[dict[str, Any]]] = {}
    counts = {t: {"stations": 0, "matching": 0} for t in templates}
    stations = sorted(st.find(Station), key=lambda s: (s.name, s.id))
    for s in stations:
        t = templates.get(s.template_id) if s.template_id else None
        if s.template_id and t is None:
            matches, diffs = False, [f"its template {s.template_id} is not in this workspace"]
        elif t is None:
            matches, diffs = None, []
        else:
            if s.current_snapshot_id not in snaps:
                snaps[s.current_snapshot_id] = st.try_get(StationSnapshot, s.current_snapshot_id) \
                    if s.current_snapshot_id else None
            diffs = match(t, snaps[s.current_snapshot_id])
            matches = not diffs
            counts[t.id]["stations"] += 1
            counts[t.id]["matching"] += matches
        d = _default(meta, p.workspace_id, s)
        rows_by_site.setdefault(s.site_id, []).append({
            "id": s.id, "name": s.name, "status": s.status, "template": t.name if t else None,
            "template_id": s.template_id, "matches": matches, "differences": diffs,
            "default": {"checkpoint_id": d["checkpoint_id"], "problem": d["problem"]},
            "changeover": _changeover(st, p.workspace_id, s.id)})
    sites = []
    for site in sorted(st.find(Site), key=lambda x: (x.name, x.id)):
        sites.append({"id": site.id, "name": site.name, "timezone": site.timezone,
                      "stations": rows_by_site.pop(site.id, []), "problem": None})
    for sid in sorted(k for k in rows_by_site if k is not None):  # a site id no Site record here names
        sites.append({"id": sid, "name": None, "timezone": None, "stations": rows_by_site.pop(sid),
                      "problem": f"site {sid} is not in this workspace"})
    if None in rows_by_site:
        sites.append({"id": None, "name": None, "timezone": None, "stations": rows_by_site.pop(None), "problem": None})
    runs = []
    for e in sorted(st.find(Event, type=fc.RUN_EVENT), key=lambda e: e.created_at, reverse=True):
        d = e.data
        plan_id = d.get("plan_id")
        end = st.try_get(Event, derived_id("ev", plan_id, RUN_ENDED)) if isinstance(plan_id, str) else None
        t = templates.get(d.get("template_id"))
        refused = _comparison(meta, p.workspace_id, plan_id)[1]
        runs.append({"plan_id": plan_id, "template_id": d.get("template_id"), "template": t.name if t else None,
                     "checkpoint_id": d.get("checkpoint_id"), "trials": d.get("trials"),
                     "at": e.created_at.isoformat(), "ended": end is not None, "refused": refused,
                     "seconds": end.data.get("seconds") if end is not None else None,
                     "stations": len(end.data.get("stations") or []) if end is not None else None,
                     "errors": sorted(str(x.get("name") or x.get("station_id")) for x in (end.data.get("stations")
                                                                                         or [])
                                      if isinstance(x, Mapping) and (x.get("error") or x.get("stopped")))
                     if end is not None else []})
    rollouts = []
    for r in ro.rollouts(st, p.workspace_id):
        got = _rollout(request, p, r.id)  # the read ``rplat rollout status ID`` and the rollout's page make
        rep = got["report"]
        rollouts.append({"id": r.id, "checkpoint_id": r.checkpoint_id, "refused": got["refused"],
                         "status": rep["status"] if rep else None,
                         "current_stage": rep["current_stage"] if rep else None,
                         "stages": len(rep["stages"]) if rep else len(r.stages),
                         "stations": len(r.station_ids), "created_at": r.created_at.isoformat()})
    return {"workspace_id": p.workspace_id, "stations": len(stations), "sites": sites,
            "templates": [{"id": t.id, "name": t.name, "control_hz": t.control_hz,
                           "devices": [{"role": x.role, "kind": x.kind, "adapter": x.adapter} for x in t.devices],
                           **counts[t.id]} for t in sorted(templates.values(), key=lambda t: (t.name, t.id))],
            "runs": runs, "rollouts": rollouts}


def run_view(request: Request, p: Principal, plan_id: str) -> dict[str, Any]:
    """One fleet run: its comparison as ``rplat fleet compare`` reads it, or why it does not read (``refused``; no
    number is shown then)."""
    from rplat.schema import Event, TrialPlan, derived_id

    st = store(request, p)
    get(st, TrialPlan, plan_id, "tp")
    end = st.try_get(Event, derived_id("ev", plan_id, RUN_ENDED))
    out: dict[str, Any] = {"plan_id": plan_id, "comparison": None, "refused": None,
                           "run": None if end is None else {
                               "seconds": end.data.get("seconds"), "at": end.created_at.isoformat(),
                               "stations": [{k: scrub(x.get(k)) for k in ("station_id", "name", "seconds", "session_id",
                                                                    "error", "stopped")}
                                            for x in end.data.get("stations") or [] if isinstance(x, Mapping)]}}
    out["comparison"], out["refused"] = _comparison(request.app.state.platform.meta, p.workspace_id, plan_id)
    return out


def _comparison(meta: Any, workspace_id: str, plan_id: Any) -> tuple[dict[str, Any] | None, str | None]:
    """The fleet run's comparison as ``rplat fleet compare`` reads it, or why it does not read (no comparison then).
    The fleet's list and the run's own page both read it here. A record that breaks the read in any other way is
    refused too, with what broke, never a server error for the whole list."""
    from rplat.fleet import compare as fc

    if not isinstance(plan_id, str):
        return None, f"its fleet_run record names no plan ({plan_id!r})"
    try:
        return scrub(fc.load_comparison(meta, workspace_id, plan_id).to_dict()), None
    except fc.ResultError as e:
        return None, file_names_only(str(e))
    except UNREADABLE as e:
        return None, unreadable(e)


def _rollout(request: Request, p: Principal, rollout_id: str) -> dict[str, Any]:
    """The rollout as ``rplat rollout status`` reads it (``report``), or why it does not read (``refused``, no
    report). The fleet's list and the rollout's own page both read it here, so a rollout whose records do not check
    is never listed as done."""
    from rplat.fleet import rollout as ro
    from rplat.schema import Station

    try:
        rep = ro.status(request.app.state.platform, rollout_id, workspace_id=p.workspace_id).to_dict()
    except ro.RolloutRefused as e:
        return {"refused": file_names_only("; ".join(e.reasons) if getattr(e, "reasons", None) else str(e)),
                "report": None}
    except UNREADABLE as e:  # a record that breaks the read another way: refused with what broke, never a 500
        return {"refused": unreadable(e), "report": None}
    names = {s.id: s.name for s in store(request, p).find(Station)}
    for stage in rep["stages"]:
        for row in stage:
            row["station"] = row.get("station") or names.get(row["station_id"], row["station_id"])
    rule = (rep.get("started") or {}).get("rule")
    if isinstance(rule, dict) and isinstance(rule.get("source"), str):
        rule["source"] = Path(rule["source"]).name  # the settings file by name: the server's folders stay its own
    return {"refused": None, "report": scrub(rep)}  # reasons name files, never where the server keeps them


def rollout_view(request: Request, p: Principal, rollout_id: str) -> dict[str, Any]:
    """One rollout, as ``rplat rollout status`` reads it, or why it does not read (``refused``)."""
    from rplat.schema import Rollout

    get(store(request, p), Rollout, rollout_id, "ro")
    return {"rollout_id": rollout_id, **_rollout(request, p, rollout_id)}


def changeover_view(request: Request, p: Principal, station_id: str) -> dict[str, Any]:
    """Every changeover of the station, newest first, each with its steps and what blocks it; or why the record does
    not read (``refused``: nothing is shown as fine then)."""
    from rplat.fleet import changeover as c
    from rplat.schema import Station, Task

    st = store(request, p)
    s = get(st, Station, station_id, "sta")
    try:
        cos = c.history(st, p.workspace_id, s.id)
    except c.ChangeoverRefused as e:
        return {"station_id": s.id, "station": s.name, "refused": file_names_only(str(e)), "changeovers": []}
    tasks: dict[str, Any] = {}

    def task(tid: str | None) -> dict[str, Any] | None:
        if tid is None:
            return None
        if tid not in tasks:
            t = st.try_get(Task, tid)
            tasks[tid] = {"id": tid, "name": t.name if t else None, "version": t.version if t else None}
        return tasks[tid]

    rows = [{**co.to_dict(), "to_task": task(co.to_task_id), "from_task": task(co.from_task_id)}
            for co in reversed(cos)]
    return {"station_id": s.id, "station": s.name, "refused": None, "changeovers": rows}


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/fleet")
def get_fleet(workspace_id: str, request: Request,
              p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: fleet_view(request, p))


@router.get("/workspaces/{workspace_id}/fleet/runs/{plan_id}")
def get_fleet_run(workspace_id: str, plan_id: str, request: Request,
                  p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: run_view(request, p, plan_id))


@router.get("/workspaces/{workspace_id}/rollouts/{rollout_id}")
def get_rollout(workspace_id: str, rollout_id: str, request: Request,
                p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: rollout_view(request, p, rollout_id))


@router.get("/workspaces/{workspace_id}/stations/{station_id}/changeover")
def get_changeover(workspace_id: str, station_id: str, request: Request,
                   p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: changeover_view(request, p, station_id))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/fleet")
def fleet_page(workspace_id: str, request: Request, p: Principal = Depends(requires("station:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: fleet_view(request, p))
    return web.screen("fleet/fleet.html", view=view, **frame(request, p, "fleet"))


@router.get("/web/workspaces/{workspace_id}/fleet/runs/{plan_id}")
def fleet_run_page(workspace_id: str, plan_id: str, request: Request,
                   p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: run_view(request, p, plan_id))
    return web.screen("fleet/run.html", view=view, **frame(request, p, "fleet"))


@router.get("/web/workspaces/{workspace_id}/rollouts/{rollout_id}")
def rollout_page(workspace_id: str, rollout_id: str, request: Request,
                 p: Principal = Depends(requires("station:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: rollout_view(request, p, rollout_id))
    return web.screen("fleet/rollout.html", view=view, **frame(request, p, "fleet"))


@router.get("/web/workspaces/{workspace_id}/stations/{station_id}/changeover")
def changeover_page(workspace_id: str, station_id: str, request: Request,
                    p: Principal = Depends(requires("station:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: changeover_view(request, p, station_id))
    return web.screen("fleet/changeover.html", view=view, **frame(request, p, "fleet"))

