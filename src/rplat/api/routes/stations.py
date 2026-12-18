"""Stations: what each station is (its snapshot), what it runs by default (its promotion history), and its rounds.

API routes return JSON; the ``/web`` routes render the Station screens from the very same reads. Both need
``station:read`` in the workspace. ``/web`` itself lists the caller's workspaces (``rplat login`` prints the same).
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, bearer, requires, signed_in
from rplat.api.routes._common import answer, frame, get, round_outcome, store

router = APIRouter()

CLI = {  # command -> the page that shows what it does or records (tests/web/test_cli_routes.py)
    "login": "/web",
    "station enroll": "/web/workspaces/{workspace_id}/stations/{station_id}",
    "station snapshot": "/web/workspaces/{workspace_id}/stations/{station_id}",
    "promote": "/web/workspaces/{workspace_id}/stations/{station_id}",
    "promotion history": "/web/workspaces/{workspace_id}/stations/{station_id}",
}


# ---------------------------------------------------------------- reads (one per screen, shared by API and page)


def _snapshot(meta: Any, station: Any) -> dict[str, Any] | None:
    from rplat.schema import StationSnapshot

    s = meta.try_get(StationSnapshot, station.current_snapshot_id)
    if s is None:
        return None
    return {"id": s.id, "version": s.version, "digest": s.digest, "control_hz": s.control_hz,
            "created_at": s.created_at.isoformat(),
            "devices": [{"role": d.role, "kind": d.kind, "adapter": d.adapter, "serial": d.serial}
                        for d in s.devices]}


def _default(meta: Any, workspace_id: str, station: Any) -> dict[str, Any]:
    """What the station runs by default, from its promotion history (A11 ``history``), or why it runs nothing.
    A history that cannot be read is said, never guessed past."""
    from rplat.improve.promote import PromotionRefused, history

    try:
        h = history(meta, workspace_id, station.id)
    except PromotionRefused as e:
        return {"checkpoint_id": None, "promotion_id": None, "problem": str(e), "promotions": []}
    ck, why = h.runnable(station.name)
    rows = [{"id": r.id, "seq": i, "action": r.action, "checkpoint_id": r.checkpoint_id,
             "previous_checkpoint_id": r.previous_checkpoint_id, "comparison_id": r.comparison_id,
             "approved_by": r.approved_by, "created_at": r.created_at.isoformat()} for i, r in enumerate(h.rows)]
    return {"checkpoint_id": ck, "promotion_id": h.current.id if ck and h.current else None, "problem": why,
            "promotions": list(reversed(rows))}


def _rounds(st: Any, station_id: str) -> list[dict[str, Any]]:
    from rplat.schema import Round

    rows = sorted(st.find(Round, station_id=station_id), key=lambda r: r.index, reverse=True)
    return [{"id": r.id, "index": r.index, "state": r.state, "outcome": round_outcome(st, r), "decision": r.decision,
             "rung": r.rung,
             "checkpoint_id": r.checkpoint_id, "comparison_id": r.comparison_id,
             "created_at": r.created_at.isoformat()} for r in rows]


def station_list(request: Request, p: Principal) -> list[dict[str, Any]]:
    """Every station of the workspace with its snapshot, default checkpoint and latest round."""
    from rplat.schema import Session, Station

    st = store(request, p)
    meta = request.app.state.platform.meta
    out = []
    for s in sorted(st.find(Station), key=lambda s: (s.name, s.id)):
        rounds = _rounds(st, s.id)
        snap = _snapshot(st, s)
        out.append({"id": s.id, "name": s.name, "status": s.status, "snapshot": snap,
                    "default": _default(meta, p.workspace_id, s), "rounds": len(rounds),
                    "last_round": rounds[0] if rounds else None,
                    "sessions": len(st.find(Session, station_id=s.id))})
    return out


def station_view(request: Request, p: Principal, station_id: str) -> dict[str, Any]:
    """One station: snapshot, default checkpoint, promotion history and rounds."""
    from rplat.schema import Session, Station

    st = store(request, p)
    s = get(st, Station, station_id, "sta")
    return {"id": s.id, "name": s.name, "status": s.status, "snapshot": _snapshot(st, s),
            "default": _default(request.app.state.platform.meta, p.workspace_id, s),
            "rounds": _rounds(st, s.id), "sessions": len(st.find(Session, station_id=s.id))}


def workspaces(request: Request) -> dict[str, Any]:
    """The caller's workspaces, as ``rplat login`` lists them (a first call makes their own, ADR 0004)."""
    from rplat.schema import Station, Workspace
    from rplat.store.scope import scoped

    me = request.app.state.access.me(bearer(request))
    meta = request.app.state.platform.meta
    for w in me["workspaces"]:
        rec = scoped(meta, w["workspace_id"]).try_get(Workspace, w["workspace_id"])
        w["name"] = rec.name if rec is not None else w["workspace_id"]
        names = {s.id: s.name for s in scoped(meta, w["workspace_id"]).find(Station)}
        w["start_station_names"] = [names.get(x, x) for x in w["start_stations"]]
    return me


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/stations")
def list_stations(workspace_id: str, request: Request,
                  p: Principal = Depends(requires("station:read"))) -> list[dict[str, Any]]:
    return answer(lambda: station_list(request, p))


@router.get("/workspaces/{workspace_id}/stations/{station_id}")
def get_station(workspace_id: str, station_id: str, request: Request,
                p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: station_view(request, p, station_id))


# ---------------------------------------------------------------- screens


@router.get("/web", dependencies=[Depends(signed_in)])
def home_page(request: Request) -> Any:
    from rplat.api import web

    me = answer(lambda: workspaces(request))
    notice = getattr(request.app.state.login, "notice", None)  # a login may have a word for this person (rplat web)
    note = notice(getattr(request.state, "identity", None)) if callable(notice) else None
    return web.render("home.html", me=me, ws=None, active="home", note=note if isinstance(note, str) else None)


@router.get("/web/workspaces/{workspace_id}/stations")
def stations_page(workspace_id: str, request: Request,
                  p: Principal = Depends(requires("station:read"))) -> Any:
    from rplat.api import web

    rows = answer(lambda: station_list(request, p))
    return web.render("stations.html", stations=rows, **frame(request, p, "stations"))


@router.get("/web/workspaces/{workspace_id}/stations/{station_id}")
def station_page(workspace_id: str, station_id: str, request: Request,
                 p: Principal = Depends(requires("station:read"))) -> Any:
    from rplat.api import web

    s = answer(lambda: station_view(request, p, station_id))
    return web.render("station.html", station=s, **frame(request, p, "stations"))
