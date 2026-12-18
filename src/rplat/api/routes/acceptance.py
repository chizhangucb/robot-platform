"""Acceptance: every acceptance report of the workspace and one report as it was recorded (``rplat accept``,
``rplat.eval.acceptance``): its verdict, every check, every number with the record it was read from, the regression
suite and the twin; whether its document still has the bytes recorded for it. Beside them: the regression checks of
promoted checkpoints (``rplat promotion check``), factory metrics over chosen sessions (``rplat factory``) and one
station's twin as it stands now (``rplat twin status``: level, gates, the calibration's residual).

Read only: writing a report runs the regression suite on a station, which has no API operation.

Data shape. ``acceptance_list``::

    {"stations": [{"id", "name", "report_id", "verdict", "created_at"}],    # each station's newest report, or none
     "reports": [{"report_id", "station", "station_id", "verdict", "accepted", "written", "checkpoint_id",
                  "reasons", "created_at"}],                                  # newest first
     "checks": [{"id", "station", "station_id", "checkpoint_id", "regressed", "refused", "reasons",
                 "created_at"}]}                                      # through each station's checked history

A regression check is listed as ``rplat promotion history`` reads it: one whose station's history does not check is
listed with ``refused`` (why) and no verdict (``regressed`` None), never as held. ``report_view`` is the recorded
report (the event's data) plus ``report_id``, ``document`` (``{"verified": bool, "problem"}``: the document's bytes
against the sha256 recorded, ``read_report``) and no file path (a path on the server is not the reader's
business). A report that says it was not written is shown with why, never as accepted paper. ``factory_view`` is
``{"sessions": [choosable], "chosen", "takt_s", "metrics": FactoryMetrics.to_dict() or None, "refused"}``.
``twin_view`` is ``{"station_id", "station", "twin": twin_section(...) or None, "numbers"}``.

Every read needs ``data:read``.
"""
from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import (UNREADABLE, Missing, answer, file_names_only, frame, get, scrub, store,
                                      unreadable)

router = APIRouter()

CLI = {
    "accept": "/web/workspaces/{workspace_id}/acceptance/{report_id}",
    "promotion check": "/web/workspaces/{workspace_id}/acceptance",
    "factory": "/web/workspaces/{workspace_id}/factory",
    "twin status": "/web/workspaces/{workspace_id}/stations/{station_id}/twin",
    "twin build": "/web/workspaces/{workspace_id}/stations/{station_id}/twin",
    "twin gate": "/web/workspaces/{workspace_id}/stations/{station_id}/twin",
    "twin calibrate": "/web/workspaces/{workspace_id}/stations/{station_id}/twin",
    "twin measure": "/web/workspaces/{workspace_id}/stations/{station_id}/twin",
    "twin decide": "/web/workspaces/{workspace_id}/stations/{station_id}/twin",
    "twin splat": "/web/workspaces/{workspace_id}/stations/{station_id}/twin",
}

REPORTS_SHOWN = 200
SESSIONS_CHOOSABLE = 100  # the newest this many sessions are offered on the factory screen
MAX_CHOSEN = 50  # sessions one factory request measures


# ---------------------------------------------------------------- reads


def acceptance_list(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.eval.acceptance import EVENT
    from rplat.improve.promote import CHECK_EVENT
    from rplat.schema import Event, Station

    st = store(request, p)
    names = {s.id: s.name for s in st.find(Station)}
    histories: dict[Any, Any] = {}
    evs = sorted(st.find(Event, type=EVENT), key=lambda e: (e.created_at, e.id), reverse=True)
    reports = []
    for e in evs[:REPORTS_SHOWN]:
        d = e.data
        ok = _accepted(d) and _document(request, e.id)["verified"]  # only a record that says accepted is read
        reports.append({"report_id": e.id, "station": d.get("station"), "station_id": e.station_id,
                        "verdict": "accepted" if ok else "not accepted", "accepted": ok,
                        "written": d.get("written") is True, "checkpoint_id": d.get("checkpoint_id"),
                        "reasons": scrub(list(d.get("reasons") or [])), "created_at": e.created_at.isoformat()})
    newest: dict[str, Any] = {}
    for r in reports:
        newest.setdefault(r["station_id"], r)
    stations = [{"id": sid, "name": name, "report_id": newest[sid]["report_id"] if sid in newest else None,
                 "verdict": newest[sid]["verdict"] if sid in newest else None,
                 "created_at": newest[sid]["created_at"] if sid in newest else None}
                for sid, name in sorted(names.items(), key=lambda x: (x[1], x[0]))]
    checks = []
    for e in sorted(st.find(Event, type=CHECK_EVENT), key=lambda e: (e.created_at, e.id),
                    reverse=True)[:REPORTS_SHOWN]:
        refused = _check_refused(request, p, e, histories)
        checks.append({"id": e.id, "station_id": e.station_id, "station": names.get(e.station_id, e.station_id),
                       "checkpoint_id": e.data.get("checkpoint_id"), "refused": refused,
                       "regressed": None if refused else e.data.get("regressed"),
                       "reasons": scrub(list(e.data.get("reasons") or [])),
                       "comparison_id": e.data.get("comparison_id"), "created_at": e.created_at.isoformat()})
    return {"stations": stations, "reports": reports, "total": len(evs), "checks": checks}


def _check_refused(request: Request, p: Principal, ev: Any, histories: dict[Any, Any]) -> str | None:
    """Why the regression check ``ev`` does not read as ``rplat promotion history`` reads it (the station's checked
    promotion history: contiguous, never changed, nothing outside it), or None. ``histories`` keeps each station's
    read for the next check of it."""
    from rplat.improve.promote import PromotionRefused, history

    sid = ev.station_id
    if sid not in histories:
        try:  # the history's own checks read the store's versions; it reads only rows of this workspace
            h = history(request.app.state.platform.meta, p.workspace_id, sid) if sid else None
            histories[sid] = {x.id for x in h.checks} if h is not None else "the check names no station"
        except PromotionRefused as e:
            histories[sid] = "its station's promotion history does not check: " + file_names_only("; ".join(e.reasons))
        except UNREADABLE as e:
            histories[sid] = unreadable(e)
    got = histories[sid]
    if isinstance(got, str):
        return got
    return None if ev.id in got else f"check {ev.id} is not in its station's promotion history"


def _accepted(d: Any) -> bool:
    """Accepted only when the record says so and says its document was written: a report whose paper is not in
    place signs nothing off. Anything missing or not exactly True is not accepted."""
    return d.get("accepted") is True and d.get("verdict") == "accepted" and d.get("written") is True


def report_view(request: Request, p: Principal, report_id: str) -> dict[str, Any]:
    from rplat.eval.acceptance import EVENT
    from rplat.schema import Event, is_id

    st = store(request, p)
    ev = st.try_get(Event, report_id) if is_id(report_id, "ev") else None
    if ev is None or ev.type != EVENT:
        raise Missing(f"acceptance report {report_id} not found")
    d = scrub(ev.model_dump(mode="json")["data"])  # platform-written reasons: file names, never the server's folders
    files = d.pop("files", None) or {}
    doc = _document(request, report_id)
    d.pop("config", None)
    ok = _accepted(d) and doc["verified"]  # a document that does not check signs nothing off
    return {**d, "report_id": report_id, "station_id": ev.station_id, "created_at": ev.created_at.isoformat(),
            "accepted": ok, "verdict": "accepted" if ok else "not accepted",
            "sha256": {k: (v or {}).get("sha256") for k, v in files.items()}, "document": doc}


def _document(request: Request, report_id: str) -> dict[str, Any]:
    """Whether the report's document still has the bytes its record names (``read_report``), with why not."""
    from rplat.eval.acceptance import read_report

    try:
        read_report(request.app.state.platform, report_id)
        return {"verified": True, "problem": None}
    except (ValueError, OSError) as e:
        return {"verified": False, "problem": file_names_only(str(e))}


def factory_view(request: Request, p: Principal, sessions: list[str], takt: float | None) -> dict[str, Any]:
    """``rplat factory`` over the chosen sessions of this workspace, and the sessions there are to choose from. A
    session not in this workspace's index is not found (404). Metrics that cannot be made are ``refused`` with why;
    incomplete ones are shown with ``complete`` false and the reasons."""
    from rplat.data.index import Index
    from rplat.eval.factory import FactoryRefused, from_index

    if takt is not None and not (math.isfinite(takt) and takt > 0):
        raise ValueError(f"takt must be a number of seconds > 0, got {takt}")
    chosen = list(dict.fromkeys(s.strip() for s in sessions if s and s.strip()))
    if len(chosen) > MAX_CHOSEN:
        raise ValueError(f"at most {MAX_CHOSEN} sessions at once, got {len(chosen)}")
    idx = Index(request.app.state.platform.home / "index")
    mine = sorted((s for s in idx.sessions() if s.workspace_id == p.workspace_id),
                  key=lambda s: (s.started_at_ns or 0, s.id), reverse=True)
    ids = {s.id for s in mine}
    for sid in chosen:
        if sid not in ids:
            raise Missing(f"session {sid} not found")
    from rplat.schema import Station

    names = {s.id: s.name for s in store(request, p).find(Station)}
    out: dict[str, Any] = {"sessions": [{"id": s.id, "mode": s.mode, "station_id": s.station_id,
                                         "station": names.get(s.station_id, s.station_id),
                                         "started_at_ns": s.started_at_ns, "chosen": s.id in chosen}
                                        for s in mine[:SESSIONS_CHOOSABLE]],
                           "chosen": chosen, "takt_s": takt, "metrics": None, "refused": None}
    if chosen:
        try:
            out["metrics"] = from_index(idx, chosen, workspace_id=p.workspace_id, takt_s=takt).to_dict()
        except FactoryRefused as e:
            out["refused"] = file_names_only(str(e))
    return out


def twin_view(request: Request, p: Principal, station_id: str) -> dict[str, Any]:
    """The station's twin as it is now, as an acceptance report shows it: its level from the scene and gates (the
    ``Twin`` record must agree), the gates passed, and the calibration's residual when the contact gate passed on
    it. Anything that does not check is a note with no number."""
    from rplat.eval.acceptance import twin_section
    from rplat.schema import Station

    s = get(store(request, p), Station, station_id, "sta")
    twin, numbers = twin_section(request.app.state.platform, s, p.workspace_id)
    return {"station_id": s.id, "station": s.name, "twin": scrub(twin), "numbers": [n.to_dict() for n in numbers]}


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/acceptance")
def list_acceptance(workspace_id: str, request: Request,
                    p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: acceptance_list(request, p))


@router.get("/workspaces/{workspace_id}/acceptance/{report_id}")
def get_acceptance(workspace_id: str, report_id: str, request: Request,
                   p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: report_view(request, p, report_id))


@router.get("/workspaces/{workspace_id}/factory")
def get_factory(workspace_id: str, request: Request, session: list[str] = Query(default=[]),
                takt: float | None = None, p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: factory_view(request, p, session, takt))


@router.get("/workspaces/{workspace_id}/stations/{station_id}/twin")
def get_twin(workspace_id: str, station_id: str, request: Request,
             p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: twin_view(request, p, station_id))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/acceptance")
def acceptance_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: acceptance_list(request, p))
    return web.screen("acceptance/acceptance.html", view=view, **frame(request, p, "acceptance"))


@router.get("/web/workspaces/{workspace_id}/acceptance/{report_id}")
def report_page(workspace_id: str, report_id: str, request: Request,
                p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    r = answer(lambda: report_view(request, p, report_id))
    return web.screen("acceptance/report.html", r=r, **frame(request, p, "acceptance"))


@router.get("/web/workspaces/{workspace_id}/factory")
def factory_page(workspace_id: str, request: Request, session: list[str] = Query(default=[]),
                 takt: str | None = None, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    # the form's empty takt box sends takt=""; on this page that is no takt
    value = None
    if takt is not None and takt.strip():
        try:
            value = float(takt)
        except ValueError:
            value = math.nan  # refused by the read, with its reason
    view = answer(lambda: factory_view(request, p, session, value))
    return web.screen("acceptance/factory.html", view=view, **frame(request, p, "acceptance"))


@router.get("/web/workspaces/{workspace_id}/stations/{station_id}/twin")
def twin_page(workspace_id: str, station_id: str, request: Request,
              p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: twin_view(request, p, station_id))
    return web.screen("acceptance/twin.html", view=view, **frame(request, p, "acceptance"))
