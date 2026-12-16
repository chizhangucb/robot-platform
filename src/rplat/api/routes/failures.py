"""Failures: every episode of the workspace that failed or waits for a person's review, newest first, with the failure
judge's tag (B05 ``rplat.rescue.failure``), the monitors that fired in it, whether a person took the arm over in it,
and the rescue request it raised with how the person resolved it (their label). Optionally one station's only.

Episodes are read from the session index, where the failure labels live (``record_label``), the way the Collect
screen reads them; the rescue requests from each station's rescue queue row. A row that cannot be read is listed by
name, with why, and the rest are still shown. Needs ``station:read``.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import answer, frame, get, store

router = APIRouter()

SHOWN = 200  # the newest this many failures


def failures_view(request: Request, p: Principal, station_id: str | None = None) -> dict[str, Any]:
    from rplat.data.index import Index
    from rplat.rescue.failure import FAILURE_TAGS
    from rplat.rescue.queue import QueueRefused, RescueQueue
    from rplat.schema import Station

    st = store(request, p)
    stations = {s.id: s for s in st.find(Station)}
    if station_id is not None and not station_id.strip():
        raise ValueError("station_id is blank: name a station, or leave it out for every station")
    if station_id is not None:
        stations = {station_id: get(st, Station, station_id, "sta")}
    platform = request.app.state.platform
    q = RescueQueue(platform.meta, p.workspace_id)
    problems, rescues = [], {}
    for sid, s in sorted(stations.items()):
        try:
            look = q.look(sid)
        except QueueRefused as e:
            problems.append({"station_id": sid, "station": s.name, "why": str(e)})
            continue
        for h in look.history:
            if h.get("episode_id"):
                rescues.setdefault(h["episode_id"], h)
    rows = []
    for e in Index(platform.home / "index").episodes():
        if e.workspace_id != p.workspace_id or e.station_id not in stations or e.derived_from is not None:
            continue
        review = "needs_review" in e.validity_flags
        if e.outcome != "failure" and e.failure_label is None and not review:
            continue
        h = rescues.get(e.id)
        rows.append({"episode_id": e.id, "session_id": e.session_id, "station_id": e.station_id,
                     "station": stations[e.station_id].name, "start_time_ns": e.start_time_ns,
                     "end_reason": e.end_reason, "outcome": e.outcome, "failure_label": e.failure_label,
                     "needs_review": review, "alerts": sorted(x.split(":", 1)[1] for x in e.labels
                                                              if x.startswith("alert:")),
                     "rescued": "rescued" in e.labels,
                     "rescue": None if h is None else {k: h.get(k) for k in ("request_id", "rung", "cause",
                                                                             "resolved_by", "resolved_ns", "how")}})
    rows.sort(key=lambda r: (-(r["start_time_ns"] or 0), r["episode_id"]))
    counts = {t: sum(1 for r in rows if r["failure_label"] == t) for t in FAILURE_TAGS}
    return {"workspace_id": p.workspace_id, "station_id": station_id, "total": len(rows), "counts": counts,
            "episodes": rows[:SHOWN], "problems": problems,
            "stations": sorted(({"id": s.id, "name": s.name} for s in st.find(Station)), key=lambda s: s["name"])}


@router.get("/workspaces/{workspace_id}/failures")
def list_failures(workspace_id: str, request: Request, station_id: str | None = None,
                  p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: failures_view(request, p, station_id))


@router.get("/web/workspaces/{workspace_id}/failures")
def failures_page(workspace_id: str, request: Request, station_id: str | None = None,
                  p: Principal = Depends(requires("station:read"))) -> Any:
    from rplat.api.routes.rescue import render

    # the form's "every station" choice submits an empty station_id: on this page that is the whole workspace
    view = answer(lambda: failures_view(request, p, station_id or None))
    return render("failures/failures.html", view=view, **frame(request, p, "rescue"))
