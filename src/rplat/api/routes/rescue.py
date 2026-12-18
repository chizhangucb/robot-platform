"""Rescue: one person covers several simulated stations from a browser (B06). The console lists every station of the
workspace, the ones waiting for a person first (most urgent first, as ``rplat rescue queue`` orders them), with what
each one's run reports live; a station's own screen is the takeover and label screen, built for hands-full use: one
big button per step.

The steps, each an API route and a form posting to ``/web`` plus that route:

- ``claim``: take request R of the station in the rescue queue (``RescueQueue.claim``).
- ``takeover``: ask the station's run for the arm (``RescueQueue.ask``). The run (``rplat rescue run --console``)
  reads the ask and takes the arm over through the takeover machine (``rplat.rescue.takeover``): System 0 checks
  every command, as for any takeover.
- ``handback``: ask the run to hand the arm back; the policy drives again.
- ``resolve``: close R with the person's label (a failure tag) and a note (``RescueQueue.resolve``). Closing it also
  gives the arm back, if it is still taken.
- ``release``: give the claim back; the station waits again and the arm goes back.

Every write names the request id it acts on (the page puts the one it showed in the form) and acts only while that
request is still the one open at the station: a request closed or replaced meanwhile is refused by name, never acted
on in its place. Writes need ``session:start`` (read fresh) and the station among the caller's stations: an Operator
acts only on the stations they hold. A takeover is asked only of a simulated station (every arm of its snapshot is
driven by an adapter that says it moves nothing real) whose run is listening to the console; a real arm is never
moved from here. Reading needs ``station:read``.

A station row that cannot be read is shown by name, with why; the other stations are still listed.
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, Form, Request
from pydantic import BaseModel, Field

from rplat.api.auth import Forbidden, Principal, requires
from rplat.api.routes._common import Refused, answer, frame, get, store

router = APIRouter()

CLI = {  # command -> the page that shows what it does or records (tests/web/test_cli_routes.py)
    "rescue queue": "/web/workspaces/{workspace_id}/rescue",
    "rescue run": "/web/workspaces/{workspace_id}/stations/{station_id}/rescue",
    "rescue resolve": "/web/workspaces/{workspace_id}/stations/{station_id}/rescue",
}

LIVE_MS = 250  # how often an open console page asks for the live part again
NOTE_MAX = 200
CLOSED_SHOWN = 10


# ---------------------------------------------------------------- pages from this folder's templates


@lru_cache(maxsize=1)
def env() -> Any:
    """The web app's template environment, also finding the templates in ``api/web/rescue`` and ``api/web/failures``
    (as ``rescue/...`` and ``failures/...``)."""
    from datetime import datetime, timezone

    from jinja2 import FileSystemLoader

    from rplat.api import web

    e = web.env().overlay(loader=FileSystemLoader([str(web.TEMPLATES), str(web.HERE)]))
    e.filters["clock"] = lambda ns: "" if ns is None else datetime.fromtimestamp(
        int(ns) / 1e9, tz=timezone.utc).strftime("%H:%M:%S UTC")
    return e


def render(name: str, status_code: int = 200, **ctx: Any) -> Any:
    from starlette.responses import HTMLResponse

    from rplat.api import web

    html = env().get_template(name).render(prefix=web.PREFIX, css=web.css_version(), **ctx)
    return HTMLResponse(html, status_code=status_code, headers=web.NO_STORE)


# ---------------------------------------------------------------- reads


def _queue(request: Request, p: Principal) -> Any:
    from rplat.rescue.queue import QueueRefused, RescueQueue

    try:
        return RescueQueue(request.app.state.platform.meta, p.workspace_id)
    except QueueRefused as e:
        raise Refused(str(e)) from None


def simulated(meta: Any, station: Any) -> tuple[bool, str | None]:
    """Whether every arm of the station's current snapshot is driven by an adapter that says it moves nothing real
    (``FAKE``), from the snapshot's stated adapters, never from a name. No snapshot, no arm, or an adapter this server
    does not know: not simulated, with why."""
    from rplat import slots
    from rplat.schema import StationSnapshot
    from rplat.slots.base import is_fake

    snap = meta.try_get(StationSnapshot, station.current_snapshot_id) if station.current_snapshot_id else None
    if snap is None:
        return False, f"station {station.name} has no snapshot, so nothing says it is simulated"
    arms = [d for d in snap.devices if d.kind == "arm"]
    if not arms:
        return False, f"station {station.name}'s snapshot names no arm"
    known = slots.adapters("robot")
    for d in arms:
        cls = known.get(d.adapter)
        if cls is None:
            return False, f"arm {d.role} of {station.name} is driven by {d.adapter!r}, a robot adapter this server " \
                          "does not know"
        if not is_fake(cls):
            return False, f"arm {d.role} of {station.name} is driven by {d.adapter}, which moves a real arm"
    return True, None


def _listening(look: Any) -> str | None:
    """Why the station's run is not taking the arm from the console for its open request, or None when it is."""
    return _deaf(look.open, look.report)


def _deaf(e: Any, r: Any) -> str | None:
    """Why the run behind report ``r`` is not taking the arm from the console for request ``e``, or None when it is:
    the report is a console run's, from the session the request came from, serving that request, and that session
    is not over. A request that names no session has no run that can say it serves it."""
    from rplat.rescue.escalation import ENDED

    if r is None:
        return "its run has never reported to the console (start it with rplat rescue run --console)"
    if r.get("console") is not True:
        return "its run is not a console run (rplat rescue run --console)"
    if e.session_id is None:
        return f"request {e.request_id} names no session, so no run can say it serves it"
    if r.get("session_id") != e.session_id:
        return f"the run that asked for a person (session {e.session_id}) is not the one reporting now"
    if r.get("state") == ENDED:
        return f"its session {r.get('session_id')} has ended"
    if r.get("request_id") != e.request_id:
        return f"its run serves request {r.get('request_id')}, not {e.request_id}"
    return None


def _card(p: Principal, st: Any, s: Any, look: Any, now_ns: int) -> dict[str, Any]:
    """One station on the console: its open request, the asks made under the claim that holds, what its run last
    reported, and what the caller may do now (``can``, decided here so the page decides nothing)."""
    from rplat.rescue.queue import CLAIMED, WAITING
    from rplat.rescue.takeover import AUTONOMOUS

    sim, not_sim = simulated(st, s)
    held = s.id in p.start_stations and p.can("session:start")
    e = look.open
    mine = e is not None and e.state == CLAIMED and e.claimed_by == p.member_id
    last = look.latest_ask()
    asked = last["what"] if last is not None else None
    report = dict(look.report) if look.report is not None else None
    deaf = _listening(look) if e is not None else None
    state = report.get("state") if report is not None else None
    taken = state not in (None, AUTONOMOUS, "starting", "ended")
    req = None
    if e is not None:
        req = {**e.to_dict(), "waited_s": round(max(0.0, (now_ns - e.requested_ns) / 1e9), 1)}
    # a takeover asked for is pending until the run reports after it; one that ended (handed back, timed out, a new
    # episode) leaves the run reporting autonomous again
    pending = asked == "takeover" and not (report is not None and state == AUTONOMOUS
                                           and report.get("ns", 0) > last["ns"])
    can = {"claim": held and e is not None and e.state == WAITING,
           "takeover": held and mine and sim and deaf is None and not taken and not pending,
           "handback": held and mine and (asked == "takeover" or taken),
           "resolve": held and mine,
           "release": held and mine}
    why_not = None
    if e is not None and not held:
        why_not = f"you do not hold {s.name}: only its Operators act on it"
    elif mine and not sim:
        why_not = f"takeover from here is for simulated stations only: {not_sim}"
    elif mine and deaf is not None:
        why_not = f"{s.name} cannot be taken over from here: {deaf}"
    changed = [x for x in (e.requested_ns if e else None, e.claimed_ns if e else None,
                           last["ns"] if last else None, report.get("ns") if report else None,
                           look.history[0]["resolved_ns"] if look.history else None) if isinstance(x, int)]
    return {"station_id": s.id, "station": s.name, "simulated": sim, "held": held, "request": req, "yours": mine,
            "asks": list(look.asks), "asked": asked, "report": report, "taken": taken, "can": can,
            "why_not": why_not, "history": [dict(h) for h in look.history], "changed_ns": max(changed, default=0)}


def _sort_key(card: dict[str, Any]) -> tuple:
    from rplat.rescue.queue import Entry

    e = card["request"]
    if e is None:
        return (1, 0, 0, card["station"], card["station_id"])
    return (0, *Entry.from_dict(e).sort_key(), card["station_id"])


def console_view(request: Request, p: Principal) -> dict[str, Any]:
    """Every station of the workspace with its live rescue state, the ones with an open request first, most urgent
    first. A station whose queue row cannot be read is listed in ``problems`` by name, with why; the others are
    still shown."""
    from rplat.rescue.queue import QUEUE_EVENT, QueueRefused
    from rplat.schema import Event, Station

    st = store(request, p)
    q = _queue(request, p)
    now = time.time_ns()
    stations = {s.id: s for s in st.find(Station)}
    with_rows = {r.station_id for r in st.find(Event, type=QUEUE_EVENT) if r.station_id}
    cards, problems = [], []
    for sid in sorted(set(stations) | with_rows):
        s = stations.get(sid)
        if s is None:
            problems.append({"station_id": sid, "station": sid, "why": "a rescue queue row names a station that is "
                                                                      "not in this workspace"})
            continue
        try:
            look = q.look(sid)
        except QueueRefused as e:
            problems.append({"station_id": sid, "station": s.name, "why": str(e)})
            continue
        cards.append(_card(p, st, s, look, now))
    cards.sort(key=_sort_key)
    closed = sorted(({**h, "station_id": c["station_id"], "station": c["station"]} for c in cards
                     for h in c["history"]), key=lambda h: -h["resolved_ns"])[:CLOSED_SHOWN]
    waiting = sum(1 for c in cards if c["request"] and c["request"]["state"] == "waiting")
    claimed = sum(1 for c in cards if c["request"] and c["request"]["state"] == "claimed")
    return {"workspace_id": p.workspace_id, "now_ns": now, "waiting": waiting, "claimed": claimed,
            "stations": cards, "problems": problems, "closed": closed,
            "changed_ns": max((c["changed_ns"] for c in cards), default=0)}


def station_view(request: Request, p: Principal, station_id: str) -> dict[str, Any]:
    """One station's rescue state, as on the console, with its closed requests. An unreadable row is refused (409)
    with why."""
    from rplat.rescue.queue import QueueRefused
    from rplat.schema import Station

    st = store(request, p)
    s = get(st, Station, station_id, "sta")
    try:
        look = _queue(request, p).look(s.id)
    except QueueRefused as e:
        raise Refused(str(e)) from None
    return {"workspace_id": p.workspace_id, "now_ns": time.time_ns(), **_card(p, st, s, look, time.time_ns())}


# ---------------------------------------------------------------- writes


def _held(request: Request, p: Principal, station_id: str) -> Any:
    """The station, if the caller holds it (``session:start`` was checked by the route, fresh)."""
    from rplat.schema import Station

    s = get(store(request, p), Station, station_id, "sta")
    if s.id not in p.start_stations:
        raise Forbidden(f"you do not hold station {s.name} ({s.id}): an Operator acts only on the stations assigned "
                        "to them")
    return s


def _write(fn: Any) -> Any:
    from rplat.rescue.queue import QueueRefused

    try:
        return fn()
    except QueueRefused as e:
        raise Refused(str(e)) from None


class Act(BaseModel):
    request_id: str = Field(min_length=1)


class Release(Act):
    why: str = Field(default="given back from the rescue console", min_length=1, max_length=NOTE_MAX)


class Resolve(Act):
    label: str = Field(min_length=1)
    note: str | None = Field(default=None, max_length=NOTE_MAX)


def claim(request: Request, p: Principal, station_id: str, body: Act) -> dict[str, Any]:
    s = _held(request, p, station_id)
    return _write(lambda: _queue(request, p).claim(s.id, p.member_id, request_id=body.request_id).to_dict())


def release(request: Request, p: Principal, station_id: str, body: Release) -> dict[str, Any]:
    s = _held(request, p, station_id)
    return _write(lambda: _queue(request, p).release(s.id, p.member_id, body.why.strip(),
                                                     request_id=body.request_id).to_dict())


def takeover(request: Request, p: Principal, station_id: str, body: Act) -> dict[str, Any]:
    """Ask the station's run for the arm, under the caller's claim of ``body.request_id``. Refused when the station
    is not simulated or its run is not listening to the console for that request. The listening check is on the
    same read as the ask's write. The snapshot check is a read before it: what acts on an ask is only ever
    ``run_rescue_session``, which drives a simulated station (``SimStation``) whatever the snapshot says, and whose
    report is what the listening check needs."""
    from rplat.rescue.queue import QueueRefused

    s = _held(request, p, station_id)
    sim, why = simulated(store(request, p), s)
    if not sim:
        raise Refused(f"takeover from the console is for simulated stations only: {why}")
    q = _queue(request, p)

    def listening(cur: Any, report: Any) -> None:  # on the same read as the ask's write
        deaf = _deaf(cur, report)
        if deaf is not None:
            raise QueueRefused(f"{s.name} cannot be taken over from here: {deaf}")

    return _write(lambda: q.ask(s.id, p.member_id, "takeover", request_id=body.request_id, require=listening))


def handback(request: Request, p: Principal, station_id: str, body: Act) -> dict[str, Any]:
    s = _held(request, p, station_id)
    return _write(lambda: _queue(request, p).ask(s.id, p.member_id, "handback", request_id=body.request_id))


def resolve(request: Request, p: Principal, station_id: str, body: Resolve) -> dict[str, Any]:
    """Close ``body.request_id`` with the person's label (one of the failure tags) and note. Only its claimant."""
    from rplat.rescue.failure import FAILURE_TAGS

    s = _held(request, p, station_id)
    label = body.label.strip()
    if label not in FAILURE_TAGS:
        raise ValueError(f"label must be one of {', '.join(FAILURE_TAGS)}, got {body.label!r}")
    note = (body.note or "").strip()
    how = f"{label}: {note}" if note else label
    return _write(lambda: _queue(request, p).resolve(s.id, p.member_id, how, request_id=body.request_id))


# ---------------------------------------------------------------- API

BASE = "/workspaces/{workspace_id}/stations/{station_id}/rescue"


@router.get("/workspaces/{workspace_id}/rescue")
def get_console(workspace_id: str, request: Request,
                p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: console_view(request, p))


@router.get(BASE)
def get_station_rescue(workspace_id: str, station_id: str, request: Request,
                       p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: station_view(request, p, station_id))


@router.post(BASE + "/claim")
def post_claim(workspace_id: str, station_id: str, body: Act, request: Request,
               p: Principal = Depends(requires("session:start"))) -> dict[str, Any]:
    return answer(lambda: claim(request, p, station_id, body))


@router.post(BASE + "/takeover")
def post_takeover(workspace_id: str, station_id: str, body: Act, request: Request,
                  p: Principal = Depends(requires("session:start"))) -> dict[str, Any]:
    return answer(lambda: takeover(request, p, station_id, body))


@router.post(BASE + "/handback")
def post_handback(workspace_id: str, station_id: str, body: Act, request: Request,
                  p: Principal = Depends(requires("session:start"))) -> dict[str, Any]:
    return answer(lambda: handback(request, p, station_id, body))


@router.post(BASE + "/resolve")
def post_resolve(workspace_id: str, station_id: str, body: Resolve, request: Request,
                 p: Principal = Depends(requires("session:start"))) -> dict[str, Any]:
    return answer(lambda: resolve(request, p, station_id, body))


@router.post(BASE + "/release")
def post_release(workspace_id: str, station_id: str, body: Release, request: Request,
                 p: Principal = Depends(requires("session:start"))) -> dict[str, Any]:
    return answer(lambda: release(request, p, station_id, body))


# ---------------------------------------------------------------- screens


def _labels() -> list[str]:
    from rplat.rescue.failure import FAILURE_TAGS

    return list(FAILURE_TAGS)


@router.get("/web/workspaces/{workspace_id}/rescue")
def console_page(workspace_id: str, request: Request, part: str | None = None,
                 p: Principal = Depends(requires("station:read"))) -> Any:
    """The console. ``?part=board``: only its live part, which the open page asks for every ``LIVE_MS``."""
    view = answer(lambda: console_view(request, p))
    ctx = {"view": view, "live_ms": LIVE_MS, **frame(request, p, "rescue")}
    if part == "board":
        return render("rescue/_board.html", **ctx)
    return render("rescue/console.html", error=None, done=None, **ctx)


@router.get("/web" + BASE)
def station_page(workspace_id: str, station_id: str, request: Request, part: str | None = None,
                 done: str | None = None, p: Principal = Depends(requires("station:read"))) -> Any:
    """A station's takeover and label screen. ``?part=panel``: only its live part."""
    view = answer(lambda: station_view(request, p, station_id))
    ctx = {"c": view, "live_ms": LIVE_MS, "labels": _labels(), **frame(request, p, "rescue")}
    if part == "panel":
        return render("rescue/_panel.html", **ctx)
    return render("rescue/station.html", error=None, done=DONE.get(done), **ctx)


DONE = {"claim": "Claimed. You have it.", "takeover": "Asked for the arm. The station takes it over through System 0.",
        "handback": "Asked to hand the arm back. The policy drives again.", "resolve": "Resolved, with your label.",
        "release": "Given back. The station waits for a person again."}


def _form(request: Request, p: Principal, station_id: str, step: str, run: Any) -> Any:
    """Run a form's step; on success back to the station screen saying what was done, else the screen again with
    the refusal and its status (a station that is not found stays a 404)."""
    from fastapi import HTTPException
    from pydantic import ValidationError

    from rplat.api import web

    try:
        answer(run)
    except (HTTPException, ValidationError) as e:
        if isinstance(e, HTTPException) and e.status_code == 404:
            raise
        status = e.status_code if isinstance(e, HTTPException) else 422
        why = e.detail if isinstance(e, HTTPException) else "; ".join(x["msg"] for x in e.errors())
        view = answer(lambda: station_view(request, p, station_id))
        return render("rescue/station.html", status_code=status, c=view, live_ms=LIVE_MS, labels=_labels(),
                      error=why, done=None, **frame(request, p, "rescue"))
    return web.redirect(f"{web.PREFIX}/workspaces/{p.workspace_id}/stations/{station_id}/rescue?done={step}")


@router.post("/web" + BASE + "/claim")
def claim_form(workspace_id: str, station_id: str, request: Request, request_id: str = Form(""),
               p: Principal = Depends(requires("session:start"))) -> Any:
    return _form(request, p, station_id, "claim", lambda: claim(request, p, station_id, Act(request_id=request_id)))


@router.post("/web" + BASE + "/takeover")
def takeover_form(workspace_id: str, station_id: str, request: Request, request_id: str = Form(""),
                  p: Principal = Depends(requires("session:start"))) -> Any:
    return _form(request, p, station_id, "takeover",
                 lambda: takeover(request, p, station_id, Act(request_id=request_id)))


@router.post("/web" + BASE + "/handback")
def handback_form(workspace_id: str, station_id: str, request: Request, request_id: str = Form(""),
                  p: Principal = Depends(requires("session:start"))) -> Any:
    return _form(request, p, station_id, "handback",
                 lambda: handback(request, p, station_id, Act(request_id=request_id)))


@router.post("/web" + BASE + "/resolve")
def resolve_form(workspace_id: str, station_id: str, request: Request, request_id: str = Form(""),
                 label: str = Form(""), note: str = Form(""),
                 p: Principal = Depends(requires("session:start"))) -> Any:
    return _form(request, p, station_id, "resolve",
                 lambda: resolve(request, p, station_id, Resolve(request_id=request_id, label=label, note=note or None)))


@router.post("/web" + BASE + "/release")
def release_form(workspace_id: str, station_id: str, request: Request, request_id: str = Form(""),
                 why: str = Form("given back from the rescue console"),
                 p: Principal = Depends(requires("session:start"))) -> Any:
    return _form(request, p, station_id, "release",
                 lambda: release(request, p, station_id, Release(request_id=request_id, why=why)))
