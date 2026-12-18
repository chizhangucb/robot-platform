"""Agent motion: every motion an agent submitted in the workspace and one artifact as its verified bytes say (C08,
``rplat motion submit``, ``rplat motion review`` read only, ``rplat motion show``): the station and calibration it is
bound to, the agent key that wrote it, its waypoints, the dry run at submit and who approved or rejected exactly
those bytes (each approver checked again now).

Read only. Submitting is an agent's (its cell key, on the station's machine), reviewing a person's at the command
line, and running drives the arm through System 0 on the station's machine (``rplat motion run``, named in the CLI
walk's exceptions): none has a web action.

Checked reads only. A row and a page read the artifact through ``rplat.agent.motion.show`` (the blob read once,
hashed, refused unless it is the sha256 asked for and its submit record names it), never the blob or the records
directly. An artifact whose read is refused is listed with ``problem`` and nothing from its bytes, and its page is
refused (409) with why: never shown approved.

Model text. The note, and anything else an agent wrote, reaches a page only through the ``model`` filter
(``rplat.agent.fence.shown``) and the page's HTML escaping. Every absolute path in an answer is cut to its file name.

Data shape: ``motion_list`` is ``{"motions": [{"sha256", "submitted_at", "station", "station_id", "author_key_id",
"waypoints", "dry_run_ok", "review", "approved_by", "rejected_by", "problem"}], "total"}``, newest first (``review`` is
``approved``, ``rejected`` or ``not reviewed``; a row with ``problem`` holds only ``sha256``, ``submitted_at`` and
``problem``); ``motion_view`` is ``rplat.agent.motion.show``'s dict.

Reads need ``data:read``. Another workspace's artifact, or a name that is not a sha256, is the same 404 as one that
does not exist.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import UNREADABLE, Missing, Refused, answer, file_names_only, frame, scrub, store, \
    unreadable

router = APIRouter()

CLI = {
    "motion submit": "/web/workspaces/{workspace_id}/agent/motion",
    "motion review": "/web/workspaces/{workspace_id}/agent/motion/{sha}",
    "motion show": "/web/workspaces/{workspace_id}/agent/motion/{sha}",
}

SHOWN = 200  # the newest this many motions


def _sha(value: Any) -> str | None:
    """``value`` when it is a sha256 (64 lowercase hex digits), else None."""
    from rplat.agent.motion import MotionRefused, check_sha

    try:
        return check_sha(value)
    except MotionRefused:
        return None


def _plain(value: Any) -> Any:
    """``value`` with every mapping a dict and every tuple a list: a record's data (a ``FrozenDict``) as JSON."""
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _checked(request: Request, p: Principal, sha: str) -> dict[str, Any]:
    """``show`` of ``sha`` in the caller's workspace, or ``Refused`` with why (paths cut to file names)."""
    from rplat.agent.fence import flat
    from rplat.agent.motion import MotionRefused, show

    try:
        return _plain(show(request.app.state.platform, sha, workspace_id=p.workspace_id))
    except MotionRefused as e:
        raise Refused(file_names_only(flat(str(e)))) from None
    except UNREADABLE as e:
        raise Refused(unreadable(e)) from None


def motion_list(request: Request, p: Principal) -> dict[str, Any]:
    from collections.abc import Mapping

    from rplat.agent.motion import EV_SUBMITTED
    from rplat.schema import Event

    rows = []
    subs = sorted(store(request, p).find(Event, type=EV_SUBMITTED), key=lambda e: (e.created_at, e.id), reverse=True)
    for ev in subs[:SHOWN]:
        sha = _sha(ev.data.get("sha256") if isinstance(ev.data, Mapping) else None)
        at = ev.created_at.isoformat()
        try:
            if sha is None:
                raise Refused("its submit record names no sha256")
            r = _checked(request, p, sha)
        except Refused as e:
            rows.append({"sha256": sha, "submitted_at": at, "problem": str(e)})
            continue
        doc, rv = r["artifact"], r["reviews"]
        review = "rejected" if rv["rejected"] else "approved" if rv["ok"] else "not reviewed"
        rows.append({"sha256": sha, "submitted_at": at, "station": doc["station"], "station_id": doc["station_id"],
                     "author_key_id": doc["author"]["key_id"], "waypoints": len(doc["motion"]["waypoints"]),
                     "dry_run_ok": (r.get("dry_run") or {}).get("ok") is True, "review": review,
                     "approved_by": rv["approved"], "rejected_by": rv["rejected"], "problem": None})
    return {"motions": rows, "total": len(subs)}


def motion_view(request: Request, p: Principal, sha: str) -> dict[str, Any]:
    """``rplat motion show`` as data. A sha256 with no submit record in this workspace (another workspace's, or
    none) is ``Missing``; one whose bytes or records do not check is ``Refused`` with why."""
    from rplat.agent.fence import flat
    from rplat.agent.motion import EV_SUBMITTED, submitted_id
    from rplat.schema import Event

    ev = store(request, p).try_get(Event, submitted_id(p.workspace_id, sha)) if _sha(sha) else None
    if ev is None or ev.type != EV_SUBMITTED:
        raise Missing(f"agent motion {flat(sha)[:64]} not found")
    return scrub(_checked(request, p, sha))


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/agent/motion")
def list_motions(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: motion_list(request, p))


@router.get("/workspaces/{workspace_id}/agent/motion/{sha}")
def get_motion(workspace_id: str, sha: str, request: Request,
               p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: motion_view(request, p, sha))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/agent/motion")
def motions_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: motion_list(request, p))
    return web.screen("experiments/motions.html", view=view, shown=SHOWN, **frame(request, p, "experiments"))


@router.get("/web/workspaces/{workspace_id}/agent/motion/{sha}")
def motion_page(workspace_id: str, sha: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from fastapi import HTTPException

    from rplat.api import web

    try:
        r, refused = answer(lambda: motion_view(request, p, sha)), None
    except HTTPException as e:
        if e.status_code != 409:
            raise
        r, refused = None, e.detail
    return web.screen("experiments/motion.html", status_code=200 if r is not None else 409, r=r, sha=sha,
                      refused=refused, **frame(request, p, "experiments"))
