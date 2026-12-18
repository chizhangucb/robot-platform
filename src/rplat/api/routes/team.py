"""Members screen: the people and agents of the workspace with their roles and the stations each may start
sessions on, from the same operation as ``rplat members list`` and its API route (``Access.list_members``, with the
caller's token, so the same check runs).

Read only on the web: adding, granting, assigning and removing have API routes (``rplat.api.routes.members``) and
stay there and on the command line; this screen offers no form for them yet. Needs ``member:read``.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, bearer, requires
from rplat.api.routes._common import frame

router = APIRouter()

CLI = {
    "members list": "/web/workspaces/{workspace_id}/members",
    "members add": "/web/workspaces/{workspace_id}/members",
    "members agent": "/web/workspaces/{workspace_id}/members",
    "members assign": "/web/workspaces/{workspace_id}/members",
    "members grant": "/web/workspaces/{workspace_id}/members",
    "members remove": "/web/workspaces/{workspace_id}/members",
}


def members_view(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.api.routes.members import _run
    from rplat.schema import Station
    from rplat.api.routes._common import store

    rows = _run(lambda: request.app.state.access.list_members(bearer(request), p.workspace_id))
    names = {s.id: s.name for s in store(request, p).find(Station)}
    for r in rows:
        r["station_names"] = {role: [names.get(s, s) for s in ids] for role, ids in (r.get("stations") or {}).items()}
    return {"members": sorted(rows, key=lambda r: (r["kind"], r["display_name"] or "", r["member_id"]))}


@router.get("/web/workspaces/{workspace_id}/members")
def members_page(workspace_id: str, request: Request, p: Principal = Depends(requires("member:read"))) -> Any:
    from rplat.api import web

    view = members_view(request, p)
    return web.screen("team/members.html", view=view, **frame(request, p, "members"))
