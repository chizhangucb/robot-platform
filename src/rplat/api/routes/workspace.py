"""Who am I, and my workspaces. A person's first call makes their own empty workspace (ADR 0004)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, bearer, requires, signed_in

router = APIRouter()


@router.get("/me", dependencies=[Depends(signed_in)])
def me(request: Request) -> dict[str, Any]:
    return request.app.state.access.me(bearer(request))


@router.get("/workspaces/{workspace_id}")
def workspace(workspace_id: str, request: Request,
              p: Principal = Depends(requires("workspace:read"))) -> dict[str, Any]:
    from rplat.schema import Workspace
    from rplat.store.scope import scoped

    ws = scoped(request.app.state.platform.meta, p.workspace_id).try_get(Workspace, p.workspace_id)
    return {"workspace_id": p.workspace_id, "name": ws.name if ws is not None else None, "you": p.to_dict()}
