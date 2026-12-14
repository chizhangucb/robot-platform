"""Members of a workspace: add people by email, give roles, assign stations, add agents with keys, remove.

Each route calls the same operation in ``rplat.api.auth.Access`` that ``rplat members`` calls, with the caller's
token, so the API and the command line make the same checks.
"""
from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from rplat.api.auth import Forbidden, NotFound, bearer, requires
from rplat.slots.base import AuthError

router = APIRouter()


class AddMember(BaseModel):
    email: str = Field(max_length=320)
    roles: list[str] = Field(min_length=1, max_length=3)
    station_ids: list[str] = Field(default_factory=list, max_length=1000)
    display_name: str | None = Field(default=None, max_length=200)


class GrantRole(BaseModel):
    role: str
    station_ids: list[str] = Field(default_factory=list, max_length=1000)


class Stations(BaseModel):
    station_ids: list[str] = Field(max_length=1000)


class AddAgent(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)
    roles: list[str] = Field(min_length=1, max_length=3)


def _run(fn: Callable[[], Any]) -> Any:
    """Each operation checks the login again, fresh (the route's own check may have used a cached one), so a
    login signed out since then gets 401 here too."""
    try:
        return fn()
    except AuthError:
        raise HTTPException(401, "login required", headers={"WWW-Authenticate": "Bearer"}) from None
    except NotFound as e:
        raise HTTPException(404, str(e)) from None
    except Forbidden as e:
        raise HTTPException(403, str(e)) from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


def _access(request: Request) -> Any:
    return request.app.state.access


@router.get("/workspaces/{workspace_id}/members", dependencies=[Depends(requires("member:read"))])
def list_members(workspace_id: str, request: Request) -> list[dict[str, Any]]:
    return _run(lambda: _access(request).list_members(bearer(request), workspace_id))


@router.post("/workspaces/{workspace_id}/members", status_code=201, dependencies=[Depends(requires("member:write"))])
def add_member(workspace_id: str, body: AddMember, request: Request) -> dict[str, Any]:
    return _run(lambda: _access(request).add_member(
        bearer(request), workspace_id, email=body.email, roles=body.roles, station_ids=body.station_ids,
        display_name=body.display_name))


@router.post("/workspaces/{workspace_id}/members/{member_id}/roles",
             dependencies=[Depends(requires("member:write"))])
def grant_role(workspace_id: str, member_id: str, body: GrantRole, request: Request) -> dict[str, Any]:
    return _run(lambda: _access(request).grant_role(bearer(request), workspace_id, member_id, body.role,
                                                    body.station_ids))


@router.put("/workspaces/{workspace_id}/members/{member_id}/roles/{role}/stations",
            dependencies=[Depends(requires("station:assign"))])
def assign_stations(workspace_id: str, member_id: str, role: str, body: Stations, request: Request) -> dict[str, Any]:
    return _run(lambda: _access(request).assign_stations(bearer(request), workspace_id, member_id, role,
                                                         body.station_ids))


@router.delete("/workspaces/{workspace_id}/members/{member_id}", dependencies=[Depends(requires("member:write"))])
def remove_member(workspace_id: str, member_id: str, request: Request) -> dict[str, Any]:
    return _run(lambda: _access(request).remove_member(bearer(request), workspace_id, member_id))


@router.post("/workspaces/{workspace_id}/agents", status_code=201, dependencies=[Depends(requires("agent:write"))])
def add_agent(workspace_id: str, body: AddAgent, request: Request) -> dict[str, Any]:
    return _run(lambda: _access(request).add_agent(bearer(request), workspace_id, display_name=body.display_name,
                                                   roles=body.roles))
