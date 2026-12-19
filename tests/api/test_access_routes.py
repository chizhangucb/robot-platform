"""The API's access checks, by walking the real route table: no login is 401, every route checks role and
workspace, and a route that declares no check stops the app from starting."""

import re

import pytest
from fastapi import APIRouter, Depends, Request
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from rplat.api import app as appmod
from rplat.api import auth
from rplat.api import create_app


@pytest.fixture
def app(plat, login):
    return create_app(plat, login)


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


class R:
    """One route of the live app, routers flattened."""

    def __init__(self, path, route, perms):
        self.path, self.route, self.perms = path, route, perms
        self.ws = isinstance(route, APIWebSocketRoute)
        self.methods = getattr(route, "methods", None) or set()


def _routes(app):
    out = [R(*t) for t in auth.walk_routes(app.routes)]
    assert all(isinstance(r.route, (APIRoute, APIWebSocketRoute)) for r in out)
    return out


def _fill(path, workspace_id="ws_0000000000000000"):
    return re.sub(
        r"\{(\w+)\}",
        lambda m: (
            workspace_id
            if m.group(1) == "workspace_id"
            else {"member_id": "mem_0000000000000000", "role": "operator"}.get(m.group(1), "x")
        ),
        path,
    )


def _h(token):
    return {"Authorization": f"Bearer {token}"}


#: every route that needs no login: health, and the web app's sign-in pages (A14). Pinned: a new public route is
#: a decision, so it fails here until it is added on purpose. ``/web/login/link`` (CHI-1088): the mailed link,
#: clicked, posts the access token from the fragment; it is checked with the login service like any bearer token.
PUBLIC = {"/health", "/web/login", "/web/login/code", "/web/login/link", "/web/logout", "/web/app.css"}


def test_the_public_routes_are_exactly_these(app):
    found = {r.path for r in _routes(app) if not r.perms}
    assert found == PUBLIC
    assert {
        path for _, router, public in appmod.discover_routes() if public for path in (x.path for x in router.routes)
    } == PUBLIC


def test_the_route_table_has_the_a13_routes(app):
    paths = {r.path for r in _routes(app)}
    assert {
        "/health",
        "/me",
        "/workspaces/{workspace_id}",
        "/workspaces/{workspace_id}/members",
        "/workspaces/{workspace_id}/agents",
    } <= paths


def test_every_route_except_health_is_401_without_login(client, app):
    """Every route but the public ones (health and the sign-in pages, pinned above) is 401 without login."""
    walked = 0
    for r in _routes(app):
        if r.path in PUBLIC - {"/health"}:
            continue
        if r.ws:
            for headers in ({}, _h("nope")):
                with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect(_fill(r.path), headers=headers):
                    pass
                assert e.value.code == 4401
            walked += 1
            continue
        for method in sorted(r.methods):
            path = _fill(r.path)
            for headers in ({}, _h("nope"), {"Authorization": "Basic abc"}):
                got = client.request(method, path, headers=headers, json={})
                if r.path == "/health":
                    assert got.status_code == 200, (method, path)
                else:
                    assert got.status_code == 401, (method, path, headers, got.status_code)
            walked += 1
    assert walked >= 8


def test_every_route_but_health_declares_a_check(app):
    for r in _routes(app):
        perms = r.perms
        if r.path in PUBLIC:
            assert perms == []
        else:
            assert perms and set(perms) <= auth.PERMISSIONS | {auth.SELF}, r.path
            assert perms == [auth.SELF] or "{workspace_id}" in r.path, r.path


def test_every_workspace_route_refuses_a_non_member_with_the_same_404(client, app, people):
    bob, ws = people["bob"], people["ws"]
    for r in _routes(app):
        if "{workspace_id}" not in r.path:
            continue
        for method in sorted(r.methods):
            for target in (ws, "ws_0000000000000000"):
                got = client.request(method, _fill(r.path, target), headers=_h(bob), json={})
                assert got.status_code == 404, (method, r.path, got.status_code, got.text)
                assert got.json() == {"detail": f"workspace {target} not found"}


def test_every_route_an_operator_may_not_use_refuses_with_403(client, app, people, access):
    """An Operator gets 403 from every workspace route whose permission its role lacks (members, data, training,
    simulation), and is let past the check on the rest (stations: A14)."""
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    access.add_member(alice, ws, email="bob@example.com", roles=["operator"], station_ids=[people["s1"]])
    allowed = auth.ROLE_PERMISSIONS[auth.OPERATOR]
    refused = 0
    for r in _routes(app):
        if "{workspace_id}/" not in r.path:
            continue
        for method in sorted(r.methods):
            got = client.request(method, _fill(r.path, ws), headers=_h(bob), json={})
            if set(r.perms) <= allowed:
                assert got.status_code not in (401, 403), (method, r.path, got.status_code)
            else:
                assert got.status_code == 403, (method, r.path, got.status_code)
                refused += 1
    assert refused >= 6
    assert client.get(f"/workspaces/{ws}", headers=_h(bob)).json()["you"]["roles"] == ["operator"]


def test_me_makes_a_home_and_shows_only_your_workspaces(client, people, sign_in):
    new = sign_in("new@example.com")
    r = client.get("/me", headers=_h(new))
    assert r.status_code == 200
    (w,) = r.json()["workspaces"]
    assert w["home"] and w["workspace_id"] not in (people["ws"], people["bob_ws"])
    got = client.get(f"/workspaces/{w['workspace_id']}", headers=_h(new)).json()
    assert got["name"] == "new's workspace" and got["you"]["roles"] == ["admin", "engineer"]


def test_admin_adds_a_member_and_access_appears_only_after(client, people):
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    assert client.get(f"/workspaces/{ws}", headers=_h(bob)).status_code == 404
    r = client.post(
        f"/workspaces/{ws}/members",
        headers=_h(alice),
        json={"email": "bob@example.com", "roles": ["operator"], "station_ids": [people["s1"]]},
    )
    assert r.status_code == 201, r.text
    mid = r.json()["member_id"]
    assert r.json()["stations"] == {"operator": [people["s1"]]}
    assert client.get(f"/workspaces/{ws}", headers=_h(bob)).status_code == 200
    r = client.put(
        f"/workspaces/{ws}/members/{mid}/roles/operator/stations",
        headers=_h(alice),
        json={"station_ids": [people["s2"]]},
    )
    assert r.status_code == 200 and r.json()["stations"] == {"operator": [people["s2"]]}
    r = client.post(f"/workspaces/{ws}/members/{mid}/roles", headers=_h(alice), json={"role": "engineer"})
    assert r.status_code == 200 and r.json()["roles"] == ["engineer", "operator"]
    assert [m["member_id"] for m in client.get(f"/workspaces/{ws}/members", headers=_h(bob)).json()] != []
    assert client.delete(f"/workspaces/{ws}/members/{mid}", headers=_h(alice)).status_code == 200
    assert client.get(f"/workspaces/{ws}", headers=_h(bob)).status_code == 404


def test_bad_input_is_422_and_unknown_member_404(client, people):
    alice, ws = people["alice"], people["ws"]
    assert (
        client.post(
            f"/workspaces/{ws}/members", headers=_h(alice), json={"email": "x@example.com", "roles": ["owner"]}
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/workspaces/{ws}/members",
            headers=_h(alice),
            json={"email": "x@example.com", "roles": ["operator"], "station_ids": ["sta_0000000000000000"]},
        ).status_code
        == 404
    )
    assert client.delete(f"/workspaces/{ws}/members/mem_0000000000000000", headers=_h(alice)).status_code == 404
    assert (
        client.put(
            f"/workspaces/{ws}/members/x/roles/engineer/stations", headers=_h(alice), json={"station_ids": []}
        ).status_code
        == 422
    )


def test_an_agent_key_over_http_has_only_its_roles_reach(client, people):
    alice, ws = people["alice"], people["ws"]
    r = client.post(
        f"/workspaces/{ws}/agents", headers=_h(alice), json={"display_name": "runner", "roles": ["operator"]}
    )
    assert r.status_code == 201
    key = r.json()["key"]
    assert client.get(f"/workspaces/{ws}", headers=_h(key)).status_code == 200
    assert client.get(f"/workspaces/{ws}/members", headers=_h(key)).status_code == 403
    assert (
        client.post(
            f"/workspaces/{ws}/members", headers=_h(key), json={"email": "x@example.com", "roles": ["admin"]}
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/workspaces/{ws}/agents", headers=_h(key), json={"display_name": "child", "roles": ["admin"]}
        ).status_code
        == 403
    )
    assert client.get(f"/workspaces/{people['bob_ws']}", headers=_h(key)).status_code == 404
    me = client.get("/me", headers=_h(key)).json()
    assert me["kind"] == "agent" and [w["workspace_id"] for w in me["workspaces"]] == [ws]


def _install(monkeypatch, router):
    orig = appmod.discover_routes
    monkeypatch.setattr(appmod, "discover_routes", lambda: [*orig(), ("extra", router, False)])


def test_a_route_with_no_check_stops_the_app_from_starting(monkeypatch, plat, login):
    r = APIRouter()

    @r.get("/workspaces/{workspace_id}/open")
    def open_route(workspace_id: str):
        return {}

    _install(monkeypatch, r)
    with pytest.raises(RuntimeError, match="/workspaces/{workspace_id}/open: declares no permission"):
        create_app(plat, login)


def test_a_workspace_check_on_a_path_with_no_workspace_stops_the_app(monkeypatch, plat, login):
    r = APIRouter()

    @r.get("/stations", dependencies=[Depends(auth.requires("station:read"))])
    def stations():
        return {}

    _install(monkeypatch, r)
    with pytest.raises(RuntimeError, match="needs {workspace_id} in the path"):
        create_app(plat, login)


def test_routers_inside_routers_and_plain_routes_are_checked_too(monkeypatch, plat, login):
    from starlette.responses import PlainTextResponse

    inner = APIRouter()

    @inner.get("/workspaces/{workspace_id}/inner")
    def ok(workspace_id: str):
        return {}

    outer = APIRouter()
    outer.include_router(inner, dependencies=[Depends(auth.requires("workspace:read"))])
    auth.check_routes(outer.routes)  # the include's own check counts
    outer.add_route("/raw", lambda request: PlainTextResponse("hi"))
    _install(monkeypatch, outer)
    with pytest.raises(RuntimeError, match="/raw: declares no permission"):
        create_app(plat, login)


def test_unknown_permissions_are_refused_when_declared():
    with pytest.raises(ValueError, match="unknown permission"):
        auth.requires("station:delete-everything")


def test_websocket_routes_check_role_and_workspace(monkeypatch, plat, login, people, access):
    from fastapi import WebSocket

    r = APIRouter()

    @r.websocket("/workspaces/{workspace_id}/live")
    async def live(ws: WebSocket, workspace_id: str, p: auth.Principal = Depends(auth.requires("member:read"))):
        await ws.accept()
        await ws.send_json({"member": p.member_id})
        await ws.close()

    _install(monkeypatch, r)
    c = TestClient(create_app(plat, login))
    access = c.app.state.access  # the app's own: a change through another instance shows after its cache window
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    with c.websocket_connect(f"/workspaces/{ws}/live", headers=_h(alice)) as s:
        assert s.receive_json()["member"].startswith("mem_")
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(f"/workspaces/{ws}/live", headers=_h(bob)):
        pass
    assert e.value.code == 4404
    access.add_member(alice, ws, email="bob@example.com", roles=["operator"])
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(f"/workspaces/{ws}/live", headers=_h(bob)):
        pass
    assert e.value.code == 4403


def test_an_access_check_that_breaks_refuses_and_is_logged(monkeypatch, client, people, caplog):
    def boom(*a, **k):
        raise RuntimeError("store down")

    monkeypatch.setattr(client.app.state.access, "_memberships", boom)
    with caplog.at_level("ERROR", logger="rplat.api"):
        assert client.get(f"/workspaces/{people['ws']}", headers=_h(people["alice"])).status_code == 401
    assert "store down" in caplog.text


def test_a_route_reads_the_principal_it_was_given(monkeypatch, plat, login, people):
    r = APIRouter()

    @r.get("/workspaces/{workspace_id}/whoami", dependencies=[Depends(auth.requires("workspace:read"))])
    def whoami(workspace_id: str, request: Request):
        return request.state.principal.to_dict()

    _install(monkeypatch, r)
    c = TestClient(create_app(plat, login))
    got = c.get(f"/workspaces/{people['ws']}/whoami", headers=_h(people["alice"])).json()
    assert got["workspace_id"] == people["ws"] and got["roles"] == ["admin", "engineer"]
