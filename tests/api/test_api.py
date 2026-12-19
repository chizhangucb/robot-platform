"""What a caller sees from the API: health is open, everything else needs login, it starts offline."""

import re

import pytest
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.testclient import TestClient

from rplat.api import create_app
from rplat.api import app as appmod
from rplat.api.auth import signed_in
from rplat.platform import Platform
from rplat.cli import build_app
from typer.testing import CliRunner


def _person(login, subject):
    from rplat.slots import Identity

    return login._issue(Identity(subject=subject, kind="person")).token


@pytest.fixture
def parts(tmp_path):
    from rplat.adapters.login.fake import FakeLogin

    return Platform.ephemeral(tmp_path), FakeLogin()


@pytest.fixture
def client(parts):
    p, login = parts
    return TestClient(create_app(p, login))


def test_health_is_200_without_login(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"  # and the build it runs: test_health_build.py


@pytest.mark.parametrize("path", ["/", "/anything", "/api/v1/stations", "/docs", "/openapi.json"])
def test_other_paths_without_login_are_401(client, path):
    assert client.get(path).status_code == 401


def test_bad_token_is_401_and_good_token_reaches_the_route(parts, monkeypatch):
    p, login = parts
    r = APIRouter(dependencies=[Depends(signed_in)])

    @r.get("/whoami")
    def whoami(request: Request):
        return {"sub": request.state.identity.subject}

    monkeypatch.setattr(appmod, "discover_routes", lambda: [("x", r, False)])
    c = TestClient(create_app(p, login))
    assert c.get("/whoami", headers={"Authorization": "Bearer nope"}).status_code == 401
    orphan = login.issue_agent_key("agent:a")  # an agent key whose member does not exist reaches nothing
    assert c.get("/whoami", headers={"Authorization": f"Bearer {orphan}"}).status_code == 401
    token = _person(login, "a")
    ok = c.get("/whoami", headers={"Authorization": f"Bearer {token}"})
    assert ok.status_code == 200 and ok.json() == {"sub": "a"}
    assert c.get("/missing", headers={"Authorization": f"Bearer {token}"}).status_code == 404
    login.revoke(token)
    assert c.get("/whoami", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_no_login_configured_refuses_everything_but_health(parts, monkeypatch):
    monkeypatch.delenv("RPLAT_LOGIN", raising=False)
    c = TestClient(create_app(parts[0]))
    assert c.get("/health").status_code == 200
    assert c.get("/x", headers={"Authorization": "Bearer t"}).status_code == 401


def test_fake_login_needs_its_own_flag(monkeypatch):
    with pytest.raises(RuntimeError, match="RPLAT_ALLOW_FAKE_LOGIN"):
        appmod.build_login({"RPLAT_LOGIN": "fake"})
    assert appmod.build_login({"RPLAT_LOGIN": "fake", "RPLAT_ALLOW_FAKE_LOGIN": "1"}) is not None
    with pytest.raises(RuntimeError, match="no adapter"):
        appmod.build_login({"RPLAT_LOGIN": "nope"})


def test_fake_login_flag_does_not_allow_fake_meta(tmp_path, monkeypatch):
    from rplat.config import Config, ConfigError, SlotChoice

    monkeypatch.setenv("RPLAT_ALLOW_FAKE_LOGIN", "1")
    cfg = Config(home=tmp_path, meta=SlotChoice("fake"), allow_fakes=False)
    with pytest.raises(ConfigError):
        Platform(cfg)


def test_starts_on_sqlite_and_local_folder_with_no_network(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)  # no rplat.yaml here: defaults
    app = create_app()  # the suite blocks sockets, so this proves it needs none
    assert type(app.state.platform.meta).__name__.lower().startswith("sqlite")
    assert app.state.platform.blob.ADAPTER_NAME == "local"  # the wrapped adapter, behind the storage cap
    assert TestClient(app).get("/health").status_code == 200


def test_serve_command_is_discovered():
    r = CliRunner().invoke(build_app(), ["serve", "--help"])
    out = re.sub(r"\x1b\[[0-9;]*m", "", r.output)  # CI sets GITHUB_ACTIONS, which makes typer color option names
    assert r.exit_code == 0 and "--port" in out


@pytest.fixture
def protected(parts, monkeypatch):
    p, login = parts
    r = APIRouter(dependencies=[Depends(signed_in)])

    @r.get("/stations")  # signed_in alone may not sit on a path with ids (auth.route_problems)
    def station(sid: str):
        raise HTTPException(404, f"station {sid} not found", headers={"X-Why": "missing"})

    monkeypatch.setattr(appmod, "discover_routes", lambda: [*_orig(), ("x", r, False)])
    return TestClient(create_app(p, login), raise_server_exceptions=False), login


_orig = appmod.discover_routes


def test_a_routes_own_404_detail_and_headers_come_through(protected):
    c, login = protected
    h = {"Authorization": f"Bearer {_person(login, 'a')}"}
    r = c.get("/stations?sid=abc", headers=h)
    assert r.status_code == 404 and r.json() == {"detail": "station abc not found"} and r.headers["x-why"] == "missing"
    assert c.get("/nothing-here", headers=h).status_code == 404


@pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS", "POST", "DELETE"])
@pytest.mark.parametrize(
    "path",
    [
        "/stations/abc",
        "/stations/abc/",
        "/stations%2fabc",
        "/stations/",
        "/stations",
        "//stations/abc",
        "/health/",
        "/health%2f",
        "/nothing",
    ],
)
def test_logged_out_callers_get_401_for_any_method_and_path(protected, method, path):
    c, _ = protected
    r = c.request(method, path, follow_redirects=False)
    assert r.status_code == 401 and "location" not in r.headers and "allow" not in r.headers


def test_head_on_health_works(client):
    r = client.head("/health")
    assert r.status_code == 200 and r.content == b""


# ---- websockets and login-slot failures ----


@pytest.fixture
def ws_app(parts, monkeypatch):
    from fastapi import WebSocket

    p, login = parts
    r = APIRouter(dependencies=[Depends(signed_in)])

    @r.websocket("/live")
    async def live(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"sub": ws.state.identity.subject})
        await ws.close()

    monkeypatch.setattr(appmod, "discover_routes", lambda: [*_orig(), ("live", r, False)])
    app = create_app(p, login)

    # added after startup, outside discovery: the gate still covers it, and it must declare its check too
    @app.websocket("/late", dependencies=[Depends(signed_in)])
    async def late(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"open": True})
        await ws.close()

    return TestClient(app), login


@pytest.mark.parametrize("path", ["/live", "/late", "/nothing"])
def test_websocket_without_login_is_closed_4401_before_accept(ws_app, path):
    from starlette.websockets import WebSocketDisconnect

    c, _ = ws_app
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(path):
        pass
    assert e.value.code == 4401
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(path, headers={"Authorization": "Bearer nope"}):
        pass
    assert e.value.code == 4401


def test_websocket_with_login_connects_and_sees_identity(ws_app):
    c, login = ws_app
    h = {"Authorization": f"Bearer {_person(login, 'w')}"}
    with c.websocket_connect("/live", headers=h) as ws:
        assert ws.receive_json() == {"sub": "w"}
    with c.websocket_connect("/late", headers=h) as ws:
        assert ws.receive_json() == {"open": True}


class BrokenLogin:
    def verify(self, token):
        raise RuntimeError("login service down")


def test_login_slot_errors_fail_closed_as_401_and_are_logged(parts, caplog):
    c = TestClient(create_app(parts[0], BrokenLogin()), raise_server_exceptions=False)
    h = {"Authorization": "Bearer t"}
    with caplog.at_level("ERROR", logger="rplat.api"):
        assert c.get("/anything", headers=h).status_code == 401
    assert "login service down" in caplog.text
    assert c.get("/health").status_code == 200


def test_login_slot_errors_close_websockets_too(parts, monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    c = TestClient(create_app(parts[0], BrokenLogin()))
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect("/x", headers={"Authorization": "Bearer t"}):
        pass
    assert e.value.code == 4401
