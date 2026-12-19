"""Signing in to the web app and the session cookie: the cookie is the same login token, checked the same way,
and it counts only where another site cannot use it (no other site's form, no websocket, never over a header)."""
from __future__ import annotations

import re

import pytest
from web_kit import HTML, ORIGIN, WS, sign_in

PAGE = f"/web/workspaces/{WS}/stations"


def test_signed_out_a_browser_gets_a_401_page_with_a_way_to_sign_in_and_an_api_client_json(site):
    c = site.client()
    r = c.get(PAGE, headers=HTML)
    assert r.status_code == 401 and 'href="/web/login"' in r.text and r.headers["www-authenticate"] == "Bearer"
    r = c.get(PAGE)
    assert r.status_code == 401 and r.json() == {"detail": "login required"}
    # the same for a path that does not exist: nothing says which pages are there
    assert c.get("/web/workspaces/nope/nothing", headers=HTML).status_code == 401


def test_a_first_sign_in_makes_your_workspace_and_sets_an_httponly_same_site_cookie(site):
    c = site.client()
    r = sign_in(c, site.login, "newcomer@example.com")
    cookie = r.headers["set-cookie"]
    assert cookie.startswith("rplat_session=") and "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert r.headers["location"] == "/web"
    home = c.get("/web", headers=HTML)
    assert home.status_code == 200 and "newcomer" in home.text and "yours" in home.text
    assert WS not in home.text  # sees nothing of a workspace it was never added to


def test_a_wrong_code_signs_nobody_in(site):
    c = site.client()
    r = c.post("/web/login", data={"email": "eng@example.com"}, headers={**HTML, "origin": ORIGIN})
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
    r = c.post("/web/login/code", data={"challenge": ch, "code": "wrong", "email": "eng@example.com"},
               headers={**HTML, "origin": ORIGIN}, follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers
    assert c.get(PAGE, headers=HTML).status_code == 401


def test_a_sign_in_form_posted_from_another_site_is_refused(site):
    c = site.client()
    for headers in ({"origin": "https://evil.example"}, {}, {"sec-fetch-site": "cross-site"},
                    {"origin": "https://testserver"}):  # same host, other scheme: another origin
        r = c.post("/web/login", data={"email": "eng@example.com"}, headers={**HTML, **headers})
        assert r.status_code == 403, headers
    before = dict(site.login.outbox)
    c.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, "origin": "https://evil.example"})
    assert site.login.outbox == before
    r = c.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, "sec-fetch-site": "same-origin"})
    assert r.status_code == 200


def test_sign_out_revokes_the_token_and_clears_the_cookie(site):
    c = site.client("eng")
    token = c.cookies.get("rplat_session")
    assert site.login.verify(token)
    assert c.post("/web/logout", headers={**HTML, "origin": "https://evil.example"}).status_code == 403
    assert site.login.verify(token)  # another site cannot sign you out
    r = c.post("/web/logout", headers={**HTML, "origin": ORIGIN}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/web/login"
    from rplat.slots.base import AuthError

    with pytest.raises(AuthError):
        site.login.verify(token)
    c.cookies.set("rplat_session", token)  # even kept, the token is dead
    assert c.get(PAGE, headers=HTML).status_code == 401


def test_the_cookie_reads_but_never_writes_for_another_site(fresh_site):
    """A form or fetch from another site carries the cookie only if the browser sends it (SameSite=Lax keeps it
    from cross-site posts); if one arrives anyway, a write without this site's Origin is not signed in."""
    c = fresh_site.client("eng")
    action = f"/web/workspaces/{WS}/stations/{fresh_site.station_id}/sessions"
    api = f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions"
    assert c.get(PAGE, headers=HTML).status_code == 200  # a read: any GET with the cookie
    for headers in ({}, {"origin": "https://evil.example"}, {"origin": "null"}, {"sec-fetch-site": "same-site"}):
        assert c.post(action, data={"episodes": "1"}, headers={**HTML, **headers}).status_code == 401, headers
        assert c.post(api, json={"episodes": 1}, headers=headers).status_code == 401, headers


def test_an_authorization_header_wins_and_a_bad_one_never_falls_back_to_the_cookie(site):
    c = site.client("eng")
    assert c.get(f"/workspaces/{WS}/stations").status_code == 200
    for bad in ("Bearer nope", "Basic abc", "Bearer "):
        assert c.get(f"/workspaces/{WS}/stations", headers={"authorization": bad}).status_code == 401, bad
    op = site.token("op")
    got = c.get(f"/workspaces/{WS}/rounds", headers={"authorization": f"Bearer {op}"})
    assert got.status_code == 403  # the header's login (an Operator) decides, not the cookie's Engineer


def test_a_websocket_never_signs_in_with_the_cookie(site):
    from fastapi import APIRouter, Depends, WebSocket
    from starlette.websockets import WebSocketDisconnect

    from rplat.api import create_app
    from rplat.api.auth import requires

    extra = APIRouter()

    @extra.websocket("/workspaces/{workspace_id}/ws-probe")
    async def probe(websocket: WebSocket, workspace_id: str, p=Depends(requires("station:read"))):
        await websocket.accept()
        await websocket.close()

    app = create_app(site.plat, site.login)
    app.include_router(extra)
    from fastapi.testclient import TestClient

    c = TestClient(app, base_url=ORIGIN)
    sign_in(c, site.login, "eng@example.com")
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(f"/workspaces/{WS}/ws-probe",
                                                                       headers={"origin": ORIGIN}):
        pass
    assert e.value.code == 4401


def test_a_sign_out_the_login_service_does_not_confirm_says_so_and_still_clears_the_cookie(site, monkeypatch):
    """Failure paths honest: if revoking fails the page says the token may still work, never a plain signed out."""
    c = site.client("eng")
    token = c.cookies.get("rplat_session")

    def broken(_token):
        raise RuntimeError("login service unreachable")

    monkeypatch.setattr(site.login, "revoke", broken)
    r = c.post("/web/logout", headers={**HTML, "origin": ORIGIN}, follow_redirects=False)
    assert r.status_code == 502
    assert "login service unreachable" in r.text and "may still work" in r.text
    assert 'rplat_session=""' in r.headers["set-cookie"] and "Max-Age=0" in r.headers["set-cookie"]
    assert site.login.verify(token)  # it really was not revoked, and the page said so
