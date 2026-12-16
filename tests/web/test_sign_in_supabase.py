"""Signing in to the web app through the Supabase login, against the local stand-in for Supabase (no network, no
mail): the free plan's sign-in mail limit, and the mailed link clicked in a browser.

Supabase's free plan allows 2 sign-in mails an hour; past that ``/auth/v1/otp`` answers 429 and the page says so
(503: the server cannot do it now, through no fault of this browser). Its mail carries ``{{ .ConfirmationURL }}``:
clicking it signs the person in at Supabase and lands on ``/web/login`` with the session in the fragment, which the
page posts once to ``/web/login/link``.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from web_kit import HTML, ORIGIN

from rplat.adapters.login._supabase_stub import SupabaseStub
from rplat.adapters.login.supabase import SupabaseLogin

POST = {**HTML, "origin": ORIGIN}
LINK = "/web/login/link"


@pytest.fixture
def stub():
    return SupabaseStub()


def make(stub, **kw):
    return SupabaseLogin(url="http://supabase.stub", anon_key=stub.anon_key, service_key=stub.service_key,
                         transport=stub.transport(), **kw)


@pytest.fixture
def web(stub, tmp_path):
    from rplat.api import create_app
    from rplat.platform import Platform

    login = make(stub)
    app = create_app(Platform.ephemeral(tmp_path / "home"), login)
    c = TestClient(app, base_url=ORIGIN, raise_server_exceptions=True)
    c.login = login
    return c


def clicked(stub, email):
    """Click the mailed link: the session Supabase puts in the fragment of the page it redirects to."""
    stub.links[email] = stub.links[email].replace("redirect_to=http://localhost", f"redirect_to={ORIGIN}/web/login")
    where = urlsplit(stub.click(stub.links[email]))
    assert where.path == "/web/login"
    return {k: v[0] for k, v in parse_qs(where.fragment).items()}


def ask_for_mail(c, email="ann@example.com"):
    return c.post("/web/login", data={"email": email}, headers=POST)


# ---- the sign-in mail limit ----


def test_the_mail_limit_shows_the_login_page_with_a_plain_503_not_a_500(web, stub):
    stub.mail_limit = 2
    assert ask_for_mail(web).status_code == 200 and ask_for_mail(web).status_code == 200
    r = ask_for_mail(web)
    assert r.status_code == 503 and r.headers["content-type"].startswith("text/html")
    assert "sign-in email limit is reached" in r.text and "try again later" in r.text
    assert 'value="ann@example.com"' in r.text  # the form keeps the address
    assert stub.mails_sent == 2 and "set-cookie" not in r.headers


def test_supabase_down_on_the_email_step_is_a_plain_503(web, stub):
    stub.down = True
    r = ask_for_mail(web)
    assert r.status_code == 503 and "Sign-in is unavailable right now" in r.text
    assert "limit" not in r.text


def test_supabase_down_on_the_code_step_is_a_plain_503_and_signs_nobody_in(web, stub):
    r = ask_for_mail(web)
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
    stub.down = True
    r = web.post("/web/login/code", data={"challenge": ch, "code": stub.outbox["ann@example.com"],
                                          "email": "ann@example.com"}, headers=POST, follow_redirects=False)
    assert r.status_code == 503 and "Sign-in is unavailable right now" in r.text and "set-cookie" not in r.headers


def test_a_rate_limited_code_step_says_the_limit(web, stub, monkeypatch):
    """Any 429 from Supabase on the code step reads as the limit too (its verify endpoint has one)."""
    from rplat.slots.base import LoginUnavailable

    r = ask_for_mail(web)
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)

    def limited(*a, **kw):
        raise LoginUnavailable("supabase POST /auth/v1/verify: HTTP 429", rate_limited=True)

    monkeypatch.setattr(web.login, "complete_email_link", limited)
    r = web.post("/web/login/code", data={"challenge": ch, "code": "123456", "email": "ann@example.com"},
                 headers=POST, follow_redirects=False)
    assert r.status_code == 503 and "limit is reached" in r.text


# ---- the clicked link ----


def test_clicking_the_mailed_link_signs_you_in_with_the_same_cookie_as_the_code(web, stub):
    assert ask_for_mail(web).status_code == 200
    frag = clicked(stub, "ann@example.com")
    assert frag["type"] == "magiclink"
    r = web.post(LINK, data={"access_token": frag["access_token"]}, headers=POST, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/web"
    cookie = r.headers["set-cookie"]
    assert cookie.startswith("rplat_session=") and "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert "Max-Age=" in cookie and "Path=/" in cookie
    home = web.get("/web", headers=HTML)
    assert home.status_code == 200 and "ann" in home.text and "yours" in home.text  # a first sign-in: own workspace


def test_the_login_page_reads_the_fragment_once_and_clears_it():
    """The page's one inline script: the fragment is cleared from the address bar before anything is sent, the
    token goes in a same-site form post, an error is shown as text (never as markup)."""
    from rplat.api import web

    html = web.render("login.html", me=None, ws=None, error=None, email="").body.decode()
    (script,) = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert script.index("history.replaceState") < script.index("submit()")
    assert "textContent" in script and "innerHTML" not in script and "fetch(" not in script
    assert f'action="{LINK}"' in html and 'name="access_token"' in html


@pytest.mark.parametrize("headers", [{"origin": "https://evil.example"}, {}, {"sec-fetch-site": "cross-site"},
                                     {"origin": "https://testserver"}])
def test_a_link_sign_in_posted_from_another_site_is_refused(web, stub, headers):
    ask_for_mail(web)
    token = clicked(stub, "ann@example.com")["access_token"]
    r = web.post(LINK, data={"access_token": token}, headers={**HTML, **headers}, follow_redirects=False)
    assert r.status_code == 403 and "set-cookie" not in r.headers


def test_a_token_from_another_project_is_refused(web):
    other = SupabaseStub(anon_key="other-anon", service_key="other-service")
    sb = make(other)
    token = sb.complete_email_link(sb.start_email_link("ann@example.com"), other.outbox["ann@example.com"]).token
    r = web.post(LINK, data={"access_token": token}, headers=POST, follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers and "did not work" in r.text


def test_a_revoked_or_expired_token_is_refused(web, stub):
    ask_for_mail(web)
    token = clicked(stub, "ann@example.com")["access_token"]
    stub.sessions.pop(token)  # signed out at Supabase (another browser, another process)
    r = web.post(LINK, data={"access_token": token}, headers=POST, follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers and "did not work" in r.text

    t = [stub.clock()]
    stub.clock = lambda: t[0]
    ask_for_mail(web, "bob@example.com")
    token = clicked(stub, "bob@example.com")["access_token"]
    t[0] += stub.session_s + 1
    r = web.post(LINK, data={"access_token": token}, headers=POST, follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers and "did not work" in r.text


def test_a_token_this_server_revoked_is_refused(web, stub):
    ask_for_mail(web)
    token = clicked(stub, "ann@example.com")["access_token"]
    web.login.revoke(token)
    r = web.post(LINK, data={"access_token": token}, headers=POST, follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers and "did not work" in r.text


@pytest.mark.parametrize("token", ["", "   ", "x" * 9000, "not-a-jwt"])
def test_a_blank_huge_or_junk_token_is_refused(web, token):
    r = web.post(LINK, data={"access_token": token}, headers=POST, follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers and "did not work" in r.text
    _no_echo(r, token) if token.strip() else _no_echo(r)


def test_an_agent_key_is_not_a_browser_sign_in(web, stub, monkeypatch):
    from rplat.slots import Identity

    monkeypatch.setattr(web.app.state.access, "identify",
                        lambda token, fresh=False: Identity(subject="agent:mem_x", kind="agent"))
    r = web.post(LINK, data={"access_token": "rpk_0123456789abcdef_" + "a" * 43}, headers=POST,
                 follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers and "did not work" in r.text


def test_supabase_down_on_the_link_step_is_a_plain_503(web, stub):
    ask_for_mail(web)
    token = clicked(stub, "ann@example.com")["access_token"]
    stub.down = True
    r = web.post(LINK, data={"access_token": token}, headers=POST, follow_redirects=False)
    assert r.status_code == 503 and "Sign-in is unavailable right now" in r.text and "set-cookie" not in r.headers


def test_a_link_sign_in_on_a_server_with_no_email_login_is_refused(stub, tmp_path):
    from rplat.api import create_app
    from rplat.platform import Platform

    c = TestClient(create_app(Platform.ephemeral(tmp_path / "h"), None), base_url=ORIGIN)
    r = c.post(LINK, data={"access_token": "x"}, headers=POST, follow_redirects=False)
    assert r.status_code == 503 and "set-cookie" not in r.headers


def test_an_expired_link_lands_on_the_login_page_and_pasting_the_link_still_works(web, stub):
    """Clicking an old link: Supabase sends ``#error=...``, which the page shows (in the browser; here the redirect).
    Pasting a fresh link into "Code or link" keeps working."""
    ask_for_mail(web)
    stub.links["ann@example.com"] = stub.links["ann@example.com"].replace("token=", "token=old")
    frag = clicked(stub, "ann@example.com")
    assert frag["error"] == "access_denied" and "expired" in frag["error_description"]
    r = ask_for_mail(web)
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
    r = web.post("/web/login/code", data={"challenge": ch, "code": stub.links["ann@example.com"],
                                          "email": "ann@example.com"}, headers=POST, follow_redirects=False)
    assert r.status_code == 303 and r.headers["set-cookie"].startswith("rplat_session=")


# ---- malformed or oversized fields: never echoed, never a 422 with the input ----


def _no_echo(r, *secrets):
    assert "set-cookie" not in r.headers and '"detail"' not in r.text and '"input"' not in r.text
    for s in secrets:
        assert s not in r.text


def test_an_oversized_token_gets_the_plain_401_page_and_is_never_echoed(web, stub):
    ask_for_mail(web)
    token = clicked(stub, "ann@example.com")["access_token"]
    for field in (token + " " * (8193 - len(token)), token * 40):
        r = web.post(LINK, data={"access_token": field}, headers=POST, follow_redirects=False)
        assert r.status_code == 401 and r.headers["content-type"].startswith("text/html") and "did not work" in r.text
        _no_echo(r, token)


def test_an_oversized_code_or_challenge_gets_the_plain_401_page_and_is_never_echoed(web, stub):
    r = ask_for_mail(web)
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
    code = stub.outbox["ann@example.com"]
    secret = "s3cret-" + "x" * 2100
    for data in ({"challenge": ch, "code": secret}, {"challenge": ch + "y" * 600, "code": code},
                 {"challenge": ch, "code": code, "email": "a" * 400 + "@example.com"}):
        r = web.post("/web/login/code", data=data, headers=POST, follow_redirects=False)
        assert r.status_code == 401 and r.headers["content-type"].startswith("text/html"), data
        _no_echo(r, secret, "y" * 600, "a" * 400)


def test_an_oversized_email_gets_the_sign_in_page_and_is_never_echoed(web, stub):
    r = ask_for_mail(web, "b" * 400 + "@example.com")
    assert r.status_code == 422 and r.headers["content-type"].startswith("text/html")
    _no_echo(r, "b" * 400)
    assert stub.mails_sent == 0


@pytest.mark.parametrize("path, field", [(LINK, "access_token"), ("/web/login/code", "code"),
                                         ("/web/login/code", "challenge"), ("/web/login", "email")])
def test_a_file_where_a_field_belongs_is_refused_plainly(web, path, field):
    """A multipart upload in place of a text field fails validation: the plain page, never the input."""
    r = web.post(path, files={field: ("t.txt", b"tok-secret-bytes", "text/plain")}, headers=POST,
                 follow_redirects=False)
    assert r.status_code in (401, 422) and r.headers["content-type"].startswith("text/html")
    _no_echo(r, "tok-secret-bytes", "t.txt")
