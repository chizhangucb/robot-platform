"""Signing in to the web app: the email link ``rplat login`` uses, kept as a session cookie.

These are the only public pages: the sign-in form, the code form, sign out and the stylesheet. Each calls the
login slot the way ``rplat login`` and ``rplat logout`` do (``start_email_link``, ``complete_email_link``,
``revoke``); the first sign-in makes the person's own workspace (``Access.me``, ADR 0004). The token goes into an
HttpOnly, SameSite=Lax cookie (``auth.SESSION_COOKIE``), which ``auth.bearer`` accepts in place of a bearer header
under its same-site rule; every other route checks it exactly as it checks a bearer token.

Every form here posts only from this site (``auth.same_origin``): a post from anywhere else is refused, so another
site cannot sign a browser in or out.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, Form, Request
from starlette.responses import Response

from rplat.api.auth import SESSION_COOKIE, same_origin
from rplat.slots.base import AuthError

PUBLIC = True
router = APIRouter()
log = logging.getLogger("rplat.api.web")


def _page(name: str, status_code: int = 200, **ctx: Any) -> Any:
    from rplat.api import web

    return web.render(name, status_code=status_code, me=None, ws=None, **ctx)


def _login(request: Request) -> Any:
    return getattr(request.app.state, "login", None)


def _refused(request: Request) -> Any | None:
    """A post from another site, or a server with no login: the page that says so, else None."""
    if not same_origin(request):
        return _page("login.html", 403, error="This form can only be sent from this site's own sign-in page.",
                     email="")
    login = _login(request)
    if login is None or not login.has("email_link"):
        return _page("login.html", 503, error="Sign-in is not set up on this server (no email link login).",
                     email="")
    return None


@router.get("/web/login")
def login_page(request: Request) -> Any:
    return _page("login.html", error=None, email="")


@router.post("/web/login")
def start_sign_in(request: Request, email: str = Form("", max_length=320)) -> Any:
    """Send the sign-in email (``rplat login``'s first step), then ask for its code."""
    refused = _refused(request)
    if refused is not None:
        return refused
    email = email.strip()
    try:
        challenge = _login(request).start_email_link(email)
    except (ValueError, AuthError) as e:
        return _page("login.html", 422, error=str(e), email=email)
    return _page("code.html", email=email, challenge=challenge, error=None)


@router.post("/web/login/code")
def finish_sign_in(request: Request, challenge: str = Form("", max_length=500), code: str = Form("", max_length=2000),
                   email: str = Form("", max_length=320)) -> Any:
    """Check the code (``rplat login``'s second step), make the person's own workspace on a first sign-in, and keep
    the token as the session cookie."""
    from rplat.api import web

    refused = _refused(request)
    if refused is not None:
        return refused
    try:
        session = _login(request).complete_email_link(challenge, code.strip())
        request.app.state.access.me(session.token)  # a first sign-in makes their own workspace (ADR 0004)
    except AuthError as e:
        return _page("login.html", 401, error=f"That code did not work ({e}). Ask for a new one.", email=email)
    resp = web.redirect(web.PREFIX)
    left = max(0, int(session.expires_at_ns / 1e9 - time.time())) if session.expires_at_ns else None
    resp.set_cookie(SESSION_COOKIE, session.token, max_age=left, path="/", httponly=True, samesite="lax",
                    secure=request.url.scheme == "https")
    return resp


@router.post("/web/logout")
def sign_out(request: Request) -> Any:
    """Sign out (``rplat logout``): the token is revoked at the login service and the cookie cleared."""
    from rplat.api import web

    if not same_origin(request):
        return _page("login.html", 403, error="This form can only be sent from this site.", email="")
    token = (request.cookies.get(SESSION_COOKIE) or "").strip()
    login = _login(request)
    resp: Any = web.redirect(f"{web.PREFIX}/login")
    if token and login is not None:
        try:
            login.revoke(token)
        except Exception as e:  # noqa: BLE001 - said on the page: this browser is out, the token may not be
            log.warning("sign out: revoking the token failed: %s", e)
            resp = _page("login.html", 502, email="",
                         error=f"Signed out of this browser, but the login service did not revoke the sign-in "
                               f"({type(e).__name__}: {e}), so it may still work until it expires.")
    resp.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax",
                       secure=request.url.scheme == "https")
    return resp


@router.get("/web/app.css")
def stylesheet() -> Response:
    from rplat.api import web

    return Response(web.stylesheet(), media_type="text/css", headers={"Cache-Control": "public, max-age=300"})
