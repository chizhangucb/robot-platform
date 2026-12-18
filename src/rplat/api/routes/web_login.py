"""Signing in to the web app: the email link ``rplat login`` uses, kept as a session cookie.

These are the only public pages: the sign-in form, the code form, the clicked link, sign out and the stylesheet.
Each calls the login slot the way ``rplat login`` and ``rplat logout`` do (``start_email_link``,
``complete_email_link``, ``revoke``); the first sign-in makes the person's own workspace (``Access.me``, ADR 0004).
The token goes into an HttpOnly, SameSite=Lax cookie (``auth.SESSION_COOKIE``), which ``auth.bearer`` accepts in
place of a bearer header under its same-site rule; every other route checks it exactly as it checks a bearer token.

The mailed link, clicked: Supabase signs the person in and sends the browser to ``/web/login`` with the session in
the fragment (``#access_token=...``), which never reaches the server. The sign-in page's one inline script clears
the fragment from the address bar and posts the access token to ``/web/login/link``, which asks the login service
about it now (``Access.identify(fresh=True)``, so a token of another project, a revoked or an expired one is
refused) and sets the same cookie as the code form. ``#error=...`` is shown on the page as text.

Every form here posts only from this site (``auth.same_origin``): a post from anywhere else is refused, so another
site cannot sign a browser in or out. When the login service cannot be asked (down, or its own limit such as the
free plan's 2 sign-in mails an hour) the sign-in page says so with a 503: the server cannot do it now, through no
fault of this browser, so not a 429 that would blame the caller's request rate.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, Form, Request
from starlette.responses import Response

from rplat.api.auth import SESSION_COOKIE, same_origin
from rplat.slots.base import AuthError, LoginUnavailable

PUBLIC = True
router = APIRouter()

CLI = {  # command -> the page that does the same (tests/web/test_cli_routes.py)
    "logout": "/web/logout",
}
log = logging.getLogger("rplat.api.web")

#: the longest field each form takes. Checked in the handler, never by request validation, whose 422 would echo the
#: field (a token, a code) back; a longer one gets the same plain page as a wrong one.
MAX_EMAIL, MAX_CHALLENGE, MAX_CODE, MAX_TOKEN = 320, 500, 2000, 8192
#: the forms here: a request that fails validation on one of them (a file where text belongs) gets ``malformed``
FORMS = frozenset({"/web/login", "/web/login/code", "/web/login/link"})


def malformed(request: Request) -> Any:
    """A sign-in form that did not even parse as one: the plain sign-in page, nothing of what was sent, no cookie.
    401 for the code and link steps (as a wrong code or token), 422 for the email step (as a bad address)."""
    if request.url.path == "/web/login":
        return _page("login.html", 422, error="That is not an email address.", email="")
    return _page("login.html", 401, error="That code or link did not work. Ask for a new one.", email="")


def _page(name: str, status_code: int = 200, **ctx: Any) -> Any:
    from rplat.api import web

    return web.render(name, status_code=status_code, me=None, ws=None, **ctx)


def _login(request: Request) -> Any:
    return getattr(request.app.state, "login", None)


def _in_terminal(request: Request) -> bool:
    """Whether this server's login prints the sign-in code in its terminal instead of mailing it (``rplat web``'s
    console login), so the pages say where to look."""
    return getattr(_login(request), "CODE_IN_TERMINAL", False) is True


def _unavailable(e: LoginUnavailable, email: str = "") -> Any:
    """The sign-in page when the login service cannot be asked: what happened, in plain words, and a 503."""
    log.warning("sign-in: the login service cannot be asked: %s", e)
    error = ("The sign-in email limit is reached, try again later." if getattr(e, "rate_limited", False)
             else "Sign-in is unavailable right now, try again in a few minutes.")
    return _page("login.html", 503, error=error, email=email)


def _keep(request: Request, resp: Any, token: str, expires_at_s: float | None) -> Any:
    """Set the session cookie: HttpOnly, SameSite=Lax, for as long as the token lives (a browser session when
    that is not known)."""
    left = max(0, int(expires_at_s - time.time())) if expires_at_s else None
    resp.set_cookie(SESSION_COOKIE, token, max_age=left, path="/", httponly=True, samesite="lax",
                    secure=request.url.scheme == "https")
    return resp


def _jwt_exp(token: str) -> float | None:
    """The ``exp`` claim of a token the login service has just accepted, for the cookie's lifetime only (never a
    check: the service decides whether it is valid). None when it is not a JWT with a numeric ``exp``."""
    import base64
    import json

    try:
        part = token.split(".")[1]
        exp = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))).get("exp")
    except (IndexError, ValueError, TypeError, AttributeError):
        return None
    return float(exp) if isinstance(exp, (int, float)) and not isinstance(exp, bool) and exp > 0 else None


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
    return _page("login.html", error=None, email="", in_terminal=_in_terminal(request))


@router.post("/web/login")
def start_sign_in(request: Request, email: str = Form("")) -> Any:
    """Send the sign-in email (``rplat login``'s first step), then ask for its code."""
    refused = _refused(request)
    if refused is not None:
        return refused
    email = email.strip()
    if len(email) > MAX_EMAIL:
        return malformed(request)
    try:
        challenge = _login(request).start_email_link(email)
    except (ValueError, AuthError) as e:
        return _page("login.html", 422, error=str(e), email=email, in_terminal=_in_terminal(request))
    except LoginUnavailable as e:
        return _unavailable(e, email)
    return _page("code.html", email=email, challenge=challenge, error=None, in_terminal=_in_terminal(request))


@router.post("/web/login/code")
def finish_sign_in(request: Request, challenge: str = Form(""), code: str = Form(""), email: str = Form("")) -> Any:
    """Check the code (``rplat login``'s second step), make the person's own workspace on a first sign-in, and keep
    the token as the session cookie."""
    from rplat.api import web

    refused = _refused(request)
    if refused is not None:
        return refused
    if len(challenge) > MAX_CHALLENGE or len(code) > MAX_CODE or len(email) > MAX_EMAIL:
        return malformed(request)
    try:
        session = _login(request).complete_email_link(challenge, code.strip())
        request.app.state.access.me(session.token)  # a first sign-in makes their own workspace (ADR 0004)
    except AuthError as e:
        return _page("login.html", 401, error=f"That code did not work ({e}). Ask for a new one.", email=email,
                     in_terminal=_in_terminal(request))
    except LoginUnavailable as e:
        return _unavailable(e, email)
    return _keep(request, web.redirect(web.PREFIX), session.token,
                 session.expires_at_ns / 1e9 if session.expires_at_ns else None)


@router.post("/web/login/link")
def finish_link_sign_in(request: Request, access_token: str = Form("")) -> Any:
    """The mailed link, clicked: the sign-in page posts the access token Supabase put in the fragment. It is asked
    about now, like any bearer token past the cache (a token of another project, a revoked or expired one is
    refused); a person's token then becomes the session cookie, as the code form's does. A first sign-in makes the
    person's own workspace."""
    from rplat.api import web

    refused = _refused(request)
    if refused is not None:
        return refused
    token = access_token.strip()
    bad = "That sign-in link did not work ({}). Ask for a new one."
    try:
        if not token:
            raise AuthError("no token")
        if len(access_token) > MAX_TOKEN:
            raise AuthError("too long to be a token")
        access = request.app.state.access
        if access.identify(token, fresh=True).kind != "person":
            raise AuthError("not a person's sign-in")
        access.me(token)  # a first sign-in makes their own workspace (ADR 0004)
    except AuthError as e:
        return _page("login.html", 401, error=bad.format(e), email="")
    except LoginUnavailable as e:
        return _unavailable(e)
    return _keep(request, web.redirect(web.PREFIX), token, _jwt_exp(token))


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
