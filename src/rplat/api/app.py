"""App factory and route discovery.

``create_app`` builds the platform (SQLite and a local folder by default, no network), finds every module in
``rplat/api/routes/`` that defines ``router``, and mounts it. Every route but a ``PUBLIC`` module's needs a
login: a bearer token the login slot verifies. With no login adapter configured, nothing passes (401).

Login comes from ``RPLAT_LOGIN`` (an adapter name: ``supabase`` on the shared server). The fake login is
refused unless ``RPLAT_ALLOW_FAKE_LOGIN=1``; that flag covers the login slot only, never meta or blob.

Past login, every non-public route declares what it needs (``rplat.api.auth.requires`` or ``auth.signed_in``)
and ``create_app`` refuses to start with one that does not. Routes added later are checked at the next request:
a table with an unchecked route answers 503 to everything (``auth.RouteGuard``).
"""
from __future__ import annotations

import importlib
import logging
import os
import pkgutil
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, WebSocketException
from fastapi.exceptions import RequestValidationError
from starlette.requests import HTTPConnection
from fastapi.responses import JSONResponse

from rplat.slots.base import AuthError, is_fake


def build_login(env: dict[str, str] | None = None) -> Any | None:
    """The configured login adapter, or None when ``RPLAT_LOGIN`` is unset. A fake needs ``RPLAT_ALLOW_FAKE_LOGIN``."""
    from rplat import slots

    env = os.environ if env is None else env
    name = (env.get("RPLAT_LOGIN") or "").strip()
    if not name:
        return None
    found = slots.adapters("login")
    if name not in found:
        raise RuntimeError(f"login: no adapter {name!r}; known: {sorted(found)}")
    cls = found[name]
    if is_fake(cls) and (env.get("RPLAT_ALLOW_FAKE_LOGIN") or "").strip().lower() not in ("1", "true", "yes", "on"):
        raise RuntimeError(f"login: {name!r} is a fake (tests only); set RPLAT_ALLOW_FAKE_LOGIN=1 to use it")
    return cls()


log = logging.getLogger("rplat.api")


def _identity(login: Any, conn: HTTPConnection) -> Any | None:
    """The caller's Identity, or None. The token is ``auth.bearer``'s: the ``Authorization`` header, else the web
    app's session cookie under its same-site rule. Fails closed: no login, a bad header or token, or any error from
    the login slot (logged) means not logged in, never a pass and never a 500."""
    from rplat.api.auth import bearer

    token = bearer(conn)
    if login is None or not token:
        return None
    try:
        return login.verify(token)
    except AuthError:
        return None
    except Exception:
        log.exception("login slot failed while verifying a token; refusing the caller")
        return None


def require_login(conn: HTTPConnection) -> Any:
    """Dependency for http and websocket routes: the caller's Identity, or 401 (websocket: close 4401)."""
    ident = _identity(conn.app.state.login, conn)
    if ident is None:
        if conn.scope["type"] == "websocket":
            raise WebSocketException(code=4401, reason="login required")
        raise HTTPException(401, "login required", headers={"WWW-Authenticate": "Bearer"})
    conn.state.identity = ident
    return ident


def discover_routes() -> list[tuple[str, Any, bool]]:
    """(module name, router, public) for every module in ``rplat.api.routes`` that defines ``router``."""
    from rplat.api import routes

    found = []
    for info in sorted(pkgutil.iter_modules(routes.__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{routes.__name__}.{info.name}")
        router = getattr(mod, "router", None)
        if router is not None:
            found.append((info.name, router, bool(getattr(mod, "PUBLIC", False))))
    return found


class LoginGate:
    """Pure ASGI middleware. Login is checked before routing, for http and websocket alike, so a logged-out
    caller learns nothing about which paths, methods or redirects exist: every path but a public http one is
    refused (http 401, websocket closed 4401 before accept), matched or not."""

    def __init__(self, app: Any, public: frozenset[str], guard: Any = None):
        self.app, self.public, self.guard = app, public, guard

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind in ("http", "websocket") and self.guard is not None and self.guard.problems(scope["app"]):
            if kind == "websocket":
                await receive()
                return await send({"type": "websocket.close", "code": 1011, "reason": "server misconfigured"})
            return await JSONResponse({"detail": "server misconfigured: a route has no access check"},
                                      status_code=503)(scope, receive, send)
        if kind not in ("http", "websocket") or (kind == "http" and scope["path"] in self.public):
            return await self.app(scope, receive, send)
        conn = HTTPConnection(scope)
        if _identity(scope["app"].state.login, conn) is not None:
            return await self.app(scope, receive, send)
        if kind == "websocket":
            await receive()  # websocket.connect
            return await send({"type": "websocket.close", "code": 4401, "reason": "login required"})
        if wants_html(conn):  # a browser: the same 401, as a page with a way to sign in
            from rplat.api.web import signed_out_page

            return await signed_out_page()(scope, receive, send)
        await JSONResponse({"detail": "login required"}, status_code=401,
                           headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)


def wants_html(conn: HTTPConnection) -> bool:
    """A browser asking for a page: ``Accept`` names text/html (an API client sends JSON or */*)."""
    return "text/html" in conn.headers.get("accept", "")


def _public_paths(found: list[tuple[str, Any, bool]]) -> frozenset[str]:
    return frozenset(r.path for _, router, public in found if public for r in router.routes if hasattr(r, "path"))


def create_app(platform: Any | None = None, login: Any | None = None) -> FastAPI:
    from rplat.platform import Platform

    # redirect_slashes off: a redirect would tell a logged-out caller that a path exists
    app = FastAPI(title="rplat", docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.platform = platform or Platform()
    app.state.login = login if login is not None else build_login()
    from rplat.api.auth import Access, RouteGuard, check_routes, walk_routes

    app.state.access = Access(app.state.platform.meta, app.state.login) if app.state.login is not None else None
    found = discover_routes()
    public = _public_paths(found)
    public_ids = [id(r) for _, router, is_public in found if is_public for _, r, _ in walk_routes(router.routes)]

    # the guard re-checks the whole route table whenever it changes, so a route added after this function
    # returns (on the app, on a discovered router, at startup) is checked too
    app.add_middleware(LoginGate, public=public, guard=RouteGuard(public_ids))

    for _, router, is_public in found:
        if not is_public:
            check_routes(router.routes)
        app.include_router(router, dependencies=[] if is_public else [Depends(require_login)])
    app.add_exception_handler(RequestValidationError, _validation_failed)
    return app


async def _validation_failed(request: Any, exc: Any) -> Any:
    """A request that fails validation. On a sign-in form (a token, a code): the plain sign-in page, never FastAPI's
    422 that echoes the input back. Anywhere else: FastAPI's own answer."""
    from fastapi.exception_handlers import request_validation_exception_handler

    from rplat.api.routes import web_login

    if request.url.path in web_login.FORMS:
        return web_login.malformed(request)
    return await request_validation_exception_handler(request, exc)
