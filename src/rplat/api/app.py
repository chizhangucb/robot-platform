"""App factory and route discovery.

``create_app`` builds the platform (SQLite and a local folder by default, no network), finds every module in
``rplat/api/routes/`` that defines ``router``, and mounts it. Every route but a ``PUBLIC`` module's needs a
login: a bearer token the login slot verifies. With no login adapter configured, nothing passes (401).

Login comes from ``RPLAT_LOGIN`` (an adapter name). The fake login is refused unless
``RPLAT_ALLOW_FAKE_LOGIN=1``; that flag covers the login slot only, never meta or blob. It is a stopgap
until A13 lands a real login adapter.
"""
from __future__ import annotations

import importlib
import os
import pkgutil
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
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


def require_login(request: Request) -> Any:
    """Dependency: the caller's Identity, or 401."""
    login = request.app.state.login
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if login is None or scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(401, "login required", headers={"WWW-Authenticate": "Bearer"})
    try:
        ident = login.verify(token.strip())
    except AuthError:
        raise HTTPException(401, "login required", headers={"WWW-Authenticate": "Bearer"}) from None
    request.state.identity = ident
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


def create_app(platform: Any | None = None, login: Any | None = None) -> FastAPI:
    from rplat.platform import Platform

    app = FastAPI(title="rplat", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.platform = platform or Platform()
    app.state.login = login if login is not None else build_login()
    for _, router, public in discover_routes():
        app.include_router(router, dependencies=[] if public else [Depends(require_login)])

    @app.exception_handler(404)
    async def not_found(request: Request, exc: Exception) -> JSONResponse:
        # an unknown path must not reveal what exists: no login is 401, a valid login is 404
        try:
            require_login(request)
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code, headers=e.headers)
        return JSONResponse({"detail": "not found"}, status_code=404)

    return app
