"""The web app's screens: plain server-rendered pages (Jinja templates in ``templates/``, one stylesheet in
``static/``).

A page holds no logic of its own (ADR 0002). Each page route calls the same read or operation as its API route
(the route modules in ``rplat.api.routes``) and hands the result to a template, which only lays it out. Every
form on a page posts to ``/web`` plus the path of the API route that does the same thing, with the same method,
so the walk in ``tests/web`` can check every action has one.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from starlette.responses import HTMLResponse, RedirectResponse

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "templates"
STATIC = HERE / "static"
PREFIX = "/web"


@lru_cache(maxsize=1)
def env() -> Any:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

    e = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=select_autoescape(["html"]),
                    undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    e.filters["pct"] = lambda v: "" if v is None else f"{float(v):.0%}"
    e.filters["signed"] = lambda v, d=3: "" if v is None else f"{float(v):+.{d}f}"
    e.filters["num"] = lambda v, d=3: "" if v is None else f"{float(v):.{d}f}"
    e.filters["val"] = lambda v: f"{int(v):d}" if float(v).is_integer() else f"{float(v):.4g}"
    e.filters["short"] = short_id
    e.filters["when"] = when
    return e


def short_id(rid: Any) -> str:
    """``ck_3f9a...`` shown as ``ck_3f9a1b``: the prefix and the first six characters, enough to tell apart on a
    screen. The full id is always in the link and the title."""
    if not isinstance(rid, str) or "_" not in rid:
        return "" if rid is None else str(rid)
    kind, _, rest = rid.partition("_")
    return f"{kind}_{rest[:6]}"


def when(ns_or_dt: Any) -> str:
    """A time for a screen, UTC, to the minute."""
    from datetime import datetime, timezone

    if ns_or_dt is None:
        return ""
    if isinstance(ns_or_dt, int):
        ns_or_dt = datetime.fromtimestamp(ns_or_dt / 1e9, tz=timezone.utc)
    if isinstance(ns_or_dt, datetime):
        if ns_or_dt.tzinfo is None:
            ns_or_dt = ns_or_dt.replace(tzinfo=timezone.utc)
        return ns_or_dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return str(ns_or_dt)


@lru_cache(maxsize=1)
def css_version() -> str:
    """A short hash of the stylesheet: its link changes when it does, so a browser never keeps an old one."""
    import hashlib

    return hashlib.sha256(stylesheet().encode()).hexdigest()[:10]


def render(name: str, status_code: int = 200, **ctx: Any) -> HTMLResponse:
    html = env().get_template(name).render(prefix=PREFIX, css=css_version(), **ctx)
    return HTMLResponse(html, status_code=status_code, headers=NO_STORE)


#: pages show a signed-in person's data: never kept by a shared cache or the back button of the next person
NO_STORE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin",
            "X-Frame-Options": "DENY"}


def redirect(path: str) -> RedirectResponse:
    """After a form: 303 to a page of this app (never a path a caller supplied)."""
    if not path.startswith(PREFIX):
        raise ValueError(f"redirect only within the web app, got {path!r}")
    return RedirectResponse(path, status_code=303, headers=NO_STORE)


def signed_out_page() -> HTMLResponse:
    """What a browser gets for any page without a sign-in: the same 401, as a page with a way to sign in."""
    resp = render("signed_out.html", status_code=401, me=None, ws=None)
    resp.headers["WWW-Authenticate"] = "Bearer"
    return resp


def stylesheet() -> str:
    return (STATIC / "app.css").read_text(encoding="utf-8")
