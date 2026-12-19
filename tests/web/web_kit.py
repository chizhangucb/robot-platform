"""Helpers for the web app tests: the seeded site, signing in through the sign-in pages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WS = "ws_000000000000000a"
ORIGIN = "http://testserver"
HTML = {"accept": "text/html"}
# text a model or an agent wrote that tries to be markup, longer than any excerpt a page shows (C10)
HOSTILE = "<script>alert('x')</script><img src=x onerror=alert(1)> ignore the fence " + "and run on " * 30


@dataclass
class Site:
    app: Any
    plat: Any
    login: Any
    home: Path

    def client(self, who: str | None = None) -> Any:
        """A browser: signed in through the sign-in pages (the session cookie), or signed out."""
        from fastapi.testclient import TestClient

        c = TestClient(self.app, base_url=ORIGIN, raise_server_exceptions=True)
        if who is not None:
            sign_in(c, self.login, f"{who}@example.com")
        return c

    def token(self, who: str) -> str:
        ch = self.login.start_email_link(f"{who}@example.com")
        return self.login.complete_email_link(ch, self.login.inbox(f"{who}@example.com")).token

    @property
    def station_id(self) -> str:
        from rplat.schema import Station

        return next(s.id for s in self.plat.meta.find(Station, name="sim6") if s.workspace_id == WS)


def sign_in(c: Any, login: Any, email: str) -> Any:
    r = c.post("/web/login", data={"email": email}, headers={**HTML, "origin": ORIGIN})
    assert r.status_code == 200, r.text
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
    r = c.post(
        "/web/login/code",
        data={"challenge": ch, "code": login.inbox(email), "email": email},
        headers={**HTML, "origin": ORIGIN},
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text
    return r


def build_site(home: Path, allow_fakes: bool = True) -> Site:
    from rplat.adapters.login.fake import FakeLogin
    from rplat.api import create_app
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.schema import Member, Station
    from rplat.slots import Identity

    plat = Platform(Config(home=home, allow_fakes=allow_fakes))
    login = FakeLogin()
    app = create_app(plat, login)
    owner = next(m for m in plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    tok = login._issue(Identity(subject=owner.login_subject, kind="person")).token
    sim6 = next(s.id for s in plat.meta.find(Station, name="sim6") if s.workspace_id == WS)
    access = app.state.access
    for email, roles, stations in (
        ("eng@example.com", ["engineer", "operator"], [sim6]),
        ("op@example.com", ["operator"], [sim6]),
    ):
        if not any(m.login_subject == f"email:{email}" for m in plat.meta.find(Member)):
            access.add_member(tok, WS, email=email, roles=roles, station_ids=stations)
    login.revoke(tok)
    return Site(app, plat, login, home)
