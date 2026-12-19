"""Fixtures for login, workspaces and roles: a local platform, the fake login, and people who sign in."""

import pytest

from rplat.adapters.login.fake import FakeLogin
from rplat.api.auth import Access
from rplat.platform import Platform


@pytest.fixture
def plat(tmp_path):
    return Platform.ephemeral(tmp_path / "plat")


@pytest.fixture
def login():
    return FakeLogin()


@pytest.fixture
def access(plat, login):
    return Access(plat.meta, login)


@pytest.fixture
def sign_in(login):
    """A person signs in by email link; returns their token."""

    def go(email: str, via=None) -> str:
        via = via or login
        ch = via.start_email_link(email)
        return via.complete_email_link(ch, via.inbox(email)).token

    return go


@pytest.fixture
def home_of(access):
    def go(token: str) -> str:
        return next(w["workspace_id"] for w in access.me(token)["workspaces"] if w["home"])

    return go


@pytest.fixture
def add_station(plat):
    def go(workspace_id: str, name: str = "bench") -> str:
        from rplat.schema import Station

        return plat.meta.put(Station(workspace_id=workspace_id, name=name)).id

    return go


@pytest.fixture
def people(sign_in, home_of, add_station):
    """Alice has her workspace with two stations; Bob has just signed in for the first time."""
    alice = sign_in("alice@example.com")
    ws = home_of(alice)
    s1, s2 = add_station(ws, "bench-1"), add_station(ws, "bench-2")
    bob = sign_in("bob@example.com")
    return {"alice": alice, "bob": bob, "ws": ws, "s1": s1, "s2": s2, "bob_ws": home_of(bob)}
