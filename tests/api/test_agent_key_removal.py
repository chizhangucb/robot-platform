"""An agent's key and its removal, in every order, on both stores: a removed agent never holds a working key.

- removal commits and applies while the key is being issued (the revocation runs before the key exists):
  add_agent takes the key back and refuses;
- key issued, then removal: the key stops verifying;
- a key the login service still accepts (a removal that died before revoking) reaches nothing through ``Access``.
"""

import pytest

from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.api.auth import ENGINEER, Access, NotFound
from rplat.schema import Member, Workspace
from rplat.slots import AuthError, Identity


class Crash(BaseException):
    pass


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    return FakeMetaStore() if request.param == "fake" else SQLiteStore(str(tmp_path / "meta.sqlite"))


@pytest.fixture
def login():
    return FakeLogin()


@pytest.fixture
def owner(login):
    return login._issue(Identity(subject="owner", kind="person", email="owner@example.com")).token


def test_removal_wins_over_delayed_key_issue(meta, login, owner, monkeypatch):
    """Codex round 5 probe: the removal commits, applies and revokes while add_agent is still issuing the key."""
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    other = Access(meta.reopen(), login)
    issue = login.issue_agent_key
    removed, keys = [], []

    def delayed_issue(subject):
        member_id = subject.removeprefix("agent:")
        other.remove_member(owner, ws, member_id)
        removed.append(member_id)
        keys.append(issue(subject))
        return keys[-1]

    monkeypatch.setattr(login, "issue_agent_key", delayed_issue)
    with pytest.raises(NotFound, match="removed while its key was issued"):
        writer.add_agent(owner, ws, display_name="worker", roles=[ENGINEER])
    assert meta.get(Member, removed[0]).login_subject is None
    with pytest.raises(AuthError):
        login.verify(keys[0])
    for access in (writer, other, Access(meta.reopen(), login)):
        with pytest.raises(AuthError):
            access.identify(keys[0])


def test_key_issued_then_removal_stops_verifying(meta, login, owner):
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    agent = writer.add_agent(owner, ws, display_name="worker", roles=[ENGINEER])
    reader = Access(meta.reopen(), login)
    assert reader.authorize(agent["key"], ws, "workspace:read").member_id == agent["member_id"]
    assert writer.identify(agent["key"]).kind == "agent"  # cached as live in the remover's Access
    writer.remove_member(owner, ws, agent["member_id"])
    with pytest.raises(AuthError):
        login.verify(agent["key"])
    with pytest.raises(AuthError):
        writer.identify(agent["key"])  # the removal cleared the cache
    with pytest.raises(AuthError):
        reader.authorize(agent["key"], ws, "workspace:read", fresh=True)


def test_a_key_the_login_still_accepts_reaches_nothing_after_removal(meta, login, owner, monkeypatch):
    """The removal commits and dies before applying or revoking: the login service still accepts the key, but the
    next check settles the removal and refuses the key, fresh or not."""
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    agent = writer.add_agent(owner, ws, display_name="worker", roles=[ENGINEER])

    def crash(*_):
        raise Crash

    monkeypatch.setattr(writer, "_committed", crash)
    with pytest.raises(Crash):
        writer.remove_member(owner, ws, agent["member_id"])
    assert meta.get(Workspace, ws).membership_entry is not None
    assert login.verify(agent["key"]).subject == f"agent:{agent['member_id']}"  # never revoked
    reader = Access(meta.reopen(), login)
    for fresh in (False, True):
        with pytest.raises(AuthError):
            reader.identify(agent["key"], fresh=fresh)
        with pytest.raises(AuthError):
            reader.authorize(agent["key"], ws, "workspace:read", fresh=fresh)
    assert meta.get(Workspace, ws).membership_entry is None


def test_an_agent_key_with_no_member_reaches_nothing(meta, login):
    access = Access(meta, login)
    for subject in ("agent:mem_0000000000000000", "agent:", "a"):
        with pytest.raises(AuthError):
            access.identify(login.issue_agent_key(subject))
