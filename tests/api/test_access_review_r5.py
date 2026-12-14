"""PR 25 round 5: a change that commits and dies before applying is recovered by the reads that need it, on both
stores. The new member's own request settles it; a lost entry's inert record grants nothing; every read of members
is taken at a settled version."""
import pytest

from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.api.auth import ENGINEER, OPERATOR, Access, NotFound, _email_key
from rplat.api.membership_log import Plan
from rplat.schema import Member, Workspace
from rplat.slots import Identity


class Crash(BaseException):
    pass


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    return FakeMetaStore() if request.param == "fake" else SQLiteStore(str(tmp_path / "meta.sqlite"))


@pytest.fixture
def login():
    return FakeLogin()


def _token(login, name):
    return login._issue(Identity(subject=name, kind="person", email=f"{name}@example.com")).token


def _crash_after_commit(monkeypatch, access):
    def crash(*_):
        raise Crash
    monkeypatch.setattr(access, "_committed", crash)


def _pending(meta, ws):
    return meta.get(Workspace, ws).membership_entry


def test_committed_add_is_recovered_by_the_new_members_own_request(meta, login, monkeypatch):
    """The reviewer's repro: add_member commits and dies before applying. The new member's first fresh request,
    on another store instance, settles the workspace and is allowed with the roles the change gave."""
    owner, alice = _token(login, "owner"), _token(login, "alice")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    _crash_after_commit(monkeypatch, writer)
    with pytest.raises(Crash):
        writer.add_member(owner, ws, email="alice@example.com", roles=[ENGINEER])
    assert _pending(meta, ws) is not None

    reader = Access(meta.reopen(), login)
    p = reader.authorize(alice, ws, "workspace:read", fresh=True)
    assert p.roles == (ENGINEER,)
    assert _pending(meta, ws) is None
    assert reader.authorize(alice, ws, "workspace:read").member_id == p.member_id  # and through the cache


def test_committed_add_is_recovered_by_a_cached_read_too(meta, login, monkeypatch):
    owner, alice = _token(login, "owner"), _token(login, "alice")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    _crash_after_commit(monkeypatch, writer)
    with pytest.raises(Crash):
        writer.add_member(owner, ws, email="alice@example.com", roles=[OPERATOR])
    assert Access(meta.reopen(), login).authorize(alice, ws, "workspace:read").roles == (OPERATOR,)


def test_a_pending_entry_for_someone_else_grants_nothing(meta, login, monkeypatch):
    """Alice's request does not reach a workspace whose pending entry turns on bob; bob's own request settles it."""
    owner, alice, bob = _token(login, "owner"), _token(login, "alice"), _token(login, "bob")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    _crash_after_commit(monkeypatch, writer)
    with pytest.raises(Crash):
        writer.add_member(owner, ws, email="bob@example.com", roles=[ENGINEER])
    reader = Access(meta.reopen(), login)
    with pytest.raises(NotFound):
        reader.authorize(alice, ws, "workspace:read", fresh=True)
    assert _pending(meta, ws) is not None  # not hers to settle
    assert reader.authorize(bob, ws, "workspace:read", fresh=True).roles == (ENGINEER,)
    with pytest.raises(NotFound):
        reader.authorize(alice, ws, "workspace:read", fresh=True)


def test_a_lost_entrys_inert_member_gives_not_found(meta, login, monkeypatch):
    """A change that loses its commit leaves its new member inert. It names alice, but it is never pointed at, so
    it never turns on: her requests get NotFound, fresh or cached, and nothing is left pending."""
    owner, alice = _token(login, "owner"), _token(login, "alice")
    access = Access(meta, login)
    ws = access.ensure_home(owner)
    v = access.log.head(ws)
    plan = Plan("add_member")
    new = plan.create(Member(workspace_id=ws, kind="person", display_name="alice",
                             login_subject=_email_key("alice@example.com")))
    other = Access(meta.reopen(), login)
    set_pointer = meta.put_expecting

    def race(record, version):  # the plan and its inert member are written; another change takes v first
        if isinstance(record, Workspace) and record.membership_entry is not None:
            monkeypatch.setattr(meta, "put_expecting", set_pointer)
            other.add_member(owner, ws, email="carol@example.com", roles=[ENGINEER])
        return set_pointer(record, version)
    monkeypatch.setattr(meta, "put_expecting", race)
    assert not access.log.commit(ws, v, plan)
    inert = meta.get(Member, new.id)
    assert inert.login_subject is None
    reader = Access(meta.reopen(), login)
    for fresh in (True, False, True):
        with pytest.raises(NotFound):
            reader.authorize(alice, ws, "workspace:read", fresh=fresh)
    assert _pending(meta, ws) is None
    assert meta.get(Member, new.id).login_subject is None
    assert new.id not in {m["member_id"] for m in access.list_members(owner, ws)}


def test_list_members_settles_a_pending_entry_first(meta, login, monkeypatch):
    """The owner's access check is cached, so list_members reads the workspace itself: it settles first."""
    owner = _token(login, "owner")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    reader = Access(meta.reopen(), login)
    reader.authorize(owner, ws, "member:read")  # cached now
    _crash_after_commit(monkeypatch, writer)
    with pytest.raises(Crash):
        writer.add_member(owner, ws, email="alice@example.com", roles=[ENGINEER])
    listed = {m["display_name"]: m for m in reader.list_members(owner, ws)}
    assert listed["alice@example.com"]["roles"] == [ENGINEER]
    assert _pending(meta, ws) is None


def test_a_committed_grant_to_an_existing_member_is_recovered_by_that_member(meta, login, monkeypatch):
    """A grant puts the new role on an inert holder until applied; the member is live, so their own read settles."""
    owner, alice = _token(login, "owner"), _token(login, "alice")
    access = Access(meta, login)
    ws = access.ensure_home(owner)
    mid = access.add_member(owner, ws, email="alice@example.com", roles=[ENGINEER])["member_id"]
    assert Access(meta.reopen(), login).authorize(alice, ws, "workspace:read", fresh=True).roles == (ENGINEER,)
    _crash_after_commit(monkeypatch, access)
    with pytest.raises(Crash):
        access.grant_role(owner, ws, mid, OPERATOR)
    assert _pending(meta, ws) is not None
    p = Access(meta.reopen(), login).authorize(alice, ws, "workspace:read", fresh=True)
    assert set(p.roles) == {ENGINEER, OPERATOR}
