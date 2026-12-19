"""Cache staleness (ADR 0012), on both stores. Another ``Access`` that warmed its cache may keep a removed login's
old answer for at most ``cache_s`` from when that read began, and a hit never extends it. Everything that can move
an arm or change who may do what is checked fresh and settled, so the window never reaches it.

Codex round 7's four probes of this window are here as assertions of the bound."""

import math

import pytest

from rplat.adapters.login._supabase_stub import SupabaseStub
from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.login.supabase import SupabaseLogin
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.api.auth import ACCESS_WRITES, ADMIN, ALWAYS_FRESH, ENGINEER, MAX_CACHE_S, OPERATOR, Access, NotFound
from rplat.schema import Station, Workspace
from rplat.slots import AuthError, Identity

TTL = 5.0
EPS = 1e-3
T0 = 1000.0


class Crash(BaseException):
    pass


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    return FakeMetaStore() if request.param == "fake" else SQLiteStore(str(tmp_path / "meta.sqlite"))


@pytest.fixture
def login():
    return FakeLogin()


@pytest.fixture
def now():
    return [T0]


def _person(login, name):
    return login._issue(Identity(subject=name, kind="person", email=f"{name}@example.com")).token


def _crash_removal(monkeypatch, writer, owner, ws, member_id):
    def crash(*_):
        raise Crash

    monkeypatch.setattr(writer, "_committed", crash)
    with pytest.raises(Crash):
        writer.remove_member(owner, ws, member_id)
    monkeypatch.undo()


def _refuses(access, token, ws, error=AuthError):
    with pytest.raises(error):
        access.authorize(token, ws, "workspace:read")


def test_the_cache_cap(meta, login):
    for bad in (-1, -EPS, MAX_CACHE_S + EPS, 1e9, math.nan, math.inf, "5", None):
        with pytest.raises(ValueError, match="cache_s"):
            Access(meta, login, cache_s=bad)
    assert MAX_CACHE_S == 30.0
    for ok in (0, 0.5, TTL, MAX_CACHE_S):
        assert Access(meta, login, cache_s=ok).cache_s == ok


def test_zero_turns_the_cache_off(meta, login):
    owner, bob = _person(login, "owner"), _person(login, "bob")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    mid = writer.add_member(owner, ws, email="bob@example.com", roles=[ENGINEER])["member_id"]
    agent = writer.add_agent(owner, ws, display_name="worker", roles=[ENGINEER])
    reader = Access(meta.reopen(), login, cache_s=0)
    reader.authorize(bob, ws, "workspace:read")
    reader.authorize(agent["key"], ws, "workspace:read")
    assert reader._cache == {} and reader._agents == {}
    writer.remove_member(owner, ws, mid)
    _refuses(reader, bob, ws, NotFound)


def test_agent_key_after_a_crashed_removal_is_bounded_by_the_ttl(meta, login, now, monkeypatch):
    """Codex round 7 (crashed removal, warmed other Access): the login service still accepts the key; the warmed
    reader accepts it until TTL after its read began, hits included, and refuses at TTL. Fresh refuses at once."""
    owner = _person(login, "owner")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    agent = writer.add_agent(owner, ws, display_name="worker", roles=[ENGINEER])
    reader = Access(meta.reopen(), login, cache_s=TTL, clock=lambda: now[0])
    reader.authorize(agent["key"], ws, "workspace:read")  # warmed at T0
    _crash_removal(monkeypatch, writer, owner, ws, agent["member_id"])
    assert meta.get(Workspace, ws).membership_entry is not None
    for elapsed in (0.0, TTL / 2, TTL - EPS):  # hits along the way do not extend the entry
        now[0] = T0 + elapsed
        assert reader.identify(agent["key"]).kind == "agent"
        assert reader.authorize(agent["key"], ws, "workspace:read").kind == "agent"
    with pytest.raises(AuthError):
        Access(meta.reopen(), login).identify(agent["key"], fresh=True)
    now[0] = T0 + TTL
    with pytest.raises(AuthError):
        reader.identify(agent["key"])
    _refuses(reader, agent["key"], ws)


def _supabase_world(meta, now):
    stub = SupabaseStub()
    stub.clock = lambda: now[0]

    def make():
        return SupabaseLogin(
            url="http://supabase.stub",
            anon_key=stub.anon_key,
            service_key=stub.service_key,
            transport=stub.transport(),
            clock=lambda: now[0],
        )

    login, other_login = make(), make()
    challenge = login.start_email_link("owner@example.com")
    owner = login.complete_email_link(challenge, stub.outbox["owner@example.com"]).token
    writer = Access(meta, login, clock=lambda: now[0])
    ws = writer.ensure_home(owner)
    agent = writer.add_agent(owner, ws, display_name="worker", roles=[ENGINEER])
    reader = Access(meta.reopen(), other_login, cache_s=TTL, clock=lambda: now[0])
    reader.authorize(agent["key"], ws, "workspace:read")  # warmed at T0, in a process with its own login cache
    writer.remove_member(owner, ws, agent["member_id"])
    return login, other_login, ws, agent, reader


def test_agent_key_after_a_completed_removal_is_bounded_by_the_ttl(meta, now):
    """Codex round 7 (completed removal, another process): revoked at the login service, but the other process's
    login cache (30 s) still accepts the key. Access refuses it at TTL all the same, since an agent key is good only
    while its member is live, and that answer lives TTL."""
    login, other_login, ws, agent, reader = _supabase_world(meta, now)
    with pytest.raises(AuthError):
        login.verify(agent["key"])
    for elapsed in (0.0, TTL / 2, TTL - EPS):
        now[0] = T0 + elapsed
        assert reader.identify(agent["key"]).kind == "agent"
    now[0] = T0 + TTL
    assert other_login.verify(agent["key"]).kind == "agent"  # the login's own cache, still within its 30 s
    with pytest.raises(AuthError):
        reader.identify(agent["key"])
    _refuses(reader, agent["key"], ws)


def test_a_removed_person_is_bounded_by_the_ttl(meta, login, now):
    """A person whose roles were all taken away (removed: there is no separate role revocation). The login stays
    good; the warmed membership answer lasts TTL from its read and no longer."""
    owner, bob = _person(login, "owner"), _person(login, "bob")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    mid = writer.add_member(owner, ws, email="bob@example.com", roles=[ENGINEER])["member_id"]
    reader = Access(meta.reopen(), login, cache_s=TTL, clock=lambda: now[0])
    assert reader.authorize(bob, ws, "data:read").roles == (ENGINEER,)  # warmed at T0
    writer.remove_member(owner, ws, mid)
    for elapsed in (0.0, TTL / 2, TTL - EPS):
        now[0] = T0 + elapsed
        assert reader.authorize(bob, ws, "data:read").roles == (ENGINEER,)
    with pytest.raises(NotFound):
        reader.authorize(bob, ws, "data:read", fresh=True)
    now[0] = T0 + TTL
    _refuses(reader, bob, ws, NotFound)


@pytest.fixture
def warm(meta, login, now):
    """An Admin, carol, removed by the owner after a reader in another process cached her as Admin."""
    owner, carol = _person(login, "owner"), _person(login, "carol")
    writer = Access(meta, login)
    ws = writer.ensure_home(owner)
    station = meta.put(Station(workspace_id=ws, name="arm"))
    mid = writer.add_member(owner, ws, email="carol@example.com", roles=[ADMIN, OPERATOR], station_ids=[station.id])[
        "member_id"
    ]
    reader = Access(meta.reopen(), login, cache_s=TTL, clock=lambda: now[0])
    p = reader.authorize(carol, ws, "workspace:read")
    assert ALWAYS_FRESH <= p.permissions and station.id in p.start_stations
    writer.remove_member(owner, ws, mid)
    assert reader.authorize(carol, ws, "workspace:read").member_id == mid  # still in the window
    return (
        reader,
        carol,
        ws,
        station.id,
        writer.add_member(owner, ws, email="dan@example.com", roles=[ENGINEER])["member_id"],
    )


def test_always_fresh_permissions_never_use_the_cache(warm):
    reader, carol, ws, _, _ = warm
    assert ALWAYS_FRESH == ACCESS_WRITES | {"session:start", "rights:decide"}  # rights:decide: R3, ADR 0012
    for permission in sorted(ALWAYS_FRESH):
        with pytest.raises(NotFound):
            reader.authorize(carol, ws, permission)  # no fresh flag: the permission makes it fresh


WRITES = {
    "add_member": lambda r, t, ws, st, dan: r.add_member(t, ws, email="eve@example.com", roles=[ENGINEER]),
    "grant_role": lambda r, t, ws, st, dan: r.grant_role(t, ws, dan, OPERATOR),
    "assign_stations": lambda r, t, ws, st, dan: r.assign_stations(t, ws, dan, OPERATOR, [st]),
    "remove_member": lambda r, t, ws, st, dan: r.remove_member(t, ws, dan),
    "add_agent": lambda r, t, ws, st, dan: r.add_agent(t, ws, display_name="bot", roles=[ENGINEER]),
    "issue_start_token": lambda r, t, ws, st, dan: r.issue_start_token(t, ws, st, method="station_button"),
}


@pytest.mark.parametrize("name", sorted(WRITES))
def test_every_write_key_and_start_token_is_checked_fresh(warm, name):
    """Inside the window, through the warmed reader: every change of access, an agent key and a start token."""
    reader, carol, ws, station, dan = warm
    with pytest.raises(NotFound):
        WRITES[name](reader, carol, ws, station, dan)
