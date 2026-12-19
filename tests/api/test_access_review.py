"""PR 25 round 1 review probes (Codex and Opus), each kept as a test of what must hold now."""

import logging

import pytest
from fastapi import APIRouter, Depends
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from rplat.adapters.login._supabase_stub import SupabaseStub
from rplat.adapters.login.supabase import SupabaseLogin
from rplat.api import app as appmod
from rplat.api import auth
from rplat.api import create_app
from rplat.api.auth import ADMIN, ENGINEER, OPERATOR, Access, Forbidden, NotFound
from rplat.schema import Member, Role
from rplat.slots import AuthError


def _h(t):
    return {"Authorization": f"Bearer {t}"}


def _mine(access, token, ws):
    return access.authorize(token, ws, "workspace:read").member_id


# ---- rulings: Admins may assign themselves; agents never change access ----


def test_an_admin_may_grant_and_assign_to_themself_and_the_grant_records_who(people, access, plat):
    """Codex repro.py: Bob, made Admin, gives himself Engineer and a station. Allowed (ADR 0012), and recorded."""
    alice, bob, ws, s1 = people["alice"], people["bob"], people["ws"], people["s1"]
    bob_id = access.add_member(alice, ws, email="bob@example.com", roles=[ADMIN])["member_id"]
    access.authorize(bob, ws, "workspace:read")  # Bob claims the membership
    c = TestClient(create_app(plat, access.login))
    r = c.post(f"/workspaces/{ws}/members/{bob_id}/roles", headers=_h(bob), json={"role": "engineer"})
    assert r.status_code == 200 and r.json()["roles"] == ["admin", "engineer"]
    r = c.put(f"/workspaces/{ws}/members/{bob_id}/roles/admin/stations", headers=_h(bob), json={"station_ids": [s1]})
    assert r.status_code == 200 and r.json()["stations"] == {"admin": [s1]}
    from rplat.store.scope import scoped

    roles = {r.name: r for r in scoped(plat.meta, ws).find(Role, member_id=bob_id)}
    assert roles[ENGINEER].granted_by == bob_id and roles[ADMIN].granted_by == bob_id
    assert access.issue_start_token(bob, ws, s1, method="station_button").member_id == bob_id


def test_an_admin_with_no_stations_assigns_their_own_then_starts(people, access, plat):
    """Opus P1: an owner runs their own stations (ruling), and the role names them as granter."""
    alice, ws, s1 = people["alice"], people["ws"], people["s1"]
    me = _mine(access, alice, ws)
    with pytest.raises(Forbidden):
        access.issue_start_token(alice, ws, s1, method="station_button")
    access.assign_stations(alice, ws, me, ADMIN, [s1])
    assert access.issue_start_token(alice, ws, s1, method="station_button").station_id == s1


def test_non_admins_cannot_grant(people, access):
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    m = access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR, ENGINEER])["member_id"]
    for op in (
        lambda: access.grant_role(bob, ws, m, ADMIN),
        lambda: access.assign_stations(bob, ws, m, OPERATOR, [people["s1"]]),
        lambda: access.add_member(bob, ws, email="x@example.com", roles=[OPERATOR]),
        lambda: access.add_agent(bob, ws, display_name="b", roles=[OPERATOR]),
        lambda: access.remove_member(bob, ws, m),
    ):
        with pytest.raises(Forbidden):
            op()


def test_agents_never_hold_admin(people, access):
    alice, ws = people["alice"], people["ws"]
    with pytest.raises(ValueError, match="never admin"):
        access.add_agent(alice, ws, display_name="bot", roles=[ADMIN])
    agent = access.add_agent(alice, ws, display_name="bot", roles=[ENGINEER])
    with pytest.raises(ValueError, match="never admin"):
        access.grant_role(alice, ws, agent["member_id"], ADMIN)


def test_an_agent_changes_no_access_whatever_its_records_say(people, access, plat, sign_in):
    """Opus P2: an agent that holds Admin (say, a record written before this rule) still cannot add a person as
    Operator on a station, mint agents, or add Admins; so no person it picks can get a start token."""
    alice, ws, s1 = people["alice"], people["ws"], people["s1"]
    agent = access.add_agent(alice, ws, display_name="bot", roles=[OPERATOR, ENGINEER])
    plat.meta.put(Role(workspace_id=ws, member_id=agent["member_id"], name=ADMIN, granted_by=_mine(access, alice, ws)))
    access.invalidate()
    key = agent["key"]
    p = access.authorize(key, ws, "workspace:read")
    assert ADMIN in p.roles and not (p.permissions & auth.ACCESS_WRITES)
    for op in (
        lambda: access.add_member(key, ws, email="carol@evil.test", roles=[OPERATOR], station_ids=[s1]),
        lambda: access.add_agent(key, ws, display_name="bot2", roles=[OPERATOR]),
        lambda: access.add_member(key, ws, email="dave@evil.test", roles=[ADMIN]),
        lambda: access.grant_role(key, ws, agent["member_id"], OPERATOR),
        lambda: access.assign_stations(key, ws, agent["member_id"], OPERATOR, []),
        lambda: access.remove_member(key, ws, _mine(access, alice, ws)),
    ):
        with pytest.raises(Forbidden, match="agent cannot change"):
            op()
    carol = sign_in("carol@evil.test")
    with pytest.raises(NotFound):
        access.issue_start_token(carol, ws, s1, method="station_button")
    c = TestClient(create_app(plat, access.login))
    assert (
        c.post(
            f"/workspaces/{ws}/members",
            headers=_h(key),
            json={"email": "carol@evil.test", "roles": ["operator"], "station_ids": [s1]},
        ).status_code
        == 403
    )


# ---- fix 1: one person, one member ----


def test_adding_an_existing_person_reuses_their_member_and_removal_takes_all(people, access, plat):
    """Codex repro_duplicate.py."""
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    original = _mine(access, alice, ws)
    c = TestClient(create_app(plat, access.login))
    r = c.post(
        f"/workspaces/{ws}/members", headers=_h(alice), json={"email": "Alice@Example.com", "roles": ["engineer"]}
    )
    assert r.status_code == 201 and r.json()["member_id"] == original
    access.add_member(alice, ws, email="bob@example.com", roles=[ADMIN])
    assert c.delete(f"/workspaces/{ws}/members/{original}", headers=_h(bob)).status_code == 200
    with pytest.raises(NotFound):
        access.authorize(alice, ws, "data:read", fresh=True)
    assert c.get(f"/workspaces/{ws}", headers=_h(alice)).status_code == 404


def test_adding_the_same_address_twice_before_and_after_sign_in_is_one_member(people, access, sign_in, plat):
    alice, ws = people["alice"], people["ws"]
    a = access.add_member(alice, ws, email="dan@example.com", roles=[OPERATOR])["member_id"]
    assert access.add_member(alice, ws, email="dan@example.com", roles=[ENGINEER])["member_id"] == a
    dan = sign_in("dan@example.com")
    assert _mine(access, dan, ws) == a
    assert access.add_member(alice, ws, email="dan@example.com", roles=[OPERATOR])["member_id"] == a
    from rplat.store.scope import scoped

    live = [m for m in scoped(plat.meta, ws).find(Member) if m.login_subject]
    assert sum(m.id == a for m in live) == 1 and len(live) == 2  # Alice and Dan


def test_a_second_waiting_member_for_a_claimed_login_is_claimed_and_removal_takes_both(people, access, plat):
    """A race left an email member beside the member a login already is: the next fresh read claims it too, and
    the login holds both members' roles."""
    alice, bob, ws, s1 = people["alice"], people["bob"], people["ws"], people["s1"]
    bob_id = access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR])["member_id"]
    access.authorize(bob, ws, "workspace:read")
    stray = plat.meta.put(
        Member(workspace_id=ws, kind="person", display_name="b", login_subject="email:bob@example.com")
    )
    plat.meta.put(Role(workspace_id=ws, member_id=stray.id, name=OPERATOR, station_ids=(s1,), granted_by=bob_id))
    p = access.authorize(bob, ws, "workspace:read", fresh=True)
    assert p.member_id == bob_id and p.start_stations == {s1} and p.member_ids == (bob_id, stray.id)
    assert plat.meta.get(Member, stray.id).login_subject == p.subject
    access.remove_member(alice, ws, bob_id)
    with pytest.raises(NotFound):
        access.authorize(bob, ws, "workspace:read", fresh=True)


# ---- fix 2: all or nothing ----


def test_a_failed_add_writes_nothing(people, access, plat):
    """Codex repro_partial_add.py: Engineer plus Operator with a station that does not exist."""
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    before = len(plat.meta.find(Role)), len(plat.meta.find(Member))
    with pytest.raises(NotFound, match="station sta_0000000000000000 not found"):
        access.add_member(
            alice, ws, email="bob@example.com", roles=[ENGINEER, OPERATOR], station_ids=["sta_0000000000000000"]
        )
    with pytest.raises(ValueError):
        access.add_member(alice, ws, email="bob@example.com", roles=[ENGINEER, "owner"])
    assert (len(plat.meta.find(Role)), len(plat.meta.find(Member))) == before
    with pytest.raises(NotFound):
        access.authorize(bob, ws, "data:read", fresh=True)


# ---- cross-workspace ids answer like missing ones (Opus P3) ----


def test_other_workspaces_ids_answer_like_missing_ones(people, access, add_station):
    alice, bob, ws, bob_ws = people["alice"], people["bob"], people["ws"], people["bob_ws"]
    bob_mem = _mine(access, bob, bob_ws)
    s_b = add_station(bob_ws, "bobs-bench")

    def words(fn, the_id):
        with pytest.raises(NotFound) as e:
            fn()
        return str(e.value).replace(the_id, "ID")  # the message with the id taken out

    missing_mem, missing_sta, missing_ws = "mem_0000000000000000", "sta_0000000000000000", "ws_0000000000000000"
    assert words(lambda: access.grant_role(alice, ws, bob_mem, OPERATOR), bob_mem) == words(
        lambda: access.grant_role(alice, ws, missing_mem, OPERATOR), missing_mem
    )
    assert words(
        lambda: access.add_member(alice, ws, email="e@x.io", roles=[OPERATOR], station_ids=[s_b]), s_b
    ) == words(
        lambda: access.add_member(alice, ws, email="e@x.io", roles=[OPERATOR], station_ids=[missing_sta]), missing_sta
    )
    assert words(lambda: access.issue_start_token(alice, bob_ws, s_b, method="b"), bob_ws) == words(
        lambda: access.issue_start_token(alice, missing_ws, s_b, method="b"), missing_ws
    )


def test_a_bad_body_from_a_non_member_says_nothing_about_the_workspace(client_for, people):
    c = client_for()
    bob = people["bob"]
    real = c.post(f"/workspaces/{people['ws']}/members", headers=_h(bob), content=b"{bad")
    missing = c.post("/workspaces/ws_0000000000000000/members", headers=_h(bob), content=b"{bad")
    assert real.status_code == missing.status_code == 404
    assert real.text.replace(people["ws"], "X") == missing.text.replace("ws_0000000000000000", "X")


@pytest.fixture
def client_for(plat, login):
    def go(**kw):
        return TestClient(create_app(plat, login), **kw)

    return go


# ---- fix 3: the link Supabase makes ----


def _sb(stub, **kw):
    return SupabaseLogin(
        url="http://supabase.stub",
        anon_key=stub.anon_key,
        service_key=stub.service_key,
        transport=stub.transport(),
        **kw,
    )


def test_the_link_supabase_generates_carries_token_and_works():
    """Codex repro_link.py, against the bundled contract (the stub builds links the way GoTrue does)."""
    from urllib.parse import parse_qs, urlsplit

    stub = SupabaseStub()
    sb = _sb(stub, send_mail=False)
    ch = sb.start_email_link("ann@example.com")
    link = sb._call(
        "POST",
        "/auth/v1/admin/generate_link",
        key=stub.service_key,
        json={"type": "magiclink", "email": "ann@example.com"},
    ).json()["action_link"]
    assert sorted(parse_qs(urlsplit(link).query)) == ["redirect_to", "token", "type"]
    assert sb.complete_email_link(ch, link).identity.email == "ann@example.com"


def test_the_link_in_the_mail_works_once():
    stub = SupabaseStub()
    sb = _sb(stub)
    ch = sb.start_email_link("ann@example.com")
    link = stub.links["ann@example.com"]
    assert "token=" in link and "token_hash" not in link
    assert sb.complete_email_link(ch, link).identity.email == "ann@example.com"
    ch = sb.start_email_link("ann@example.com")
    with pytest.raises(AuthError):
        sb.complete_email_link(ch, link)  # that link was used


# ---- fix 4: a sign-out or deleted account gets no start token, even with the login cached ----


@pytest.fixture
def two_processes(tmp_path):
    from rplat.platform import Platform

    stub = SupabaseStub()
    cli, station = _sb(stub, send_mail=False), _sb(stub, send_mail=False)
    plat = Platform.ephemeral(tmp_path / "p")
    A, B = Access(plat.meta, cli), Access(plat.meta, station)
    ch = cli.start_email_link("own@example.com")
    own = cli.complete_email_link(ch, cli.inbox("own@example.com")).token
    ws = next(w["workspace_id"] for w in A.me(own)["workspaces"] if w["home"])
    from rplat.schema import Station

    st = plat.meta.put(Station(workspace_id=ws, name="b")).id
    A.assign_stations(own, ws, _mine(A, own, ws), ADMIN, [st])
    B.issue_start_token(own, ws, st, method="station_button")  # warms the station process's login cache
    return stub, cli, station, A, B, own, ws, st


def test_a_sign_out_elsewhere_stops_the_next_start_token(two_processes):
    """Opus P5, sign-out."""
    stub, cli, station, A, B, own, ws, st = two_processes
    cli.revoke(own)  # `rplat logout` in the command-line process
    assert station.verify(own)  # still cached for ordinary reads there
    with pytest.raises(AuthError):
        B.issue_start_token(own, ws, st, method="station_button")
    with pytest.raises(AuthError):
        B.add_member(own, ws, email="x@example.com", roles=[OPERATOR])


def test_a_deleted_account_gets_no_start_token(two_processes):
    """Opus P5, account deleted at Supabase."""
    stub, cli, station, A, B, own, ws, st = two_processes
    stub.users.clear()
    with pytest.raises(AuthError):
        B.issue_start_token(own, ws, st, method="station_button")


# ---- fix 6: confirmed addresses only, bound on first claim ----


def test_an_unconfirmed_address_matches_no_waiting_membership(tmp_path):
    """Opus P6."""
    from rplat.platform import Platform

    stub = SupabaseStub()
    sb = _sb(stub, send_mail=False)
    access = Access(Platform.ephemeral(tmp_path / "p").meta, sb)
    ch = sb.start_email_link("boss@example.com")
    boss = sb.complete_email_link(ch, sb.inbox("boss@example.com")).token
    ws = next(w["workspace_id"] for w in access.me(boss)["workspaces"] if w["home"])
    access.add_member(boss, ws, email="victim@example.com", roles=[OPERATOR])
    stub.users["u-x"] = {"id": "u-x", "email": "victim@example.com", "email_confirmed_at": None, "aud": "authenticated"}
    token = stub._session(stub.users["u-x"])["access_token"]
    me = access.me(token)
    assert me["email"] is None and all(w["workspace_id"] != ws for w in me["workspaces"])
    with pytest.raises(NotFound):
        access.authorize(token, ws, "workspace:read")


def test_a_claimed_membership_follows_the_account_not_the_address(people, access, sign_in, login):
    alice, ws = people["alice"], people["ws"]
    access.add_member(alice, ws, email="erin@example.com", roles=[OPERATOR])
    erin = sign_in("erin@example.com")
    first = access.authorize(erin, ws, "workspace:read")
    from rplat.slots import Identity

    # the address moves to another account (reused, or Erin changed hers): the new holder inherits nothing
    login._tokens["reuse"] = (
        Identity(subject="user:someone-else", kind="person", email="erin@example.com"),
        login._tokens[erin][1],
    )
    with pytest.raises(NotFound):
        access.authorize("reuse", ws, "workspace:read", fresh=True)
    # Erin's account with a new address keeps her membership
    login._tokens["moved"] = (
        Identity(subject=first.subject, kind="person", email="erin@new.example.com"),
        login._tokens[erin][1],
    )
    assert access.authorize("moved", ws, "workspace:read", fresh=True).member_id == first.member_id


# ---- fix 5: every route, including ones added later, declares a fitting check ----


def _only_check(router):
    try:
        auth.check_routes(router.routes)
        return "accepted"
    except RuntimeError as e:
        return str(e)


def test_signed_in_alone_is_refused_on_paths_with_ids():
    """Opus probe_http.py: signed_in on a workspace path, or on a record id path."""
    r1 = APIRouter()

    @r1.get("/workspaces/{workspace_id}/episodes", dependencies=[Depends(auth.signed_in)])
    def eps(workspace_id: str): ...

    r2 = APIRouter()

    @r2.get("/episodes/{episode_id}", dependencies=[Depends(auth.signed_in)])
    def ep(episode_id: str): ...

    assert "signed_in checks no workspace" in _only_check(r1)
    assert "signed_in checks no workspace" in _only_check(r2)


def test_a_route_added_to_the_app_after_create_app_stops_every_request(client_for, people, caplog):
    """Opus probe_http.py: a route straight on the app, after create_app, reached a non-member with 200."""
    c = client_for()
    assert c.get("/health").status_code == 200

    @c.app.get("/workspaces/{workspace_id}/leak")
    def leak(workspace_id: str):
        return {"leak": workspace_id}

    with caplog.at_level(logging.ERROR, logger="rplat.api"):
        assert c.get(f"/workspaces/{people['ws']}/leak", headers=_h(people["bob"])).status_code == 503
    assert "/workspaces/{workspace_id}/leak: declares no permission" in caplog.text
    assert c.get("/health").status_code == 503  # the deploy's health check fails too
    assert c.get("/me", headers=_h(people["alice"])).status_code == 503


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # on_event: the simplest way to add a route at startup
def test_a_route_added_at_startup_is_checked_too(plat, login, people):
    app = create_app(plat, login)

    @app.on_event("startup")
    def add_late():
        @app.get("/workspaces/{workspace_id}/late")
        def late(workspace_id: str):
            return {}

    with TestClient(app) as c:
        assert c.get(f"/workspaces/{people['ws']}/late", headers=_h(people["alice"])).status_code == 503


def test_a_late_route_on_a_discovered_router_is_checked_too(monkeypatch, plat, login, people):
    r = APIRouter()

    @r.get("/workspaces/{workspace_id}/fine", dependencies=[Depends(auth.requires("workspace:read"))])
    def fine(workspace_id: str):
        return {}

    orig = appmod.discover_routes
    monkeypatch.setattr(appmod, "discover_routes", lambda: [*orig(), ("late", r, False)])
    c = TestClient(create_app(plat, login))
    assert c.get(f"/workspaces/{people['ws']}/fine", headers=_h(people["alice"])).status_code == 200

    @r.get("/workspaces/{workspace_id}/later")
    def later(workspace_id: str):
        return {}

    assert c.get(f"/workspaces/{people['ws']}/later", headers=_h(people["alice"])).status_code == 503


def test_a_late_websocket_with_no_check_closes(client_for, people):
    from fastapi import WebSocket

    c = client_for()

    @c.app.websocket("/workspaces/{workspace_id}/feed")
    async def feed(ws: WebSocket, workspace_id: str):
        await ws.accept()

    with (
        pytest.raises(WebSocketDisconnect) as e,
        c.websocket_connect(f"/workspaces/{people['ws']}/feed", headers=_h(people["alice"])),
    ):
        pass
    assert e.value.code == 1011


def test_a_late_route_with_a_proper_check_is_served(client_for, people):
    c = client_for()

    @c.app.get("/workspaces/{workspace_id}/ok", dependencies=[Depends(auth.requires("station:read"))])
    def ok(workspace_id: str):
        return {"ok": True}

    assert c.get(f"/workspaces/{people['ws']}/ok", headers=_h(people["alice"])).json() == {"ok": True}
    assert c.get(f"/workspaces/{people['ws']}/ok", headers=_h(people["bob"])).status_code == 404


# ---- fix 7: removing an agent revokes its key ----


def test_removing_an_agent_revokes_its_key_row():
    from rplat.platform import Platform
    import tempfile

    stub = SupabaseStub()
    sb = _sb(stub, send_mail=False)
    access = Access(Platform.ephemeral(tempfile.mkdtemp()).meta, sb)
    ch = sb.start_email_link("own@example.com")
    own = sb.complete_email_link(ch, sb.inbox("own@example.com")).token
    ws = next(w["workspace_id"] for w in access.me(own)["workspaces"] if w["home"])
    agent = access.add_agent(own, ws, display_name="bot", roles=[ENGINEER])
    other = _sb(stub)
    assert other.verify(agent["key"]).kind == "agent"
    access.remove_member(own, ws, agent["member_id"])
    (row,) = stub.keys.values()
    assert row["revoked_at"] is not None
    with pytest.raises(AuthError):
        other.verify_fresh(agent["key"])
    with pytest.raises(AuthError):
        _sb(stub).verify(agent["key"])


# ---- fix 8: a table the Postgres store makes at run time has row level security ----


def test_postgres_tables_made_at_run_time_get_row_level_security():
    from sqlalchemy import create_mock_engine

    from rplat.adapters.meta.postgres import rls_on_create, rplat_tables

    rls_on_create()
    rls_on_create()  # once only
    for dialect, want in (("postgresql", True), ("sqlite", False)):
        sql = []
        eng = create_mock_engine(f"{dialect}://", lambda s, *a, **k: sql.append(str(s.compile(dialect=eng.dialect))))
        for md in {id(t.metadata): t.metadata for t in rplat_tables()}.values():
            md.create_all(eng, checkfirst=False)
        alters = [s for s in sql if "ENABLE ROW LEVEL SECURITY" in s]
        names = sorted(t.name for t in rplat_tables())
        assert sorted(s.split()[2] for s in alters) == (names if want else []), dialect
        assert sum(s.count("ENABLE ROW LEVEL SECURITY") for s in sql) == (len(names) if want else 0)
