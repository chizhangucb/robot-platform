"""PR 25 round 2 review probes (Codex), each kept as a test: the person, not the member record, is the unit.

A login may be several members of one workspace (a race, or two of its addresses). It holds all their roles, every
change of access acts on all of them, and a removal always wins a race with a claim.
"""
import pytest
from fastapi.testclient import TestClient

from rplat.adapters.login._supabase_stub import SupabaseStub
from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.login.supabase import SupabaseLogin
from rplat.api import app as appmod
from rplat.api.auth import ENGINEER, OPERATOR, Access, Forbidden, NotFound
from rplat.platform import Platform
from rplat.schema import Event, Member, Role, Station
from rplat.slots import Identity


@pytest.fixture
def env(tmp_path):
    p = Platform.ephemeral(tmp_path)
    login = FakeLogin()
    a = Access(p.meta, login)

    def sign(email):
        ch = login.start_email_link(email)
        return login.complete_email_link(ch, login.inbox(email)).token

    own = sign("owner@example.com")
    ws = a.me(own)["workspaces"][0]["workspace_id"]
    sid = p.meta.put(Station(workspace_id=ws, name="bench")).id
    op = sign("op@example.com")
    mid = a.add_member(own, ws, email="op@example.com", roles=[OPERATOR], station_ids=[sid])["member_id"]
    a.authorize(op, ws, "workspace:read", fresh=True)  # op claims the membership
    return p, login, a, sign, own, ws, sid, op, mid


def _start(a, token, ws, sid):
    try:
        return a.issue_start_token(token, ws, sid, method="station_button")
    except (Forbidden, NotFound):
        return None


# ---- P1: a removal that lands during a claim wins ----

def test_removal_between_pending_read_and_claim_cannot_restore_access(env, monkeypatch):
    p, login, a, sign, own, ws, sid, op, mid = env
    target = sign("new@example.com")
    pending = a.add_member(own, ws, email="new@example.com", roles=[OPERATOR], station_ids=[sid])["member_id"]
    second = Access(p.meta, login)  # another process: its own caches
    find, armed = p.meta.find, [True]

    def interleave(cls, **where):
        snapshot = find(cls, **where)
        if armed[0] and cls is Member and not where:
            armed[0] = False
            a.remove_member(own, ws, pending)
        return snapshot

    monkeypatch.setattr(p.meta, "find", interleave)
    assert _start(second, target, ws, sid) is None
    assert p.meta.get(Member, pending).login_subject is None


def test_removal_between_versioned_read_and_claim_write_wins(env, monkeypatch):
    """The removal lands after the claim read the record's version: the claim's write is refused, it reads again,
    sees the member gone, and claims nothing."""
    p, login, a, sign, own, ws, sid, op, mid = env
    target = sign("new@example.com")
    pending = a.add_member(own, ws, email="new@example.com", roles=[OPERATOR], station_ids=[sid])["member_id"]
    second = Access(p.meta, login)
    get_versioned, armed = p.meta.get_versioned, [True]

    def interleave(cls, id):
        got = get_versioned(cls, id)
        if armed[0] and cls is Member and id == pending:
            armed[0] = False
            a.remove_member(own, ws, pending)
        return got

    monkeypatch.setattr(p.meta, "get_versioned", interleave)
    assert _start(second, target, ws, sid) is None
    assert p.meta.get(Member, pending).login_subject is None
    assert not [e for e in p.meta.find(Event, type="member_bound") if e.data.get("member_id") == pending]


def test_a_member_bound_to_the_person_during_removal_goes_too(env, monkeypatch):
    """A claim (or a racing add) binds one more member to the person while the removal runs: the removal looks
    again and takes it as well."""
    p, login, a, sign, own, ws, sid, op, mid = env
    subject = login.verify(op).subject
    update, armed = p.meta.update, [True]

    def interleave(cls, id, **fields):
        if armed[0] and cls is Member and fields.get("login_subject") is None:
            armed[0] = False
            late = p.meta.put(Member(workspace_id=ws, kind="person", display_name="late", login_subject=subject))
            p.meta.put(Role(workspace_id=ws, member_id=late.id, name=OPERATOR, station_ids=(sid,), granted_by=mid))
        return update(cls, id, **fields)

    monkeypatch.setattr(p.meta, "update", interleave)
    a.remove_member(own, ws, mid)
    with pytest.raises(NotFound):
        a.authorize(op, ws, "workspace:read", fresh=True)
    assert _start(a, op, ws, sid) is None


# ---- P2: clearing stations clears them for the whole person ----

def test_duplicate_subject_station_replacement_revokes_all(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    stray = p.meta.put(Member(workspace_id=ws, kind="person", display_name="race duplicate",
                              login_subject=login.verify(op).subject))
    p.meta.put(Role(workspace_id=ws, member_id=stray.id, name=OPERATOR, station_ids=(sid,), granted_by=mid))
    a.assign_stations(own, ws, mid, OPERATOR, [])
    assert _start(a, op, ws, sid) is None


def test_assigning_stations_through_a_duplicate_sets_the_whole_persons_list(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    s2 = p.meta.put(Station(workspace_id=ws, name="bench 2")).id
    stray = p.meta.put(Member(workspace_id=ws, kind="person", display_name="race duplicate",
                              login_subject=login.verify(op).subject))
    p.meta.put(Role(workspace_id=ws, member_id=stray.id, name=OPERATOR, station_ids=(sid,), granted_by=mid))
    out = a.assign_stations(own, ws, stray.id, OPERATOR, [s2])
    assert out["stations"] == {OPERATOR: [s2]}
    assert a.authorize(op, ws, "workspace:read", fresh=True).start_stations == {s2}
    assert _start(a, op, ws, sid) is None and _start(a, op, ws, s2) is not None


# ---- P3: removing any member of a person takes the person's waiting email members too ----

def test_removing_duplicate_subject_takes_pending_email_too(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    subject = login.verify(op).subject
    dup = p.meta.put(Member(workspace_id=ws, kind="person", display_name="subject duplicate", login_subject=subject))
    waiting = p.meta.put(Member(workspace_id=ws, kind="person", display_name="email duplicate",
                                login_subject="email:op@example.com"))
    p.meta.put(Role(workspace_id=ws, member_id=waiting.id, name=OPERATOR, station_ids=(sid,), granted_by=mid))
    a.remove_member(own, ws, dup.id)
    assert _start(a, op, ws, sid) is None
    assert {p.meta.get(Member, i).login_subject for i in (mid, dup.id, waiting.id)} == {None}


def test_removing_a_waiting_email_member_takes_the_login_that_claimed_that_address(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    waiting = p.meta.put(Member(workspace_id=ws, kind="person", display_name="email duplicate",
                                login_subject="email:op@example.com"))
    a.remove_member(own, ws, waiting.id)
    with pytest.raises(NotFound):
        a.authorize(op, ws, "workspace:read", fresh=True)


# ---- P4: claims keep every role of every member of the login ----

def test_bound_duplicates_and_pending_merge_preserves_roles(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    subject = login.verify(op).subject
    dup = p.meta.put(Member(workspace_id=ws, kind="person", display_name="subject duplicate", login_subject=subject))
    p.meta.put(Role(workspace_id=ws, member_id=dup.id, name=ENGINEER, granted_by=mid))
    waiting = p.meta.put(Member(workspace_id=ws, kind="person", display_name="email duplicate",
                                login_subject="email:op@example.com"))
    p.meta.put(Role(workspace_id=ws, member_id=waiting.id, name=OPERATOR, granted_by=mid))
    first = a.authorize(op, ws, "workspace:read", fresh=True)
    second = a.authorize(op, ws, "workspace:read", fresh=True)
    assert ENGINEER in first.roles and first.roles == second.roles
    assert first.member_id == mid and set(first.member_ids) == {mid, dup.id, waiting.id}


def test_claim_preserves_all_roles_from_race_left_subject_duplicates(tmp_path):
    platform, login = Platform.ephemeral(tmp_path), FakeLogin()
    access = Access(platform.meta, login)

    def sign(email):
        c = login.start_email_link(email)
        return login.complete_email_link(c, login.inbox(email)).token

    owner, bob = sign("owner@example.com"), sign("bob@example.com")
    ws = access.me(owner)["workspaces"][0]["workspace_id"]
    station = platform.meta.put(Station(workspace_id=ws, name="bench")).id
    access.add_member(owner, ws, email="bob@example.com", roles=[ENGINEER])
    first = access.authorize(bob, ws, "workspace:read")
    duplicate = platform.meta.put(Member(workspace_id=ws, kind="person", display_name="Bob race duplicate",
                                         login_subject=first.subject))
    platform.meta.put(Role(workspace_id=ws, member_id=duplicate.id, name=OPERATOR, station_ids=(station,),
                           granted_by=access.me(owner)["workspaces"][0]["member_id"]))
    pending = platform.meta.put(Member(workspace_id=ws, kind="person", display_name="Bob pending duplicate",
                                       login_subject="email:bob@example.com"))
    platform.meta.put(Role(workspace_id=ws, member_id=pending.id, name=ENGINEER, granted_by=first.member_id))
    observed = access.authorize(bob, ws, "workspace:read", fresh=True)
    second = access.authorize(bob, ws, "workspace:read", fresh=True)
    assert observed.roles == second.roles == (ENGINEER, OPERATOR)
    assert observed.start_stations == second.start_stations == {station}


# ---- round 1 guarantees, rechecked against the new model ----

def test_add_validation_is_atomic(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    before = tuple(tuple(p.meta.find(c)) for c in (Member, Role, Event))
    for roles, stations in [([ENGINEER, OPERATOR], ["sta_0000000000000000"]), ([OPERATOR, "bad"], [sid]),
                            ([ENGINEER], [sid])]:
        with pytest.raises((NotFound, ValueError)):
            a.add_member(own, ws, email="new@example.com", roles=roles, station_ids=stations)
    assert before == tuple(tuple(p.meta.find(c)) for c in (Member, Role, Event))


def test_email_claim_sticks_to_subject_across_change_and_reuse(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    ident, expires = login._tokens[op]
    login._tokens["changed"] = (Identity(subject=ident.subject, kind="person", email="new@example.com"), expires)
    login._tokens["reused"] = (Identity(subject="new-owner", kind="person", email=ident.email), expires)
    assert a.authorize("changed", ws, "workspace:read", fresh=True).member_id == mid
    with pytest.raises(NotFound):
        a.issue_start_token("reused", ws, sid, method="station_button")


def test_same_confirmed_email_dedupes_pending_and_claimed(env):
    p, login, a, sign, own, ws, sid, op, mid = env
    assert a.add_member(own, ws, email="OP@EXAMPLE.COM", roles=[ENGINEER])["member_id"] == mid
    assert a.authorize(op, ws, "data:read", fresh=True).member_id == mid
    assert len([m for m in p.meta.find(Member) if m.workspace_id == ws and m.login_subject]) == 2


# ---- P5: a login revoked since the route's cached check gets 401 from the write, not 500 ----

def test_revoked_cached_admin_gets_401_from_http_write(tmp_path):
    stub = SupabaseStub()

    def sb():
        return SupabaseLogin("https://stub", stub.anon_key, stub.service_key, transport=stub.transport(),
                             send_mail=False)

    cli, server = sb(), sb()
    c0 = cli.start_email_link("owner@example.com")
    token = cli.complete_email_link(c0, cli.inbox("owner@example.com")).token
    app = appmod.create_app(Platform.ephemeral(tmp_path), server)
    c = TestClient(app, raise_server_exceptions=False)
    h = {"Authorization": f"Bearer {token}"}
    ws = c.get("/me", headers=h).json()["workspaces"][0]["workspace_id"]
    cli.revoke(token)
    r = c.post(f"/workspaces/{ws}/members", headers=h, json={"email": "new@example.com", "roles": ["operator"]})
    assert r.status_code == 401 and r.headers.get("www-authenticate") == "Bearer"
    for method, path, body in [("post", f"/workspaces/{ws}/agents", {"display_name": "b", "roles": ["operator"]}),
                               ("delete", f"/workspaces/{ws}/members/mem_0000000000000000", None)]:
        assert c.request(method, path, headers=h, json=body).status_code == 401


# ---- route probes (already held in round 2; kept so they stay held) ----

@pytest.fixture
def parts(tmp_path):
    p, login = Platform.ephemeral(tmp_path), FakeLogin()
    app = appmod.create_app(p, login)

    def sign(email):
        ch = login.start_email_link(email)
        return login.complete_email_link(ch, login.inbox(email)).token

    token = sign("owner@example.com")
    ws = app.state.access.me(token)["workspaces"][0]["workspace_id"]
    return app, token, ws, sign("outsider@example.com")


def _h(t):
    return {"Authorization": f"Bearer {t}"}


def test_late_good_and_bad_routes_and_recovery(parts):
    from fastapi import Depends

    from rplat.api.auth import requires, signed_in

    app, token, ws, outsider = parts
    c = TestClient(app)
    assert c.get("/health").status_code == 200

    @app.get("/workspaces/{workspace_id}/late", dependencies=[Depends(requires("workspace:read"))])
    def late(workspace_id: str):
        return {"ok": True}

    assert c.get(f"/workspaces/{ws}/late", headers=_h(token)).status_code == 200
    assert c.get(f"/workspaces/{ws}/late", headers=_h(outsider)).status_code == 404

    @app.get("/unsafe/{station_id}", dependencies=[Depends(signed_in)])
    def unsafe(station_id: str):
        return {"station": station_id}

    for path in ("/health", "/me", "/unsafe/foo"):
        assert c.get(path, headers=_h(token)).status_code == 503
    app.router.routes.pop()
    assert c.get("/health").status_code == 200


def test_late_bad_websocket_closes_1011(parts):
    from fastapi import WebSocket
    from starlette.websockets import WebSocketDisconnect

    app, token, ws, outsider = parts

    @app.websocket("/unchecked")
    async def unchecked(socket: WebSocket):
        await socket.accept()

    c = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as err, c.websocket_connect("/unchecked", headers=_h(token)):
        pass
    assert err.value.code == 1011
    assert c.get("/health").status_code == 503


def test_late_route_on_discovered_router(parts, monkeypatch):
    from fastapi import APIRouter, Depends

    from rplat.api.auth import requires

    app, token, ws, outsider = parts
    router = APIRouter()

    @router.get("/workspaces/{workspace_id}/initial", dependencies=[Depends(requires("workspace:read"))])
    def initial(workspace_id: str):
        return {}

    orig = appmod.discover_routes
    monkeypatch.setattr(appmod, "discover_routes", lambda: [*orig(), ("extra", router, False)])
    c = TestClient(appmod.create_app(app.state.platform, app.state.login))
    assert c.get("/health").status_code == 200

    @router.get("/workspaces/{workspace_id}/later")
    def later(workspace_id: str):
        return {}

    assert c.get("/health").status_code == 503
