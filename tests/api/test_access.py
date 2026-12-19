"""Workspaces, roles, station assignment and agent keys, through the operations both the API and CLI call."""

import pytest

from rplat.api.membership_log import LOG_TYPE
from rplat.api.auth import ADMIN, ENGINEER, OPERATOR, PERMISSIONS, ROLE_PERMISSIONS, Access, Forbidden, NotFound
from rplat.safety.tokens import TokenLedger, token_problems
from rplat.schema import Event, Member, Role, StartToken, Workspace
from rplat.slots import AuthError


def test_first_login_gets_its_own_empty_workspace_as_admin_and_engineer(plat, access, sign_in):
    tok = sign_in("new@example.com")
    me = access.me(tok)
    assert me["kind"] == "person" and me["email"] == "new@example.com"
    (w,) = me["workspaces"]
    assert w["home"] and w["roles"] == [ADMIN, ENGINEER] and w["start_stations"] == []
    ws = w["workspace_id"]
    assert plat.meta.get(Workspace, ws).workspace_id == ws
    from rplat.store.scope import scoped
    from rplat.schema import Station

    assert scoped(plat.meta, ws).find(Station) == []  # empty
    assert access.me(tok)["workspaces"] == me["workspaces"]  # a second call makes nothing new
    assert len(plat.meta.find(Workspace)) == 1


def test_a_new_login_sees_nothing_of_another_workspace(people, access):
    bob, ws = people["bob"], people["ws"]
    assert [w["workspace_id"] for w in access.me(bob)["workspaces"]] == [people["bob_ws"]]
    for perm in sorted(PERMISSIONS):
        with pytest.raises(NotFound) as e:
            access.authorize(bob, ws, perm)
        assert str(e.value) == f"workspace {ws} not found"
    with pytest.raises(NotFound) as missing:
        access.authorize(bob, "ws_0000000000000000", "workspace:read")
    assert str(missing.value) == "workspace ws_0000000000000000 not found"  # the same words: existence leaks nothing
    for op in (
        lambda: access.list_members(bob, ws),
        lambda: access.add_member(bob, ws, email="bob@example.com", roles=[ADMIN]),
        lambda: access.add_agent(bob, ws, display_name="sneaky", roles=[ENGINEER]),
        lambda: access.issue_start_token(bob, ws, people["s1"], method="station_button"),
    ):
        with pytest.raises(NotFound):
            op()


def test_roles_add_up(people, access):
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    m = access.add_member(alice, ws, email="Bob@Example.com", roles=[OPERATOR], station_ids=[people["s1"]])
    p = access.authorize(bob, ws, "workspace:read")
    assert p.roles == (OPERATOR,) and p.permissions == ROLE_PERMISSIONS[OPERATOR]
    with pytest.raises(Forbidden):
        access.authorize(bob, ws, "data:read")
    access.grant_role(alice, ws, m["member_id"], ENGINEER)
    p = access.authorize(bob, ws, "data:read")
    assert p.roles == (ENGINEER, OPERATOR)
    assert p.permissions == ROLE_PERMISSIONS[OPERATOR] | ROLE_PERMISSIONS[ENGINEER]
    assert p.start_stations == {people["s1"]}
    with pytest.raises(Forbidden):
        access.authorize(bob, ws, "member:write")
    # adding again adds roles to the same member, it does not make a second one
    again = access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR], station_ids=[people["s2"]])
    assert again["member_id"] == m["member_id"]
    assert access.authorize(bob, ws, "workspace:read").start_stations == {people["s1"], people["s2"]}


def test_an_unassigned_operator_cannot_get_a_start_token(people, access):
    alice, bob, ws, s1, s2 = people["alice"], people["bob"], people["ws"], people["s1"], people["s2"]
    m = access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR], station_ids=[s1])
    with pytest.raises(Forbidden, match="not assigned to station"):
        access.issue_start_token(bob, ws, s2, method="station_button")
    tok = access.issue_start_token(bob, ws, s1, method="station_button")
    assert isinstance(tok, StartToken) and tok.station_id == s1 and tok.workspace_id == ws
    assert tok.member_id == m["member_id"]
    assert token_problems(tok, station_id=s1, workspace_id=ws, now_ns=tok.issued_at_ns + 1, ledger=TokenLedger()) == []
    assert token_problems(tok, station_id=s2, now_ns=tok.issued_at_ns + 1, ledger=TokenLedger())  # not for s2
    # unassigned: refused at once, whatever the cache holds
    access.authorize(bob, ws, "workspace:read")  # warm the cache
    access.assign_stations(alice, ws, m["member_id"], OPERATOR, [])
    with pytest.raises(Forbidden):
        access.issue_start_token(bob, ws, s1, method="station_button")


def test_an_operator_with_no_stations_and_an_engineer_start_nothing(people, access, sign_in, home_of):
    alice, ws, s1 = people["alice"], people["ws"], people["s1"]
    access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR])
    with pytest.raises(Forbidden):
        access.issue_start_token(people["bob"], ws, s1, method="station_button")
    carol = sign_in("carol@example.com")
    access.add_member(alice, ws, email="carol@example.com", roles=[ENGINEER])
    with pytest.raises(Forbidden, match="session:start"):
        access.issue_start_token(carol, ws, s1, method="station_button")
    with pytest.raises(ValueError, match="stations go on an admin or operator role"):
        access.add_member(alice, ws, email="carol@example.com", roles=[ENGINEER], station_ids=[s1])
    with pytest.raises(ValueError, match="takes no stations"):
        access.grant_role(alice, ws, access.authorize(carol, ws, "workspace:read").member_id, ENGINEER, [s1])


def test_an_admin_also_needs_the_station_assigned(people, access):
    alice, ws, s1 = people["alice"], people["ws"], people["s1"]
    with pytest.raises(Forbidden, match="not assigned"):
        access.issue_start_token(alice, ws, s1, method="station_button")
    me = next(w for w in access.me(alice)["workspaces"] if w["home"])
    access.assign_stations(alice, ws, me["member_id"], ADMIN, [s1])
    assert access.issue_start_token(alice, ws, s1, method="station_button").station_id == s1


def test_stations_must_be_in_the_workspace(people, access, add_station):
    alice, ws = people["alice"], people["ws"]
    elsewhere = add_station(people["bob_ws"], "bobs-bench")
    with pytest.raises(NotFound, match=elsewhere):
        access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR], station_ids=[elsewhere])
    with pytest.raises(NotFound):
        access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR], station_ids=["sta_0000000000000000"])


def test_start_token_lifetime_is_bounded(people, access):
    alice, ws, s1 = people["alice"], people["ws"], people["s1"]
    access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR], station_ids=[s1])
    with pytest.raises(ValueError, match="at most"):
        access.issue_start_token(people["bob"], ws, s1, method="station_button", lifetime_ns=10**12)


def test_an_agent_key_has_only_its_roles_reach(people, access, login):
    alice, ws = people["alice"], people["ws"]
    op = access.add_agent(alice, ws, display_name="runner", roles=[OPERATOR])
    key = op["key"]
    assert op["kind"] == "agent" and op["roles"] == [OPERATOR]
    assert login.verify(key).kind == "agent"
    assert access.authorize(key, ws, "workspace:read").kind == "agent"
    for perm in sorted(PERMISSIONS - ROLE_PERMISSIONS[OPERATOR]):
        with pytest.raises(Forbidden):
            access.authorize(key, ws, perm)
    with pytest.raises(Forbidden):
        access.list_members(key, ws)
    with pytest.raises(Forbidden):
        access.add_member(key, ws, email="x@example.com", roles=[ADMIN])
    with pytest.raises(Forbidden):
        access.add_agent(key, ws, display_name="child", roles=[OPERATOR])
    with pytest.raises(NotFound):
        access.authorize(key, people["bob_ws"], "workspace:read")
    me = access.me(key)
    assert [w["workspace_id"] for w in me["workspaces"]] == [ws] and not me["workspaces"][0]["home"]  # no home made
    eng = access.add_agent(alice, ws, display_name="analyst", roles=[ENGINEER])["key"]
    assert access.list_members(eng, ws)
    with pytest.raises(Forbidden):
        access.add_member(eng, ws, email="x@example.com", roles=[OPERATOR])


def test_an_agent_never_gets_a_start_token(people, access):
    alice, ws, s1 = people["alice"], people["ws"], people["s1"]
    agent = access.add_agent(alice, ws, display_name="bot", roles=[OPERATOR])
    with pytest.raises(ValueError, match="agent cannot start"):
        access.assign_stations(alice, ws, agent["member_id"], OPERATOR, [s1])
    with pytest.raises(ValueError, match="agent cannot start"):
        access.grant_role(alice, ws, agent["member_id"], OPERATOR, [s1])
    with pytest.raises(Forbidden, match="only a person"):
        access.issue_start_token(agent["key"], ws, s1, method="station_button")


def test_an_agent_identity_never_matches_a_person_member(people, access, login):
    """An agent key whose subject is a person's subject, or an email entry, still reaches nothing: it names no
    live agent member, so the login itself is refused."""
    alice, ws = people["alice"], people["ws"]
    alice_subject = access.identify(alice).subject
    forged = login.issue_agent_key(alice_subject)
    with pytest.raises(AuthError):
        access.authorize(forged, ws, "workspace:read")
    access.add_member(alice, ws, email="bot@example.com", roles=[ADMIN])
    with pytest.raises(AuthError):
        access.authorize(login.issue_agent_key("email:bot@example.com"), ws, "workspace:read")


def test_a_removed_member_and_its_agent_key_lose_access(people, access, login):
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    m = access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR, ENGINEER], station_ids=[people["s1"]])
    access.authorize(bob, ws, "data:read")
    access.remove_member(alice, ws, m["member_id"])
    with pytest.raises(NotFound):
        access.authorize(bob, ws, "workspace:read")
    agent = access.add_agent(alice, ws, display_name="bot", roles=[ENGINEER])
    access.authorize(agent["key"], ws, "data:read")
    access.remove_member(alice, ws, agent["member_id"])
    with pytest.raises(AuthError):
        access.authorize(agent["key"], ws, "workspace:read")
    with pytest.raises(AuthError):
        login.verify(agent["key"])  # the key itself is revoked, not just unmatched
    with pytest.raises(NotFound):
        access.remove_member(alice, ws, m["member_id"])  # already out


def test_the_last_admin_cannot_be_removed(people, access):
    alice, ws = people["alice"], people["ws"]
    mine = next(w for w in access.me(alice)["workspaces"] if w["home"])["member_id"]
    with pytest.raises(Forbidden, match="last Admin"):
        access.remove_member(alice, ws, mine)
    access.add_agent(alice, ws, display_name="bot", roles=[OPERATOR, ENGINEER])
    with pytest.raises(Forbidden, match="last Admin"):
        access.remove_member(alice, ws, mine)  # an agent never counts
    access.add_member(alice, ws, email="bob@example.com", roles=[ADMIN])
    access.remove_member(alice, ws, mine)
    with pytest.raises(NotFound):
        access.authorize(alice, ws, "workspace:read")


def test_a_member_added_by_email_needs_that_verified_address(people, access, sign_in):
    alice, ws = people["alice"], people["ws"]
    access.add_member(alice, ws, email="dave@example.com", roles=[OPERATOR])
    eve = sign_in("eve@example.com")
    with pytest.raises(NotFound):
        access.authorize(eve, ws, "workspace:read")
    dave = sign_in("dave@example.com")  # first sign-in after being added: own workspace too, and access here
    spaces = {w["workspace_id"]: w for w in access.me(dave)["workspaces"]}
    assert len(spaces) == 2 and spaces[ws]["roles"] == [OPERATOR] and not spaces[ws]["home"]


def test_bad_logins_and_unknown_roles_are_refused(people, access):
    for bad in ("", "nope", None):
        with pytest.raises(AuthError):
            access.authorize(bad, people["ws"], "workspace:read")
    with pytest.raises(ValueError, match="unknown permission"):
        access.authorize(people["alice"], people["ws"], "everything")
    with pytest.raises(ValueError, match="unknown role"):
        access.add_member(people["alice"], people["ws"], email="x@example.com", roles=["owner"])
    with pytest.raises(ValueError, match="at least one role"):
        access.add_member(people["alice"], people["ws"], email="x@example.com", roles=[])
    assert Access(None, None).login is None
    with pytest.raises(AuthError):
        Access(None, None).identify("t")


def test_another_process_sees_a_change_within_the_cache_window(plat, login, people):
    alice, bob, ws, s1 = people["alice"], people["bob"], people["ws"], people["s1"]
    t = [0.0]
    here = Access(plat.meta, login)
    there = Access(plat.meta.reopen(), login, cache_s=5.0, clock=lambda: t[0])
    m = here.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR], station_ids=[s1])
    there.authorize(bob, ws, "workspace:read")  # cached there
    here.assign_stations(alice, ws, m["member_id"], OPERATOR, [])
    here.remove_member(alice, ws, m["member_id"])
    assert there.authorize(bob, ws, "workspace:read")  # stale for up to cache_s
    with pytest.raises(NotFound):
        there.issue_start_token(bob, ws, s1, method="station_button")  # the start always reads fresh
    t[0] = 5.0
    with pytest.raises(NotFound):
        there.authorize(bob, ws, "workspace:read")


def test_two_processes_making_the_same_home_make_one(plat, login, sign_in):
    tok = sign_in("twin@example.com")
    a, b = Access(plat.meta, login), Access(plat.meta.reopen(), login)
    assert a.ensure_home(tok) == b.ensure_home(tok)
    assert len(plat.meta.find(Workspace)) == 1 and len(plat.meta.find(Member)) == 1 and len(plat.meta.find(Role)) == 2


def test_every_change_leaves_an_event(people, access, plat):
    alice, ws = people["alice"], people["ws"]
    m = access.add_member(alice, ws, email="bob@example.com", roles=[OPERATOR], station_ids=[people["s1"]])
    access.add_agent(alice, ws, display_name="bot", roles=[ENGINEER])
    access.issue_start_token(people["bob"], ws, people["s1"], method="station_button")
    access.remove_member(alice, ws, m["member_id"])
    events = plat.meta.find(Event, workspace_id=ws)
    assert [e.type for e in events if e.type != LOG_TYPE] == [
        "member_bound",
        "member_added",
        "agent_added",
        "member_bound",
        "start_token_issued",
        "member_removed",
    ]  # bound: Alice's home, then Bob claiming his membership
    # and each change is one entry in the workspace's membership log, in order
    assert [e.data["op"] for e in events if e.type == LOG_TYPE] == [
        "add_member",
        "add_agent",
        "claim",
        "start_token",
        "remove_member",
    ]
    assert [e.type for e in plat.meta.find(Event, workspace_id=people["bob_ws"])] == ["member_bound"]
