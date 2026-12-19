"""R3, CHI-987: ``Access.member_access`` and ``Access.check_member``, the public check of what a named member (not
the caller) may do in a workspace. Same answer as ``authorize`` gives that member's own login, read fresh."""

import pytest

from rplat.api.auth import (
    ACCESS_WRITES,
    ADMIN,
    ENGINEER,
    OPERATOR,
    RIGHTS_DECIDE,
    Forbidden,
    NotFound,
    WorkspaceNotFound,
)


@pytest.fixture
def team(people, access, sign_in):
    alice, ws = people["alice"], people["ws"]
    carol = access.add_member(alice, ws, email="carol@example.com", roles=[OPERATOR], station_ids=[people["s1"]])
    dan = access.add_member(alice, ws, email="dan@example.com", roles=[ENGINEER])
    agent = access.add_agent(alice, ws, display_name="bot", roles=[ENGINEER])
    gone = access.add_member(alice, ws, email="gone@example.com", roles=[ADMIN])
    access.remove_member(alice, ws, gone["member_id"])
    return {
        **people,
        "carol": carol["member_id"],
        "dan": dan["member_id"],
        "agent": agent["member_id"],
        "gone": gone["member_id"],
        "carol_tok": sign_in("carol@example.com"),
    }


def test_member_access_is_what_authorize_gives_that_members_login(team, access):
    ws = team["ws"]
    p = access.member_access(ws, team["carol"])
    via_login = access.authorize(team["carol_tok"], ws, "workspace:read")
    assert (p.member_id, p.kind, p.roles, p.permissions, p.start_stations) == (
        via_login.member_id,
        via_login.kind,
        via_login.roles,
        via_login.permissions,
        via_login.start_stations,
    )
    assert p.start_stations == {team["s1"]} and RIGHTS_DECIDE not in p.permissions


def test_an_agent_never_holds_access_writes_through_member_access(team, access):
    p = access.member_access(team["ws"], team["agent"])
    assert p.kind == "agent" and not (p.permissions & ACCESS_WRITES)


def test_check_member_refuses_by_name(team, access):
    ws = team["ws"]
    admin = next(
        m["member_id"] for m in access.list_members(team["alice"], ws) if m["display_name"] == "alice@example.com"
    )
    assert access.check_member(ws, admin, RIGHTS_DECIDE).member_id == admin
    for who, roles in ((team["carol"], "operator"), (team["dan"], "engineer")):
        with pytest.raises(Forbidden) as e:
            access.check_member(ws, who, RIGHTS_DECIDE)
        assert str(e.value) == "rights:decide needs one of the roles ['admin']", roles
    with pytest.raises(ValueError, match="unknown permission"):
        access.check_member(ws, admin, "rights:everything")


@pytest.mark.parametrize("who", ["gone", "made_up", "blank", "not_a_string"])
def test_member_access_refuses_anyone_not_live_here(team, access, who):
    member = {"gone": team["gone"], "made_up": "mem_0000000000000000", "blank": "", "not_a_string": 7}[who]
    with pytest.raises(NotFound) as e:
        access.member_access(team["ws"], member)
    assert not isinstance(e.value, WorkspaceNotFound)


def test_member_access_across_workspaces(team, access):
    with pytest.raises(NotFound):
        access.member_access(team["bob_ws"], team["carol"])  # a member of alice's workspace, not bob's
    with pytest.raises(WorkspaceNotFound):
        access.member_access("ws_0000000000000000", team["carol"])  # no such workspace record
    with pytest.raises(WorkspaceNotFound):
        access.member_access("not-a-workspace", team["carol"])
