"""R3, CHI-987: deciding a licence (and which exports it allows) checks the ``rights:decide`` permission, held by
Admin in ``ROLE_PERMISSIONS`` (ADR 0012), not the Admin role by name; the member check goes through A13's public
``Access.member_access``, not its private helpers.

A member without the permission is refused by name, in its own workspace, in another workspace, and whatever
stations its roles give it."""

import inspect
from types import SimpleNamespace

import pytest
from import_helpers import write_dataset

from rplat.adapters.data_source.lerobot_import import LeRobotImport
from rplat.adapters.login.fake import FakeLogin
from rplat.api import auth
from rplat.api.auth import ADMIN, ENGINEER, OPERATOR, RIGHTS_DECIDE, Access
from rplat.data import index as index_mod
from rplat.data.index import LICENSE_UNKNOWN, Index, RightsRefused, check_rights_decider
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.platform import Platform
from rplat.schema import Station, new_id


@pytest.fixture
def world(tmp_path):
    """Two workspaces in one member store, an index holding one unknown-licence import in each.

    - ws A (alice's home): alice Admin, bob Operator on station s1 (so he may start sessions there), eve Engineer.
    - ws B (dora's home): dora Admin; alice is not a member there."""
    plat = Platform.ephemeral(tmp_path)  # the own store of the home holding <tmp_path>/index (R2 round 1)
    login = FakeLogin()
    access = Access(plat.meta, login, cache_s=0)

    def sign_in(email):
        return login.complete_email_link(login.start_email_link(email), login.inbox(email)).token

    def home(tok):
        return next(w["workspace_id"] for w in access.me(tok)["workspaces"] if w["home"])

    alice, dora = sign_in("alice@example.com"), sign_in("dora@example.com")
    a, b = home(alice), home(dora)
    s1 = plat.meta.put(Station(workspace_id=a, name="bench-1")).id
    bob = access.add_member(alice, a, email="bob@example.com", roles=[OPERATOR], station_ids=[s1])["member_id"]
    eve = access.add_member(alice, a, email="eve@example.com", roles=[ENGINEER])["member_id"]
    members = {m["display_name"]: m["member_id"] for m in access.list_members(alice, a)}
    dora_id = next(m["member_id"] for m in access.list_members(dora, b) if m["display_name"] == "dora@example.com")
    idx = Index(tmp_path / "index")

    def imported(ws, name):
        src = LeRobotImport(write_dataset(tmp_path / name, episodes=1, video=False, license=None))
        written = write_sessions(
            src.episodes(10**6),
            Target(ws, new_id("sta"), new_id("snap"), "ab" * 32, tmp_path / "raw"),
            src.provenance(),
            nominal_hz=src.fps,
        )
        assert all(r.gate_passed for r in index_and_gate_all(written, idx))
        return next(e.id for e in idx.episodes() if e.session_id == written[0].session_id)

    return SimpleNamespace(
        meta=plat.meta,
        access=access,
        idx=idx,
        a=a,
        b=b,
        s1=s1,
        alice=members["alice@example.com"],
        bob=bob,
        eve=eve,
        dora=dora_id,
        ep_a=imported(a, "dsa"),
        ep_b=imported(b, "dsb"),
    )


def _undecided(w, ep):
    assert LICENSE_UNKNOWN in w.idx.episode(ep).rights.restrictions
    assert not [r for r in w.idx.rows("label") if r["key"] == "license" and r["episode_id"] == ep]


def test_rights_decide_is_admins_by_default_and_always_fresh():
    assert RIGHTS_DECIDE == "rights:decide"
    assert RIGHTS_DECIDE in auth.ROLE_PERMISSIONS[ADMIN]
    assert RIGHTS_DECIDE not in auth.ROLE_PERMISSIONS[ENGINEER] | auth.ROLE_PERMISSIONS[OPERATOR]
    assert RIGHTS_DECIDE in auth.PERMISSIONS and RIGHTS_DECIDE in auth.ALWAYS_FRESH
    assert index_mod.rights_roles() == [ADMIN]


def test_an_admin_decides_and_members_without_the_permission_are_refused_by_name(world):
    w = world
    w.idx.add_label(w.ep_a, "license", "mit", member_id=w.alice, meta=w.meta)  # the Admin: allowed
    assert w.idx.episode(w.ep_a).rights.license == "mit"
    for who, holds in ((w.bob, "['operator']"), (w.eve, "['engineer']")):  # bob may start sessions on s1
        with pytest.raises(RightsRefused) as e:
            w.idx.add_label(w.ep_a, "license", "apache-2.0", member_id=who, meta=w.meta)
        assert str(e.value) == (
            f"member {who} holds {holds}; deciding rights needs admin (the rights:decide permission)"
        )
    assert w.idx.episode(w.ep_a).rights.license == "mit"


def test_the_permission_is_per_workspace(world):
    w = world
    with pytest.raises(RightsRefused, match=f"member '{w.alice}' is not a member of workspace {w.b}"):
        w.idx.add_label(w.ep_b, "license", "mit", member_id=w.alice, meta=w.meta)  # Admin of A, nothing in B
    with pytest.raises(RightsRefused, match=f"member '{w.dora}' is not a member of workspace {w.a}"):
        w.idx.add_label(w.ep_a, "license", "mit", member_id=w.dora, meta=w.meta)  # Admin of B, nothing in A
    _undecided(w, w.ep_a)
    _undecided(w, w.ep_b)


def test_a_non_admin_role_holding_the_permission_decides_and_without_it_is_refused(world, monkeypatch):
    """The check reads the permission, not the role name: a role table that gives Engineer ``rights:decide``
    lets eve decide (red on main: ``RIGHTS_ROLES`` named Admin). Only in her own workspace, never for an Operator."""
    w = world
    monkeypatch.setitem(auth.ROLE_PERMISSIONS, ENGINEER, auth.ROLE_PERMISSIONS[ENGINEER] | {RIGHTS_DECIDE})
    w.idx.add_label(w.ep_a, "license", "cc-by-4.0", member_id=w.eve, meta=w.meta)
    row = w.idx.license_row(w.ep_a)
    assert (row["value"], row["member_id"]) == ("cc-by-4.0", w.eve)
    with pytest.raises(RightsRefused, match=r"holds \['operator'\]; deciding rights needs admin or engineer"):
        w.idx.add_label(w.ep_a, "license", "mit", member_id=w.bob, meta=w.meta)
    with pytest.raises(RightsRefused, match=f"is not a member of workspace {w.b}"):
        w.idx.add_label(w.ep_b, "license", "mit", member_id=w.eve, meta=w.meta)
    _undecided(w, w.ep_b)

    monkeypatch.setitem(auth.ROLE_PERMISSIONS, ENGINEER, auth.ROLE_PERMISSIONS[ENGINEER] - {RIGHTS_DECIDE})
    monkeypatch.setitem(auth.ROLE_PERMISSIONS, ADMIN, auth.ROLE_PERMISSIONS[ADMIN] - {RIGHTS_DECIDE})
    with pytest.raises(RightsRefused, match="deciding rights needs a role that no role table grants"):
        w.idx.add_label(w.ep_a, "license", "mit", member_id=w.alice, meta=w.meta)  # Admin without it: refused
    assert w.idx.license_row(w.ep_a)["value"] == "cc-by-4.0"


def test_allow_export_is_decided_by_the_same_permission(world, monkeypatch):
    w = world
    w.idx.add_label(w.ep_a, "license", "mit", member_id=w.alice, meta=w.meta)
    with pytest.raises(RightsRefused, match=r"holds \['engineer'\]; deciding rights needs admin"):
        w.idx.decide_export([w.ep_a], "lerobot", allow=True, member_id=w.eve, meta=w.meta)
    with pytest.raises(RightsRefused, match=r"holds \['operator'\]; deciding rights needs admin"):
        w.idx.decide_export([w.ep_a], "lerobot", allow=False, member_id=w.bob, meta=w.meta)
    with pytest.raises(RightsRefused, match=f"is not a member of workspace {w.a}"):
        w.idx.decide_export([w.ep_a], "lerobot", allow=True, member_id=w.dora, meta=w.meta)
    assert not [r for r in w.idx.rows("label") if r["key"].startswith("allowed_export")]
    monkeypatch.setitem(auth.ROLE_PERMISSIONS, ENGINEER, auth.ROLE_PERMISSIONS[ENGINEER] | {RIGHTS_DECIDE})
    by, done = w.idx.decide_export([w.ep_a], "lerobot", allow=True, member_id=w.eve, meta=w.meta)
    assert by == w.eve and done == [w.ep_a]


def test_an_agent_is_refused_even_when_its_role_holds_the_permission(world, monkeypatch):
    w = world
    monkeypatch.setitem(auth.ROLE_PERMISSIONS, ENGINEER, auth.ROLE_PERMISSIONS[ENGINEER] | {RIGHTS_DECIDE})
    agent = _agent(w)
    assert RIGHTS_DECIDE in w.access.member_access(w.a, agent).permissions  # its role holds it
    with pytest.raises(RightsRefused, match=f"member {agent} is an agent: a person decides rights"):
        check_rights_decider(w.meta, w.a, agent)


def _agent(w):
    """An agent member with the Engineer role, as ``Access.add_agent`` leaves it (no login key needed here)."""
    from rplat.schema import Member, Role
    from rplat.schema.ids import derived_id

    mid = new_id("mem")
    w.meta.put(Member(id=mid, workspace_id=w.a, kind="agent", display_name="bot", login_subject=f"agent:{mid}"))
    w.meta.put(
        Role(id=derived_id("role", mid, ENGINEER), workspace_id=w.a, member_id=mid, name=ENGINEER, granted_by=w.alice)
    )
    return mid


def test_the_rights_check_uses_no_private_access_helper():
    src = inspect.getsource(index_mod)
    assert "access._" not in src and "Access(meta, None" in src and ".member_access(" in src
