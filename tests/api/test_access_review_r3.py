"""PR 25 round 3 review probes (Codex), kept as tests. Every interleaving runs synchronously on FakeMetaStore: the
second change runs whole inside one store call of the first.

``test_claim_during_removal_cannot_leave_older_membership_live`` is re-pointed: the probe hooked the removal's
``meta.update``, which removals no longer call (they plan, then commit through the workspace's membership log).
It now runs the claim at the same moment, after the removal has read the waiting member and before anything is
cleared, which is the interleaving the probe was after."""

from time import perf_counter
from types import SimpleNamespace

import pytest

from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.api.auth import ENGINEER, OPERATOR, Access, Forbidden, NotFound
from rplat.schema import Event, Member, Role, Station, Workspace
from rplat.schema.ids import new_id
from rplat.slots import Identity
from rplat.store.scope import scoped


@pytest.fixture
def env():
    meta, login = FakeMetaStore(), FakeLogin()
    access = Access(meta, login, clock=lambda: 0.0)

    def sign(subject, email):
        return login._issue(Identity(subject=subject, kind="person", email=email)).token

    owner = sign("owner", "owner@example.com")
    ws = access.ensure_home(owner)
    s1 = meta.put(Station(workspace_id=ws, name="first")).id
    s2 = meta.put(Station(workspace_id=ws, name="second")).id
    token = sign("alice", "alice@example.com")
    mid = access.add_member(owner, ws, email="alice@example.com", roles=[OPERATOR], station_ids=[s1])["member_id"]
    access.authorize(token, ws, "workspace:read", fresh=True)
    return SimpleNamespace(
        meta=meta, login=login, a=access, owner=owner, ws=ws, s1=s1, s2=s2, token=token, mid=mid, sign=sign
    )


def member(e, subject, role=OPERATOR, stations=(), ws=None):
    ws = ws or e.ws
    m = e.meta.put(Member(workspace_id=ws, kind="person", display_name=subject, login_subject=subject))
    granter = e.mid if ws == e.ws else m.id
    e.meta.put(Role(workspace_id=ws, member_id=m.id, name=role, station_ids=tuple(stations), granted_by=granter))
    return m


def bound(e, m, email, subject=None, ws=None):
    return e.meta.put(
        Event(
            workspace_id=ws or m.workspace_id,
            type="member_bound",
            data={"member_id": m.id, "subject": subject or m.login_subject, "email": email},
        )
    )


def assert_removed(e, token=None):
    token = token or e.token
    for fresh in (False, True):
        with pytest.raises(NotFound):
            e.a.authorize(token, e.ws, "workspace:read", fresh=fresh)
    with pytest.raises(NotFound):
        e.a.issue_start_token(token, e.ws, e.s1, method="station_button")


def roles_or_none(e, token, fresh=False):
    try:
        return e.a.authorize(token, e.ws, "workspace:read", fresh=fresh).roles
    except NotFound:
        return None


def test_remove_clears_all_records_and_preserves_unrelated_person(env):
    e = env
    duplicate = member(e, "alice", stations=[e.s1])
    waiting = member(e, "email:alice@example.com", stations=[e.s1])
    stranger = member(e, "stranger", stations=[e.s2])
    other = e.sign("stranger", "stranger@example.com")
    e.a.remove_member(e.owner, e.ws, duplicate.id)
    assert {e.meta.get(Member, i).login_subject for i in (e.mid, duplicate.id, waiting.id)} == {None}
    assert_removed(e)
    assert e.a.authorize(other, e.ws, "workspace:read", fresh=True).start_stations == {e.s2}
    assert e.meta.get(Member, stranger.id).login_subject == "stranger"
    for operation in (
        lambda: e.a.grant_role(e.owner, e.ws, e.mid, ENGINEER),
        lambda: e.a.assign_stations(e.owner, e.ws, waiting.id, OPERATOR, []),
    ):
        with pytest.raises(NotFound):
            operation()


def test_claim_read_before_removal_cannot_restore_membership(env, monkeypatch):
    e = env
    token = e.sign("waiting", "waiting@example.com")
    waiting = member(e, "email:waiting@example.com", stations=[e.s1])
    original, armed = e.meta.get_versioned, True

    def read(cls, id):
        nonlocal armed
        result = original(cls, id)
        if armed and cls is Member and id == waiting.id:
            armed = False
            e.a.remove_member(e.owner, e.ws, id)
        return result

    monkeypatch.setattr(e.meta, "get_versioned", read)
    with pytest.raises(NotFound):
        e.a.authorize(token, e.ws, "workspace:read", fresh=True)
    assert e.meta.get(Member, waiting.id).login_subject is None
    assert_removed(e, token)


def test_claim_started_before_removal_cannot_repopulate_cache(env, monkeypatch):
    e = env
    token = e.sign("waiting", "waiting@example.com")
    waiting = member(e, "email:waiting@example.com", stations=[e.s1])
    original, armed = e.meta.put, True

    def put(record):
        nonlocal armed
        if (
            armed
            and isinstance(record, Event)
            and record.type == "member_bound"
            and record.data.get("member_id") == waiting.id
        ):
            armed = False
            e.a.remove_member(e.owner, e.ws, waiting.id)
            assert e.meta.get(Member, waiting.id).login_subject is None
        return original(record)

    monkeypatch.setattr(e.meta, "put", put)
    try:
        e.a.authorize(token, e.ws, "workspace:read", fresh=True)
    except NotFound:
        pass
    assert e.meta.get(Member, waiting.id).login_subject is None
    assert_removed(e, token)


def test_bound_read_before_removal_cannot_repopulate_cache(env, monkeypatch):
    e = env
    original, armed = e.meta.find, True

    def find(cls, **where):
        nonlocal armed
        result = original(cls, **where)
        if armed and cls is Member and not where:
            armed = False
            e.a.remove_member(e.owner, e.ws, e.mid)
        return result

    monkeypatch.setattr(e.meta, "find", find)
    try:
        e.a.authorize(e.token, e.ws, "workspace:read", fresh=True)
    except NotFound:
        pass
    assert e.meta.get(Member, e.mid).login_subject is None
    assert_removed(e)


def test_claim_during_removal_cannot_leave_older_membership_live(env, monkeypatch):
    e = env
    token = e.sign("alice", "new@example.com")
    pending = member(e, "email:new@example.com", stations=[e.s1])
    remover = Access(e.meta.reopen(), e.login)
    original, armed = remover.meta.get_versioned, True

    def read(cls, id):
        nonlocal armed
        result = original(cls, id)
        if armed and cls is Member and id == pending.id:
            armed = False  # the removal has read the waiting member; Alice's claim lands now
            e.a.authorize(token, e.ws, "workspace:read", fresh=True)
            assert e.meta.get(Member, pending.id).login_subject == "alice"
        return result

    monkeypatch.setattr(remover.meta, "get_versioned", read)
    remover.remove_member(e.owner, e.ws, pending.id)
    assert not armed
    assert e.meta.get(Member, pending.id).login_subject is None
    live = [m.id for m in e.meta.find(Member, workspace_id=e.ws) if m.login_subject == "alice"]
    assert live == [], f"removal completed but older membership remains live: {live}"
    for t in (token, e.token):  # another Access removed it: e.a's cache may lag (cache_s), fresh reads may not
        with pytest.raises(NotFound):
            e.a.authorize(t, e.ws, "workspace:read", fresh=True)
        with pytest.raises(NotFound):
            e.a.issue_start_token(t, e.ws, e.s1, method="station_button")


def test_grant_started_before_removal_does_not_restore_membership(env, monkeypatch):
    e = env
    other = Access(e.meta.reopen(), e.login)
    original, armed = e.a._member, True

    def read(store, id):
        nonlocal armed
        result = original(store, id)
        if armed and id == e.mid:
            armed = False
            other.remove_member(e.owner, e.ws, e.mid)
        return result

    monkeypatch.setattr(e.a, "_member", read)
    try:
        e.a.grant_role(e.owner, e.ws, e.mid, ENGINEER)
    except NotFound:
        pass
    assert_removed(e)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_set_stations_through_any_record_has_same_effect(env, which):
    e = env
    dup = member(e, "alice", stations=[e.s1])
    pending = member(e, "email:alice@example.com", stations=[e.s1])
    target = [e.mid, dup.id, pending.id][which]
    e.a.assign_stations(e.owner, e.ws, target, OPERATOR, [e.s2])
    for _ in range(2):
        assert e.a.authorize(e.token, e.ws, "workspace:read", fresh=True).start_stations == {e.s2}
    with pytest.raises(Forbidden):
        e.a.issue_start_token(e.token, e.ws, e.s1, method="station_button")
    assert e.a.issue_start_token(e.token, e.ws, e.s2, method="station_button")


def second_login_same_address(e):
    # A second subject first confirmed another address, then claims a race-created
    # pending record for the address already confirmed by Alice.
    token = e.sign("second", "other@example.com")
    second = member(e, "second", stations=[e.s1])
    bound(e, second, "other@example.com")
    token = e.sign("second", "alice@example.com")
    member(e, "email:alice@example.com", stations=[e.s1])
    e.a.authorize(token, e.ws, "workspace:read", fresh=True)
    return token, second


def test_two_logins_same_address_get_same_assigned_stations(env):
    e = env
    token, second = second_login_same_address(e)
    e.a.assign_stations(e.owner, e.ws, second.id, OPERATOR, [e.s2])
    assert e.a.authorize(e.token, e.ws, "workspace:read", fresh=True).start_stations == {e.s2}
    assert e.a.authorize(token, e.ws, "workspace:read", fresh=True).start_stations == {e.s2}


def test_two_logins_same_address_get_same_granted_roles(env):
    e = env
    token, second = second_login_same_address(e)
    e.a.grant_role(e.owner, e.ws, second.id, ENGINEER)
    assert e.a.authorize(e.token, e.ws, "data:read", fresh=True)
    assert e.a.authorize(token, e.ws, "data:read", fresh=True)


def test_two_logins_same_address_are_removed_together(env):
    e = env
    token, second = second_login_same_address(e)
    e.a.remove_member(e.owner, e.ws, second.id)
    assert_removed(e)
    assert_removed(e, token)


def test_events_in_another_workspace_do_not_join_people_here(env):
    e = env
    stranger = member(e, "stranger", stations=[e.s2])
    stranger_token = e.sign("stranger", "stranger@example.com")
    other_ws = e.meta.put(Workspace(workspace_id=new_id("ws"), name="elsewhere"))
    other_alice = member(e, "alice", ws=other_ws.id)
    other_stranger = member(e, "stranger", ws=other_ws.id)
    bound(e, other_alice, "shared@example.com")
    bound(e, other_stranger, "shared@example.com")
    e.a.assign_stations(e.owner, e.ws, e.mid, OPERATOR, [])
    assert e.a.authorize(stranger_token, e.ws, "workspace:read", fresh=True).start_stations == {e.s2}
    e.a.remove_member(e.owner, e.ws, e.mid)
    assert_removed(e)
    assert e.meta.get(Member, stranger.id).login_subject == "stranger"
    assert e.meta.get(Member, other_alice.id).login_subject == "alice"
    assert e.meta.get(Member, other_stranger.id).login_subject == "stranger"


def test_grant_racing_station_replacement_does_not_restore_revoked_station(env, monkeypatch):
    e = env
    other = Access(e.meta.reopen(), e.login)
    original, armed = e.meta.find, True

    def find(cls, **where):
        nonlocal armed
        result = original(cls, **where)
        if armed and cls is Role and where == {"workspace_id": e.ws}:
            armed = False
            other.assign_stations(e.owner, e.ws, e.mid, OPERATOR, [])
        return result

    # The admin permission read also scans roles. Arm only after grant validation.
    check = e.a._check_grant

    def checked(*args, **kwargs):
        result = check(*args, **kwargs)
        monkeypatch.setattr(e.meta, "find", find)
        return result

    monkeypatch.setattr(e.a, "_check_grant", checked)
    e.a.grant_role(e.owner, e.ws, e.mid, OPERATOR, [e.s2])
    actual = e.a.authorize(e.token, e.ws, "workspace:read", fresh=True).start_stations
    assert e.s1 not in actual, f"revoked station restored by stale grant: {actual}"


def test_many_events_lookup_time(env):
    e = env
    # Reverse chain gives graph expansion its worst deterministic input ordering.
    n = 1500
    for i in reversed(range(n)):
        for subject in (f"chain-{i + 1}", f"chain-{i}"):
            e.meta.put(
                Event(
                    workspace_id=e.ws, type="member_bound", data={"subject": subject, "email": f"chain-{i}@example.com"}
                )
            )
    target = member(e, f"chain-{n}")
    started = perf_counter()
    same = e.a._person(scoped(e.meta, e.ws), ["chain-0"], "person")
    assert perf_counter() - started < 2.0
    started = perf_counter()
    e.a.authorize(e.token, e.ws, "workspace:read", fresh=True)
    assert perf_counter() - started < 1.0
    assert [m.id for m in same] == [target.id]
