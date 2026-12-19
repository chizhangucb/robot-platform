"""PR 25 round 4 review probes (Codex), kept as tests, on FakeMetaStore and SQLite.

The membership log: recovery, replay, advancing once, late appliers. Changes: a retried change keeps its inputs
(an iterator is read once), and a removal that loses its commit revokes no agent key.
``test_same_timestamp_commits_are_exclusive`` was the open finding; the commit is now a compare-and-set on the
``Workspace`` record (ADR 0013), and it passes.
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.api.auth import ENGINEER, OPERATOR, Access, NotFound
from rplat.api.membership_log import LOG_TYPE, Plan, WorkspaceLog, after
from rplat.schema import Event, Member, Station, Workspace
from rplat.schema.ids import new_id
from rplat.slots import Identity
from rplat.store.integrity import StaleVersion


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    return FakeMetaStore() if request.param == "fake" else SQLiteStore(str(tmp_path / "meta.sqlite"))


def pointer(meta, ws_id):
    """The entry the workspace's commit points at (None once applied)."""
    return meta.get(Workspace, ws_id).membership_entry


def setup(meta):
    ws = meta.put(Workspace(workspace_id=new_id("ws"), name="test"))
    m = meta.put(Member(workspace_id=ws.id, kind="person", display_name="alice", login_subject="alice"))
    return ws, m


def test_same_timestamp_commits_are_exclusive(meta, monkeypatch):
    ws, m = setup(meta)
    other = meta.reopen()
    a, b = WorkspaceLog(meta), WorkspaceLog(other)
    v = a.head(ws.id)
    cur, row_v = meta.get_versioned(Member, m.id)
    remove = Plan("remove")
    remove.set(cur, row_v, login_subject=None)
    unrelated = Plan("unrelated")
    unrelated.event("unrelated")
    stamp = datetime(2026, 12, 14, tzinfo=timezone.utc)
    for store in (meta, other):
        original = store.put

        def put(record, original=original):
            if isinstance(record, Event) and record.type == LOG_TYPE:
                record = Event.model_validate({**record.model_dump(), "created_at": stamp})
            return original(record)

        monkeypatch.setattr(store, "put", put)
    first = a.commit(ws.id, v, remove)
    second = b.commit(ws.id, v, unrelated)
    b.head(ws.id)
    assert first and not second, "both committers acknowledged; removal was overwritten and never applied"
    assert meta.get(Member, m.id).login_subject is None


def test_workspace_cas_is_exclusive(meta):
    ws, _ = setup(meta)
    record, v = meta.get_versioned(Workspace, ws.id)
    meta.put_expecting(record, v)
    with pytest.raises(StaleVersion):
        meta.reopen().put_expecting(record, v)
    assert meta.get_versioned(Workspace, ws.id)[1] == v + 1


def test_sql_plain_insert_is_exclusive(tmp_path):
    from sqlalchemy import insert
    from sqlalchemy.exc import IntegrityError
    from rplat.adapters.meta._sql import Row

    meta = SQLiteStore(str(tmp_path / "insert.sqlite"))
    ws, _ = setup(meta)
    entry = Event(id=new_id("ev"), workspace_id=ws.id, type=LOG_TYPE)
    values = meta._db._row(entry)
    with meta.engine.begin() as connection:
        connection.execute(insert(Row).values(**values, version=1))
    with pytest.raises(IntegrityError):
        with meta.reopen().engine.begin() as connection:
            connection.execute(insert(Row).values(**values, version=1))


def test_recover_unapplied_entry_and_advance_only_once(meta):
    ws, m = setup(meta)
    log = WorkspaceLog(meta)
    v = log.head(ws.id)
    current, mv = meta.get_versioned(Member, m.id)
    plan = Plan("remove")
    plan.set(current, mv, login_subject=None)
    plan.create(Member(workspace_id=ws.id, kind="person", display_name="bob", login_subject="bob"))
    plan.event("member_removed", member_id=m.id)
    assert log.commit(ws.id, v, plan)
    assert meta.get(Member, m.id).login_subject == "alice"
    entry = meta.get(Event, pointer(meta, ws.id))
    recovering = WorkspaceLog(meta.reopen())
    assert recovering.head(ws.id) == after(v)
    assert meta.get(Member, m.id).login_subject is None
    before = [(r.id, meta.get_versioned(type(r), r.id)[1]) for cls in (Member, Event) for r in meta.find(cls)]
    recovering._apply(ws.id, entry)
    recovering._apply(ws.id, entry)
    assert recovering.head(ws.id) == after(v)
    again = [(r.id, meta.get_versioned(type(r), r.id)[1]) for cls in (Member, Event) for r in meta.find(cls)]
    assert before == again


def test_recover_partial_entry_and_late_apply_cannot_undo_newer_entry(meta):
    ws, m = setup(meta)
    log = WorkspaceLog(meta)
    cur, mv = meta.get_versioned(Member, m.id)
    plan = Plan("first")
    plan.set(cur, mv, display_name="first")
    created = plan.create(Member(workspace_id=ws.id, kind="person", display_name="bob", login_subject="bob"))
    v = log.head(ws.id)
    assert log.commit(ws.id, v, plan)
    first = meta.get(Event, pointer(meta, ws.id))
    meta.put_expecting(cur.model_copy(update={"display_name": "first"}), mv)
    next_log = WorkspaceLog(meta.reopen())
    assert next_log.head(ws.id) == after(v)
    newer = Plan("newer")
    for ident in (m.id, created.id):
        current, ver = meta.get_versioned(Member, ident)
        newer.set(current, ver, login_subject=None)
    assert next_log.commit(ws.id, after(v), newer)
    assert next_log.head(ws.id) == after(after(v))
    log._apply(ws.id, first)
    assert all(meta.get(Member, ident).login_subject is None for ident in (m.id, created.id))
    assert log.head(ws.id) == after(after(v))


@pytest.fixture(params=["fake", "sqlite"])
def env(request, tmp_path):
    m = FakeMetaStore() if request.param == "fake" else SQLiteStore(str(tmp_path / "meta.sqlite"))
    login = FakeLogin()
    owner = login._issue(Identity(subject="owner", kind="person", email="owner@example.com")).token
    alice = login._issue(Identity(subject="alice", kind="person", email="alice@example.com")).token
    a = Access(m, login, clock=lambda: 0)
    ws = a.ensure_home(owner)
    s1 = m.put(Station(workspace_id=ws, name="one")).id
    s2 = m.put(Station(workspace_id=ws, name="two")).id
    mid = a.add_member(owner, ws, email="alice@example.com", roles=[OPERATOR], station_ids=[s1])["member_id"]
    a.authorize(alice, ws, "workspace:read", fresh=True)
    return SimpleNamespace(m=m, l=login, a=a, owner=owner, alice=alice, ws=ws, mid=mid, s1=s1, s2=s2)


def test_recovery_and_exactly_once_advance(env):
    e = env
    log = WorkspaceLog(e.m)
    v = log.head(e.ws)
    m, mv = e.m.get_versioned(Member, e.mid)
    p = Plan("remove")
    p.set(m, mv, login_subject=None)
    p.event("member_removed", member_id=m.id)
    assert log.commit(e.ws, v, p)
    entry = e.m.get(Event, pointer(e.m, e.ws))
    # Committer dies before applying; another process opens the same store.
    recovered = WorkspaceLog(e.m.reopen())
    assert recovered.head(e.ws) == after(v)
    assert e.m.get(Member, e.mid).login_subject is None
    assert len(e.m.find(Event, type="member_removed")) == 1
    recovered._apply(e.ws, entry)
    log._apply(e.ws, entry)
    assert recovered.head(e.ws) == after(v)
    assert e.m.get_versioned(Member, e.mid)[1] == mv + 1
    assert len(e.m.find(Event, type="member_removed")) == 1


def test_competing_settle_advances_once(env, monkeypatch):
    e = env
    other = WorkspaceLog(e.m.reopen())
    v = e.a.log.head(e.ws)
    m, mv = e.m.get_versioned(Member, e.mid)
    p = Plan("remove")
    p.set(m, mv, login_subject=None)
    assert e.a.log.commit(e.ws, v, p)
    original = e.m.put_expecting
    ran = []

    def cas(record, version):
        if isinstance(record, Workspace) and not ran:
            ran.append(True)
            assert other.head(e.ws) == after(v)
        return original(record, version)

    monkeypatch.setattr(e.m, "put_expecting", cas)
    assert e.a.log.head(e.ws) == after(v)
    assert ran
    assert e.m.get_versioned(Member, e.mid)[1] == mv + 1


def test_local_generation_blocks_older_read_cache(env, monkeypatch):
    e = env
    reader = Access(e.m.reopen(), e.l, clock=lambda: 0)
    # A pre-removal settled result is delayed until after this same Access writes removal.
    orig = reader._read_person
    ran = []

    def read(*args, **kwargs):
        result = orig(*args, **kwargs)
        if args[0].subject == "alice" and not ran:
            ran.append(True)
            generation = reader._gen
            reader.remove_member(e.owner, e.ws, e.mid)
            assert reader._gen > generation
            assert reader._floor[e.ws] > result[3]
        return result

    monkeypatch.setattr(reader, "_read_person", read)
    reader.authorize(e.alice, e.ws, "workspace:read", fresh=True)
    assert ran
    with pytest.raises(NotFound):
        reader.authorize(e.alice, e.ws, "workspace:read")


def force_retry(e, monkeypatch):
    original = e.a.log.commit
    competitor = Access(e.m.reopen(), e.l)
    ran = []

    def commit(ws, version, plan):
        if not ran:
            ran.append(True)
            competitor.grant_role(e.owner, e.ws, e.mid, ENGINEER)
        return original(ws, version, plan)

    monkeypatch.setattr(e.a.log, "commit", commit)
    return ran


def test_retry_preserves_station_iterable(env, monkeypatch):
    e = env
    ran = force_retry(e, monkeypatch)
    e.a.assign_stations(e.owner, e.ws, e.mid, OPERATOR, iter([e.s2]))
    assert ran
    actual = e.a.authorize(e.alice, e.ws, "workspace:read", fresh=True).start_stations
    assert actual == {e.s2}


def test_retry_preserves_roles_iterable(env, monkeypatch):
    e = env
    ran = force_retry(e, monkeypatch)
    e.a.add_member(e.owner, e.ws, email="bob@example.com", roles=iter([OPERATOR]))
    assert ran


def test_stale_update_applier_cannot_restore_removed_member(env, monkeypatch):
    e = env
    v = e.a.log.head(e.ws)
    m, mv = e.m.get_versioned(Member, e.mid)
    p = Plan("rename")
    p.set(m, mv, display_name="rename")
    assert e.a.log.commit(e.ws, v, p)
    original = e.m.put_expecting
    ran = []
    other = Access(e.m.reopen(), e.l)

    def cas(record, version):
        if isinstance(record, Member) and not ran:
            ran.append(True)
            # Another process finishes the pending rename, then removes this member.
            other.remove_member(e.owner, e.ws, e.mid)
        return original(record, version)

    monkeypatch.setattr(e.m, "put_expecting", cas)
    assert e.a.log.head(e.ws) == after(after(v))
    assert ran
    assert e.m.get(Member, e.mid).login_subject is None


def test_start_refuses_removal_while_applying_entry(env, monkeypatch):
    e = env
    original = e.m.put
    ran = []
    other = Access(e.m.reopen(), e.l)
    from rplat.schema import StartToken

    def put(record):
        if isinstance(record, StartToken) and not ran:
            ran.append(True)
            other.remove_member(e.owner, e.ws, e.mid)
        return original(record)

    monkeypatch.setattr(e.m, "put", put)
    with pytest.raises(NotFound):
        e.a.issue_start_token(e.alice, e.ws, e.s1, method="station_button")
    assert ran
    assert e.m.get(Member, e.mid).login_subject is None


def test_second_access_cache_expires_and_fresh_start_refuses_removed_member(env):
    e = env
    now = [0]
    reader = Access(e.m.reopen(), e.l, clock=lambda: now[0])
    reader.authorize(e.alice, e.ws, "workspace:read")
    e.a.remove_member(e.owner, e.ws, e.mid)
    # ADR explicitly permits an existing different-process ordinary cache for 5 s.
    reader.authorize(e.alice, e.ws, "workspace:read")
    with pytest.raises(NotFound):
        reader.issue_start_token(e.alice, e.ws, e.s1, method="station_button")
    now[0] = 6
    with pytest.raises(NotFound):
        reader.authorize(e.alice, e.ws, "workspace:read")


def test_losing_removal_does_not_revoke_unremoved_agent(env, monkeypatch):
    from rplat.api.auth import ADMIN
    from rplat.slots import AuthError

    e = env
    e.a.grant_role(e.owner, e.ws, e.mid, ADMIN)
    agent = e.a.add_agent(e.owner, e.ws, display_name="worker", roles=[ENGINEER])
    victim = agent["member_id"]
    key = agent["key"]
    competitor = Access(e.m.reopen(), e.l)
    original = e.a.log.commit
    ran = []

    def commit(ws, version, plan):
        if not ran:
            ran.append(True)
            competitor.remove_member(e.owner, e.ws, e.mid)
        return original(ws, version, plan)

    monkeypatch.setattr(e.a.log, "commit", commit)
    with pytest.raises(NotFound):
        e.a.remove_member(e.alice, e.ws, victim)
    assert ran
    assert e.m.get(Member, victim).login_subject is not None
    try:
        e.l.verify(key)
        revoked = False
    except AuthError:
        revoked = True
    assert not revoked
