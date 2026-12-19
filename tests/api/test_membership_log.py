"""The membership log's commit point is a compare-and-set on the Workspace record (ADR 0013), on both stores."""

import json
from datetime import datetime, timezone

import pytest

from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.api.auth import OPERATOR, Access, NotFound
from rplat.api.membership_log import LOG_TYPE, Plan, WorkspaceLog, after
from rplat.schema import Event, Member, Station, Workspace
from rplat.schema.ids import new_id
from rplat.slots import Identity


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    return FakeMetaStore() if request.param == "fake" else SQLiteStore(str(tmp_path / "meta.sqlite"))


def _setup(meta):
    ws = meta.put(Workspace(workspace_id=new_id("ws"), name="test"))
    m = meta.put(Member(workspace_id=ws.id, kind="person", display_name="alice", login_subject="alice"))
    return ws, m


def _removal(meta, m):
    cur, ver = meta.get_versioned(Member, m.id)
    plan = Plan("remove")
    plan.set(cur, ver, login_subject=None)
    return plan


def test_two_committers_that_both_read_the_version_one_wins(meta, monkeypatch):
    """Both read v with no entry pending, both write their plan (stamped with the same created_at), then race the
    pointer: exactly one compare-and-set lands. The loser's entry is never applied."""
    ws, m = _setup(meta)
    other = meta.reopen()
    a, b = WorkspaceLog(meta), WorkspaceLog(other)
    v = a.head(ws.id)
    stamp = datetime(2026, 12, 14, tzinfo=timezone.utc)
    for store in (meta, other):
        put = store.put

        def stamped(record, put=put):
            if isinstance(record, Event) and record.type == LOG_TYPE:
                record = Event.model_validate({**record.model_dump(), "created_at": stamp})
            return put(record)

        monkeypatch.setattr(store, "put", stamped)
    removal, unrelated = _removal(meta, m), Plan("unrelated")
    unrelated.event("unrelated")
    results = {}
    set_pointer = meta.put_expecting

    def race(record, version):  # a's plan is written; b commits whole before a's compare-and-set
        if isinstance(record, Workspace) and "b" not in results:
            results["b"] = b.commit(ws.id, v, unrelated)
        return set_pointer(record, version)

    monkeypatch.setattr(meta, "put_expecting", race)
    results["a"] = a.commit(ws.id, v, removal)
    assert results == {"a": False, "b": True}
    monkeypatch.setattr(meta, "put_expecting", set_pointer)
    assert a.head(ws.id) == after(v)
    assert meta.get(Member, m.id).login_subject == "alice"  # the removal lost and was never applied
    entries = {e.data["op"]: e.data for e in meta.find(Event, type=LOG_TYPE)}
    assert entries["remove"].get("lost") and "applied" not in entries["remove"]
    assert entries["unrelated"].get("applied") == v + 1 and not entries["unrelated"].get("lost")


def test_a_winner_that_dies_before_applying_is_settled_by_the_next_caller(meta):
    ws, m = _setup(meta)
    log = WorkspaceLog(meta)
    v = log.head(ws.id)
    assert log.commit(ws.id, v, _removal(meta, m))
    # the winner dies here: pointer set, nothing applied
    w, ver = meta.get_versioned(Workspace, ws.id)
    assert w.membership_entry is not None and ver == v + 1
    assert meta.get(Member, m.id).login_subject == "alice"
    later = WorkspaceLog(meta.reopen())
    assert not later.settled(ws.id, ver)
    assert later.head(ws.id) == after(v)
    assert meta.get(Workspace, ws.id).membership_entry is None
    assert meta.get(Member, m.id).login_subject is None
    assert not later.commit(ws.id, v, Plan("stale"))  # the version it read is gone


def test_a_removal_whose_process_dies_after_commit_holds_for_the_next_reader(tmp_path, monkeypatch):
    meta, login = SQLiteStore(str(tmp_path / "meta.sqlite")), FakeLogin()
    owner = login._issue(Identity(subject="owner", kind="person", email="owner@example.com")).token
    alice = login._issue(Identity(subject="alice", kind="person", email="alice@example.com")).token
    a = Access(meta, login)
    ws = a.ensure_home(owner)
    s1 = meta.put(Station(workspace_id=ws, name="one")).id
    mid = a.add_member(owner, ws, email="alice@example.com", roles=[OPERATOR], station_ids=[s1])["member_id"]
    a.authorize(alice, ws, "workspace:read", fresh=True)

    class Died(BaseException):
        pass

    def die(*_):
        raise Died

    monkeypatch.setattr(a, "_committed", die)
    with pytest.raises(Died):
        a.remove_member(owner, ws, mid)
    assert meta.get(Workspace, ws).membership_entry is not None  # committed, not applied
    reader = Access(meta.reopen(), login)
    with pytest.raises(NotFound):
        reader.authorize(alice, ws, "workspace:read", fresh=True)
    with pytest.raises(NotFound):
        reader.issue_start_token(alice, ws, s1, method="station_button")
    assert meta.get(Workspace, ws).membership_entry is None


def _as_v3(meta, ws_id):
    """Rewrite the stored Workspace body without the field, as a schema version 3 row was written."""
    if isinstance(meta, FakeMetaStore):
        key = ("workspace", ws_id)
        body, created, seq = meta._db.rows[key]
        old = json.loads(body)
        old.pop("membership_entry")
        meta._db.rows[key] = (json.dumps(old), created, seq)
        return old
    from sqlalchemy import update

    from rplat.adapters.meta._sql import Row

    with meta.engine.begin() as c:
        old = json.loads(c.execute(Row.__table__.select().where(Row.kind == "workspace", Row.id == ws_id)).first().body)
        old.pop("membership_entry")
        c.execute(update(Row).where(Row.kind == "workspace", Row.id == ws_id).values(body=json.dumps(old)))
    return old


def test_a_version_3_workspace_row_reads_as_none_and_works(meta):
    ws, m = _setup(meta)
    stored = _as_v3(meta, ws.id)
    assert "membership_entry" not in stored
    got = meta.get(Workspace, ws.id)
    assert got.membership_entry is None and got.name == "test"
    log = WorkspaceLog(meta)
    v = log.head(ws.id)
    assert log.commit(ws.id, v, _removal(meta, m))
    assert log.head(ws.id) == after(v)
    assert meta.get(Member, m.id).login_subject is None
