"""Meta conformance: every meta adapter (sqlite, postgres, fake) keeps the F06 store guarantees.

- A write-once record is never replaced: an equal put again is a no-op, a different one is refused.
- A put never changes a record's workspace_id or created_at.
- Both hold across two store instances on the same data, with no window between check and write.
- created_at is compared and ordered as a UTC instant.
"""
import contextlib
import threading
from datetime import datetime, timedelta, timezone

import pytest
from harness import slot_targets

from rplat.schema import Recipe, Station, StationSnapshot, Task, WriteOnce, new_id
from rplat.schema.examples import one_of_each

pytestmark = slot_targets("meta")

WS = new_id("ws")
EXAMPLES = one_of_each()
BY_CLS = {type(r): r for r in EXAMPLES}
NOON = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
PLUS_ONE = timezone(timedelta(hours=1))


# ---- basics ----


def test_every_record_kind_round_trips(adapter):
    for r in EXAMPLES:
        assert adapter.put(r) == r
    for r in EXAMPLES:
        assert adapter.get(type(r), r.id) == r


def test_missing_is_key_error(adapter):
    with pytest.raises(KeyError):
        adapter.get(Station, new_id("sta"))
    assert adapter.try_get(Station, new_id("sta")) is None
    assert adapter.try_get(Station, None) is None


def test_find_filters_and_update(adapter):
    site = new_id("site")
    a = adapter.put(Station(workspace_id=WS, name="a", site_id=site))
    adapter.put(Station(workspace_id=WS, name="b"))
    assert [s.id for s in adapter.find(Station, site_id=site)] == [a.id]
    assert {s.name for s in adapter.find(Station, workspace_id=WS)} >= {"a", "b"}
    adapter.update(Station, a.id, status="operating")
    assert [s.id for s in adapter.find(Station, status="operating")] == [a.id]
    assert len(adapter.all(Station)) >= 2


def test_stored_record_is_a_copy(adapter):
    st = Station(workspace_id=WS, name="bench")
    adapter.put(st)
    st.name = "changed after put"
    assert adapter.get(Station, st.id).name == "bench"


# ---- write-once ----


@pytest.mark.parametrize("cls", [c for c in BY_CLS if issubclass(c, WriteOnce)], ids=lambda c: c.__name__)
def test_a_write_once_record_is_never_replaced(adapter, cls):
    rec = BY_CLS[cls]
    adapter.put(rec)
    adapter.put(rec)  # the very same record again (a retried sync) changes nothing
    body = rec.model_dump()
    body["created_at"] = body["created_at"].replace(year=2000)  # same id, other content
    if cls is StationSnapshot:
        body["digest"] = None
    with pytest.raises(ValueError, match="write-once"):
        adapter.put(cls.model_validate(body))
    assert adapter.get(cls, rec.id) == rec


def test_an_equal_write_once_record_with_reordered_maps_is_a_no_op(adapter):
    d1 = Recipe(workspace_id=WS, key="act", name="a", rung="act", trainer="t", config={"a": 1, "b": 2})
    d2 = Recipe.model_validate(d1.model_dump() | {"config": {"b": 2, "a": 1}})
    assert d1 == d2 and d1.model_dump_json() != d2.model_dump_json()
    adapter.put(d1)
    adapter.put(d2)
    assert adapter.get(Recipe, d1.id) == d1


# ---- identity of mutable records ----


def test_mutable_records_are_replaced(adapter):
    st = Station(workspace_id=WS, name="bench")
    adapter.put(st)
    st.status = "operating"
    adapter.put(st)
    assert adapter.get(Station, st.id).status == "operating"


def test_a_put_cannot_move_a_record_or_change_created_at(adapter):
    st = Station(workspace_id=WS, name="bench")
    adapter.put(st)
    moved = Station.model_validate(st.model_dump() | {"workspace_id": new_id("ws")})
    with pytest.raises(ValueError, match="workspace_id or created_at"):
        adapter.put(moved)
    redated = Station.model_validate(st.model_dump() | {"created_at": st.created_at.replace(year=2000)})
    with pytest.raises(ValueError, match="workspace_id or created_at"):
        adapter.put(redated)
    assert adapter.get(Station, st.id) == st


def test_update_cannot_move_a_record_to_another_workspace(adapter):
    st = Station(workspace_id=WS, name="bench")
    adapter.put(st)
    with pytest.raises(TypeError):
        adapter.update(Station, st.id, workspace_id=new_id("ws"))
    assert adapter.get(Station, st.id).workspace_id == WS


# ---- created_at is an instant ----


def test_find_orders_by_instant_not_wall_text(adapter):
    site = new_id("site")
    early = Station(workspace_id=WS, name="early", site_id=site, created_at=NOON.replace(hour=13, tzinfo=PLUS_ONE))
    late = Station(workspace_id=WS, name="late", site_id=site, created_at=NOON.replace(minute=30))
    adapter.put(late)
    adapter.put(early)
    assert [x.name for x in adapter.find(Station, site_id=site)] == ["early", "late"]
    assert adapter.get(Station, early.id).created_at == NOON


def test_identity_guard_compares_instants(adapter):
    original = Station(workspace_id=WS, name="original", created_at=NOON)
    adapter.put(original)
    same_instant = Station.model_validate(original.model_dump() | {"name": "same", "created_at": NOON.astimezone(PLUS_ONE)})
    adapter.put(same_instant)  # 13:00+01:00 is the same instant: accepted
    other = Station.model_validate(original.model_dump() | {"name": "other", "created_at": NOON.replace(tzinfo=PLUS_ONE)})
    with pytest.raises(ValueError, match="workspace_id or created_at"):
        adapter.put(other)  # same wall time, an hour earlier: refused
    stored = adapter.get(Station, original.id)
    assert stored.name == "same" and stored.created_at == NOON


# ---- two store instances on the same data ----


@contextlib.contextmanager
def held_first_write(store, started: threading.Event, done: threading.Event):
    """Pause ``store`` at its first statement of a put until ``done``: another store writes in that window."""
    def hold(*_args):
        statement = _args[2] if len(_args) > 2 else "SELECT"
        if statement.lstrip().upper().startswith(("SELECT", "INSERT", "UPDATE")) and not started.is_set():
            started.set()
            assert done.wait(timeout=10)

    if hasattr(store, "engine"):  # SQL adapters: pause just before the statement reaches the database
        from sqlalchemy import event
        event.listen(store.engine, "before_cursor_execute", hold)
        try:
            yield
        finally:
            event.remove(store.engine, "before_cursor_execute", hold)
    elif hasattr(store, "_before_write"):  # the fake: pause before it takes its lock
        store._before_write = hold
        try:
            yield
        finally:
            store._before_write = None
    else:
        pytest.skip(f"meta:{store.ADAPTER_NAME} has no write hook; the concurrent stress test still covers it")


def race(store_a, store_b, first, second):
    """A starts putting ``first`` and is held; B puts ``second``; then A goes on. Returns A's ValueError or None."""
    started, done, errors = threading.Event(), threading.Event(), []

    def other():
        try:
            assert started.wait(timeout=10)
            store_b.put(second)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            done.set()

    with held_first_write(store_a, started, done):
        t = threading.Thread(target=other)
        t.start()
        try:
            store_a.put(first)
            result = None
        except ValueError as e:
            result = e
        t.join()
    assert not errors, errors
    return result


def test_a_concurrent_different_write_once_put_is_refused(adapter):
    original = Task(workspace_id=WS, key="pick", name="pick", success_criteria="original")
    replacement = Task.model_validate(original.model_dump() | {"success_criteria": "replacement"})
    refused = race(adapter, adapter.reopen(), replacement, original)
    assert isinstance(refused, ValueError) and "write-once" in str(refused)
    assert adapter.get(Task, original.id).success_criteria == "original"


def test_a_concurrent_equal_write_once_put_is_a_no_op(adapter):
    original = Task(workspace_id=WS, key="pick", name="pick", success_criteria="original")
    assert race(adapter, adapter.reopen(), original, Task.model_validate(original.model_dump())) is None
    assert adapter.get(Task, original.id) == original


def test_a_concurrent_put_cannot_move_a_mutable_record(adapter):
    original = Station(workspace_id=WS, name="original")
    moved = Station.model_validate(original.model_dump() | {"workspace_id": new_id("ws"), "name": "moved",
                                                            "created_at": original.created_at.replace(year=2000)})
    refused = race(adapter, adapter.reopen(), moved, original)
    assert isinstance(refused, ValueError) and "workspace_id or created_at" in str(refused)
    stored = adapter.get(Station, original.id)
    assert stored.workspace_id == WS and stored.created_at == original.created_at and stored.name == "original"


def test_a_concurrent_put_of_the_same_mutable_record_updates_it(adapter):
    original = Station(workspace_id=WS, name="original")
    renamed = Station.model_validate(original.model_dump() | {"name": "renamed", "status": "operating"})
    assert race(adapter, adapter.reopen(), renamed, original) is None
    stored = adapter.get(Station, original.id)
    assert stored.name == "renamed" and stored.workspace_id == WS


def test_a_concurrent_put_with_another_instant_is_refused(adapter):
    original = Station(workspace_id=WS, name="original", created_at=NOON)
    other = Station.model_validate(original.model_dump() | {"name": "other", "created_at": NOON.replace(tzinfo=PLUS_ONE)})
    refused = race(adapter, adapter.reopen(), other, original)
    assert isinstance(refused, ValueError)
    assert adapter.get(Station, original.id).name == "original"
    same = Station.model_validate(original.model_dump() | {"name": "same", "created_at": NOON.astimezone(PLUS_ONE)})
    original2 = Station.model_validate(original.model_dump() | {"id": new_id("sta")})
    same2 = Station.model_validate(same.model_dump() | {"id": original2.id})
    assert race(adapter, adapter.reopen(), same2, original2) is None
    assert adapter.get(Station, original2.id).name == "same"


def _stampede(stores, records):
    """Every store puts its record at once. Returns (winners, refused, other errors)."""
    barrier = threading.Barrier(len(stores))
    out = [None] * len(stores)

    def go(i):
        barrier.wait(timeout=10)
        try:
            stores[i].put(records[i])
            out[i] = "ok"
        except ValueError as e:
            out[i] = e
        except BaseException as e:  # noqa: BLE001
            out[i] = ("error", e)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(stores))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


@pytest.mark.parametrize("round_", range(3))
def test_stampede_of_different_write_once_puts_has_one_winner(adapter, round_):
    n = 6
    stores = [adapter] + [adapter.reopen() for _ in range(n - 1)]
    base = Task(workspace_id=WS, key="pick", name="pick", success_criteria="0")
    recs = [Task.model_validate(base.model_dump() | {"success_criteria": str(i)}) for i in range(n)]
    out = _stampede(stores, recs)
    assert not [o for o in out if isinstance(o, tuple)], out
    winners = [i for i, o in enumerate(out) if o == "ok"]
    assert len(winners) == 1, out
    assert all(isinstance(o, ValueError) and "write-once" in str(o) for i, o in enumerate(out) if i not in winners)
    assert adapter.get(Task, base.id) == recs[winners[0]]


@pytest.mark.parametrize("round_", range(3))
def test_stampede_cannot_move_a_mutable_record(adapter, round_):
    n = 6
    stores = [adapter] + [adapter.reopen() for _ in range(n - 1)]
    base = Station(workspace_id=WS, name="0")
    recs = [Station.model_validate(base.model_dump() | {"workspace_id": new_id("ws"), "name": str(i)})
            for i in range(n)]
    out = _stampede(stores, recs)
    assert not [o for o in out if isinstance(o, tuple)], out
    winners = [i for i, o in enumerate(out) if o == "ok"]
    assert len(winners) == 1, out
    assert adapter.get(Station, base.id).workspace_id == recs[winners[0]].workspace_id
