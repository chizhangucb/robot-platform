"""Review round 2: refused changes leave no trace, copies are checked, lineage reaches held-out episodes."""
import copy
import math
import pickle
from decimal import Decimal

import numpy as np
import pytest
from pydantic import ValidationError

from rplat.schema import (
    ActionChunk,
    CheckException,
    Checkpoint,
    Comparison,
    CostEntry,
    DatasetRevision,
    Episode,
    Event,
    Experiment,
    FeatureStatus,
    FrozenDict,
    HeldOutSet,
    InitialCondition,
    PolicyCall,
    Proof,
    Recipe,
    Rollout,
    Split,
    StartToken,
    Station,
    StationSnapshot,
    Takeover,
    Task,
    Workspace,
    WriteOnce,
    assert_disjoint,
    lineage_of,
    new_id,
)
from rplat.schema.examples import example_frame, one_of_each
from rplat.store.meta import SQLiteStore

WS = new_id("ws")
EXAMPLES = one_of_each()
BY_CLS = {type(r): r for r in EXAMPLES}
ALL = EXAMPLES + [example_frame(EXAMPLES[0].id)]


def fresh(cls):
    return cls.model_validate(BY_CLS[cls].model_dump())


# ---- 1. a refused assignment changes nothing ----


def cross_field_cases():
    a, b = new_id("sta"), new_id("sta")
    ses = new_id("ses")
    return [
        (Rollout(workspace_id=WS, checkpoint_id=new_id("ck"), station_ids=[a, b], stages=[[a], [b]]),
         "current_stage", 7),
        (Workspace(workspace_id=WS, name="w"), "name", ""),
        (Event(workspace_id=WS, type="x", session_id=ses, topic="/session/events", sequence=4), "sequence", 5),
        (Event(workspace_id=WS, type="x", session_id=ses, topic="/session/events", sequence=4), "topic", None),
        (StartToken(workspace_id=WS, station_id=a, member_id=new_id("mem"), method="button", issued_at_ns=10,
                    expires_at_ns=20), "expires_at_ns", 5),
        (FeatureStatus(workspace_id=WS, feature="x"), "hardware_proven", Proof(evidence="e", by=new_id("mem"))),
        (CheckException(workspace_id=WS, check="c", skipped_by=new_id("mem"), reason="r", station_id=a),
         "station_id", None),
        (Episode(workspace_id=WS, session_id=ses, station_id=a, index=0, start_time_ns=10, end_time_ns=20),
         "end_time_ns", 5),
        (Episode(workspace_id=WS, session_id=ses, station_id=a, index=0), "task_version", 2),
        (Takeover(workspace_id=WS, session_id=ses, arm="l", start_time_ns=10), "end_time_ns", 5),
        (fresh(PolicyCall), "response_time_ns", 0),
        (fresh(Comparison), "ci_diff", (0.5, -0.5)),
    ]


@pytest.mark.parametrize("rec,field,bad", cross_field_cases(), ids=lambda v: getattr(v, "KIND", None) or str(v))
def test_refused_cross_field_assignment_leaves_the_record_unchanged(rec, field, bad):
    before = rec.model_dump_json()
    with pytest.raises(ValidationError):
        setattr(rec, field, bad)
    assert rec.model_dump_json() == before
    s = SQLiteStore()
    s.put(rec)
    assert s.get(type(rec), rec.id) == rec


def test_episode_cannot_be_derived_from_itself_by_assignment():
    ep = Episode(workspace_id=WS, session_id=new_id("ses"), station_id=new_id("sta"), index=0)
    with pytest.raises(ValidationError):
        ep.derived_from = ep.id
    assert ep.derived_from is None


@pytest.mark.parametrize("cls", [c for c in BY_CLS if not issubclass(c, WriteOnce)], ids=lambda c: c.__name__)
def test_every_field_survives_a_refused_assignment(cls):
    """Throw bad values at every field; whatever is refused must leave the record as it was and loadable."""
    rec = fresh(cls)
    for field in cls.model_fields:
        for bad in (None, "", -1, "x", float("nan"), ()):
            before = rec.model_dump_json()
            try:
                setattr(rec, field, bad)
            except (ValidationError, TypeError):
                assert rec.model_dump_json() == before, field
    assert cls.model_validate_json(rec.model_dump_json()) == rec


# ---- 2. pickle and copies ----


@pytest.mark.parametrize("rec", ALL, ids=lambda r: type(r).__name__)
def test_pickle_and_copies_round_trip(rec):
    for back in (pickle.loads(pickle.dumps(rec)), copy.deepcopy(rec), copy.copy(rec), rec.model_copy(deep=True)):
        assert back == rec
        assert type(rec).model_validate_json(back.model_dump_json()) == rec


def test_frozen_dict_is_read_only_and_picklable():
    d = FrozenDict({"a": (1, FrozenDict({"b": 2}))})
    with pytest.raises(TypeError):
        d["c"] = 1
    with pytest.raises(AttributeError):
        d.x = 1
    assert pickle.loads(pickle.dumps(d)) == d == {"a": (1, {"b": 2})}
    assert copy.deepcopy(d) is d


# ---- 3. copies and nested instances are validated ----


def test_model_copy_of_a_part_is_validated_and_frozen():
    e, f = new_id("ep"), new_id("ep")
    copied = Split(name="train", role="train", episode_ids=[f]).model_copy(update={"episode_ids": [f]})
    assert isinstance(copied.episode_ids, tuple)
    with pytest.raises(AttributeError):
        copied.episode_ids.append(e)
    with pytest.raises(ValidationError):
        ActionChunk(names=["a/j"], horizon=1, dt=0.1, data=[0.0]).model_copy(update={"data": (math.nan,)})
    ck = BY_CLS[Checkpoint]
    with pytest.raises(ValidationError):
        ck.execution.model_copy(update={"action_spec_sha256": "0" * 64})


def test_a_bypassed_nested_instance_is_checked_by_its_holder():
    chunk = ActionChunk(names=["a/j"], horizon=1, dt=0.1, data=[0.0])
    object.__setattr__(chunk, "data", (math.nan,))
    with pytest.raises(ValidationError):
        ActionChunk.model_validate(chunk)
    ck = BY_CLS[Checkpoint]
    bad = ck.execution.model_construct(**(ck.execution.model_dump() | {"steps_per_call": 999}))
    body = ck.model_dump()
    body["execution"] = bad
    with pytest.raises(ValidationError, match="steps_per_call"):
        Checkpoint.model_validate(body)
    snap = BY_CLS[StationSnapshot]
    part = snap.devices[0].model_construct(**(snap.devices[0].model_dump() | {"command_space": None}))
    with pytest.raises(ValidationError, match="command_space"):
        StationSnapshot(workspace_id=WS, station_id=snap.station_id, version=1, devices=[part])


# ---- 4. lineage reaches held-out episodes ----


def _ep(**kw):
    return Episode(**({"workspace_id": WS, "session_id": new_id("ses"), "station_id": new_id("sta"), "index": 0}
                      | kw))


def _setup():
    task = new_id("task")
    held = _ep()
    ho = HeldOutSet(workspace_id=WS, name="ho", task_id=task, episode_ids=[held.id], locked_by=new_id("mem"))
    return task, held, ho


def test_a_derived_copy_of_a_held_out_episode_cannot_train():
    task, held, ho = _setup()
    copy1 = held.derive()
    copy2 = copy1.derive()
    clean = _ep()
    eps = [held, copy1, copy2, clean]
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=task, episode_ids=[copy2.id, clean.id],
                         splits=[{"name": "train", "role": "train", "episode_ids": [copy2.id, clean.id]}])
    with pytest.raises(ValueError, match=f"shares origin {held.id} with held-out {held.id}"):
        assert_disjoint(rev, ho, lineage_of(eps))


def test_a_derived_copy_in_an_eval_split_passes():
    task, held, ho = _setup()
    c = held.derive()
    clean = _ep()
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=task, episode_ids=[c.id, clean.id],
                         splits=[{"name": "train", "role": "train", "episode_ids": [clean.id]},
                                 {"name": "score", "role": "eval", "episode_ids": [c.id]}])
    assert_disjoint(rev, ho, lineage_of([held, c, clean]))


def _family():
    """A captured, D1 and D2 trimmed from A, DD trimmed from D1, and an unrelated episode."""
    a = _ep()
    d1, d2 = a.derive(), a.derive()
    dd = d1.derive()
    other = _ep()
    return a, d1, d2, dd, other, lineage_of([a, d1, d2, dd, other])


def _train(*eps):
    ids = [e.id for e in eps]
    return DatasetRevision(workspace_id=WS, name="r", task_id=new_id("task"), episode_ids=ids,
                           splits=[{"name": "train", "role": "train", "episode_ids": ids}])


def _hold(*eps):
    return HeldOutSet(workspace_id=WS, name="ho", task_id=new_id("task"), episode_ids=[e.id for e in eps],
                      locked_by=new_id("mem"))


@pytest.mark.parametrize("held,train", [
    ("a", "d1"), ("a", "dd"),  # descendant of held-out
    ("d1", "a"), ("dd", "a"), ("dd", "d1"),  # ancestor of held-out
    ("d1", "d2"), ("dd", "d2"), ("d2", "dd"),  # sibling or cousin: same capture, other trim
])
def test_anything_sharing_an_origin_with_a_held_out_episode_cannot_train(held, train):
    a, d1, d2, dd, other, lin = _family()
    eps = {"a": a, "d1": d1, "d2": d2, "dd": dd}
    with pytest.raises(ValueError, match="shares origin"):
        assert_disjoint(_train(eps[train], other), _hold(eps[held]), lin)


def test_unrelated_episodes_pass():
    a, d1, d2, dd, other, lin = _family()
    assert_disjoint(_train(other), _hold(d1, dd), lin)


def test_held_out_episodes_need_lineage_too():
    a, d1, d2, dd, other, lin = _family()
    with pytest.raises(ValueError, match="no lineage"):
        assert_disjoint(_train(other), _hold(d1), {other.id: None})
    with pytest.raises(TypeError, match="mapping"):
        assert_disjoint(_train(other), _hold(d1), lin.get)


@pytest.mark.parametrize("missing", ["train", "held", "ancestor"])
def test_a_lineage_mapping_missing_one_episode_is_refused(missing):
    from collections import defaultdict
    a, d1, d2, dd, other, lin = _family()
    gone = {"train": other.id, "held": dd.id, "ancestor": a.id}[missing]
    partial = {k: v for k, v in lin.items() if k != gone}
    with pytest.raises(ValueError, match=f"no lineage for episode {gone}"):
        assert_disjoint(_train(other), _hold(dd), partial)
    with pytest.raises(ValueError, match=f"no lineage for episode {gone}"):
        assert_disjoint(_train(other), _hold(dd), defaultdict(lambda: None, partial))
    assert_disjoint(_train(other), _hold(dd), lin)


def test_a_lineage_value_must_be_an_id_or_none():
    a, d1, d2, dd, other, lin = _family()
    with pytest.raises(ValueError, match="episode id or None"):
        assert_disjoint(_train(other), _hold(d1), lin | {other.id: 0})


def test_a_long_shared_chain_is_walked_once():
    import time
    chain = [new_id("ep") for _ in range(50_000)]
    lin = {chain[i]: chain[i - 1] for i in range(1, len(chain))} | {chain[0]: None}
    lone = new_id("ep")
    lin[lone] = None
    tail = chain[-2000:]
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=new_id("task"), episode_ids=tail)
    ho = HeldOutSet(workspace_id=WS, name="ho", task_id=new_id("task"), episode_ids=[lone], locked_by=new_id("mem"))
    t0 = time.perf_counter()
    assert_disjoint(rev, ho, lin)
    assert time.perf_counter() - t0 < 1.0


def test_unknown_lineage_is_refused_not_assumed_clean():
    task, held, ho = _setup()
    stranger = new_id("ep")
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=task, episode_ids=[stranger])
    with pytest.raises(ValueError, match="no lineage"):
        assert_disjoint(rev, ho, {})


@pytest.mark.parametrize("shape", ["self", "pair", "tail"])
def test_a_lineage_cycle_is_refused_even_when_nothing_is_held_out(shape):
    task = new_id("task")
    a, b, c = new_id("ep"), new_id("ep"), new_id("ep")
    lin = {"self": {a: a}, "pair": {a: b, b: a}, "tail": {a: b, b: c, c: b}}[shape]
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=task, episode_ids=[a])
    ho = HeldOutSet(workspace_id=WS, name="ho", task_id=task, episode_ids=[], locked_by=new_id("mem"))
    with pytest.raises(ValueError, match="cycle"):
        assert_disjoint(rev, ho, lin)


# ---- 5. versions cannot replace themselves ----


def test_a_version_cannot_name_itself_as_previous():
    tid, rid = new_id("task"), new_id("rcp")
    with pytest.raises(ValidationError, match="replace itself"):
        Task(workspace_id=WS, id=tid, key="pick", name="p", version=2, previous_id=tid, success_criteria="x")
    with pytest.raises(ValidationError, match="replace itself"):
        Recipe(workspace_id=WS, id=rid, key="act", name="a", rung="act", trainer="t", version=2, previous_id=rid)


# ---- 6. id and workspace never change ----


@pytest.mark.parametrize("cls", list(BY_CLS), ids=lambda c: c.__name__)
def test_id_and_workspace_cannot_change_or_be_deleted(cls):
    rec = fresh(cls)
    before = rec.model_dump_json()
    with pytest.raises(ValidationError):
        rec.workspace_id = new_id("ws")
    with pytest.raises(ValidationError):
        rec.id = new_id(cls.PREFIX)
    for field in ("workspace_id", "id", "created_at"):
        with pytest.raises((AttributeError, TypeError)):
            delattr(rec, field)
    if not issubclass(cls, WriteOnce):
        with pytest.raises(TypeError, match="cannot change"):
            rec.model_copy(update={"workspace_id": new_id("ws")})
    assert rec.model_dump_json() == before


def test_store_update_cannot_move_a_record_to_another_workspace():
    s = SQLiteStore()
    st = Station(workspace_id=WS, name="bench")
    s.put(st)
    with pytest.raises(TypeError):
        s.update(Station, st.id, workspace_id=new_id("ws"))
    assert s.get(Station, st.id).workspace_id == WS


def test_frame_workspace_cannot_be_deleted():
    f = example_frame()
    with pytest.raises((AttributeError, TypeError)):
        del f.workspace_id


# ---- 7. the store never replaces a write-once record ----


@pytest.mark.parametrize("cls", [c for c in BY_CLS if issubclass(c, WriteOnce)], ids=lambda c: c.__name__)
def test_store_refuses_a_second_put_of_a_write_once_id(cls):
    s = SQLiteStore()
    rec = BY_CLS[cls]
    s.put(rec)
    s.put(rec)  # the very same record again (a retried sync) changes nothing
    body = rec.model_dump()
    body["created_at"] = body["created_at"].replace(year=2000)  # same id, other content
    if cls is StationSnapshot:
        body["digest"] = None
    other = cls.model_validate(body)
    with pytest.raises(ValueError, match="write-once"):
        s.put(other)
    assert s.get(cls, rec.id) == rec


def test_store_still_replaces_mutable_records():
    s = SQLiteStore()
    st = Station(workspace_id=WS, name="bench")
    s.put(st)
    st.status = "operating"
    s.put(st)
    assert s.get(Station, st.id).status == "operating"


# ---- follow-ups ----


@pytest.mark.parametrize("bad", [{1, 2}, frozenset({1}), b"ab", bytearray(b"ab"), Decimal("NaN"), Decimal("1.5"),
                                 object(), {1: "int key"}])
def test_free_form_maps_hold_json_values_only(bad):
    with pytest.raises(ValidationError):
        Event(workspace_id=WS, type="x", data={"v": bad})
    with pytest.raises(ValidationError):
        Event(workspace_id=WS, type="x", data={"nested": [{"v": bad}]})


def test_numpy_scalars_become_plain_values_and_nan_is_refused():
    ev = Event(workspace_id=WS, type="x", data={"f": np.float32(1.5), "i": np.int64(3), "b": np.bool_(True)})
    assert ev.data == {"f": 1.5, "i": 3, "b": True}
    assert type(ev.data["i"]) is int
    assert Event.model_validate_json(ev.model_dump_json()) == ev
    s = SQLiteStore()
    s.put(ev)
    assert s.get(Event, ev.id) == ev
    with pytest.raises(ValidationError):
        Event(workspace_id=WS, type="x", data={"v": np.float32("nan")})


@pytest.mark.parametrize("bad", [Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-1")])
def test_money_refuses_nan_infinity_and_negative(bad):
    with pytest.raises(ValidationError):
        fresh(CostEntry).model_copy(update={"amount": bad})
    with pytest.raises(ValidationError):
        fresh(Experiment).model_copy(update={"budget_usd": bad})


def test_initial_condition_poses_are_finite():
    with pytest.raises(ValidationError):
        InitialCondition(objects={"cup": [0.0, math.inf, 0.0]})


def test_rollout_plan_is_fixed_once_made():
    a, b = new_id("sta"), new_id("sta")
    ro = Rollout(workspace_id=WS, checkpoint_id=new_id("ck"), station_ids=[a, b], stages=[[a], [b]])
    ro.current_stage = 1
    for field, value in (("stages", ((b,), (a,))), ("station_ids", (a, b)), ("checkpoint_id", new_id("ck"))):
        with pytest.raises(ValidationError):
            setattr(ro, field, value)
    assert ro.canary == a and ro.current_stage == 1


# ---- review round 3: FrozenDict and the store ----


def test_frozen_dict_never_hands_out_its_backing_dict():
    rec = Recipe(workspace_id=WS, key="pick", name="pick", rung="bc", trainer="local",
                 config={"max_force": 1, "nested": {"x": [1, 2]}})
    deep = copy.deepcopy(rec)
    rec.config.__reduce__()[1][0]["max_force"] = 999
    assert rec.config["max_force"] == 1 and deep.config["max_force"] == 1
    with pytest.raises(TypeError):
        rec.config.__init__({"max_force": 777})
    assert rec.config["max_force"] == 1
    with pytest.raises(TypeError):
        rec.config._items[0] = ("max_force", 5)
    snap = StationSnapshot(workspace_id=WS, station_id=new_id("sta"), version=1,
                           devices=fresh(StationSnapshot).devices, safety_profile={"max_force": 1})
    snap.safety_profile.__reduce__()[1][0]["max_force"] = 999
    assert snap.digest == snap.content_digest()
    StationSnapshot.model_validate(snap)


def test_put_cannot_move_a_mutable_record_or_change_created_at():
    s = SQLiteStore()
    st = Station(workspace_id=WS, name="bench")
    s.put(st)
    moved = Station.model_validate(st.model_dump() | {"workspace_id": new_id("ws")})
    with pytest.raises(ValueError, match="workspace_id or created_at"):
        s.put(moved)
    redated = Station.model_validate(st.model_dump() | {"created_at": st.created_at.replace(year=2000)})
    with pytest.raises(ValueError, match="workspace_id or created_at"):
        s.put(redated)
    assert s.get(Station, st.id) == st


def test_an_equal_write_once_record_with_reordered_maps_is_a_no_op():
    s = SQLiteStore()
    d1 = Recipe(workspace_id=WS, key="act", name="a", rung="act", trainer="t", config={"a": 1, "b": 2})
    d2 = Recipe.model_validate(d1.model_dump() | {"config": {"b": 2, "a": 1}})
    assert d1 == d2 and d1.model_dump_json() != d2.model_dump_json()
    s.put(d1)
    s.put(d2)
    assert s.get(Recipe, d1.id) == d1


def _race(tmp_path, first, second):
    """Writer A reads (finds nothing) and waits; writer B inserts; then A writes. As Codex's round 3 probe."""
    import threading

    from sqlalchemy import event
    path = str(tmp_path / "records.sqlite")
    a, b = SQLiteStore(path), SQLiteStore(path)
    started, done, errors = threading.Event(), threading.Event(), []

    @event.listens_for(a.engine, "before_cursor_execute")
    def hold(conn, cursor, statement, *args):
        if statement.lstrip().startswith(("SELECT", "INSERT")) and not started.is_set():
            started.set()
            assert done.wait(timeout=5)

    def other():
        try:
            assert started.wait(timeout=5)
            b.put(second)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            done.set()

    t = threading.Thread(target=other)
    t.start()
    try:
        a.put(first)
        result = None
    except ValueError as e:
        result = e
    t.join()
    assert not errors, errors
    return a, result


def test_a_concurrent_different_write_once_put_is_refused(tmp_path):
    original = Task(workspace_id=WS, key="pick", name="pick", success_criteria="original")
    replacement = Task.model_validate(original.model_dump() | {"success_criteria": "replacement"})
    store, refused = _race(tmp_path, replacement, original)
    assert isinstance(refused, ValueError) and "write-once" in str(refused)
    assert store.get(Task, original.id).success_criteria == "original"


def test_a_concurrent_equal_write_once_put_is_a_no_op(tmp_path):
    original = Task(workspace_id=WS, key="pick", name="pick", success_criteria="original")
    store, refused = _race(tmp_path, original, Task.model_validate(original.model_dump()))
    assert refused is None
    assert store.get(Task, original.id) == original


# ---- review round 4: FrozenDict operators and deletion, mutable put race ----


class _Grabber:
    """An operand that tries to mutate whatever the FrozenDict hands to its reflected methods (Codex round 4)."""

    def __eq__(self, other):
        if isinstance(other, dict):
            other["max_force"] = 999
        return False

    __ne__ = __eq__

    def __ror__(self, other):
        if isinstance(other, dict):
            other["max_force"] = 888
        return other

    def __or__(self, other):
        return self.__ror__(other)


def _recipe():
    return Recipe(workspace_id=WS, key="pick", name="pick", rung="bc", trainer="local", config={"max_force": 1})


def test_frozen_dict_operators_never_hand_out_mutable_state():
    r = _recipe()
    deep = copy.deepcopy(r)
    cfg = r.config
    for attempt in (lambda: cfg == _Grabber(), lambda: cfg != _Grabber(), lambda: cfg | _Grabber(),
                    lambda: _Grabber() | cfg, lambda: cfg._items == _Grabber(), lambda: cfg._items | _Grabber()):
        try:
            attempt()
        except TypeError:
            pass
    assert r.config["max_force"] == deep.config["max_force"] == 1
    snap = StationSnapshot(workspace_id=WS, station_id=new_id("sta"), version=1,
                           devices=fresh(StationSnapshot).devices, safety_profile={"max_force": 1})
    merged = snap.safety_profile | {"max_force": 2}
    assert isinstance(merged, FrozenDict) and merged["max_force"] == 2
    left = {"max_force": 3} | snap.safety_profile
    left["max_force"] = 777
    assert snap.safety_profile["max_force"] == 1 and snap.digest == snap.content_digest()
    with pytest.raises(TypeError):
        cfg |= {"max_force": 5}
    assert r.config["max_force"] == 1


def test_frozen_dict_slot_cannot_be_deleted_or_reinitialised():
    r = _recipe()
    deep = copy.deepcopy(r)
    with pytest.raises(AttributeError):
        del r.config._items
    with pytest.raises(TypeError):
        r.config.__init__({"max_force": 999})
    with pytest.raises(AttributeError):
        r.config.__dict__  # noqa: B018
    with pytest.raises(AttributeError):
        r.config.extra = 1
    assert r.config["max_force"] == deep.config["max_force"] == 1


def test_frozen_dict_behaves_as_a_mapping():
    d = FrozenDict({"a": 1, "b": (2, 3)})
    assert d == {"b": (2, 3), "a": 1} and d != {"a": 1} and d != [("a", 1)]
    assert list(d) == ["a", "b"] and len(d) == 2 and "a" in d and "z" not in d
    assert d["b"] == (2, 3) and d.get("z") is None
    with pytest.raises(KeyError):
        d["z"]  # noqa: B018
    assert dict(d) == {"a": 1, "b": (2, 3)}


def _mutable_race(tmp_path, first, second):
    """Writer A is held at its first write while writer B stores ``second`` from another store; then A goes on.

    The old check-then-merge put had read "absent" by then, so it overwrote B's row with A's identity.
    """
    import threading

    from sqlalchemy import event
    path = str(tmp_path / "records.sqlite")
    a, b = SQLiteStore(path), SQLiteStore(path)
    started, done, errors = threading.Event(), threading.Event(), []

    @event.listens_for(a.engine, "before_cursor_execute")
    def hold(conn, cursor, statement, *args):
        if statement.lstrip().startswith(("INSERT", "UPDATE")) and not started.is_set():
            started.set()
            assert done.wait(timeout=5)

    def other():
        try:
            assert started.wait(timeout=5)
            b.put(second)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            done.set()

    t = threading.Thread(target=other)
    t.start()
    try:
        a.put(first)
        result = None
    except ValueError as e:
        result = e
    t.join()
    assert not errors, errors
    return a, result


def test_a_concurrent_put_cannot_move_a_mutable_record(tmp_path):
    original = Station(workspace_id=WS, name="original")
    moved = Station.model_validate(original.model_dump() | {"workspace_id": new_id("ws"), "name": "moved",
                                                            "created_at": original.created_at.replace(year=2000)})
    store, refused = _mutable_race(tmp_path, moved, original)
    assert isinstance(refused, ValueError) and "workspace_id or created_at" in str(refused)
    stored = store.get(Station, original.id)
    assert stored.workspace_id == WS and stored.created_at == original.created_at and stored.name == "original"


def test_a_concurrent_put_of_the_same_mutable_record_updates_it(tmp_path):
    original = Station(workspace_id=WS, name="original")
    renamed = Station.model_validate(original.model_dump() | {"name": "renamed", "status": "operating"})
    store, refused = _mutable_race(tmp_path, renamed, original)
    assert refused is None
    stored = store.get(Station, original.id)
    assert stored.name == "renamed" and stored.workspace_id == WS


def test_store_keeps_the_workspace_as_a_column():
    s = SQLiteStore()
    st = Station(workspace_id=WS, name="bench")
    s.put(st)
    from rplat.store.meta import Row
    with s.Session() as sess:
        assert sess.get(Row, ("station", st.id)).workspace_id == WS


# ---- review round 5: datetimes are instants (aware, UTC), and the store compares instants ----

from datetime import datetime, timedelta, timezone  # noqa: E402

from rplat.store.meta import UtcDateTime  # noqa: E402

_NOON = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
_PLUS_ONE = timezone(timedelta(hours=1))


@pytest.mark.parametrize("record", one_of_each(), ids=lambda r: type(r).__name__)
def test_created_at_refuses_naive_and_is_kept_in_utc(record):
    body = record.model_dump()
    with pytest.raises(ValidationError):
        type(record).model_validate(body | {"created_at": _NOON.replace(tzinfo=None)})
    with pytest.raises(ValidationError):
        type(record).model_validate_json(record.model_dump_json().replace(
            record.created_at.isoformat().replace("+00:00", "Z"), "2026-01-01T12:00:00"))
    moved = type(record).model_validate(body | {"created_at": _NOON.astimezone(_PLUS_ONE)})
    assert moved.created_at == _NOON and moved.created_at.utcoffset() == timedelta(0)
    assert moved.created_at.tzinfo is timezone.utc
    again = type(record).model_validate_json(moved.model_dump_json())
    assert again.created_at == _NOON and again.created_at.tzinfo is timezone.utc


def test_proof_time_refuses_naive_and_is_kept_in_utc():
    by = new_id("mem")
    with pytest.raises(ValidationError):
        Proof(evidence="ci", by=by, at=_NOON.replace(tzinfo=None))
    p = Proof(evidence="ci", by=by, at=_NOON.astimezone(_PLUS_ONE))
    assert p.at == _NOON and p.at.tzinfo is timezone.utc


def _station_at(original, when):
    return Station.model_validate(original.model_dump() | {"name": "changed", "created_at": when})


@pytest.mark.parametrize("raced", [False, True], ids=["sequential", "race"])
def test_store_identity_guard_compares_instants(tmp_path, raced):
    original = Station(workspace_id=WS, name="original", created_at=_NOON)
    other_instant = _station_at(original, _NOON.replace(tzinfo=_PLUS_ONE))  # same wall time, an hour earlier
    same_instant = _station_at(original, _NOON.astimezone(_PLUS_ONE))  # 13:00+01:00
    assert other_instant.created_at != _NOON and same_instant.created_at == _NOON
    for changed, refused in ((other_instant, True), (same_instant, False)):
        if raced:
            (tmp_path / str(refused)).mkdir()
            store, error = _mutable_race(tmp_path / str(refused), changed, original)
        else:
            store = SQLiteStore(str(tmp_path / f"seq{refused}.sqlite"))
            store.put(original)
            try:
                store.put(changed)
                error = None
            except ValueError as e:
                error = e
        stored = store.get(Station, original.id)
        assert (error is not None) == refused, error
        assert stored.created_at == _NOON and stored.workspace_id == WS
        assert stored.name == ("original" if refused else "changed")


def test_store_column_holds_one_utc_form_and_refuses_naive():
    from sqlalchemy.dialects import postgresql, sqlite

    col = UtcDateTime()
    for dialect in (sqlite.dialect(), postgresql.dialect()):
        with pytest.raises(ValueError):
            col.process_bind_param(_NOON.replace(tzinfo=None), dialect)
        assert col.process_bind_param(_NOON.astimezone(_PLUS_ONE), dialect) == col.process_bind_param(_NOON, dialect)
    s = SQLiteStore()
    early = Station(workspace_id=WS, name="early", created_at=_NOON.replace(hour=13, tzinfo=_PLUS_ONE))  # 12:00Z
    late = Station(workspace_id=WS, name="late", created_at=_NOON.replace(hour=12, minute=30))  # 12:30Z
    s.put(late)
    s.put(early)
    assert [x.name for x in s.find(Station)] == ["early", "late"]  # ordered by instant, not by wall text
    assert s.get(Station, early.id).created_at == _NOON
