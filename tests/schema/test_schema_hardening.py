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
    with pytest.raises(ValueError, match=f"derived from held-out {held.id}"):
        assert_disjoint(rev, ho, lineage_of(eps))
    with pytest.raises(ValueError, match="derived from held-out"):
        assert_disjoint(rev, ho, lambda i: lineage_of(eps)[i])


def test_a_derived_copy_in_an_eval_split_passes():
    task, held, ho = _setup()
    c = held.derive()
    clean = _ep()
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=task, episode_ids=[c.id, clean.id],
                         splits=[{"name": "train", "role": "train", "episode_ids": [clean.id]},
                                 {"name": "score", "role": "eval", "episode_ids": [c.id]}])
    assert_disjoint(rev, ho, lineage_of([held, c, clean]))


def test_unknown_lineage_is_refused_not_assumed_clean():
    task, held, ho = _setup()
    stranger = new_id("ep")
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=task, episode_ids=[stranger])
    with pytest.raises(ValueError, match="no lineage"):
        assert_disjoint(rev, ho, {})


def test_a_lineage_cycle_ends():
    task, held, ho = _setup()
    a, b = new_id("ep"), new_id("ep")
    rev = DatasetRevision(workspace_id=WS, name="r", task_id=task, episode_ids=[a])
    assert_disjoint(rev, ho, {a: b, b: a})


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
