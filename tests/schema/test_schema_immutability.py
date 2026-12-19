"""Records cannot be changed behind validation: no in-place edits, no NaN, validated assignment, write-once."""

import json
import math

import pytest
from pydantic import ValidationError

from rplat.schema import (
    ActionChunk,
    Checkpoint,
    DatasetRevision,
    Derivation,
    Event,
    Frame,
    HeldOutSet,
    NormStats,
    PlannerConfig,
    Recipe,
    Station,
    StationSnapshot,
    Task,
    TrainingJob,
    TrialPlan,
    WriteOnce,
    new_id,
)
from rplat.schema.examples import example_frame, one_of_each
from rplat.adapters.meta.sqlite import SQLiteStore

BY_CLS = {type(r): r for r in one_of_each()}
WRITE_ONCE = [c for c in BY_CLS if issubclass(c, WriteOnce)]


def test_the_write_once_types():
    assert set(WRITE_ONCE) == {
        Task,
        Recipe,
        StationSnapshot,
        DatasetRevision,
        Derivation,
        HeldOutSet,
        NormStats,
        TrialPlan,
        PlannerConfig,
    }


# ---- NaN and infinity ----


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_numbers_are_refused(bad):
    body = example_frame().model_dump()
    with pytest.raises(ValidationError):
        Frame.model_validate(body | {"commanded": [bad] * 6})
    with pytest.raises(ValidationError):
        ActionChunk(names=["a/j"], horizon=1, dt=0.1, data=[bad])
    with pytest.raises(ValidationError):
        ActionChunk(names=["a/j"], horizon=1, dt=bad, data=[0.0])
    ck = BY_CLS[Checkpoint].model_dump()
    with pytest.raises(ValidationError):
        Checkpoint.model_validate(ck | {"metrics": {"loss": bad}})
    with pytest.raises(ValidationError):
        Event(workspace_id=new_id("ws"), type="x", data={"nested": [1.0, {"v": bad}]})


def test_a_diverged_run_is_a_job_status():
    job = BY_CLS[TrainingJob]
    job.status = "diverged"
    assert TrainingJob.model_validate_json(job.model_dump_json()).status == "diverged"


# ---- assignment is validated ----


@pytest.mark.parametrize("cls", [c for c in BY_CLS if c not in WRITE_ONCE], ids=lambda c: c.__name__)
def test_workspace_cannot_be_cleared_after_construction(cls):
    rec = BY_CLS[cls].model_copy()
    for bad in ("", None, "sta_0000000000000000"):
        with pytest.raises((ValidationError, TypeError)):
            rec.workspace_id = bad


def test_a_cleared_workspace_row_cannot_reach_the_store():
    s = SQLiteStore()
    good = Station(workspace_id=new_id("ws"), name="good")
    bad = Station(workspace_id=new_id("ws"), name="bad")
    s.put(good)
    with pytest.raises(ValidationError):
        bad.workspace_id = ""
    s.put(bad)
    assert [r.id for r in s.find(Station, workspace_id=good.workspace_id)] == [good.id]


def test_mutable_fields_are_validated_on_assignment():
    st = Station(workspace_id=new_id("ws"), name="bench")
    st.status = "operating"
    with pytest.raises(ValidationError, match="station status"):
        st.status = "bogus_status"
    with pytest.raises(ValidationError):
        st.current_snapshot_id = new_id("ep")


def test_model_copy_with_update_is_validated():
    st = Station(workspace_id=new_id("ws"), name="bench")
    with pytest.raises(TypeError, match="workspace_id cannot change"):
        st.model_copy(update={"workspace_id": ""})
    with pytest.raises(ValidationError):
        st.model_copy(update={"status": "bogus"})
    assert st.model_copy(update={"status": "paused"}).status == "paused"


# ---- in-place mutation ----


def test_lists_and_mappings_cannot_be_changed_in_place():
    rev = BY_CLS[DatasetRevision]
    with pytest.raises(AttributeError):
        rev.episode_ids.append(new_id("ep"))
    with pytest.raises(AttributeError):
        rev.splits[0].episode_ids.append(new_id("ep"))
    with pytest.raises(TypeError):
        rev.mix["unreviewed"] = 1.0
    with pytest.raises(AttributeError):
        BY_CLS[HeldOutSet].episode_ids.append(new_id("ep"))
    with pytest.raises(TypeError):
        BY_CLS[Checkpoint].metrics["loss"] = 0.1
    with pytest.raises(TypeError):
        BY_CLS[Derivation].params["idle_s"] = 2.0
    with pytest.raises(AttributeError):
        example_frame().flags.append("late")
    ep = next(r for r in one_of_each() if r.KIND == "episode")
    with pytest.raises(AttributeError):
        ep.validity_flags.remove("late_sample_dropped")


def test_nested_values_are_frozen_too():
    snap = BY_CLS[StationSnapshot]
    with pytest.raises(ValidationError):
        snap.devices[0].serial = "swapped"
    with pytest.raises(AttributeError):
        snap.devices[0].joint_names.append("extra")
    plan = BY_CLS[TrialPlan]
    with pytest.raises(ValidationError):
        plan.trials[0].checkpoint_id = new_id("ck")


def test_frozen_mappings_round_trip_as_plain_json():
    d = BY_CLS[Derivation]
    body = json.loads(d.model_dump_json())
    assert body["params"] == {"idle_s": 1.0}
    assert Derivation.model_validate(body) == d
    assert Derivation.model_validate(d.model_dump()) == d


# ---- write-once ----


@pytest.mark.parametrize("cls", WRITE_ONCE, ids=lambda c: c.__name__)
def test_write_once_records_refuse_assignment_and_updates(cls):
    rec = BY_CLS[cls]
    field = next(f for f in cls.model_fields if f not in ("id", "workspace_id", "created_at"))
    with pytest.raises(ValidationError):
        setattr(rec, field, getattr(rec, field))
    with pytest.raises(TypeError, match="write-once"):
        rec.model_copy(update={field: getattr(rec, field)})
    s = SQLiteStore()
    s.put(rec)
    with pytest.raises(TypeError, match="write-once"):
        s.update(cls, rec.id, **{field: getattr(rec, field)})
    assert s.get(cls, rec.id) == rec


def test_defaults_are_frozen_too():
    rev = DatasetRevision(workspace_id=new_id("ws"), name="r", task_id=new_id("task"), episode_ids=[])
    with pytest.raises(TypeError):
        rev.mix["x"] = 1.0
    st = Station(workspace_id=new_id("ws"), name="bench")
    assert st.model_copy().status == "setup"
