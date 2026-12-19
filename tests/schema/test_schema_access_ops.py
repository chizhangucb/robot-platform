"""Members and roles, exceptions, cost entries, feature status, trial plans."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from rplat.schema import (
    CheckException,
    Checkpoint,
    CostEntry,
    FeatureStatus,
    Member,
    Role,
    TrialPlan,
    new_id,
)
from rplat.schema.examples import example_execution_settings

WS = new_id("ws")


def test_member_is_a_person_or_an_agent():
    Member(workspace_id=WS, kind="agent", display_name="experimenter")
    with pytest.raises(ValidationError, match="member kind"):
        Member(workspace_id=WS, kind="robot", display_name="x")


def test_roles_are_separate_records_that_add_up():
    m = Member(workspace_id=WS, kind="person", display_name="op")
    sta = new_id("sta")
    grants = [
        Role(workspace_id=WS, member_id=m.id, name="operator", station_ids=[sta], granted_by=new_id("mem")),
        Role(workspace_id=WS, member_id=m.id, name="engineer", granted_by=new_id("mem")),
    ]
    assert {g.name for g in grants} == {"operator", "engineer"}
    with pytest.raises(ValidationError, match="role"):
        Role(workspace_id=WS, member_id=m.id, name="owner", granted_by=new_id("mem"))


def test_exception_names_the_check_who_and_why():
    e = CheckException(
        workspace_id=WS,
        check="camera_reference",
        skipped_by=new_id("mem"),
        reason="reference image being retaken",
        session_id=new_id("ses"),
    )
    assert e.excludes_from_clean_comparisons
    with pytest.raises(ValidationError):
        CheckException(
            workspace_id=WS, check="camera_reference", skipped_by=new_id("mem"), reason="  ", session_id=new_id("ses")
        )
    with pytest.raises(ValidationError, match="scope"):
        CheckException(workspace_id=WS, check="camera_reference", skipped_by=new_id("mem"), reason="why")


def test_cost_entry_keeps_exact_money():
    c = CostEntry(
        workspace_id=WS,
        kind="estimate",
        amount=Decimal("0.10"),
        provider="runpod",
        resource="pod/abc",
        basis="measured throughput",
        training_job_id=new_id("job"),
    )
    back = CostEntry.model_validate_json(c.model_dump_json())
    assert back.amount == Decimal("0.10") and back.currency == "USD"
    with pytest.raises(ValidationError):
        CostEntry(workspace_id=WS, kind="actual", amount=Decimal("-1"), provider="x", resource="y")
    with pytest.raises(ValidationError, match="cost kind"):
        CostEntry(workspace_id=WS, kind="guess", amount=Decimal("1"), provider="x", resource="y")


def test_feature_status_keeps_sim_and_hardware_apart():
    f = FeatureStatus(
        workspace_id=WS, feature="F06 schema v1", sim_proven={"evidence": "PR 11 CI", "by": new_id("mem")}
    )
    assert f.sim_proven and f.hardware_proven is None
    with pytest.raises(ValidationError, match="bench session"):
        FeatureStatus(
            workspace_id=WS, feature="takeover", hardware_proven={"evidence": "looked fine", "by": new_id("mem")}
        )
    FeatureStatus(
        workspace_id=WS,
        feature="takeover",
        hardware_proven={"evidence": "bench run", "by": new_id("mem"), "session_id": new_id("ses")},
    )


def test_checkpoint_needs_its_execution_settings():
    es = example_execution_settings()
    ck = Checkpoint(workspace_id=WS, task_id=new_id("task"), policy_adapter="act", execution=es)
    assert ck.execution.norm_stats_id.startswith("ns_")
    body = ck.model_dump(mode="json")
    del body["execution"]["norm_stats_id"]
    with pytest.raises(ValidationError, match="norm_stats_id"):
        Checkpoint.model_validate(body)
    body = ck.model_dump(mode="json")
    body["execution"]["steps_per_call"] = body["execution"]["horizon"] + 1
    with pytest.raises(ValidationError, match="steps_per_call"):
        Checkpoint.model_validate(body)


def test_trial_plan_is_frozen_and_trials_use_its_checkpoints():
    ck = [new_id("ck"), new_id("ck")]
    sta = new_id("sta")
    plan = TrialPlan(
        workspace_id=WS,
        task_id=new_id("task"),
        task_version=1,
        checkpoint_ids=ck,
        trials=[
            {"index": 0, "checkpoint_id": ck[0], "station_id": sta, "pair": 0},
            {"index": 1, "checkpoint_id": ck[1], "station_id": sta, "pair": 0},
        ],
    )
    with pytest.raises(ValidationError):
        plan.alpha = 0.5
    with pytest.raises(ValidationError, match="checkpoint"):
        TrialPlan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            checkpoint_ids=ck,
            trials=[{"index": 0, "checkpoint_id": new_id("ck"), "station_id": sta, "pair": 0}],
        )


def test_rollout_stage_rules():
    from rplat.schema import Rollout

    a, b, ck = new_id("sta"), new_id("sta"), new_id("ck")
    ok = Rollout(workspace_id=WS, checkpoint_id=ck, station_ids=[a, b], stages=[[a], [b]])
    assert ok.canary == a
    for label, kw in [
        ("twice", dict(station_ids=[a, a], stages=[[a], [a]])),
        ("two stages", dict(station_ids=[a, b], stages=[[a], [b, a]])),
        ("empty", dict(station_ids=[a, b], stages=[[a], [], [b]])),
        ("canary", dict(station_ids=[a, b], stages=[[a, b]])),
        ("every station", dict(station_ids=[a, b], stages=[[a]])),
    ]:
        with pytest.raises(ValidationError):
            Rollout(workspace_id=WS, checkpoint_id=ck, **kw)
