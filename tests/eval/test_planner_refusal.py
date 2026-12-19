"""A planner that gave no plan the cell would run failed its trial (C06), and that failure counts only from the cell's
refusal record (C09, ADR 0021): never from what the trial says, and never as a success.

The ones that count a refusal fail on 0b2882d (every trial with no episode and no judge was refused there)."""

from __future__ import annotations

import pytest

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.eval.compare import ResultError, compare, comparison_standing, save_comparison
from rplat.eval.plan import build_plan
from rplat.eval.provenance import (
    REFUSAL_EVENT,
    planner_trial_id,
    record_refusal,
    refusal_event_id,
    refusal_problem,
)
from rplat.schema import Event, InitialCondition, Trial, new_id
from rplat.store.integrity import StaleVersion

WS = new_id("ws")


@pytest.fixture
def meta():
    return FakeMetaStore()


def planner_plan(meta, pairs=3):
    a, b = new_id("plc"), new_id("plc")
    plan = meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(pairs)],
            planner_config_ids=[a, b],
            sequential=False,
        )
    )
    return plan, a, b


def trial(plan, spec, success, **kw):
    return Trial(
        **{
            "id": planner_trial_id(plan.id, spec.index),
            "workspace_id": WS,
            "plan_id": plan.id,
            "index": spec.index,
            "planner_config_id": spec.planner_config_id,
            "station_id": spec.station_id,
            "initial_condition": spec.initial_condition,
            "success": success,
            **kw,
        }
    )


def all_refused(meta, plan):
    """Both planners refuse every trial, each refusal recorded: every trial counts from its refusal record."""
    trials = []
    for s in plan.trials:
        record_refusal(meta, plan, s, "the planner found no plan")
        trials.append(meta.put(trial(plan, s, False)))
    return trials


def test_a_recorded_refusal_counts_as_a_failure_of_that_planner(meta):
    plan, a, b = planner_plan(meta)
    trials = all_refused(meta, plan)
    r = compare(plan, trials, a, b, meta=meta, index=None)
    assert r.pairs.n == 3 and r.comparison.p_baseline == 0.0 and r.comparison.p_candidate == 0.0
    assert any("the planner gave no plan the cell would run" in line for line in r.judging)
    c = save_comparison(meta, r)
    assert comparison_standing(meta, None, c)["counts"]


def test_a_refused_trial_is_never_left_out_it_loses_the_pair(meta):
    """Dropping a refusal would favour the planner that refuses: it is a failure in its pair."""
    plan, a, b = planner_plan(meta, pairs=1)
    (sa, sb) = sorted(plan.trials, key=lambda s: s.contender != a)
    record_refusal(meta, plan, sa, "no plan")
    record_refusal(meta, plan, sb, "no plan")
    ts = [meta.put(trial(plan, sa, False)), meta.put(trial(plan, sb, False))]
    r = compare(plan, ts, a, b, meta=meta, index=None)
    assert r.pairs.n == 1 and r.pairs_pending == 0


def test_a_forged_success_on_a_trial_with_no_record_is_refused(meta):
    plan, a, b = planner_plan(meta)
    trials = [trial(plan, s, True) for s in plan.trials]
    with pytest.raises(ResultError, match="trial 0 names no judge and no episode.*no planner refusal is recorded"):
        compare(plan, trials, a, b, meta=meta, index=None)


def test_a_failure_with_no_refusal_record_is_refused(meta):
    plan, a, b = planner_plan(meta)
    with pytest.raises(ResultError, match="no planner refusal is recorded for it"):
        compare(plan, [trial(plan, s, False) for s in plan.trials], a, b, meta=meta, index=None)


def test_a_success_over_a_refusal_record_is_refused(meta):
    plan, a, b = planner_plan(meta)
    trials = all_refused(meta, plan)
    forged = [t.model_copy(update={"success": True}) if t.index == 0 else t for t in trials]
    with pytest.raises(ResultError, match="its planner's refusal is recorded"):
        compare(plan, forged, a, b, meta=meta, index=None)
    assert "it says success" in refusal_problem(meta, forged[0])  # the record's own check says so too


def test_a_recorded_refusal_is_never_left_out_by_unjudging_it(meta):
    """Dropping a refused trial (success reset to None) would leave its pair out and favour the planner that
    refused: a recorded refusal binds its trial."""
    plan, a, b = planner_plan(meta)
    trials = all_refused(meta, plan)
    dropped = [t.model_copy(update={"success": None}) if t.index == 0 else t for t in trials]
    with pytest.raises(ResultError, match="its planner's refusal is recorded"):
        compare(plan, dropped, a, b, meta=meta, index=None)


def test_a_refusal_record_counts_only_for_its_own_trial_and_planner(meta):
    plan, a, b = planner_plan(meta)
    trials = all_refused(meta, plan)
    s0 = next(s for s in plan.trials if s.index == 0)
    other = trial(plan, s0, False, id=new_id("tr"))  # another trial at the same index
    with pytest.raises(ResultError, match="is not of this trial and planner config"):
        compare(plan, [other, *trials[1:]], a, b, meta=meta, index=None)


@pytest.mark.parametrize(
    "change,why",
    [
        ({}, None),  # the record as written counts
        ({"type": "planner_trial"}, "no planner refusal is recorded"),
        ({"data_outcome": "success"}, "is not of this trial"),
        ({"data_index": True}, "is not of this trial"),
        ({"data_trial_id": "tr_000000000000000a"}, "is not of this trial"),
        ({"data_planner_config_id": "plc_000000000000000a"}, "is not of this trial"),
        ({"workspace_id": "ws_000000000000000b"}, "is not of this trial"),
    ],
)
def test_a_forged_or_altered_refusal_record_does_not_count(meta, change, why):
    plan, a, b = planner_plan(meta, pairs=1)
    spec = sorted(plan.trials, key=lambda s: s.index)[0]
    ev = record_refusal(meta, plan, spec, "no plan")
    data = dict(ev.data)
    for k, v in change.items():
        if k.startswith("data_"):
            data[k[5:]] = v
    top = {k: v for k, v in change.items() if not k.startswith("data_")}
    forged = Event(**{**ev.model_dump(), "data": data, **top})
    m2 = FakeMetaStore()  # the plan is not stored here, so a record in another workspace can be
    m2.put(forged)
    got = refusal_problem(m2, trial(plan, spec, False))
    assert got is None if why is None else why in got


def test_a_refusal_is_recorded_once_for_a_planner_trial_with_a_reason(meta):
    plan, a, b = planner_plan(meta, pairs=1)
    spec = plan.trials[0]
    ev = record_refusal(meta, plan, spec, "no plan")
    assert ev.id == refusal_event_id(plan.id, spec.index) and ev.type == REFUSAL_EVENT
    assert ev.data["trial_id"] == planner_trial_id(plan.id, spec.index) and ev.data["outcome"] == "failure"
    with pytest.raises(StaleVersion):
        record_refusal(meta, plan, spec, "again")
    with pytest.raises(ValueError, match="needs its reason"):
        record_refusal(meta, plan, plan.trials[1], "  ")


def test_a_checkpoint_trial_has_no_refusal_record(meta):
    a, b = new_id("ck"), new_id("ck")
    plan = meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=0)],
            checkpoint_ids=[a, b],
        )
    )
    with pytest.raises(ValueError, match="runs no planner config"):
        record_refusal(meta, plan, plan.trials[0], "no plan")
    ts = [
        Trial(
            workspace_id=WS,
            plan_id=plan.id,
            index=s.index,
            checkpoint_id=s.checkpoint_id,
            station_id=s.station_id,
            initial_condition=s.initial_condition,
            success=False,
        )
        for s in plan.trials
    ]
    with pytest.raises(ResultError, match="runs no planner config"):
        compare(plan, ts, a, b, meta=meta, index=None)


def test_with_no_meta_store_a_refusal_cannot_be_read(meta):
    plan, a, b = planner_plan(meta)
    trials = all_refused(meta, plan)
    with pytest.raises(ResultError, match="no meta store was given to read a planner refusal record"):
        compare(plan, trials, a, b, meta=None, index=None)
