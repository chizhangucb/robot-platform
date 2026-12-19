"""B15 fault injection on the regression suite (``rplat.eval.regression``): bad settings, a bar nobody set, a case that
repeats a training placement, a trial that was never judged or ran another case, a run that stops part way or is
interrupted, and a recorded verdict that its stored trials no longer give. Each is refused or recorded incomplete
by name, and nothing ever passes on it. Fast: a fake meta store, trials stubbed at the runner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.eval import regression as rg
from rplat.schema import (
    Checkpoint,
    DatasetRevision,
    Episode,
    Event,
    InitialCondition,
    Station,
    Task,
    Trial,
    TrialPlan,
    new_id,
)
from rplat.schema.examples import example_execution_settings

GOOD = dict(cases=4, min_success=0.2)


def world(monkeypatch, *, trained_seed=None):
    meta = FakeMetaStore()
    ws = new_id("ws")
    task = meta.put(
        Task(
            workspace_id=ws,
            key="ball_into_tray",
            name="ball into tray",
            instruction="put the ball in the tray",
            success_criteria="ball rests in the tray",
        )
    )
    rev = None
    if trained_seed is not None:
        ep = meta.put(
            Episode(
                workspace_id=ws,
                session_id=new_id("ses"),
                station_id=new_id("sta"),
                index=0,
                initial_condition=InitialCondition(seed=trained_seed),
                end_reason="finished",
            )
        )
        rev = meta.put(DatasetRevision(workspace_id=ws, name="r", task_id=task.id, episode_ids=[ep.id])).id
    ck = meta.put(
        Checkpoint(
            workspace_id=ws,
            task_id=task.id,
            policy_adapter="bc_mlp",
            execution=example_execution_settings(),
            dataset_revision_id=rev,
        )
    )
    st = meta.put(Station(workspace_id=ws, name="sim6"))
    snap_id = new_id("snap")
    monkeypatch.setattr("rplat.station.snapshot.current_snapshot", lambda m, s: SimpleNamespace(id=snap_id))
    monkeypatch.setattr(rg, "_start_pose", lambda shot, role: [0.0] * 6)
    return SimpleNamespace(platform=SimpleNamespace(meta=meta), meta=meta, ws=ws, ck=ck, st=st, task=task)


def runner(outcome, *, stop_after=None, exc=RuntimeError("the sim died")):
    """A stand-in for A11's ``run_plan``: stores a trial per case with ``outcome(spec)``; raises ``exc`` after
    ``stop_after`` cases when given."""

    def run(platform, plan, **kw):
        out = []
        for spec in sorted(plan.trials, key=lambda s: s.index):
            if stop_after is not None and len(out) == stop_after:
                raise exc
            out.append(
                platform.meta.put(
                    Trial(
                        workspace_id=plan.workspace_id,
                        plan_id=plan.id,
                        index=spec.index,
                        checkpoint_id=spec.checkpoint_id,
                        station_id=spec.station_id,
                        initial_condition=spec.initial_condition,
                        success=outcome(spec),
                    )
                )
            )
        return out

    return run


def go(w, suite):
    return rg.run_suite(
        w.platform,
        suite,
        station=w.st,
        checkpoint_id=w.ck.id,
        wiring=SimpleNamespace(role="follower"),
        workspace_id=w.ws,
        allow_fakes=True,
    )


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"min_success": None}, "not stated"),
        ({"min_success": 0}, "min_success"),
        ({"min_success": 1.5}, "min_success"),
        ({"min_success": float("nan")}, "min_success"),
        ({"min_success": True}, "min_success"),
        ({"cases": 0}, "cases"),
        ({"cases": True}, "cases"),
        ({"cases": 1001}, "cases"),
        ({"cases": 2.0}, "cases"),
        ({"episode_s": 0}, "episode_s"),
        ({"episode_s": float("inf")}, "episode_s"),
        ({"first_seed": -1}, "first_seed"),
        ({"first_seed": 1.5}, "first_seed"),
        ({"level": 1.0}, "level"),
        ({"level": 0}, "level"),
        ({"name": " "}, "name"),
    ],
)
def test_a_suite_that_does_not_check_is_refused_and_nothing_is_recorded(monkeypatch, bad, match):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", lambda *a, **k: pytest.fail("trials ran"))
    with pytest.raises(rg.RegressionRefused, match=match):
        go(w, rg.RegressionSuite(**{**GOOD, **bad}))
    assert w.meta.find(TrialPlan) == [] and w.meta.find(Event) == []


def test_a_case_that_repeats_a_training_placement_is_refused_before_the_plan_is_frozen(monkeypatch):
    w = world(monkeypatch, trained_seed=rg.DEFAULT_FIRST_SEED + 2)
    monkeypatch.setattr("rplat.improve.promote.run_plan", lambda *a, **k: pytest.fail("trials ran"))
    with pytest.raises(rg.RegressionRefused, match=f"case seeds \\[{rg.DEFAULT_FIRST_SEED + 2}\\]"):
        go(w, rg.RegressionSuite(**GOOD))
    assert w.meta.find(TrialPlan) == []


def test_a_checkpoint_from_another_workspace_is_refused(monkeypatch):
    w = world(monkeypatch)
    other = world(monkeypatch)
    with pytest.raises(rg.RegressionRefused, match="not stored in workspace"):
        rg.run_suite(
            w.platform,
            rg.RegressionSuite(**GOOD),
            station=w.st,
            checkpoint_id=other.ck.id,
            wiring=SimpleNamespace(role="follower"),
            workspace_id=w.ws,
            allow_fakes=True,
        )


def test_every_case_judged_above_the_bar_passes_and_reads_back(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: True))
    r = go(w, rg.RegressionSuite(**GOOD))
    v = r.verdict
    assert (v.verdict, v.planned, v.judged, v.successes, v.reasons) == ("pass", 4, 4, 4, ())
    assert v.ci_low >= 0.2
    plan = w.meta.get(TrialPlan, r.plan_id)
    assert (
        plan.checkpoint_ids == (w.ck.id,)
        and [s.initial_condition.seed for s in plan.trials] == rg.RegressionSuite(**GOOD).seeds()
    )
    assert rg.check_recorded(w.meta, r.event_id, w.ws).verdict == v
    assert {n.name for n in r.numbers()} >= {"regression.success_rate", "regression.ci_low"}


def test_below_the_bar_fails_and_names_the_bound(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: s.index == 0))
    r = go(w, rg.RegressionSuite(**GOOD))
    assert r.verdict.verdict == "fail" and "lower bound" in r.verdict.reasons[0]
    assert w.meta.get(Event, r.event_id).severity == "warn"


def test_an_unjudged_case_makes_the_run_incomplete_even_when_every_judged_case_succeeded(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: None if s.index == 3 else True))
    r = go(w, rg.RegressionSuite(cases=4, min_success=0.01))
    assert r.verdict.verdict == "incomplete" and "1 cases have no judged outcome (first: case 3)" in r.verdict.reasons
    assert r.verdict.judged == 3
    assert rg.check_recorded(w.meta, r.event_id, w.ws).verdict.verdict == "incomplete"


def test_a_run_that_stops_part_way_is_recorded_incomplete_never_a_pass(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: True, stop_after=2))
    r = go(w, rg.RegressionSuite(cases=4, min_success=0.01))
    assert r.verdict.verdict == "incomplete" and r.verdict.reasons[0].startswith("the run stopped: RuntimeError")
    assert "2 of 4 cases have no stored trial" in "; ".join(r.verdict.reasons)
    assert rg.check_recorded(w.meta, r.event_id, w.ws).verdict.verdict == "incomplete"


def test_an_interrupt_records_no_verdict_and_goes_on(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: True, stop_after=1, exc=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        go(w, rg.RegressionSuite(**GOOD))
    assert [e for e in w.meta.find(Event) if e.type == rg.EVENT] == []
    assert len(w.meta.find(TrialPlan)) == 1  # the frozen plan is kept: a write-once fact, with no verdict on it


def test_a_runner_that_returns_other_trials_than_it_stored_is_incomplete(monkeypatch):
    w = world(monkeypatch)
    real = runner(lambda s: True)
    monkeypatch.setattr("rplat.improve.promote.run_plan", lambda p, plan, **k: real(p, plan, **k)[:-1])
    r = go(w, rg.RegressionSuite(**GOOD))
    assert r.verdict.verdict == "incomplete" and "the trial runner returned" in r.verdict.reasons[0]


def _plan(ws, ck, st, n=3):
    return TrialPlan(
        workspace_id=ws,
        task_id=new_id("task"),
        task_version=1,
        checkpoint_ids=(ck,),
        sequential=False,
        trials=[
            {
                "index": i,
                "station_id": st,
                "pair": i,
                "checkpoint_id": ck,
                "initial_condition": InitialCondition(seed=10 + i),
            }
            for i in range(n)
        ],
    )


def _trial(plan, i, success=True, **over):
    s = plan.trials[i]
    kw = dict(
        workspace_id=plan.workspace_id,
        plan_id=plan.id,
        index=s.index,
        checkpoint_id=s.checkpoint_id,
        station_id=s.station_id,
        initial_condition=s.initial_condition,
        success=success,
    )
    return Trial(**{**kw, **over})


@pytest.mark.parametrize(
    "fault,match",
    [
        ("other_plan", "belongs to plan"),
        ("other_case", "does not run case"),
        ("unplanned", "does not plan"),
        ("twice", "more than one stored trial"),
        ("missing", "have no stored trial"),
    ],
)
def test_judge_counts_only_the_planned_cases_as_planned(fault, match):
    ws, ck, st = new_id("ws"), new_id("ck"), new_id("sta")
    plan = _plan(ws, ck, st)
    trials = [_trial(plan, i) for i in range(3)]
    if fault == "other_plan":
        trials[0] = _trial(plan, 0, plan_id=new_id("tp"))
    elif fault == "other_case":
        trials[1] = _trial(plan, 1, initial_condition=InitialCondition(seed=99))
    elif fault == "unplanned":
        trials.append(_trial(plan, 2, index=7))
    elif fault == "twice":
        trials.append(_trial(plan, 2))
    else:
        trials.pop()
    v = rg.judge(rg.RegressionSuite(cases=3, first_seed=10, min_success=0.01), plan, trials)
    assert v.verdict == "incomplete" and any(match in r for r in v.reasons), v.reasons


@pytest.mark.parametrize(
    "tamper,match",
    [
        (lambda d: {**d, "rate": 1.0}, "recorded rate"),
        (lambda d: {**d, "verdict": "pass"}, "recorded verdict"),
        (lambda d: {**d, "suite_digest": "0" * 64}, "digest"),
        (lambda d: {**d, "trial_ids": d["trial_ids"][:-1]}, "recorded trials"),
        (lambda d: {**d, "suite": {**d["suite"], "min_success": 0.001}}, "digest"),
        (lambda d: {**d, "suite": {**d["suite"], "extra": 1}}, "keys"),
    ],
)
def test_a_recorded_verdict_its_trials_no_longer_give_is_refused(monkeypatch, tamper, match):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: s.index % 2 == 0))
    r = go(w, rg.RegressionSuite(**GOOD))
    ev = w.meta.get(Event, r.event_id)
    w.meta.update(Event, ev.id, data=tamper(dict(ev.data)))
    with pytest.raises(rg.RegressionMismatch, match=match):
        rg.check_recorded(w.meta, r.event_id, w.ws)


def test_a_trial_outcome_changed_after_the_verdict_is_found(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: True))
    r = go(w, rg.RegressionSuite(**GOOD))
    t = w.meta.find(Trial, plan_id=r.plan_id)[0]
    w.meta.update(Trial, t.id, success=False)
    with pytest.raises(rg.RegressionMismatch, match="its stored trials give"):
        rg.check_recorded(w.meta, r.event_id, w.ws)


def test_check_recorded_refuses_an_event_that_is_not_a_verdict_here(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", runner(lambda s: True))
    r = go(w, rg.RegressionSuite(**GOOD))
    with pytest.raises(rg.RegressionMismatch, match="not a regression suite verdict"):
        rg.check_recorded(w.meta, r.event_id, new_id("ws"))
    other = w.meta.put(Event(workspace_id=w.ws, type="something_else", data={}))
    with pytest.raises(rg.RegressionMismatch, match="not a regression suite verdict"):
        rg.check_recorded(w.meta, other.id, w.ws)
