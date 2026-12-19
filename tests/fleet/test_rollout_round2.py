"""C02 round 2: a regression recorded on a station the rollout already reached rolls it back before anything new is
touched; a person's own restore is never taken for A11's; a pass whose comparison no longer counts is never reused
and never ends a rollout done; a rollback that left stations behind can be tried again."""

from __future__ import annotations

import pytest
from rollout_kit import WS, seeded, template

from rplat.fleet import rollout as ro
from rplat.fleet.template import wiring_for
from rplat.improve import promote as pm
from rplat.improve.promote import RegressionRule, history
from rplat.schema import Event, Judge, Rollout, Station, Trial

RULE = RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 4})


class Stop(BaseException):
    pass


def stations(p):
    return sorted((s for s in p.meta.find(Station, workspace_id=WS) if s.template_id), key=lambda s: s.name)


def runs(p):
    return {s.name: history(p.meta, WS, s.id).runnable(s.name)[0] for s in stations(p)}


def rows(p):
    return {s.name: len(history(p.meta, WS, s.id).rows) for s in stations(p)}


def events(p, ro_id, type_):
    return sorted(
        (e for e in p.meta.find(Event, type=type_) if e.data.get("rollout_id") == ro_id), key=lambda e: e.created_at
    )


def begin(p, f, ck=None, **kw):
    return ro.start(
        p, ck or f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True, **kw
    )


def run(p, f, r, runner=None):
    return ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=runner or seeded())


def check(p, f, name, runner, rule=RULE):
    return pm.check_regression(
        p,
        station=name,
        member_id=f.alice,
        workspace_id=WS,
        rule=rule,
        wiring=wiring_for(template(p, f), name),
        allow_fakes=True,
        runner=runner,
    )


def stop_when(monkeypatch, *, stage_moved_to=None, stage_ended=None):
    """Stop the run right after the record moves to ``stage_moved_to``, or right after the stage-ended record of
    stage ``stage_ended`` (before the record moves)."""
    real_set, real_event = ro._set, ro._event

    def set_(ctx, **kw):
        real_set(ctx, **kw)
        if stage_moved_to is not None and kw.get("current_stage") == stage_moved_to:
            raise Stop("between stages")

    def event(ctx, eid, type_, data, **kw):
        got = real_event(ctx, eid, type_, data, **kw)
        if type_ == ro.ENDED_STAGE_EVENT and data.get("stage") == stage_ended:
            raise Stop("after the stage-ended record")
        return got

    monkeypatch.setattr(ro, "_set", set_)
    monkeypatch.setattr(ro, "_event", event)


def judged_by(judge_id):
    """Every trial succeeds, judged by ``judge_id``."""

    def run_(platform, plan, **kw):
        return [
            platform.meta.put(
                Trial(
                    workspace_id=plan.workspace_id,
                    plan_id=plan.id,
                    index=s.index,
                    checkpoint_id=s.checkpoint_id,
                    station_id=s.station_id,
                    initial_condition=s.initial_condition,
                    success=True,
                    judge_id=judge_id,
                )
            )
            for s in plan.trials
        ]

    return run_


def unvalidate(p, judge_id):
    """The judge that scored a comparison stops counting (C09): no longer a validated reference."""
    j = p.meta.get(Judge, judge_id)
    p.meta.put(j.model_copy(update={"adapter": "rule", "kind": "rule"}))


# ---------------------------------------------------------------- 1. a regression on a station already reached


@pytest.mark.parametrize("how", ["later_check", "interrupted_restore", "after_stage_ended"])
def test_a_regression_recorded_on_a_reached_station_rolls_back_before_anything_new_is_touched(fleet, monkeypatch, how):
    p, f = fleet
    canary = stations(p)[0]
    r = begin(p, f)
    if how == "after_stage_ended":  # the canary passed and its stage-ended record says advanced; the record did not
        stop_when(monkeypatch, stage_ended=0)  # move on yet
    else:
        stop_when(monkeypatch, stage_moved_to=1)
    with pytest.raises(Stop):
        run(p, f, r)
    monkeypatch.undo()
    before = rows(p)
    if how == "interrupted_restore":  # the regression verdict lands, the process dies before A11's restore

        def die(*a, **k):
            raise Stop("between the verdict and the restore")

        monkeypatch.setattr(pm, "_restore", die)
        with pytest.raises(Stop):
            check(p, f, canary.name, seeded(regress={canary.id}))
        monkeypatch.undo()
        assert runs(p)[canary.name] is None  # no runnable checkpoint: the regressed one, no restore yet
    else:  # a later check (by hand) finds the canary regressed; A11 restores it
        assert check(p, f, canary.name, seeded(regress={canary.id})).status == "regressed"
    looked = ro.status(p, r.id, workspace_id=WS)
    calls = []
    rep = run(p, f, r, seeded(calls=calls))
    assert rep.status == "rolled_back" and rep.not_restored == [], (rep.reasons, rep.not_restored)
    assert calls == []  # nothing new checked
    assert {n: c for n, c in rows(p).items() if n != canary.name} == {
        n: c for n, c in before.items() if n != canary.name
    }  # no station past the canary was touched
    assert set(runs(p).values()) == {f.good}
    assert p.meta.try_get(Event, ro._eid(r.id, ro.BEGAN_EVENT, "1")) is None  # stage 1 never began
    again = run(p, f, r, seeded(calls=calls))  # resumed again: it stays rolled back, nothing more runs
    assert again.status == "rolled_back" and calls == []
    assert looked.status == "in_progress" and any("a regression is recorded" in x for x in looked.reasons)


# ---------------------------------------------------------------- 2. a person's restore is never A11's


@pytest.mark.parametrize("with_verdict", [False, True])
def test_an_abort_leaves_a_persons_own_restore_and_names_it(fleet, monkeypatch, with_verdict):
    p, f = fleet
    canary = stations(p)[0]
    r = begin(p, f)
    stop_when(monkeypatch, stage_moved_to=1)
    with pytest.raises(Stop):
        run(p, f, r)
    monkeypatch.undo()
    comparison = check_id = None
    if with_verdict:  # a regression verdict on the rollout's promotion, its restore not made yet

        def die(*a, **k):
            raise Stop("between the verdict and the restore")

        monkeypatch.setattr(pm, "_restore", die)
        with pytest.raises(Stop):
            check(p, f, canary.name, seeded(regress={canary.id}))
        monkeypatch.undo()
        verdict = history(p.meta, WS, canary.id).checks[-1]
        comparison, check_id = verdict.data["comparison_id"], verdict.id
    n = len(history(p.meta, WS, canary.id).rows)
    mine = pm.restore_to(
        p,
        f.worse,
        station=canary.name,
        member_id=f.alice,
        workspace_id=WS,
        replacing=f.good2,
        expect_rows=n,
        reason="a person picks worse by hand",
        wiring=wiring_for(template(p, f), canary.name),
        allow_fakes=True,
        comparison_id=comparison,
        check_event_id=check_id,
    )
    rep = ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    assert rep.status == "rolled_back"
    assert runs(p)[canary.name] == f.worse and history(p.meta, WS, canary.id).rows[-1].id == mine.id  # untouched
    assert len(rep.not_restored) == 1 and rep.not_restored[0].startswith(f"t-01: runs {f.worse}")
    end = events(p, r.id, ro.END_EVENT)[-1]
    row = next(x for x in end.data["rollback"] if x["station"] == canary.name)
    assert row["result"].startswith("NOT restored") and "a person's choice" in row["result"]
    assert all(ck == f.good for n_, ck in runs(p).items() if n_ != canary.name)


# ---------------------------------------------------------------- 3. a pass that no longer counts


def test_a_pass_whose_comparison_no_longer_counts_never_ends_a_rollout_done(fleet, monkeypatch):
    p, f = fleet
    canary = stations(p)[0]
    r = begin(p, f, stations=[canary.name])
    stop_when(monkeypatch, stage_ended=0)  # the canary passed; stopped before the read-back and done
    with pytest.raises(Stop):
        run(p, f, r)
    monkeypatch.undo()
    passed = ro.status(p, r.id, workspace_id=WS).stages[0][0]
    assert passed["state"] == "passed"
    jid = next(t.judge_id for t in p.meta.find(Trial) if t.station_id == canary.id)
    unvalidate(p, jid)
    looked = ro.status(p, r.id, workspace_id=WS).stages[0][0]
    calls = []
    rep = run(p, f, r, lambda platform, plan, **kw: (calls.append(1), judged_by(jid)(platform, plan))[1])
    assert calls == [1]  # a fresh check ran; it is judged by the same judge, so it does not count either
    assert rep.status == "halted" and p.meta.get(Rollout, r.id).status == "halted"
    assert any("does not count now" in x for x in rep.reasons), rep.reasons
    assert not [e for e in events(p, r.id, ro.END_EVENT) if e.data["status"] == "done"]
    rep = run(p, f, r, seeded(calls=calls))  # a check that counts: done on it
    assert rep.status == "done" and len(calls) == 2
    assert looked["state"] == "promoted" and "does not count now" in looked["pass_problem"]  # status said so


def test_a_manual_pass_that_no_longer_counts_is_not_reused(fleet, monkeypatch):
    p, f = fleet
    canary = stations(p)[0]
    r = begin(p, f)
    real = pm.check_regression

    def stop(*a, **k):
        raise Stop("stopped before the canary's check")

    monkeypatch.setattr(pm, "check_regression", stop)
    with pytest.raises(Stop):
        run(p, f, r)
    monkeypatch.setattr(pm, "check_regression", real)
    jid = p.meta.put(Judge(workspace_id=WS, name="by hand", kind="ground_truth", adapter="sim_truth")).id
    assert check(p, f, canary.name, judged_by(jid)).status == "passed"  # by hand, the rollout's own rule
    assert ro.status(p, r.id, workspace_id=WS).stages[0][0]["state"] == "passed"
    unvalidate(p, jid)
    calls = []
    rep = run(p, f, r, seeded(calls=calls))
    assert canary.id in calls and rep.status == "done"  # the rollout ran its own check, which counts


def test_a_stale_pass_at_an_earlier_stage_is_checked_again_before_the_next_stage_is_touched(fleet, monkeypatch):
    p, f = fleet
    canary = stations(p)[0]
    jid = p.meta.put(Judge(workspace_id=WS, name="soon stale", kind="ground_truth", adapter="sim_truth")).id
    r = begin(p, f)
    stop_when(monkeypatch, stage_moved_to=1)
    with pytest.raises(Stop):
        run(p, f, r, judged_by(jid))
    monkeypatch.undo()
    unvalidate(p, jid)
    before = rows(p)
    calls = []
    rep = run(p, f, r, seeded(regress={canary.id}, calls=calls))  # checked again, now it regresses
    assert calls == [canary.id] and rep.status == "rolled_back", (calls, rep.reasons)
    assert {n: c for n, c in rows(p).items() if n != canary.name} == {
        n: c for n, c in before.items() if n != canary.name
    }
    assert set(runs(p).values()) == {f.good}


# ---------------------------------------------------------------- notes


def test_done_is_decided_again_when_a_station_moves_while_it_is_recorded(fleet, monkeypatch):
    p, f = fleet
    canary = stations(p)[0]
    r = begin(p, f, stations=[canary.name])
    real = ro._end

    def end(ctx, data, *a, **kw):
        if data.get("status") == "done":  # a person switches the canary right after the read-back
            pm.promote(
                p,
                f.worse,
                station=canary.name,
                member_id=f.alice,
                workspace_id=WS,
                wiring=wiring_for(template(p, f), canary.name),
                allow_fakes=True,
            )
            monkeypatch.setattr(ro, "_end", real)
        return real(ctx, data, *a, **kw)

    monkeypatch.setattr(ro, "_end", end)
    rep = run(p, f, r)
    assert rep.status == "halted" and not [e for e in events(p, r.id, ro.END_EVENT) if e.data["status"] == "done"]
    assert any("t-01" in x and "off" in x for x in rep.reasons), rep.reasons


def test_a_rollback_that_left_a_station_behind_is_tried_again(fleet, monkeypatch):
    p, f = fleet
    from rplat.improve.checkpoint import CheckpointRefused

    r = begin(p, f)
    stop_when(monkeypatch, stage_moved_to=1)
    with pytest.raises(Stop):
        run(p, f, r)
    monkeypatch.undo()
    real = pm.verify_for_station

    def verify(platform, ck, *, station, **kw):
        if station.name == "t-01" and ck == f.good:
            raise CheckpointRefused(["seeded: not verifiable for now"])
        return real(platform, ck, station=station, **kw)

    monkeypatch.setattr(pm, "verify_for_station", verify)
    rep = ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    assert rep.status == "rolled_back" and len(rep.not_restored) == 1 and runs(p)["t-01"] == f.good2
    monkeypatch.undo()  # the cause is fixed
    rep = ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    assert rep.status == "rolled_back" and rep.not_restored == [] and runs(p)["t-01"] == f.good
    ends = events(p, r.id, ro.END_EVENT)
    assert len(ends) == 2 and ends[1].data["supersedes"] == ends[0].id
    assert ro.status(p, r.id, workspace_id=WS).not_restored == []
    with pytest.raises(ro.RolloutRefused, match="nothing to abort"):
        ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)


def test_a_restore_killed_before_its_log_keeps_the_rollouts_reason(fleet, monkeypatch):
    p, f = fleet
    canary = stations(p)[0]
    r = begin(p, f)
    stop_when(monkeypatch, stage_moved_to=1)
    with pytest.raises(Stop):
        run(p, f, r)
    monkeypatch.undo()
    real = pm._log_restore

    def die(meta, **kw):
        raise Stop("killed between the restore row and its log")

    monkeypatch.setattr(pm, "_log_restore", die)
    with pytest.raises(Stop):
        ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    monkeypatch.setattr(pm, "_log_restore", real)
    rep = run(p, f, r)
    assert rep.status == "rolled_back" and rep.not_restored == []
    row = history(p.meta, WS, canary.id).rows[-1]
    log = p.meta.get(Event, pm.restore_event_id(WS, row.id))
    assert log.data["recovered"] is True and log.data["reason"].startswith(f"rollout {r.id} rolled back")
    assert log.data["context"]["rollout_id"] == r.id


def test_a_hold_when_the_claimed_row_was_filled_by_someone_else_says_what_status_shows(fleet, monkeypatch):
    p, f = fleet
    real = pm.promote

    def promote(platform, ck, *, station, expect_rows=None, **kw):
        if expect_rows is not None:  # the same member promotes the checkpoint by hand right after the claim
            real(platform, ck, station=station, **kw)
        return real(platform, ck, station=station, expect_rows=expect_rows, **kw)

    monkeypatch.setattr(pm, "promote", promote)
    r = begin(p, f)
    rep = run(p, f, r)
    monkeypatch.undo()
    st = ro.status(p, r.id, workspace_id=WS)
    assert rep.status == "halted" and st.stages[0][0]["state"] == "promoted"
    assert any("reads back promoted" in x for x in st.reasons), st.reasons


def test_done_reads_every_pass_afresh_right_before_it_is_written(fleet, monkeypatch):
    """C02 final fix: a pass that stops counting after the last read-back (its judge no longer a reference) never
    ends the rollout done; the done write reads it afresh, and the read-back checks the station again."""
    p, f = fleet
    canary = stations(p)[0]
    r = begin(p, f, stations=[canary.name])
    real, lapsed = ro._end, []

    def end(ctx, data, *a, **kw):
        if data.get("status") == "done" and not lapsed:  # inside the done window: after the read-back
            lapsed.append(next(t.judge_id for t in p.meta.find(Trial) if t.station_id == canary.id))
            unvalidate(p, lapsed[0])
        return real(ctx, data, *a, **kw)

    monkeypatch.setattr(ro, "_end", end)
    calls = []
    rep = run(p, f, r, seeded(calls=calls))
    assert rep.status == "done" and calls == [canary.id, canary.id]  # checked again once the pass lapsed
    (done,) = [e for e in events(p, r.id, ro.END_EVENT) if e.data["status"] == "done"]
    (st,) = done.data["stations"]
    checks = history(p.meta, WS, canary.id).checks
    assert st["state"] == "passed" and st["pass_problem"] is None and st["check_event_id"] == checks[-1].id
    assert (
        len(checks) == 2
        and p.meta.get(Event, st["check_event_id"]).data["comparison_id"] != checks[0].data["comparison_id"]
    )
