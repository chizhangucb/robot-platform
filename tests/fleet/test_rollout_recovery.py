"""C02 round 1: after any rollout ends (done, rolled back, aborted, interrupted and resumed) every station runs what
the record says, and that is the candidate or what the station ran just before the rollout touched it; a station the
rollout did not switch is never touched; the saved record never says two things."""

from __future__ import annotations

import pytest
from rollout_kit import WS, seeded, template

from rplat.cli.rollout import _text
from rplat.fleet import rollout as ro
from rplat.fleet.template import wiring_for
from rplat.improve import promote as pm
from rplat.improve.promote import RegressionRule, history
from rplat.schema import Event, Rollout, Station, Trial

RULE = RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 4})


def stations(p):
    return sorted((s for s in p.meta.find(Station, workspace_id=WS) if s.template_id), key=lambda s: s.name)


def runs(p):
    return {s.name: history(p.meta, WS, s.id).runnable(s.name)[0] for s in stations(p)}


def pointers(p):
    return {s.name: p.meta.get(Station, s.id).live_checkpoint_id for s in stations(p)}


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


def stopped_after_stage(p, f, r, monkeypatch, k=0):
    """Advance until stage ``k`` advanced and the record moved to ``k + 1``, then stop the process."""
    real = ro._set

    def stop(ctx, **kw):
        real(ctx, **kw)
        if kw.get("current_stage") == k + 1:
            raise SystemExit("stopped between stages")

    monkeypatch.setattr(ro, "_set", stop)
    with pytest.raises(SystemExit):
        run(p, f, r)
    monkeypatch.setattr(ro, "_set", real)


# ---------------------------------------------------------------- 1. an interrupted abort only ever rolls back


@pytest.mark.parametrize("where", ["before_status", "after_first_restore"])
def test_an_interrupted_abort_is_finished_by_resume_and_never_advanced(fleet, monkeypatch, where):
    p, f = fleet
    r = begin(p, f)
    stopped_after_stage(p, f, r, monkeypatch, k=1)  # stages 0 and 1 (three stations) on good2, passed
    if where == "before_status":  # the end record is written, the status is not
        real = ro._set

        def stop(ctx, **kw):
            if kw.get("status") == "rolled_back":
                raise SystemExit("stopped after the abort's end record")
            return real(ctx, **kw)

        monkeypatch.setattr(ro, "_set", stop)
    else:  # one station is back, the others are not
        real = pm._commit

        def stop(platform, **kw):
            real(platform, **kw)
            raise SystemExit("stopped after the abort's first restore")

        monkeypatch.setattr(pm, "_commit", stop)
    with pytest.raises(SystemExit):
        ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    monkeypatch.undo()
    looked = ro.status(p, r.id, workspace_id=WS)
    assert looked.status == "in_progress" and looked.running is False
    calls = []
    rep = run(p, f, r, seeded(calls=calls))
    assert rep.status == "rolled_back" and p.meta.get(Rollout, r.id).status == "rolled_back", rep.reasons
    assert getattr(looked, "rolling_back", None) is True  # and status said so, without inviting a resume
    assert "resume it" not in _text(looked) and "rplat rollout abort" in _text(looked)
    assert calls == [] and rep.not_restored == [] and rep.reasons[0].startswith(f"aborted by {f.alice}")
    assert set(runs(p).values()) == {f.good} and set(pointers(p).values()) == {f.good}
    assert {e.data["status"] for e in events(p, r.id, ro.END_EVENT)} == {"rolled_back"}
    assert not p.meta.try_get(Event, ro._eid(r.id, ro.BEGAN_EVENT, "2"))  # never advanced past the abort
    with pytest.raises(ro.RolloutRefused, match="rolled_back: nothing to abort"):
        ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)


def test_done_reads_back_every_station_and_holds_when_one_left_the_checkpoint(fleet):
    p, f = fleet
    sts = stations(p)
    inner = seeded()

    def runner(platform, plan, **kw):  # while the last stage is checked, someone switches t-01 to worse
        if plan.trials[0].station_id == sts[7].id and runs(platform)["t-01"] == f.good2:
            pm.promote(
                platform,
                f.worse,
                station="t-01",
                member_id=f.alice,
                workspace_id=WS,
                wiring=wiring_for(template(p, f), "t-01"),
                allow_fakes=True,
            )
        return inner(platform, plan, **kw)

    r = begin(p, f)
    rep = run(p, f, r, runner)
    assert rep.status == "halted" and rep.current_stage == 3, rep.status
    assert any("t-01 (stage 0)" in x and "off" in x for x in rep.reasons), rep.reasons
    assert not [e for e in events(p, r.id, ro.END_EVENT) if e.data["status"] == "done"]
    rep = run(p, f, r)  # resumed: still not done
    assert rep.status == "halted"
    rep = ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    assert rep.status == "rolled_back" and runs(p)["t-01"] == f.worse  # not the rollout's to undo
    assert len(rep.not_restored) == 1 and rep.not_restored[0].startswith(f"t-01: runs {f.worse}")
    assert all(ck == f.good for n, ck in runs(p).items() if n != "t-01")


# ---------------------------------------------------------------- 2. only rows this rollout wrote are its own


@pytest.mark.parametrize("manual", ["worse_then_candidate", "candidate_in_the_rollouts_row"])
def test_an_abort_never_takes_back_a_promotion_the_rollout_did_not_write(fleet, manual):
    p, f = fleet
    r = begin(p, f)
    ctx = ro._context(p, WS, r.id, member_id=f.alice, allow_fakes=True)
    ro._begin(ctx, 0)  # the stage began (recorded), then the run stopped before its own promotion
    canary = stations(p)[0]
    w = wiring_for(template(p, f), canary.name)
    for ck in [f.worse, f.good2] if manual == "worse_then_candidate" else [f.good2]:
        pm.promote(p, ck, station=canary.name, member_id=f.alice, workspace_id=WS, wiring=w, allow_fakes=True)
    rows = len(history(p.meta, WS, canary.id).rows)
    assert ro.status(p, r.id, workspace_id=WS).stages[0][0]["state"] == "moved_on"
    rep = ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    assert rep.status == "rolled_back" and rep.not_restored == []
    assert runs(p)[canary.name] == f.good2 and len(history(p.meta, WS, canary.id).rows) == rows  # untouched
    end = events(p, r.id, ro.END_EVENT)[-1]
    assert end.data["rollback"][0]["result"].startswith("not switched by this rollout")


def test_a_resume_never_adopts_a_promotion_someone_else_wrote_in_its_row(fleet):
    p, f = fleet
    r = begin(p, f)
    ro._begin(ro._context(p, WS, r.id, member_id=f.alice, allow_fakes=True), 0)
    canary = stations(p)[0]
    pm.promote(
        p,
        f.good2,
        station=canary.name,
        member_id=f.alice,
        workspace_id=WS,
        wiring=wiring_for(template(p, f), canary.name),
        allow_fakes=True,
    )
    calls = []
    rep = run(p, f, r, seeded(calls=calls))
    assert rep.status == "halted" and calls == [] and any("moved on" in x for x in rep.reasons), rep.reasons


# ---------------------------------------------------------------- 3. a check under another rule is never reused


def test_a_looser_check_of_the_same_promotion_never_stands_in_for_the_rollouts_own(fleet, monkeypatch):
    p, f = fleet
    from _helpers.judge_kit import sim_truth_id

    r = begin(p, f)
    real = pm.check_regression

    def stop(*a, **k):
        raise SystemExit("stopped before the canary's check")

    monkeypatch.setattr(pm, "check_regression", stop)
    with pytest.raises(SystemExit):
        run(p, f, r)
    monkeypatch.setattr(pm, "check_regression", real)
    canary = stations(p)[0]

    def one_fails(platform, plan, **kw):  # the candidate fails one pair of four: a drop of 0.25
        base, n, out = plan.trials[0].checkpoint_id, 0, []
        for s in plan.trials:
            n += s.checkpoint_id != base
            out.append(
                platform.meta.put(
                    Trial(
                        workspace_id=WS,
                        plan_id=plan.id,
                        index=s.index,
                        checkpoint_id=s.checkpoint_id,
                        station_id=s.station_id,
                        initial_condition=s.initial_condition,
                        success=not (s.checkpoint_id != base and n == 1),
                        judge_id=sim_truth_id(platform.meta, WS),
                    )
                )
            )
        return out

    loose = RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.9, "pairs": 4})
    manual = pm.check_regression(
        p,
        station=canary.name,
        member_id=f.alice,
        workspace_id=WS,
        rule=loose,
        wiring=wiring_for(template(p, f), canary.name),
        allow_fakes=True,
        runner=one_fails,
    )
    assert manual.status == "passed" and manual.drop > RULE.max_drop
    assert ro.status(p, r.id, workspace_id=WS).stages[0][0]["state"] == "promoted"  # not a pass for the rollout
    calls = []
    rep = run(p, f, r, seeded(regress={canary.id}, calls=calls))
    assert calls == [canary.id]  # the rollout ran its own check, under its own rule
    assert rep.status == "rolled_back" and set(runs(p).values()) == {f.good}


def test_a_check_under_the_same_rule_and_baseline_is_reused(fleet, monkeypatch):
    p, f = fleet
    r = begin(p, f)
    real = pm.check_regression

    def stop(*a, **k):
        raise SystemExit("stopped before the canary's check")

    monkeypatch.setattr(pm, "check_regression", stop)
    with pytest.raises(SystemExit):
        run(p, f, r)
    monkeypatch.setattr(pm, "check_regression", real)
    canary = stations(p)[0]
    same = pm.check_regression(
        p,
        station=canary.name,
        member_id=f.alice,
        workspace_id=WS,
        rule=RULE,
        wiring=wiring_for(template(p, f), canary.name),
        allow_fakes=True,
        runner=seeded(),
    )
    assert same.status == "passed" and same.event.data["episode_s"] == RULE.episode_s
    calls = []
    rep = run(p, f, r, seeded(calls=calls))
    assert rep.status == "done" and canary.id not in calls


# ---------------------------------------------------------------- 4. a regression goes back to what the station ran


def test_a_regression_brings_the_station_back_to_what_it_ran_before_not_an_older_good_one(fleet):
    p, f = fleet
    canary = stations(p)[0]
    pm.promote(
        p,
        f.good2,
        station=canary.name,
        member_id=f.alice,
        workspace_id=WS,  # unchecked, by hand
        wiring=wiring_for(template(p, f), canary.name),
        allow_fakes=True,
    )
    r = begin(p, f, f.worse)
    rep = run(p, f, r, seeded(regress={canary.id}))
    assert rep.status == "rolled_back" and rep.not_restored == [], (rep.reasons, rep.not_restored)
    assert runs(p)[canary.name] == f.good2 == pointers(p)[canary.name]
    began = p.meta.get(Event, ro._eid(r.id, ro.BEGAN_EVENT, "0"))
    assert began.data["stations"][canary.id]["from_checkpoint_id"] == f.good2
    rows = history(p.meta, WS, canary.id).rows
    assert [(x.action, x.checkpoint_id) for x in rows[-3:]] == [
        ("promote", f.worse),
        ("rollback", f.good),
        ("rollback", f.good2),
    ]
    assert all(ck == f.good for n, ck in runs(p).items() if n != canary.name)


# ---------------------------------------------------------------- 5. a station taken back has its old baseline back


@pytest.mark.parametrize("how", ["passed", "promoted_unchecked"])
def test_a_station_taken_back_keeps_what_it_ran_as_its_baseline(fleet, monkeypatch, how):
    p, f = fleet
    sts = stations(p)
    r = begin(p, f)
    if how == "passed":
        stopped_after_stage(p, f, r, monkeypatch, k=0)  # the canary passed
        taken = [sts[0]]
    else:  # the canary passed and t-02 was promoted, then the run stopped before t-02's check
        real = pm.check_regression
        n = {"checks": 0}

        def stop(*a, **k):
            n["checks"] += 1
            if n["checks"] == 2:
                raise SystemExit("stopped before t-02's check")
            return real(*a, **k)

        monkeypatch.setattr(pm, "check_regression", stop)
        with pytest.raises(SystemExit):
            run(p, f, r)
        monkeypatch.setattr(pm, "check_regression", real)
        taken = sts[:3]
        assert [s["state"] for s in ro.status(p, r.id, workspace_id=WS).stages[1]] == ["promoted", "promoted"]
    rep = ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    assert rep.status == "rolled_back" and rep.not_restored == []
    for s in taken:  # recorded the same way, passed or not: good2 rolled back, good is the good baseline again
        h = history(p.meta, WS, s.id)
        assert (h.rows[-1].action, h.rows[-1].checkpoint_id, h.rows[-1].previous_checkpoint_id) == (
            "rollback",
            f.good,
            f.good2,
        )
        assert h.last_good(exclude=f.worse) == f.good
    canary = sts[0]
    r2 = begin(p, f, f.worse)
    rep = run(p, f, r2, seeded(regress={canary.id}))
    assert rep.status == "rolled_back" and rep.not_restored == []
    check = [e for e in history(p.meta, WS, canary.id).checks if e.data["checkpoint_id"] == f.worse][-1]
    assert check.data["baseline_id"] == f.good and check.data["regressed"] is True
    assert runs(p)[canary.name] == f.good  # never the aborted good2


# ---------------------------------------------------------------- notes: the end record and the pointers


def test_a_finished_rollback_supersedes_a_stale_end_record(fleet, monkeypatch):
    p, f = fleet
    from rplat.improve.checkpoint import CheckpointRefused

    r = begin(p, f)
    stopped_after_stage(p, f, r, monkeypatch, k=0)
    real_verify, real_set = pm.verify_for_station, ro._set

    def verify(platform, ck, *, station, **kw):
        if station.name == "t-01" and ck == f.good:
            raise CheckpointRefused(["seeded: not verifiable for now"])
        return real_verify(platform, ck, station=station, **kw)

    def stop(ctx, **kw):
        if kw.get("status") == "rolled_back":
            raise SystemExit("stopped after the end record")
        return real_set(ctx, **kw)

    monkeypatch.setattr(pm, "verify_for_station", verify)
    monkeypatch.setattr(ro, "_set", stop)
    with pytest.raises(SystemExit):
        ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    monkeypatch.undo()
    first = events(p, r.id, ro.END_EVENT)
    assert len(first) == 1 and first[0].data["not_restored"][0].startswith(f"t-01: runs {f.good2}")
    rep = run(p, f, r)
    assert rep.status == "rolled_back" and rep.not_restored == [] and runs(p)["t-01"] == f.good
    ends = events(p, r.id, ro.END_EVENT)
    assert len(ends) == 2 and ends[1].data["supersedes"] == ends[0].id and list(ends[1].data["not_restored"]) == []
    again = ro.status(p, r.id, workspace_id=WS)
    assert again.not_restored == [] and again.status == "rolled_back"
    assert {s["station"]: s["runs"] for s in ends[1].data["stations"]} == runs(p)  # what every station runs


def test_a_restore_killed_before_its_pointer_is_reconciled_when_the_rollback_finishes(fleet, monkeypatch):
    p, f = fleet
    canary = stations(p)[0]
    real = pm._point_station
    hit = []

    def die(meta, station_id, workspace_id):  # a hard kill between A11's restore row and the station's pointer
        if not hit and pm.history(meta, workspace_id, station_id).current.action == "rollback":
            hit.append(station_id)
            raise SystemExit("killed between the restore row and the pointer")
        return real(meta, station_id, workspace_id)

    monkeypatch.setattr(pm, "_point_station", die)
    r = begin(p, f, f.worse)
    with pytest.raises(SystemExit):
        run(p, f, r, seeded(regress={canary.id}))
    monkeypatch.setattr(pm, "_point_station", real)
    assert hit == [canary.id] and pointers(p)[canary.name] == f.worse and runs(p)[canary.name] == f.good
    rep = run(p, f, r)
    assert rep.status == "rolled_back" and rep.not_restored == []
    assert pointers(p)[canary.name] == f.good


def test_a_promotion_landing_between_the_stage_read_and_the_claim_is_never_adopted(fleet, monkeypatch):
    """The claim is pinned to its row being free: a switch that lands just before it makes the claim fail, and the
    rollout holds instead of calling that row its own."""
    p, f = fleet
    real = ro._claim
    slipped = []

    def claim(ctx, k, sid, slot):
        if not slipped:  # someone promotes the candidate on the canary right before the rollout claims the row
            name = ctx.name(sid)
            slipped.append(
                pm.promote(
                    p,
                    f.good2,
                    station=name,
                    member_id=f.alice,
                    workspace_id=WS,
                    wiring=wiring_for(template(p, f), name),
                    allow_fakes=True,
                )
            )
        return real(ctx, k, sid, slot)

    monkeypatch.setattr(ro, "_claim", claim)
    r = begin(p, f)
    calls = []
    rep = run(p, f, r, seeded(calls=calls))
    canary = stations(p)[0]
    assert rep.status == "halted" and calls == [] and any("moved on" in x for x in rep.reasons), rep.reasons
    assert slipped[0].id == history(p.meta, WS, canary.id).rows[-1].id and not ro._claims(p.meta, WS, r.id, canary.id)
    rep = ro.abort(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True)
    assert runs(p)[canary.name] == f.good2 and rep.not_restored == []  # not the rollout's: untouched
