"""C02 rollouts: a checkpoint moves across ten simulated stations in stages, canary first; a regression is restored
and the checkpoint comes back off every station it reached; anything that is not a passed check holds it."""

from __future__ import annotations

import threading

import pytest
from rollout_kit import WS, seeded, template

from rplat.fleet import rollout as ro
from rplat.improve import promote as pm
from rplat.improve.promote import RegressionRule, history
from rplat.schema import Checkpoint, Event, Rollout, Station, new_id

RULE = RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 4})


def stations(p):
    return sorted((s for s in p.meta.find(Station, workspace_id=WS) if s.template_id), key=lambda s: s.name)


def snapshot_of(p):
    """Every fleet station's promotion rows and pointer, to show which stations changed."""
    return {
        s.name: (
            [(r.id, r.action, r.checkpoint_id) for r in history(p.meta, WS, s.id).rows],
            p.meta.get(Station, s.id).live_checkpoint_id,
        )
        for s in stations(p)
    }


def runs(p):
    return {s.name: history(p.meta, WS, s.id).runnable(s.name)[0] for s in stations(p)}


def go(p, f, ck, *, runner, member=None, **kw):
    r = ro.start(
        p, ck, workspace_id=WS, member_id=member or f.alice, template=template(p, f), rule=RULE, allow_fakes=True, **kw
    )
    return r, ro.advance(p, r.id, workspace_id=WS, member_id=member or f.alice, allow_fakes=True, runner=runner)


def events(p, ro_id, type_):
    return sorted(
        (e for e in p.meta.find(Event, type=type_) if e.data.get("rollout_id") == ro_id), key=lambda e: e.created_at
    )


# ---------------------------------------------------------------- the two outcomes


def test_a_seeded_regression_at_the_canary_stops_the_rollout_and_restores_it(fleet):
    p, f = fleet
    before = snapshot_of(p)
    canary = stations(p)[0]
    calls = []
    r, rep = go(p, f, f.worse, runner=seeded(regress={canary.id}, calls=calls))
    assert rep.status == "rolled_back" and p.meta.get(Rollout, r.id).status == "rolled_back"
    assert calls == [canary.id]  # only the canary was checked
    after = snapshot_of(p)
    assert {n: v for n, v in after.items() if n != canary.name} == {
        n: v for n, v in before.items() if n != canary.name
    }  # no station past the canary changed
    rows = history(p.meta, WS, canary.id).rows
    assert [(x.action, x.checkpoint_id) for x in rows[-2:]] == [("promote", f.worse), ("rollback", f.good)]
    assert runs(p)[canary.name] == f.good == p.meta.get(Station, canary.id).live_checkpoint_id
    assert all(ck == f.good for ck in runs(p).values())
    ended = events(p, r.id, ro.ENDED_STAGE_EVENT)
    assert [e.data["outcome"] for e in ended] == ["regressed"]
    st = ended[0].data["stations"][0]
    assert st["state"] == "regressed" and st["check_event_id"] and st["comparison_id"] and st["drop"] == 1.0
    end = events(p, r.id, ro.END_EVENT)[0]
    assert end.data["status"] == "rolled_back" and list(end.data["not_restored"]) == []
    assert rep.stages[0][0]["state"] == "regressed" and rep.stages[0][0]["runs"] == f.good
    assert all(s["state"] == "waiting" for stage in rep.stages[1:] for s in stage)


def test_a_good_checkpoint_reaches_all_ten_stations_stage_by_stage(fleet):
    p, f = fleet
    calls = []
    r, rep = go(p, f, f.good2, runner=seeded(calls=calls))
    assert rep.status == "done" and [len(s) for s in r.stages] == [1, 2, 4, 3]
    assert set(runs(p).values()) == {f.good2} and len(runs(p)) == 10
    assert calls == [sid for stage in r.stages for sid in stage]  # canary first, then stage by stage
    ended = events(p, r.id, ro.ENDED_STAGE_EVENT)
    assert [e.data["stage"] for e in ended] == [0, 1, 2, 3] and {e.data["outcome"] for e in ended} == {"advanced"}
    for e in ended:  # the comparison that let it advance, for every station
        for s in e.data["stations"]:
            assert s["state"] == "passed" and s["comparison_id"] and s["check_event_id"] and s["promotion_id"]
            assert s["baseline_id"] == f.good and s["drop"] == 0.0 and s["max_drop"] == 0.1
    began = events(p, r.id, ro.BEGAN_EVENT)
    assert [e.data["stage"] for e in began] == [0, 1, 2, 3]
    assert all(e.created_at <= x.created_at for e, x in zip(began, ended))
    started = p.meta.get(Event, ro._eid(r.id, ro.STARTED_EVENT))
    assert started.data["started_by"] == f.alice and started.data["checkpoint_id"] == f.good2
    assert started.data["canary"] == r.stages[0][0] and started.data["rule"]["max_drop"] == 0.1
    for s in stations(p):  # through the promotion path: one promote row each, by who ran it
        row = history(p.meta, WS, s.id).rows[-1]
        assert (row.action, row.checkpoint_id, row.approved_by) == ("promote", f.good2, f.alice)


# ---------------------------------------------------------------- fail closed


@pytest.mark.parametrize("kind", ["incomplete", "error"])
def test_a_check_that_is_incomplete_or_errors_holds_the_stage_by_name(fleet, kind):
    p, f = fleet
    sts = stations(p)
    bad = sts[2]  # stage 2 (two stations): t-02, t-03
    before = snapshot_of(p)
    r, rep = go(p, f, f.good2, runner=seeded(**{kind: {bad.id}}))
    assert rep.status == "halted" and p.meta.get(Rollout, r.id).current_stage == 1
    assert any(bad.name in x for x in rep.reasons), rep.reasons
    if kind == "error":
        assert any("RuntimeError: seeded failure" in x for x in rep.reasons)
    else:
        assert any("incomplete" in x for x in rep.reasons)
    assert events(p, r.id, ro.HELD_EVENT) and not p.meta.try_get(Event, ro._eid(r.id, ro.ENDED_STAGE_EVENT, "1"))
    later = {s.name for stage in r.stages[2:] for s in sts if s.id in stage}
    assert {n: before[n] for n in later} == {n: v for n, v in snapshot_of(p).items() if n in later}
    # resumed with checks that pass: the held stage is checked again and the rollout finishes
    rep = ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded())
    assert rep.status == "done" and set(runs(p).values()) == {f.good2}


def test_a_refused_check_holds_and_never_advances(fleet, monkeypatch):
    p, f = fleet

    def refuse(*a, **k):
        raise pm.CheckRefused("seeded: the rule cannot be read")

    monkeypatch.setattr(pm, "check_regression", refuse)
    r, rep = go(p, f, f.good2, runner=seeded())
    assert rep.status == "halted" and rep.current_stage == 0
    assert "t-01: the regression check did not run: seeded: the rule cannot be read" in rep.reasons
    assert rep.stages[0][0]["state"] == "promoted"  # on the checkpoint, recorded, not yet passed
    assert all(s["state"] == "waiting" for stage in rep.stages[1:] for s in stage)


def test_a_station_that_cannot_be_verified_is_named_and_nothing_starts(fleet, monkeypatch):
    p, f = fleet
    from rplat.improve.checkpoint import CheckpointRefused

    real = pm.verify_for_station

    def verify(platform, ck, *, station, **kw):
        if station.name == "t-05":
            raise CheckpointRefused(["seeded: no measurement on this host"])
        return real(platform, ck, station=station, **kw)

    monkeypatch.setattr(pm, "verify_for_station", verify)
    with pytest.raises(ro.RolloutRefused) as e:
        ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)
    assert e.value.reasons == [
        f"t-05: {f.good2} does not pass its start verification: seeded: no measurement on this host"
    ]
    assert p.meta.find(Rollout) == [] and p.meta.find(Event, type=ro.STARTED_EVENT) == []


def test_a_station_that_cannot_be_promoted_mid_rollout_holds_by_name(fleet, monkeypatch):
    p, f = fleet
    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)
    from rplat.improve.checkpoint import CheckpointRefused

    real = pm.verify_for_station

    def verify(platform, ck, *, station, **kw):  # t-04 stops verifying after the start
        if station.name == "t-04":
            raise CheckpointRefused(["seeded: artifact changed"])
        return real(platform, ck, station=station, **kw)

    monkeypatch.setattr(pm, "verify_for_station", verify)
    rep = ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded())
    assert rep.status == "halted" and rep.current_stage == 2
    assert any("t-04" in x and "seeded: artifact changed" in x for x in rep.reasons), rep.reasons
    assert runs(p)["t-04"] == f.good and all(runs(p)[n] == f.good for n in ("t-05", "t-06", "t-07", "t-08"))


def test_start_refusals_name_every_station_and_write_nothing(fleet):
    p, f = fleet
    t = template(p, f)
    for kw, want in (
        ({"stages": [2, 8]}, "the first stage is the canary"),
        ({"stages": [1, 2]}, "add up to 3"),
        ({"canary": "t-99"}, "canary 't-99' is not one"),
        ({"stations": ["t-01", "nope"]}, "are not in template t's fleet"),
    ):
        with pytest.raises(ro.RolloutRefused, match=want):
            ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=t, rule=RULE, allow_fakes=True, **kw)
    with pytest.raises(ro.RolloutRefused, match="already runs"):
        ro.start(p, f.good, workspace_id=WS, member_id=f.alice, template=t, rule=RULE, allow_fakes=True)
    with pytest.raises(ro.RolloutRefused, match="no checkpoint"):
        ro.start(p, new_id("ck"), workspace_id=WS, member_id=f.alice, template=t, rule=RULE, allow_fakes=True)
    with pytest.raises(ro.RolloutRefused, match="no regression section"):
        ro.start(
            p,
            f.good2,
            workspace_id=WS,
            member_id=f.alice,
            template=t,
            rule=RegressionRule.from_dict(None),
            allow_fakes=True,
        )
    assert p.meta.find(Rollout) == []


def test_a_checkpoint_with_a_recorded_regression_on_a_station_is_refused_there(fleet):
    p, f = fleet
    canary = stations(p)[0]
    go(p, f, f.worse, runner=seeded(regress={canary.id}))
    with pytest.raises(ro.RolloutRefused, match=f"t-01: {f.worse} has a recorded regression there"):
        ro.start(p, f.worse, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)


# ---------------------------------------------------------------- rollback past the canary


def test_a_regression_at_a_later_stage_takes_the_checkpoint_off_every_station_it_reached(fleet):
    p, f = fleet
    sts = stations(p)
    before = snapshot_of(p)
    bad = sts[4]  # stage 3 (four stations): t-04 to t-07
    r, rep = go(p, f, f.good2, runner=seeded(regress={bad.id}))
    assert rep.status == "rolled_back" and rep.not_restored == []
    assert set(runs(p).values()) == {f.good}  # off every station again
    reached = {s.name for s in sts[:7]}
    for s in sts:
        rows = history(p.meta, WS, s.id).rows
        if s.name not in reached:
            assert snapshot_of(p)[s.name] == before[s.name]  # stage 4 never changed
        elif s.id == bad.id:
            assert rows[-1].action == "rollback"  # restored by its own check (A11)
        else:  # passed or not yet checked: the checkpoint it ran before, as a restore of it (it is good again)
            assert (
                rows[-1].action,
                rows[-1].checkpoint_id,
                rows[-1].previous_checkpoint_id,
                rows[-2].checkpoint_id,
            ) == ("rollback", f.good, f.good2, f.good2)
    end = events(p, r.id, ro.END_EVENT)[0]
    assert {b["station"] for b in end.data["rollback"]} == reached
    assert end.data["status"] == "rolled_back"


def test_a_station_whose_restore_is_refused_is_named_never_skipped(fleet):
    p, f = fleet
    canary = stations(p)[0]
    inner = seeded(regress={canary.id})

    def run(platform, plan, **kw):  # the baseline stops verifying after the check's own verification
        out = inner(platform, plan, **kw)
        ck = platform.meta.get(Checkpoint, f.good)
        platform.blob.put(ck.artifact_key, platform.blob.get(ck.artifact_key)[:-1] + b"\x01")
        return out

    r, rep = go(p, f, f.worse, runner=run)
    assert rep.status == "rolled_back" and len(rep.not_restored) == 1
    assert rep.not_restored[0].startswith("t-01: runs nothing (station t-01: its promoted checkpoint")
    assert runs(p)["t-01"] is None
    end = events(p, r.id, ro.END_EVENT)[0]
    assert end.severity == "critical" and list(end.data["not_restored"]) == rep.not_restored


def test_a_station_the_rollback_cannot_restore_is_named(fleet, monkeypatch):
    p, f = fleet
    from rplat.improve.checkpoint import CheckpointRefused

    sts = stations(p)
    bad = sts[3]  # stage 3; t-01 to t-03 passed before it
    inner = seeded(regress={bad.id})
    real = pm.verify_for_station

    def verify(platform, ck, *, station, **kw):
        if station.name == "t-02" and ck == f.good and broken["on"]:
            raise CheckpointRefused(["seeded: the old checkpoint no longer verifies here"])
        return real(platform, ck, station=station, **kw)

    broken = {"on": False}

    def run(platform, plan, **kw):
        if plan.trials[0].station_id == bad.id:
            broken["on"] = True
        return inner(platform, plan, **kw)

    monkeypatch.setattr(pm, "verify_for_station", verify)
    r, rep = go(p, f, f.good2, runner=run)
    assert rep.status == "rolled_back" and len(rep.not_restored) == 1
    assert rep.not_restored[0].startswith(f"t-02: runs {f.good2}; rollback: NOT restored: ")
    assert "seeded: the old checkpoint no longer verifies here" in rep.not_restored[0]
    assert runs(p)["t-02"] == f.good2 and runs(p)["t-01"] == f.good == runs(p)["t-03"]
    end = events(p, r.id, ro.END_EVENT)[0]
    assert end.severity == "critical"


# ---------------------------------------------------------------- interrupted


def test_a_run_interrupted_mid_stage_reports_its_state_and_resumes(fleet):
    p, f = fleet
    sts = stations(p)
    calls = []
    inner = seeded(calls=calls)

    def run(platform, plan, **kw):  # Ctrl-C during the second station's check of stage 2
        if plan.trials[0].station_id == sts[2].id and sts[2].id not in calls:
            calls.append(sts[2].id)
            raise KeyboardInterrupt
        return inner(platform, plan, **kw)

    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)
    with pytest.raises(KeyboardInterrupt):
        ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=run)
    rep = ro.status(p, r.id, workspace_id=WS)
    assert rep.status == "in_progress" and rep.running is False and rep.current_stage == 1
    states = {s["station"]: (s["state"], s["runs"], s["promotion_id"]) for stage in rep.stages for s in stage}
    assert states["t-01"][:2] == ("passed", f.good2) and states["t-02"][:2] == ("passed", f.good2)
    assert states["t-03"][:2] == ("promoted", f.good2) and states["t-03"][2]
    assert all(states[s.name][:2] == ("waiting", f.good) for s in sts[3:])
    for s in sts:  # no station runs a checkpoint its history does not record
        assert p.meta.get(Station, s.id).live_checkpoint_id == history(p.meta, WS, s.id).runnable(s.name)[0]
    rep = ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=run)
    assert rep.status == "done" and set(runs(p).values()) == {f.good2}
    assert calls.count(sts[1].id) == 1 and calls.count(sts[0].id) == 1  # recorded verdicts are never run again
    assert len(events(p, r.id, ro.RUN_EVENT)) == 2


def test_a_crash_between_promote_and_its_check_resumes_from_the_promotion_history(fleet, monkeypatch):
    p, f = fleet
    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)
    real = pm.promote
    n = {"promotes": 0}

    def promote(*a, **k):  # the second station of stage 2 is promoted, then the process dies
        out = real(*a, **k)
        n["promotes"] += 1
        if n["promotes"] == 3:
            raise SystemExit("killed")
        return out

    monkeypatch.setattr(pm, "promote", promote)
    with pytest.raises(SystemExit):
        ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded())
    monkeypatch.setattr(pm, "promote", real)
    rep = ro.status(p, r.id, workspace_id=WS)
    assert [s["state"] for s in rep.stages[1]] == ["promoted", "promoted"]
    rep = ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded())
    assert rep.status == "done"
    for s in stations(p):  # one promotion of the checkpoint per station, never two
        assert sum(x.checkpoint_id == f.good2 for x in history(p.meta, WS, s.id).rows) == 1


def test_a_crash_after_a_stage_ended_record_applies_it_without_checking_again(fleet, monkeypatch):
    p, f = fleet
    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)
    real = ro._set

    def dies(ctx, **kw):
        if kw.get("current_stage") == 1:
            raise SystemExit("killed after the stage-ended record")
        return real(ctx, **kw)

    monkeypatch.setattr(ro, "_set", dies)
    calls = []
    with pytest.raises(SystemExit):
        ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded(calls=calls))
    assert p.meta.try_get(Event, ro._eid(r.id, ro.ENDED_STAGE_EVENT, "0")) is not None
    monkeypatch.setattr(ro, "_set", real)
    rep = ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded(calls=calls))
    assert rep.status == "done" and calls.count(r.stages[0][0]) == 1


def test_a_second_run_of_the_same_rollout_is_refused_while_one_holds_it(fleet):
    p, f = fleet
    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)
    with ro._run_lock(p, WS, r.id) as got:
        assert got
        with pytest.raises(ro.RolloutRefused, match="being run by another process"):
            ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded())
        assert ro.status(p, r.id, workspace_id=WS).running is True
    assert ro.status(p, r.id, workspace_id=WS).running is False


def test_a_regression_recorded_before_the_check_errors_still_rolls_the_fleet_back(fleet, monkeypatch):
    """check_regression records the verdict and restores, then fails: the recorded verdict decides, not the error."""
    p, f = fleet
    bad = stations(p)[1]  # stage 2: t-01 passed, t-03 promoted before t-02's check
    real = pm._log_restore

    def log_then_fail(*a, **k):
        real(*a, **k)
        raise RuntimeError("seeded: failed after the restore was logged")

    monkeypatch.setattr(pm, "_log_restore", log_then_fail)
    r, rep = go(p, f, f.good2, runner=seeded(regress={bad.id}))
    assert rep.status == "rolled_back" and rep.not_restored == [], (rep.status, rep.reasons)
    assert any("seeded: failed after the restore was logged" in x for x in rep.reasons)
    assert set(runs(p).values()) == {f.good}
    assert {p.meta.get(Station, s.id).live_checkpoint_id for s in stations(p)} == {f.good}


def test_a_restore_stopped_after_its_verdict_is_finished_on_resume(fleet, monkeypatch):
    p, f = fleet
    bad = stations(p)[1]
    real = pm._restore

    def die(*a, **k):
        raise SystemExit("seeded: stopped after the verdict, before the restore row")

    monkeypatch.setattr(pm, "_restore", die)
    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=template(p, f), rule=RULE, allow_fakes=True)
    with pytest.raises(SystemExit):
        ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded(regress={bad.id}))
    monkeypatch.setattr(pm, "_restore", real)
    h = history(p.meta, WS, bad.id)
    assert h.rows[-1].checkpoint_id == f.good2 and runs(p)[bad.name] is None  # verdict recorded, no restore
    calls = []
    rep = ro.advance(p, r.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded(calls=calls))
    assert rep.status == "rolled_back" and rep.not_restored == [], (rep.reasons, rep.not_restored)
    assert calls == []  # restored on the stored verdict: no trial ran again
    assert [(x.action, x.checkpoint_id) for x in history(p.meta, WS, bad.id).rows[-2:]] == [
        ("promote", f.good2),
        ("rollback", f.good),
    ]
    assert set(runs(p).values()) == {f.good}
    assert {p.meta.get(Station, s.id).live_checkpoint_id for s in stations(p)} == {f.good}


def test_a_station_switched_after_the_stage_read_it_is_never_overwritten(fleet, monkeypatch):
    """Someone promotes t-02 between the rollout's read and its switch: the switch is refused at the commit."""
    p, f = fleet
    real = pm.promote
    slipped = []

    def promote(platform, ck, *, station, **kw):
        if station == "t-02" and ck == f.good2 and not slipped:
            slipped.append(
                real(
                    platform,
                    f.worse,
                    station=station,
                    member_id=f.alice,
                    workspace_id=WS,
                    wiring=kw["wiring"],
                    allow_fakes=True,
                )
            )
        return real(platform, ck, station=station, **kw)

    monkeypatch.setattr(pm, "promote", promote)
    r, rep = go(p, f, f.good2, runner=seeded())
    assert rep.status == "halted" and rep.current_stage == 1
    assert any(x.startswith("t-02: not switched to") and "history moved on" in x for x in rep.reasons), rep.reasons
    rows = history(p.meta, WS, stations(p)[1].id).rows
    assert rows[-1].id == slipped[0].id and runs(p)["t-02"] == f.worse  # never stacked over
    assert rep.stages[1][0]["state"] == "moved_on"


def test_the_rollback_never_restores_over_a_switch_made_since(fleet, monkeypatch):
    """A later stage regresses; t-01 is switched by someone else between the rollback's read and its restore."""
    p, f = fleet
    sts = stations(p)
    real = pm.restore_to
    slipped = []

    def restore_to(platform, ck, *, station, **kw):
        if station == "t-01" and ck == f.good and not slipped:  # the rollback's restore of t-01
            slipped.append(
                pm.promote(
                    platform,
                    f.worse,
                    station=station,
                    member_id=f.alice,
                    workspace_id=WS,
                    wiring=kw["wiring"],
                    allow_fakes=True,
                )
            )
        return real(platform, ck, station=station, **kw)

    monkeypatch.setattr(pm, "restore_to", restore_to)
    r, rep = go(p, f, f.good2, runner=seeded(regress={sts[3].id}))
    assert rep.status == "rolled_back"
    rows = history(p.meta, WS, sts[0].id).rows
    assert rows[-1].id == slipped[0].id and runs(p)["t-01"] == f.worse  # the rollback did not stack over it
    end = events(p, r.id, ro.END_EVENT)[0]
    t01 = next(x for x in end.data["rollback"] if x["station"] == "t-01")
    assert t01["result"].startswith("NOT restored:") and "history moved on" in t01["result"]
    assert runs(p)["t-02"] == f.good == runs(p)["t-03"]


# ---------------------------------------------------------------- rights and workspace


def test_only_a_person_allowed_to_promote_may_roll_out(fleet):
    p, f = fleet
    t = template(p, f)
    for who, want in (
        (f.oscar, "holds \\['operator'\\]; a rollout needs admin"),
        (f.agent, "is an agent"),
        (new_id("mem"), "is not a member of workspace"),
        ("someone", "not a member id"),
    ):
        with pytest.raises(ro.RolloutRefused, match=want):
            ro.start(p, f.good2, workspace_id=WS, member_id=who, template=t, rule=RULE, allow_fakes=True)
    assert p.meta.find(Rollout) == []
    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=t, rule=RULE, allow_fakes=True)
    for who in (f.oscar, f.agent):  # nor resume or abort one
        with pytest.raises(ro.RolloutRefused):
            ro.advance(p, r.id, workspace_id=WS, member_id=who, allow_fakes=True, runner=seeded())
        with pytest.raises(ro.RolloutRefused):
            ro.abort(p, r.id, workspace_id=WS, member_id=who, allow_fakes=True)
    assert set(runs(p).values()) == {f.good}


def test_a_rollout_only_touches_stations_of_its_own_workspace(fleet):
    from rplat.schema import Member, Role, Workspace, derived_id

    p, f = fleet
    other = new_id("ws")
    p.meta.put(Workspace(id=other, workspace_id=other, name="other"))
    bob = derived_id("mem", other, "user:bob")
    p.meta.put(Member(id=bob, workspace_id=other, kind="person", display_name="bob", login_subject="user:bob"))
    p.meta.put(
        Role(id=derived_id("role", bob, "admin"), workspace_id=other, member_id=bob, name="admin", granted_by=bob)
    )
    t = template(p, f)
    with pytest.raises(ro.RolloutRefused, match=f"template {t.id} is not in workspace {other}"):
        ro.start(p, f.good2, workspace_id=other, member_id=bob, template=t, rule=RULE, allow_fakes=True)
    with pytest.raises(ro.RolloutRefused, match="is not a member of workspace"):  # alice is not a member there
        ro.start(p, f.good2, workspace_id=other, member_id=f.alice, template=t, rule=RULE, allow_fakes=True)
    r = ro.start(p, f.good2, workspace_id=WS, member_id=f.alice, template=t, rule=RULE, allow_fakes=True)
    for call in (
        lambda: ro.advance(p, r.id, workspace_id=other, member_id=bob, allow_fakes=True, runner=seeded()),
        lambda: ro.status(p, r.id, workspace_id=other),
        lambda: ro.abort(p, r.id, workspace_id=other, member_id=bob, allow_fakes=True),
    ):
        with pytest.raises(ro.RolloutRefused, match=f"no rollout {r.id} in workspace {other}"):
            call()
    assert set(runs(p).values()) == {f.good}


def test_two_rollouts_never_hold_one_station(fleet):
    p, f = fleet
    t = template(p, f)
    a = ro.start(
        p,
        f.good2,
        workspace_id=WS,
        member_id=f.alice,
        template=t,
        rule=RULE,
        allow_fakes=True,
        stations=["t-01", "t-02", "t-03"],
    )
    with pytest.raises(ro.RolloutRefused, match=f"rollout {a.id} \\(in_progress\\) already holds stations"):
        ro.start(
            p,
            f.worse,
            workspace_id=WS,
            member_id=f.alice,
            template=t,
            rule=RULE,
            allow_fakes=True,
            stations=["t-03", "t-04"],
        )
    b = ro.start(
        p,
        f.worse,
        workspace_id=WS,
        member_id=f.alice,
        template=t,
        rule=RULE,
        allow_fakes=True,
        stations=["t-04", "t-05"],
    )  # no shared station: fine
    assert ro.advance(p, a.id, workspace_id=WS, member_id=f.alice, allow_fakes=True, runner=seeded()).status == "done"
    assert ro.abort(p, b.id, workspace_id=WS, member_id=f.alice, allow_fakes=True).status == "rolled_back"
    ro.start(
        p,
        f.worse,
        workspace_id=WS,
        member_id=f.alice,
        template=t,
        rule=RULE,
        allow_fakes=True,
        stations=["t-03", "t-04"],
    )  # both finished: the stations are free again


def test_two_starts_at_once_cannot_both_take_a_station(fleet, monkeypatch):
    """The check and the record are one step under the index lock: the second start waits, then sees the first."""
    p, f = fleet
    t = template(p, f)
    inside, release = threading.Event(), threading.Event()
    real = ro._held_by_others
    first = {"done": False}

    def held(*a, **k):
        out = real(*a, **k)
        if not first["done"]:
            first["done"] = True
            inside.set()
            assert release.wait(10)
        return out

    monkeypatch.setattr(ro, "_held_by_others", held)
    got = {}

    def a():
        got["a"] = ro.start(
            p,
            f.good2,
            workspace_id=WS,
            member_id=f.alice,
            template=t,
            rule=RULE,
            allow_fakes=True,
            stations=["t-01", "t-02"],
        )

    th = threading.Thread(target=a)
    th.start()
    assert inside.wait(30)
    res = {}

    def b():
        try:
            res["b"] = ro.start(
                p,
                f.worse,
                workspace_id=WS,
                member_id=f.alice,
                template=t,
                rule=RULE,
                allow_fakes=True,
                stations=["t-02", "t-03"],
            )
        except ro.RolloutRefused as e:
            res["b"] = e

    tb = threading.Thread(target=b)
    tb.start()
    tb.join(1.0)
    assert tb.is_alive()  # waiting for the lock the first start holds
    release.set()
    th.join(30)
    tb.join(30)
    assert isinstance(res["b"], ro.RolloutRefused) and got["a"].id in str(res["b"])
    assert len(p.meta.find(Rollout)) == 1


# ---------------------------------------------------------------- the one path


def test_every_switch_goes_through_the_promotion_path(fleet, monkeypatch):
    p, f = fleet
    canary = stations(p)[0]
    commits = []
    real = pm._commit

    def commit(platform, **kw):
        commits.append((kw["station"].name, kw["action"]))
        return real(platform, **kw)

    monkeypatch.setattr(pm, "_commit", commit)
    go(p, f, f.worse, runner=seeded(regress={canary.id}))
    assert commits == [("t-01", "promote"), ("t-01", "rollback")]
    commits.clear()
    go(p, f, f.good2, runner=seeded())
    assert sorted(commits) == sorted((s.name, "promote") for s in stations(p))
    total = sum(len(history(p.meta, WS, s.id).rows) for s in stations(p))
    assert total == 10 + 2 + 10  # starting points, the canary's promote and restore, the good rollout


def test_the_rollout_module_writes_no_promotion_or_pointer_of_its_own():
    import inspect

    src = inspect.getsource(ro)
    for banned in ("Promotion(", "live_checkpoint_id", "rplat.safety", "run_sim_session(", "System0"):
        assert banned not in src.split('"""', 2)[2], banned  # past the module docstring


def test_status_reads_back_every_field_of_a_finished_rollout(fleet):
    p, f = fleet
    r, rep = go(p, f, f.good2, runner=seeded())
    again = ro.status(p, r.id, workspace_id=WS)
    assert again.to_dict() | {"running": None} == rep.to_dict() | {"running": None}
    assert again.running is False and again.started["started_by"] == f.alice
    assert [e["type"] for e in again.events][:3] == [ro.STARTED_EVENT, ro.RUN_EVENT, ro.BEGAN_EVENT]
    assert again.events[-1]["type"] == ro.END_EVENT and again.events[-1]["status"] == "done"
    assert ro.rollouts(p.meta, WS)[0].id == r.id
    with pytest.raises(ro.RolloutRefused, match="not a rollout id"):
        ro.status(p, "nope", workspace_id=WS)


def test_default_stages():
    assert ro.default_stages(1) == [1]
    assert ro.default_stages(2) == [1, 1]
    assert ro.default_stages(10) == [1, 2, 4, 3]
    assert ro.default_stages(16) == [1, 2, 4, 8, 1]
    with pytest.raises(ro.RolloutRefused):
        ro.default_stages(0)
