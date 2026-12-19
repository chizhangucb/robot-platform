"""A11 promotion: a recorded, verified step; a regression check against the recorded baseline; automatic restore of
the last good checkpoint through the same verified path, logged as its own step."""

from __future__ import annotations

import pytest
from _helpers.judge_kit import sim_truth_id
from a10_kit import WS

from rplat.improve.promote import (
    CHECK_EVENT,
    RESTORE_EVENT,
    RESTORE_REFUSED_EVENT,
    CheckRefused,
    PromotionRefused,
    RegressionRule,
    check_regression,
    history,
    promote,
    promotion_id,
    run_plan,
    station_default,
)
from rplat.schema import Checkpoint, Event, Promotion, Station, Trial, new_id

RULE = RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 6})


def seeded(baseline_wins: bool):
    """A trial runner with outcomes fixed in advance: the baseline always succeeds and the candidate always fails
    (a seeded regression), or both succeed."""

    def run(platform, plan, **kw):
        base = min(plan.trials, key=lambda s: s.index).checkpoint_id  # pair 0 runs the baseline first
        return [
            platform.meta.put(
                Trial(
                    workspace_id=plan.workspace_id,
                    plan_id=plan.id,
                    index=s.index,
                    checkpoint_id=s.checkpoint_id,
                    station_id=s.station_id,
                    initial_condition=s.initial_condition,
                    success=True if not baseline_wins else s.checkpoint_id == base,
                    judge_id=sim_truth_id(platform.meta, plan.workspace_id),
                )
            )
            for s in plan.trials
        ]

    return run


def tamper(p, ck_id):
    ck = p.meta.get(Checkpoint, ck_id)
    p.blob.put(ck.artifact_key, p.blob.get(ck.artifact_key)[:-1] + b"\x01")


def kw(pr):
    return dict(member_id=pr.member, workspace_id=WS, allow_fakes=True)


def station_of(p):
    return next(s for s in p.meta.find(Station, name="sim6") if s.workspace_id == WS)


def test_promote_records_the_step_and_the_baseline(pair):
    p, pr = pair
    a = promote(p, pr.good, **kw(pr))
    b = promote(p, pr.worse, **kw(pr))
    st = station_of(p)
    assert (a.id, a.action, a.previous_checkpoint_id) == (promotion_id(WS, st.id, 0), "promote", None)
    assert (b.id, b.action, b.previous_checkpoint_id) == (promotion_id(WS, st.id, 1), "promote", pr.good)
    assert b.approved_by == pr.member
    assert p.meta.get(Station, st.id).live_checkpoint_id == pr.worse == station_default(p.meta, WS, st.id)


def test_a_seeded_regression_restores_the_last_good_checkpoint_and_logs_it(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    bad = promote(p, pr.worse, **kw(pr))
    res = check_regression(p, rule=RULE, runner=seeded(baseline_wins=True), **kw(pr))
    assert res.status == "regressed" and res.drop == pytest.approx(1.0)
    assert res.baseline_id == pr.good and res.checkpoint_id == pr.worse
    r = res.restored
    assert (r.action, r.checkpoint_id, r.previous_checkpoint_id, r.comparison_id) == (
        "rollback",
        pr.good,
        pr.worse,
        res.comparison.id,
    )
    st = station_of(p)
    assert station_default(p.meta, WS, st.id) == pr.good == p.meta.get(Station, st.id).live_checkpoint_id
    ev = res.restore_event
    assert ev.type == RESTORE_EVENT and ev.data["from_checkpoint_id"] == pr.worse
    assert ev.data["to_checkpoint_id"] == pr.good and ev.data["regressed_promotion_id"] == bad.id
    assert "drop +1.000 above max_drop 0.1" in ev.data["reason"]
    check = p.meta.get(Event, res.event.id)
    assert check.type == CHECK_EVENT and check.data["regressed"] is True and check.data["baseline_id"] == pr.good
    h = history(p.meta, WS, st.id)
    assert [x.action for x in h.rows] == ["promote", "promote", "rollback"]
    assert h.last_good() == pr.good and not h.is_good(1)


def test_a_check_that_passes_restores_nothing_and_marks_the_promotion_good(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    res = check_regression(p, rule=RULE, runner=seeded(baseline_wins=False), **kw(pr))
    assert res.status == "passed" and res.restored is None
    st = station_of(p)
    assert history(p.meta, WS, st.id).last_good() == pr.worse
    assert station_default(p.meta, WS, st.id) == pr.worse


def test_restore_goes_through_start_verification_and_a_tampered_target_is_refused(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    run = seeded(baseline_wins=True)

    def tampered_during_the_trials(platform, plan, **k):
        out = run(platform, plan, **k)
        tamper(platform, pr.good)  # the restore target no longer matches its recorded sha256
        return out

    res = check_regression(p, rule=RULE, runner=tampered_during_the_trials, **kw(pr))
    assert res.status == "regressed" and res.restored is None
    assert res.restore_event.type == RESTORE_REFUSED_EVENT and res.restore_event.severity == "critical"
    assert any("sha256" in r for r in res.restore_event.data["reasons"])
    st = station_of(p)
    assert [x.action for x in history(p.meta, WS, st.id).rows] == ["promote", "promote"]
    with pytest.raises(PromotionRefused, match="regressed and the last good one could not be restored"):
        station_default(p.meta, WS, st.id)


def test_promote_refuses_a_tampered_or_unmeasured_checkpoint_and_records_nothing(pair):
    p, pr = pair
    tamper(p, pr.worse)
    with pytest.raises(PromotionRefused, match="sha256"):
        promote(p, pr.worse, **kw(pr))
    from rplat.improve.checkpoint import TrainRecipe, train_checkpoint
    from a10_kit import recipe_dict

    fresh = train_checkpoint(
        p, revision_id=pr.revision, recipe=TrainRecipe.from_dict(recipe_dict(name="f", steps=3)), member_id=pr.member
    )
    with pytest.raises(PromotionRefused, match="latency"):
        promote(p, fresh.checkpoint.id, **kw(pr))
    assert p.meta.find(Promotion) == []


def test_promote_refuses_bad_ids_a_foreign_comparison_and_the_current_default(pair):
    p, pr = pair
    for ck, mem in (("ck_x", pr.member), (pr.good, "someone")):
        with pytest.raises(PromotionRefused):
            promote(p, ck, member_id=mem, workspace_id=WS, allow_fakes=True)
    with pytest.raises(PromotionRefused, match="no comparison"):
        promote(p, pr.good, comparison_id=new_id("cmp"), **kw(pr))
    promote(p, pr.good, **kw(pr))
    with pytest.raises(PromotionRefused, match="already"):
        promote(p, pr.good, **kw(pr))
    with pytest.raises(PromotionRefused, match="not enrolled"):
        promote(p, pr.worse, member_id=pr.member, workspace_id=new_id("ws"), allow_fakes=True)


def test_a_regression_check_needs_a_stated_metric_and_threshold(pair, tmp_path):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    for rule in (
        RegressionRule.load(tmp_path),  # no settings file
        RegressionRule.from_dict(None),
        RegressionRule.from_dict({"metric": "success_rate"}),
        RegressionRule.from_dict({"max_drop": 0.1}),
        RegressionRule.from_dict({"metric": "reward", "max_drop": 0.1}),
        RegressionRule.from_dict({"metric": "success_rate", "max_drop": float("nan")}),
        RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "auto_restore": False}),
    ):
        assert rule.problems
        with pytest.raises(CheckRefused):
            check_regression(p, rule=rule, runner=seeded(True), **kw(pr))
    assert p.meta.find(Event, type=CHECK_EVENT) == []


def test_settings_file_states_the_rule(tmp_path):
    (tmp_path / "improve.yaml").write_text("regression: {metric: success_rate, max_drop: 0.05, pairs: 4}\n")
    r = RegressionRule.load(tmp_path)
    assert (r.metric, r.max_drop, r.pairs, r.problems) == ("success_rate", 0.05, 4, ())


def test_nothing_to_check_without_a_baseline_or_after_a_restore(pair):
    p, pr = pair
    with pytest.raises(CheckRefused, match="nothing is promoted"):
        check_regression(p, rule=RULE, runner=seeded(True), **kw(pr))
    promote(p, pr.good, **kw(pr))
    with pytest.raises(CheckRefused, match="no recorded baseline: it is the station's starting point"):
        check_regression(p, rule=RULE, runner=seeded(True), **kw(pr))
    promote(p, pr.worse, **kw(pr))
    check_regression(p, rule=RULE, runner=seeded(True), **kw(pr))
    with pytest.raises(CheckRefused, match="restored checkpoint"):
        check_regression(p, rule=RULE, runner=seeded(True), **kw(pr))


def test_an_unjudged_pair_gives_no_verdict_and_restores_nothing(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    run = seeded(baseline_wins=True)

    def one_unjudged(platform, plan, **k):
        out = run(platform, plan, **k)
        t = out[0]
        out[0] = platform.meta.put(t.model_copy(update={"success": None}))
        return out

    res = check_regression(p, rule=RULE, runner=one_unjudged, **kw(pr))
    assert res.status == "incomplete" and res.restored is None
    assert res.event.data["regressed"] is None
    assert station_default(p.meta, WS, station_of(p).id) == pr.worse


def test_a_restore_never_lands_over_a_promotion_made_meanwhile(pair):
    """Interleaving: a person promotes the good checkpoint again between the check and the restore's append. The
    restore reads the moved history and restores nothing; it never points the station back on its own. The station
    runs the newer promotion correctly, so that is logged as superseded (info), not a critical restore_refused
    (CHI-1024)."""
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    meta = p.meta
    real = meta.put_if_unmoved
    fired = []

    def put_if_unmoved(rec, expect):
        if isinstance(rec, Promotion) and rec.action == "rollback" and not fired:
            from rplat.platform import Platform

            fired.append(promote(Platform.ephemeral(pr.home), pr.good, **kw(pr)))
        return real(rec, expect)

    meta.put_if_unmoved = put_if_unmoved
    res = check_regression(p, rule=RULE, runner=seeded(True), **kw(pr))
    assert res.status == "regressed" and res.restored is None and fired
    assert res.restore_event.type == "restore_superseded" and res.restore_event.severity == "info"
    assert "moved on" in res.restore_event.data["reason"] and meta.find(Event, type=RESTORE_REFUSED_EVENT) == []
    rows = history(meta, WS, station_of(p).id).rows
    assert [(x.action, x.checkpoint_id) for x in rows] == [
        ("promote", pr.good),
        ("promote", pr.worse),
        ("promote", pr.good),
    ]


def test_two_promotions_cannot_both_take_the_same_slot(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    meta = p.meta
    real = meta.put_if_unmoved
    fired = []

    def put_if_unmoved(rec, expect):
        if isinstance(rec, Promotion) and not fired:
            from rplat.platform import Platform

            fired.append(promote(Platform.ephemeral(pr.home), pr.worse, **kw(pr)))
        return real(rec, expect)

    meta.put_if_unmoved = put_if_unmoved
    with pytest.raises(PromotionRefused, match="already"):  # read again: worse is the default now
        promote(p, pr.worse, **kw(pr))
    rows = history(meta, WS, station_of(p).id).rows
    assert [x.checkpoint_id for x in rows] == [pr.good, pr.worse]


def test_a_changed_history_row_refuses_the_history(pair):
    p, pr = pair
    a = promote(p, pr.good, **kw(pr))
    p.meta.update(Promotion, a.id, previous_checkpoint_id=pr.worse)
    with pytest.raises(PromotionRefused, match="changed after it was written"):
        promote(p, pr.worse, **kw(pr))


def test_the_check_runs_on_the_station_through_system_0(pair, monkeypatch):
    """The default trial runner is ``run_sim_session`` (health check, start checks, System 0), one episode per trial
    from the plan's initial condition; each trial names its recorded episode."""
    from rplat.schema import Episode
    from rplat.station import loop

    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    calls = []
    real = loop.run_sim_session

    def spy(*a, **k):
        calls.append(k["checkpoint_id"])
        return real(*a, **k)

    monkeypatch.setattr(loop, "run_sim_session", spy)
    rule = RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.5, "pairs": 1, "episode_s": 0.5})
    res = check_regression(p, rule=rule, **kw(pr))
    assert sorted(calls) == sorted([pr.good, pr.worse])
    trials = p.meta.find(Trial, plan_id=res.plan_id)
    assert len(trials) == 2
    for t in trials:
        ep = p.meta.get(Episode, t.episode_id)
        assert ep.initial_condition == t.initial_condition and ep.checkpoint_id == t.checkpoint_id
    assert res.status in ("passed", "regressed")


def test_promotion_code_drives_nothing_itself():
    """promote.py reaches a station only through ``run_sim_session``: it never creates a robot or sends a command."""
    import inspect

    import rplat.improve.promote as mod

    src = inspect.getsource(mod)
    for word in ("slots.create", "send_command", ".command(", "System0(", "ensure_station("):
        assert word not in src
    assert run_plan.__module__ == mod.__name__
