import pytest

from rplat import slots
from rplat.eval import plan as P
from rplat.eval.compare import ResultError, compare, save_comparison, settings_of, validate_comparison
from rplat.schema import Comparison, InitialCondition, Trial, new_id


def test_clear_win_is_decided_by_the_sequential_test(world):
    plan = world.plan(40)
    # B wins every pair where they differ: A fails the odd pairs, B always succeeds
    r = compare(plan, world.trials(plan, lambda c, p: c == world.b or p % 2 == 0), world.a, world.b, meta=world.meta)
    c = r.comparison
    assert c.decision == "candidate_better" and not c.exploratory
    assert r.sequential.decision == "candidate_better" and r.sequential.pairs_used == 40  # 20 discordant need 40 pairs
    assert c.n_baseline == c.n_candidate == 40
    assert (c.p_baseline, c.p_candidate) == (0.5, 1.0)
    assert c.ci_diff[0] > 0 and c.ci_diff[0] < 0.5 < c.ci_diff[1] <= 1.0
    assert c.p_value < 1e-4 and c.ci_level == pytest.approx(0.95)
    assert r.pairs.n01 == 20 and r.pairs.n10 == 0


def test_worse_candidate(world):
    plan = world.plan(40)
    r = compare(plan, world.trials(plan, lambda c, p: c == world.a or p % 2 == 0), world.a, world.b, meta=world.meta)
    assert r.comparison.decision == "candidate_worse" and r.comparison.ci_diff[1] < 0


def test_few_pairs_say_continue_and_exploratory(world):
    plan = world.plan(40)
    trials = [t for t in world.trials(plan, lambda c, p: c == world.b) if t.index < 10]  # 5 pairs judged
    r = compare(plan, trials, world.a, world.b, meta=world.meta)
    c = r.comparison
    assert c.decision == "continue" and c.exploratory
    assert r.pairs.n == 5 and r.pairs_pending == 35
    assert any("5 of 40 pairs" in x for x in r.exploratory_reasons)


def test_no_results_yet(world):
    plan = world.plan(10)
    r = compare(plan, [], world.a, world.b, meta=world.meta)
    assert r.comparison.decision == "continue" and r.comparison.exploratory and r.comparison.ci_diff == (-1.0, 1.0)
    assert r.comparison.p_value == 1.0


def test_under_powered_complete_run_is_labelled_exploratory(world):
    plan = world.plan(30, sequential=False)  # 30 pairs, a small effect: nowhere near enough for min_effect 0.1
    r = compare(
        plan,
        world.trials(plan, lambda c, p: c == world.b and p % 3 == 0 or p % 2 == 0),
        world.a,
        world.b,
        meta=world.meta,
    )
    assert r.comparison.exploratory
    assert any("needed to see" in x for x in r.exploratory_reasons)
    assert r.comparison.decision in {"no_difference", "candidate_better"}


def test_fixed_run_with_enough_pairs_is_not_exploratory(world):
    plan = world.plan(900, sequential=False)
    r = compare(
        plan,
        world.trials(plan, lambda c, p: p % 2 == 0 or (c == world.b and p % 5 == 0)),
        world.a,
        world.b,
        meta=world.meta,
    )
    assert not r.comparison.exploratory and r.comparison.decision == "candidate_better"


def test_sequential_plan_that_runs_out_falls_back_to_the_interval_and_says_so(world):
    plan = world.plan(12)  # identical contenders: never reaches a boundary in 12 pairs, or decides no_difference
    r = compare(plan, world.trials(plan, lambda c, p: p % 2 == 0), world.a, world.b, meta=world.meta)
    assert r.comparison.decision == "no_difference" and r.comparison.exploratory
    assert r.pairs.n10 == r.pairs.n01 == 0 and r.comparison.p_value == 1.0


def test_a_result_that_breaks_its_spec_is_rejected(world):
    plan = world.plan(6)
    good = world.trials(plan, lambda c, p: True)
    other_plan = world.plan(6)

    def swap(i, **kw):
        t = good[i]
        return [*good[:i], Trial.model_validate({**t.model_dump(), **kw}), *good[i + 1 :]]

    cases = {
        "belongs to plan": [Trial.model_validate({**good[0].model_dump(), "plan_id": other_plan.id}), *good[1:]],
        "another workspace": swap(0, workspace_id=new_id("ws")),
        "does not have": swap(0, index=99),
        "two results": [*good, good[0]],
        "plan says": swap(0, checkpoint_id=good[1].checkpoint_id),
        "ran on": swap(0, station_id=new_id("sta")),
        "initial condition": swap(0, initial_condition=InitialCondition(seed=777)),
        "judged by": swap(0, judge_id=new_id("jdg")),
        "one side only": swap(0, in_coverage=True),
    }
    for msg, trials in cases.items():
        with pytest.raises(ResultError, match=msg):
            compare(plan, trials, world.a, world.b, meta=world.meta)


def test_compare_refuses_a_bad_spec(world):
    plan = world.plan(6)
    with pytest.raises(ValueError, match="same id is on both sides"):
        compare(plan, [], world.a, world.a, meta=world.meta)
    with pytest.raises(ValueError, match="not run by plan"):
        compare(plan, [], world.a, new_id("ck"), meta=world.meta)


def test_skipped_check_excludes_the_pair(world):
    plan = world.plan(10)
    trials = world.trials(plan, lambda c, p: c == world.b)
    bad = trials[0].model_copy(update={"exception_ids": (new_id("exc"),)})
    trials[0] = bad
    r = compare(plan, trials, world.a, world.b, meta=world.meta)
    assert r.pairs.n == 9
    assert set(r.comparison.excluded_trial_ids) == {bad.id, trials[1].id}


def test_coverage_is_reported_by_group(world):
    plan = world.plan(8, sequential=False)
    cov = P.Coverage.of(lambda ic: ic.seed < 4)
    trials = P.tag_trials(world.trials(plan, lambda c, p: c == world.b or p % 2 == 0), cov)
    r = compare(plan, trials, world.a, world.b, meta=world.meta)
    assert r.by_coverage["in"]["pairs"] == 4 and r.by_coverage["out"]["pairs"] == 4
    assert r.by_coverage["in"]["diff"] == pytest.approx(0.5)
    assert "untagged" not in r.by_coverage
    assert compare(
        plan, world.trials(plan, lambda c, p: True), world.a, world.b, meta=world.meta
    ).by_coverage.keys() == {"untagged"}


def test_swapping_sides_flips_the_difference(world):
    plan = world.plan(40)
    trials = world.trials(plan, lambda c, p: c == world.b or p % 2 == 0)
    ab, ba = (
        compare(plan, trials, world.a, world.b, meta=world.meta),
        compare(plan, trials, world.b, world.a, meta=world.meta),
    )
    assert ab.pairs.diff == pytest.approx(-ba.pairs.diff)
    lo, hi = ab.comparison.ci_diff
    assert ba.comparison.ci_diff == pytest.approx((-hi, -lo))
    assert ba.comparison.decision == "candidate_worse"


def test_planner_config_against_checkpoint(world):
    plc = new_id("plc")
    plan = P.build_plan(
        workspace_id=world.ws,
        task_id=world.task,
        task_version=1,
        station_id=world.station,
        initial_conditions=world.ics(30),
        checkpoint_ids=[world.a],
        planner_config_ids=[plc],
        judge_id=world.judge,
    )
    trials = [
        Trial(
            workspace_id=world.ws,
            plan_id=plan.id,
            index=s.index,
            checkpoint_id=s.checkpoint_id,
            planner_config_id=s.planner_config_id,
            station_id=s.station_id,
            initial_condition=s.initial_condition,
            success=s.planner_config_id is not None or s.pair % 2 == 0,
            judge_id=plan.judge_id,
        )
        for s in plan.trials
    ]
    r = compare(plan, trials, world.a, plc, meta=world.meta)
    assert r.comparison.candidate_id == plc and r.comparison.decision == "candidate_better"


def test_stored_comparison_is_checked_against_its_plan_and_trials(world):
    plan = world.plan(40)
    trials = world.trials(plan, lambda c, p: c == world.b or p % 2 == 0)
    c = compare(plan, trials, world.a, world.b, meta=world.meta).comparison
    validate_comparison(c, plan, trials, meta=world.meta)  # round trip
    base = c.model_dump()

    def make(**kw):
        return Comparison.model_validate({**base, **kw})

    with pytest.raises(ResultError, match="for plan"):
        validate_comparison(make(plan_id=new_id("tp")), plan)
    with pytest.raises(ValueError, match="same id is on both sides"):
        validate_comparison(make(candidate_id=c.baseline_id), plan)
    with pytest.raises(ValueError, match="not run by plan"):
        validate_comparison(make(candidate_id=new_id("ck")), plan)
    with pytest.raises(ResultError, match="another workspace"):
        validate_comparison(make(workspace_id=new_id("ws")), plan)
    with pytest.raises(ResultError, match="p_candidate"):
        validate_comparison(make(p_candidate=0.9), plan, trials, meta=world.meta)
    with pytest.raises(ResultError, match="decision"):
        validate_comparison(make(decision="no_difference"), plan, trials, meta=world.meta)
    with pytest.raises(ResultError, match="ci_diff"):
        validate_comparison(make(ci_diff=(0.0, 1.0)), plan, trials, meta=world.meta)


def excluded(trials, index):
    return [t.model_copy(update={"exception_ids": (new_id("exc"),)}) if t.index == index else t for t in trials]


def test_one_excluded_pair_does_not_block_a_fixed_plan_decision(world):
    plan = world.plan(900, sequential=False)
    trials = world.trials(plan, lambda c, p: p % 2 == 0 or (c == world.b and p % 5 == 0))
    r = compare(plan, excluded(trials, 0), world.a, world.b, meta=world.meta)
    assert r.pairs.n == 899 and r.pairs_excluded == 1 and r.pairs_pending == 0
    assert r.comparison.decision == "candidate_better" and not r.comparison.exploratory


def test_one_excluded_pair_does_not_block_the_sequential_fallback(world):
    plan = world.plan(12)  # never reaches a boundary: falls back to the interval once every pair is judged or excluded
    trials = world.trials(plan, lambda c, p: p % 2 == 0)
    clean = compare(plan, trials, world.a, world.b, meta=world.meta)
    r = compare(plan, excluded(trials, 0), world.a, world.b, meta=world.meta)
    assert clean.comparison.decision == r.comparison.decision == "no_difference"
    assert r.pairs.n == 11 and r.pairs_excluded == 1
    assert any("reached no boundary" in x for x in r.exploratory_reasons)
    assert not any("pairs judged" in x for x in r.exploratory_reasons)


def test_a_pending_pair_still_means_continue(world):
    plan = world.plan(12)
    trials = [t for t in world.trials(plan, lambda c, p: p % 2 == 0) if t.index != 5]
    r = compare(plan, trials, world.a, world.b, meta=world.meta)
    assert r.comparison.decision == "continue" and r.pairs_pending == 1


def test_a_comparison_made_with_other_settings_validates_with_them(world):
    plan = world.plan(25)
    trials = world.trials(plan, lambda c, p: c == world.b)
    r = compare(plan, trials, world.a, world.b, meta=world.meta, discordance=1.0, beta=0.1)
    assert r.settings["discordance"] == 1.0 and r.settings["beta"] == 0.1
    validate_comparison(r.comparison, plan, trials, meta=world.meta, discordance=1.0, beta=0.1)
    default = compare(plan, trials, world.a, world.b, meta=world.meta).comparison
    assert default.decision != r.comparison.decision or default != r.comparison  # the settings change something here
    with pytest.raises(ResultError):
        validate_comparison(r.comparison, plan, trials, meta=world.meta)  # the defaults do not reproduce it


def test_settings_travel_with_a_saved_comparison(world, tmp_path):
    meta = slots.create("meta", "sqlite", path=str(tmp_path / "m.sqlite"))
    plan = P.freeze(meta, world.plan(25))
    trials = world.trials(plan, lambda c, p: c == world.b)
    r = compare(plan, trials, world.a, world.b, meta=world.meta, discordance=1.0, beta=0.1)
    c = save_comparison(meta, r)
    assert meta.get(Comparison, c.id) == c
    s = settings_of(meta, c.id)
    assert s == {"discordance": 1.0, "beta": 0.1}
    validate_comparison(c, plan, trials, meta=world.meta, **s)
    assert settings_of(meta, new_id("cmp")) == {"discordance": 0.5, "beta": 0.2}


def test_bad_settings_are_refused_before_counting(world):
    plan = world.plan(4)
    for kw in ({"discordance": 0}, {"discordance": 1.2}, {"beta": 0}, {"beta": 1}):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            compare(plan, [], world.a, world.b, meta=world.meta, **kw)


def test_no_difference_from_the_sequential_test_says_what_it_assumed(world):
    plan = world.plan(400)
    # the candidate and the baseline each win every other pair that differs: no lean either way
    r = compare(
        plan,
        world.trials(plan, lambda c, p: p % 4 == 0 if c == world.a else p % 4 == 2),
        world.a,
        world.b,
        meta=world.meta,
    )
    assert r.sequential.decision == "no_difference"
    assert "assuming 0.5 of pairs differ" in r.settings["no_difference_means"]


def test_settings_that_cross_the_sequential_lines_are_refused(world):
    """Codex's reproducer: beta 0.99 at alpha 0.05 put the upper line below the lower, and a run where the baseline
    won every pair came out as candidate_better."""
    plan = world.plan(25)
    trials = world.trials(plan, lambda c, p: c == world.a)  # the baseline wins every pair
    with pytest.raises(ValueError, match="beta must be below"):
        compare(plan, trials, world.a, world.b, meta=world.meta, beta=0.99)
    with pytest.raises(ValueError, match="beta must be below"):
        validate_comparison(
            compare(plan, trials, world.a, world.b, meta=world.meta).comparison,
            plan,
            trials,
            meta=world.meta,
            beta=0.99,
        )
    assert compare(plan, trials, world.a, world.b, meta=world.meta, beta=0.97).comparison.decision == "candidate_worse"
    from rplat.eval import sequential

    with pytest.raises(ValueError, match="beta must be below"):
        sequential.SprtDesign(alpha=0.05, beta=0.99, q1=0.6)
    with pytest.raises(ValueError, match="beta must be below"):
        P.check_settings(alpha=0.5, min_effect=0.1, beta=0.75)
