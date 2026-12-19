"""Lesson: a trial that ran something other than the plan says is not evidence for the plan; a run too small to
settle the question is labelled exploratory, never presented as a verdict."""

import pytest

from rplat.eval.compare import ResultError, compare
from rplat.schema import InitialCondition, Trial


def test_a_trial_that_ran_another_checkpoint_is_rejected(world):
    plan = world.plan(6)
    trials = world.trials(plan, lambda c, p: True)
    t = trials[0].model_dump()
    t["checkpoint_id"] = trials[1].checkpoint_id
    with pytest.raises(ResultError, match="plan says"):
        compare(plan, [Trial.model_validate(t), *trials[1:]], world.a, world.b, meta=world.meta)


def test_a_trial_from_a_different_start_is_rejected(world):
    plan = world.plan(6)
    trials = world.trials(plan, lambda c, p: True)
    t = {**trials[2].model_dump(), "initial_condition": InitialCondition(seed=123)}
    with pytest.raises(ResultError, match="initial condition"):
        compare(plan, [*trials[:2], Trial.model_validate(t), *trials[3:]], world.a, world.b, meta=world.meta)


def test_a_small_run_is_exploratory_whatever_it_shows(world):
    plan = world.plan(8, sequential=False)
    r = compare(plan, world.trials(plan, lambda c, p: c == world.b), world.a, world.b, meta=world.meta)
    assert r.comparison.p_candidate == 1.0 and r.comparison.p_baseline == 0.0
    assert r.comparison.exploratory
