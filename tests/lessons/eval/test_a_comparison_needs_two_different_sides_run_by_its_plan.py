"""Lesson: a comparison of a contender with itself, or with one the plan never ran, proves nothing (F11 review)."""

import pytest

from rplat.eval.compare import ResultError, compare, validate_comparison
from rplat.schema import Comparison, new_id


def test_same_id_on_both_sides_is_refused_before_and_after_the_run(world):
    plan = world.plan(10)
    with pytest.raises(ValueError, match="same id is on both sides"):
        compare(plan, [], world.a, world.a, meta=world.meta)
    c = compare(plan, world.trials(plan, lambda c, p: True), world.a, world.b, meta=world.meta).comparison
    same = Comparison.model_validate({**c.model_dump(), "candidate_id": c.baseline_id})
    with pytest.raises(ValueError, match="same id is on both sides"):
        validate_comparison(same, plan)


def test_a_side_outside_the_plan_is_refused(world):
    plan = world.plan(10)
    c = compare(plan, world.trials(plan, lambda c, p: True), world.a, world.b, meta=world.meta).comparison
    stray = Comparison.model_validate({**c.model_dump(), "baseline_id": new_id("ck")})
    with pytest.raises(ValueError, match="not run by plan"):
        validate_comparison(stray, plan)
    with pytest.raises(ResultError, match="for plan"):
        validate_comparison(Comparison.model_validate({**c.model_dump(), "plan_id": new_id("tp")}), plan)
