"""Planner conformance: plans use only the tools given; checks answer yes or no with a reason."""

import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import PlanStep, Unsupported

pytestmark = slot_targets("planner")

TOOLS = [{"name": "pick", "description": "pick an object"}, {"name": "place", "description": "place it"}]


def test_tier_is_known(adapter):
    assert adapter.tier in ("none", "rule", "local_vlm", "frontier")


def test_plan_uses_only_given_tools(adapter):
    steps = adapter.plan("pick the ball and place it in the tray", {}, TOOLS)
    assert steps and all(isinstance(s, PlanStep) for s in steps)
    assert {s.skill for s in steps} <= {t["name"] for t in TOOLS}


def test_no_tools_no_steps(adapter):
    assert adapter.plan("pick the ball", {}, []) == []


def test_check_answers_with_a_reason(adapter):
    for ctx in ({"success": True}, {"success": False}, {}):
        ok, why = adapter.check("pick the ball", ctx)
        assert isinstance(ok, bool) and isinstance(why, str) and why
    assert adapter.check("pick the ball", {})[0] is False  # no evidence, no success


def test_freeform(adapter):
    needs(adapter, "freeform")
    assert isinstance(adapter.complete("say hi"), str)


def test_no_freeform_is_refused(adapter):
    lacks(adapter, "freeform")
    with pytest.raises(Unsupported):
        adapter.complete("say hi")
