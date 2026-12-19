"""A11 stage advisor: three canned A08 comparisons give continue, climb and stop. It only recommends: it writes
nothing and starts nothing, and refuses a comparison that does not check out."""

from __future__ import annotations

import pytest

from a11_kit import Canned, better, same, worse

from rplat.improve.advisor import AdviceRefused, advise, advise_stored
from rplat.schema import Trial, new_id


def test_three_canned_comparisons_give_continue_climb_and_stop():
    b, s, w = better(), same(), worse()
    assert (b.c.decision, s.c.decision, w.c.decision) == ("candidate_better", "no_difference", "candidate_worse")
    assert not (b.c.exploratory or s.c.exploratory or w.c.exploratory)
    got = [
        advise_stored(b.meta, b.c.id, rung_of_candidate=1),
        advise_stored(s.meta, s.c.id, rung_of_candidate=1),
        advise_stored(w.meta, w.c.id, rung_of_candidate=6),
    ]
    assert [a.verdict for a in got] == ["continue", "climb", "stop"]
    assert "still pays" in got[0].reasons[0]
    assert got[1].next_rung == 2 and "climb to rung 2 (bc_large)" in got[1].reasons[0]
    assert "no rung above 6 is built yet" in got[2].reasons[0]
    assert all(a.to_dict()["recommendation_only"] for a in got)


def test_a_stall_on_rung_two_climbs_to_the_upper_rungs_c04():
    w = worse()
    a = advise_stored(w.meta, w.c.id, rung_of_candidate=2)
    assert a.verdict == "climb" and a.next_rung == 3 and "climb to rung 3 (dagger_weighted)" in a.reasons[0]
    assert advise_stored(w.meta, w.c.id, rung_of_candidate="residual_rl").next_rung == 6


def test_a_loss_on_rung_one_climbs():
    w = worse()
    assert advise_stored(w.meta, w.c.id, rung_of_candidate=1).verdict == "climb"


def test_meeting_the_target_stops_but_never_on_a_loss():
    b = better()
    assert advise_stored(b.meta, b.c.id, rung_of_candidate=1, target=0.75).verdict == "stop"
    assert advise_stored(b.meta, b.c.id, rung_of_candidate=1, target=0.9).verdict == "continue"
    w = worse()
    assert advise_stored(w.meta, w.c.id, rung_of_candidate=1, target=0.1).verdict == "climb"


def test_an_exploratory_or_unfinished_comparison_says_continue_never_climb_or_stop():
    small = Canned(6, lambda cand, p: p % 2 == 0, sequential=False)
    assert small.c.exploratory
    a = advise_stored(small.meta, small.c.id, rung_of_candidate=2)
    assert a.verdict == "continue" and "exploratory" in a.reasons[0]


def test_the_advisor_writes_nothing():
    b = better()
    counts = {cls.__name__: len(b.meta.find(cls)) for cls in _all_kinds()}
    advise_stored(b.meta, b.c.id, rung_of_candidate=1)
    assert counts == {cls.__name__: len(b.meta.find(cls)) for cls in _all_kinds()}


def _all_kinds():
    from rplat.schema import Comparison, CostEntry, Event, Promotion, Recipe, Station, TrainingJob, TrialPlan

    return (Comparison, CostEntry, Event, Promotion, Recipe, Station, TrainingJob, Trial, TrialPlan)


def test_the_advisor_module_cannot_start_anything():
    """It imports no training, queue, ledger or promotion code: a recommendation is all it can make."""
    import ast
    import inspect

    import rplat.improve.advisor as mod

    names = {n.module for n in ast.walk(ast.parse(inspect.getsource(mod))) if isinstance(n, ast.ImportFrom)}
    assert not names & {
        "rplat.improve.queue",
        "rplat.improve.checkpoint",
        "rplat.improve.promote",
        "rplat.improve.ledger",
        "rplat.station.loop",
    }


def test_a_comparison_whose_numbers_do_not_recompute_is_refused():
    b = better()
    forged = b.c.model_copy(update={"decision": "no_difference"})
    with pytest.raises(AdviceRefused, match="does not check out"):
        advise(forged, rung_of_candidate=1, plan=b.plan, trials=b.trials, meta=b.meta)
    with pytest.raises(AdviceRefused, match="does not check out"):
        advise(b.c, rung_of_candidate=1, plan=b.plan, trials=b.trials[:-2], meta=b.meta)


def test_guards():
    b = better()
    with pytest.raises(AdviceRefused, match="changed station snapshot"):
        advise(b.c.model_copy(update={"snapshot_digest_ok": False}), rung_of_candidate=1)
    odd = b.c.model_construct(**{**b.c.model_dump(), "decision": "promote"})  # past the schema, as a stand-in might
    with pytest.raises(AdviceRefused, match="unknown decision"):
        advise(odd, rung_of_candidate=1)


@pytest.mark.parametrize("rung", [0, 7, "lerobot policies (ACT first)", None])
def test_an_unbuilt_rung_is_refused(rung):
    b = better()
    with pytest.raises(AdviceRefused):
        advise(b.c, rung_of_candidate=rung)


@pytest.mark.parametrize("target", [0, 1.5, float("nan"), True, "0.5"])
def test_a_bad_target_is_refused(target):
    b = better()
    with pytest.raises(AdviceRefused, match="target"):
        advise(b.c, rung_of_candidate=1, target=target)


def test_trials_without_their_plan_are_refused_and_an_unknown_comparison_too():
    b = better()
    with pytest.raises(AdviceRefused, match="without their plan"):
        advise(b.c, rung_of_candidate=1, trials=b.trials)
    with pytest.raises(AdviceRefused, match="no comparison"):
        advise_stored(b.meta, new_id("cmp"), rung_of_candidate=1)
