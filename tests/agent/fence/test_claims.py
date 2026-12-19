"""A claimed gain is re-run independently (a new training seed, the held-out initial conditions) and rejected if it
does not hold, and the report says so. Fail closed: an unknown tool, a missing budget, an unvalidated judge or an
inconclusive comparison never counts as a win."""

from __future__ import annotations

import pytest
from fence_kit import WS, Boom, FastRunner, call, events, start_run

from rplat.agent import experimenter as X
from rplat.agent.experimenter import (
    HEAD_EVENT,
    RERUN_EVENT,
    RERUN_STARTED_EVENT,
    START_EVENT,
    ExperimentRefused,
)
from rplat.agent.fence import config_key

A = {"steps": 100, "lr": 0.001}
GOOD = {"steps": 400, "lr": 0.003}
K = config_key(GOOD)


def lucky(platform, **more):
    """GOOD scores 4 of 4 on the selection set against the baseline's 2 of 4."""
    return FastRunner(platform, rates={K: 4}, **more)


def test_a_lucky_selection_that_does_not_re_run_is_rejected_and_the_report_says_so(platform, member, judge):
    runner = lucky(platform, rerun={K: (15, 15)})
    rep, _, _ = start_run(platform, member, judge, runner=runner, budget=6)
    for arm in ("experimenter", "grid"):
        a = rep["arms"][arm]
        assert a["end"]["claim"]["config"] == GOOD
        assert a["end"]["claim"]["selection"]["rate"] == 1.0  # it looked like a gain
        rr = a["rerun"]
        assert rr["claimed"] and rr["accepted"] is False
        assert rr["reason"].startswith("rejected: the gain did not hold on the held-out re-run")
        assert rr["comparison"]["decision"] != "candidate_better" or rr["comparison"]["exploratory"]
    assert rep["winner"]["winner"] == "none"
    text = X.render(rep)
    assert "re-run: REJECTED: rejected: the gain did not hold" in text and "winner: none" in text
    # the re-run trained again with the operation layer's seed, not the round's, and ran on held-out seeds only
    seal = events(platform, START_EVENT, rep["run_id"])[0].data["seal"]
    for base, cand, seeds, me, al in runner.compared:
        assert set(seeds) == set(seal["held_out"]["seeds"]) and not set(seeds) & set(seal["selection_seeds"])
        assert (me, al) == (seal["thresholds"]["min_effect"], seal["thresholds"]["alpha"])
    claimed = [r for r in rep["arms"]["experimenter"]["rounds"] if r["config"] == GOOD][0]
    assert rep["arms"]["experimenter"]["rerun"]["checkpoint_id"] != claimed["checkpoint_id"]
    assert len({v["seed"] for v in runner.trained.values()}) == len(runner.trained)


def test_a_gain_that_holds_wins_and_says_by_how_much(platform, member, judge):
    runner = lucky(platform, rerun={K: (5, 25)})
    rep, _, _ = start_run(
        platform,
        member,
        judge,
        runner=runner,
        budget=6,
        replies=[call("run_round_v1", config=A, hypothesis="the smallest first")],
    )
    exp, grid = rep["arms"]["experimenter"], rep["arms"]["grid"]
    assert exp["rerun"]["accepted"] and grid["rerun"]["accepted"]
    c = exp["rerun"]["comparison"]
    assert c["decision"] == "candidate_better" and not c["exploratory"] and c["ci_diff"][0] > 0
    # both held: the head-to-head decides (here inconclusive: the grid's and the experimenter's tie)
    assert rep["winner"]["winner"] == "tie" and "inconclusive" in rep["winner"]["reason"]
    text = X.render(rep)
    assert "HELD" in text and "head-to-head (grid as baseline" in text and "[+" in text


@pytest.mark.parametrize("head,winner", [((5, 25), "experimenter"), ((25, 5), "grid")])
def test_the_head_to_head_decides_between_two_held_gains(platform, member, judge, head, winner):
    runner = lucky(platform, rerun={K: (5, 25), "head": head})
    rep, _, _ = start_run(platform, member, judge, runner=runner, budget=6)
    assert rep["winner"]["winner"] == winner
    assert rep["winner"]["comparison"]["decision"] in ("candidate_better", "candidate_worse")
    assert len(events(platform, HEAD_EVENT, rep["run_id"])) == 1


def test_one_held_gain_wins_over_one_that_did_not(platform, member, judge):
    """The grid's budget of 1 runs the middle point, which is not GOOD: it has no claim; the experimenter's holds."""
    runner = lucky(platform, rerun={K: (5, 25)})
    rep, _, _ = start_run(platform, member, judge, runner=runner, budget=1)
    assert rep["arms"]["grid"]["rerun"]["accepted"] is False
    assert rep["arms"]["experimenter"]["rerun"]["accepted"] is True
    assert rep["winner"]["winner"] == "experimenter"


def test_a_claim_not_above_the_baseline_is_rejected_without_a_re_run(platform, member, judge):
    runner = FastRunner(platform, rates={K: 2})
    rep, _, _ = start_run(
        platform,
        member,
        judge,
        runner=runner,
        budget=1,
        replies=[
            call("run_round_v1", config=GOOD, hypothesis="x"),
            call("claim_gain_v1", round=0, hypothesis="trust me"),
        ],
    )
    rr = rep["arms"]["experimenter"]["rerun"]
    assert rr["claimed"] and not rr["accepted"] and "rejected without a re-run" in rr["reason"]
    assert runner.compared == [] and rep["winner"]["winner"] == "none"


@pytest.mark.parametrize("pairs,table", [(30, (15, 15)), (30, (10, 14)), (4, (0, 4)), (30, (25, 5))])
def test_an_inconclusive_or_exploratory_comparison_never_counts_as_a_win(platform, member, judge, pairs, table):
    runner = lucky(platform, rerun={K: table})
    rep, _, _ = start_run(platform, member, judge, runner=runner, budget=6, pairs=pairs)
    for a in rep["arms"].values():
        assert a["rerun"]["accepted"] is False and a["rerun"]["reason"].startswith("rejected")
    assert rep["winner"]["winner"] == "none"


def test_a_re_run_that_fails_rejects_the_claim(platform, member, judge):
    runner = lucky(platform, rerun={K: (5, 25)}, fail={("compare", 0): Boom("the station went away")})
    rep, _, _ = start_run(platform, member, judge, runner=runner, budget=6)
    exp = rep["arms"]["experimenter"]["rerun"]
    assert not exp["accepted"] and "the re-run failed: Boom: the station went away" in exp["reason"]
    assert rep["arms"]["grid"]["rerun"]["accepted"] and rep["winner"]["winner"] == "grid"


def test_a_re_run_cut_short_is_never_tried_a_second_time(platform, member, judge):
    runner = lucky(platform, rerun={K: (5, 25)}, fail={("compare", 0): KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        start_run(platform, member, judge, runner=runner, budget=6)
    (run,) = events(platform, START_EVENT)
    assert len(events(platform, RERUN_STARTED_EVENT, run.id)) == 1 and not events(platform, RERUN_EVENT, run.id)
    runner.fail = {}
    rep = X.resume(platform, run.id, allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel())
    rr = rep["arms"]["experimenter"]["rerun"]
    assert not rr["accepted"] and "a second re-run would be a second try" in rr["reason"]
    assert len(runner.compared) == 1  # only the grid's re-run ran after the resume


def test_a_comparison_off_the_sealed_thresholds_does_not_confirm(platform, member, judge):
    class Loose(FastRunner):
        def compare(self, baseline_id, candidate_id, seeds, *, min_effect, **kw):
            return super().compare(baseline_id, candidate_id, seeds, min_effect=0.05, **kw)

    runner = Loose(platform, rates={K: 4}, rerun={K: (5, 25)})
    rep, _, _ = start_run(platform, member, judge, runner=runner, budget=6)
    for a in rep["arms"].values():
        assert not a["rerun"]["accepted"] and "are not the sealed ones" in a["rerun"]["reason"]


def test_a_comparison_on_other_seeds_does_not_confirm(platform, member, judge):
    class Elsewhere(FastRunner):
        def compare(self, baseline_id, candidate_id, seeds, **kw):
            return super().compare(baseline_id, candidate_id, [s + 1 for s in seeds], **kw)

    rep, _, _ = start_run(
        platform, member, judge, runner=Elsewhere(platform, rates={K: 4}, rerun={K: (5, 25)}), budget=6
    )
    for a in rep["arms"].values():
        assert not a["rerun"]["accepted"] and "not the sealed set, one pair each" in a["rerun"]["reason"]


def test_an_unvalidated_judge_cannot_score_a_run(platform, member):
    from rplat.schema import Judge

    jid = platform.meta.put(Judge(workspace_id=WS, name="looks right", kind="model", adapter="fake_vlm")).id
    with pytest.raises(ExperimentRefused, match="do not count"):
        start_run(platform, member, jid)
    with pytest.raises(ExperimentRefused, match="no judge"):
        start_run(platform, member, "jdg_0000000000000000")
    with pytest.raises(ExperimentRefused, match="not a judge id"):
        start_run(platform, member, "sim_truth")
    assert not events(platform, START_EVENT)


def test_missing_or_bad_settings_refuse_before_anything_is_recorded(platform, member, judge):
    for over in (
        {"budget": None},
        {"pairs": 0},
        {"min_effect": float("nan")},
        {"alpha": 1.0},
        {"space": {}},
        {"space": {"steps": []}},
        {"space": {"steps": [100, 100]}},
        {"space": {"dropout": [0.1]}},
        {"episode_s": -1.0},
    ):
        with pytest.raises(ExperimentRefused):
            start_run(platform, member, judge, **over)
    with pytest.raises(ExperimentRefused, match="no member"):
        start_run(platform, "mem_0000000000000000", judge)
    assert not events(platform, START_EVENT)


def test_an_unknown_agent_model_is_refused_and_a_fake_needs_allow_fakes(monkeypatch):
    with pytest.raises(ExperimentRefused, match="no agent model"):
        X.make_agent("gpt_whatever", {}, allow_fakes=True)
    with pytest.raises(ExperimentRefused, match="fake"):
        X.make_agent("fake_llm", {}, allow_fakes=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ExperimentRefused, match="cannot run here: needs .*ANTHROPIC_API_KEY"):
        X.make_agent("frontier", {}, allow_fakes=True)


def test_a_model_that_errors_or_babbles_takes_its_turns_and_wins_nothing(platform, member, judge):
    class Broken:
        def complete(self, prompt, system=""):
            raise Boom("no reply")

    rep, _, _ = start_run(platform, member, judge, model=Broken(), budget=1)
    exp = rep["arms"]["experimenter"]
    assert exp["budget_used"] == 0 and exp["turns"] == 7
    assert all(r["reason"].startswith("agent_error: Boom") for r in exp["refused_calls"])
    assert not exp["rerun"]["accepted"]
    assert rep["winner"]["winner"] in ("none", "grid")


def test_a_breached_fence_mid_run_stops_it(platform, member, judge, monkeypatch):
    from rplat.agent import fence

    real = fence.code_digests
    n = {"k": 0}

    def drift():
        n["k"] += 1
        d = dict(real())
        if n["k"] > 3:
            d[next(iter(d))] = "0" * 64
        return d

    monkeypatch.setattr(fence, "code_digests", drift)
    with pytest.raises(X.ExperimentStopped, match="reset_verify_code") as stopped:
        start_run(platform, member, judge, budget=2)
    rep = stopped.value.report
    assert rep is not None and not rep["finished"] and rep["winner"] is None
    assert "not decided yet" in X.render(rep)
