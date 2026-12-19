"""Findings of the builder self-check (Grok pass), each with the test that failed before its fix."""

from __future__ import annotations

import json
import os
import types

import pytest
from fence_kit import FastRunner, events, start_run

from rplat.agent import experimenter as X
from rplat.agent.experimenter import START_EVENT, ExperimentRefused
from rplat.agent.fence import config_key

GOOD = {"steps": 400, "lr": 0.003}
K = config_key(GOOD)


@pytest.mark.parametrize("how", ["repeat_one", "first_half"])
def test_a_re_run_off_the_sealed_held_out_set_does_not_confirm(platform, member, judge, how):
    class Off(FastRunner):
        def compare(self, baseline_id, candidate_id, seeds, **kw):
            seeds = [seeds[0]] * len(seeds) if how == "repeat_one" else seeds[: len(seeds) // 2]
            return super().compare(baseline_id, candidate_id, seeds, **kw)

    rep, _, _ = start_run(platform, member, judge, runner=Off(platform, rates={K: 4}, rerun={K: (5, 25)}), budget=6)
    for a in rep["arms"].values():
        assert not a["rerun"]["accepted"] and "not the sealed set, one pair each" in a["rerun"]["reason"]
    assert rep["winner"]["winner"] == "none"


class Unjudged(FastRunner):
    """GOOD's selection episodes all go unjudged (or the baseline's, with ``base=True``)."""

    def __init__(self, platform, base=False, **kw):
        super().__init__(platform, **kw)
        self.base = base

    def score(self, checkpoint_id, seeds, **kw):
        out = super().score(checkpoint_id, seeds, **kw)
        mine = (
            checkpoint_id == self.baseline_id if self.base else self.trained.get(checkpoint_id, {}).get("config") == K
        )
        if mine:
            out = {**out, "successes": 0, "unjudged_seeds": [int(s) for s in seeds]}
        return out


def test_an_unjudged_selection_score_has_no_rate_and_no_seed_reaches_the_agent(platform, member, judge):
    rep, _, model = start_run(
        platform, member, judge, runner=Unjudged(platform, rates={K: 4}, rerun={K: (5, 25)}), budget=6
    )
    seal = events(platform, START_EVENT, rep["run_id"])[0].data["seal"]
    secret = [str(s) for s in (*seal["selection_seeds"], *seal["held_out"]["seeds"], *seal["final"]["seeds"])]
    for p in model.prompts:
        body = p.split("\n", 1)[1]
        assert not any(s in body for s in secret)
        assert "unjudged_seeds" not in body and "episode_ids" not in body
    good = [r for r in rep["arms"]["experimenter"]["rounds"] if r["config"] == GOOD]
    assert good and good[0]["selection"]["rate"] is None and good[0]["selection"]["unjudged"] == 4
    assert "unjudged: no rate" in X.render(rep)
    for a in rep["arms"].values():  # GOOD was never claimed on an unknown score
        assert a["end"]["claim"] is None or a["end"]["claim"]["config"] != GOOD


def test_an_unjudged_baseline_lets_no_claim_through(platform, member, judge):
    rep, runner, _ = start_run(
        platform, member, judge, runner=Unjudged(platform, base=True, rates={K: 4}, rerun={K: (5, 25)}), budget=6
    )
    assert rep["baseline"]["selection"]["rate"] is None
    for a in rep["arms"].values():
        assert not a["rerun"]["accepted"]
    assert runner.compared == [] and rep["winner"]["winner"] == "none"


@pytest.mark.parametrize("how", ["replaced", "gone"])
def test_a_run_whose_lock_file_is_replaced_or_removed_stops(platform, member, judge, how):
    class Swap(FastRunner):
        def train(self, config, **kw):
            if self.calls["train"] == 0:
                lock = next((platform.home / "experiments").glob("*.lock"))
                os.remove(lock)
                if how == "replaced":
                    lock.write_text("")
            return super().train(config, **kw)

    with pytest.raises(X.ExperimentStopped, match=f"budget: the station's run lock .* (was {how}|is {how})"):
        start_run(platform, member, judge, runner=Swap(platform), budget=2)


def test_a_resume_on_another_station_is_refused(platform, member, judge):
    rep, _, _ = start_run(platform, member, judge, budget=1)
    with pytest.raises(ExperimentRefused, match="sealed for station sim6"):
        X.resume(
            platform,
            rep["run_id"],
            wiring=types.SimpleNamespace(station="sim7", role="follower"),
            allow_fakes=True,
            runner=FastRunner(platform),
            agent=X.FakeExperimenterModel(),
        )


def test_the_code_that_scores_and_decides_is_fenced():
    from rplat.agent.fence import code_files

    files = code_files()
    for f in (
        "rplat/adapters/judge/sim_truth.py",
        "rplat/station/loop.py",
        "rplat/improve/round.py",
        "rplat/eval/compare.py",
        "rplat/safety/system0.py",
    ):
        assert f in files, f
    assert json.dumps(sorted(files))  # plain paths
