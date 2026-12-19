"""The sequential test: boundaries by hand, scalar and array forms agree, simulated error rates."""

import math

import numpy as np
import pytest

from rplat.eval import sequential as sq


def test_design_boundaries_by_hand():
    d = sq.design(alpha=0.05, min_effect=0.1, discordance=0.5, beta=0.2)
    assert d.q1 == pytest.approx(0.6)
    assert d.upper == pytest.approx(math.log(0.8 / 0.025))  # 3.4657
    assert d.lower == pytest.approx(math.log(0.2 / 0.975))  # -1.5841
    assert d.step_win == pytest.approx(math.log(1.2)) and d.step_loss == pytest.approx(math.log(0.8))


def test_design_refuses_nonsense():
    for kw in ({"alpha": 0, "min_effect": 0.1}, {"alpha": 0.05, "min_effect": 0}, {"alpha": 0.05, "min_effect": 1}):
        with pytest.raises(ValueError):
            sq.design(**kw)


def test_every_discordant_win_stops_better_at_the_hand_counted_pair():
    d = sq.design(0.05, 0.1)
    need = math.ceil(d.upper / d.step_win)  # 3.4657 / 0.18232 -> 20
    assert need == 20
    r = sq.run(d, [(False, True)] * 30)
    assert (r.decision, r.pairs_used) == ("candidate_better", need)
    r = sq.run(d, [(True, False)] * 30)
    assert (r.decision, r.pairs_used) == ("candidate_worse", need)


def test_ties_alone_never_decide():
    r = sq.run(sq.design(0.05, 0.1), [(True, True), (False, False)] * 500)
    assert (r.decision, r.pairs_used) == ("continue", 1000)


def test_alternating_wins_and_losses_accept_no_difference():
    d = sq.design(0.05, 0.1)
    r = sq.run(d, [(False, True), (True, False)] * 200)
    assert r.decision == "no_difference"


def test_a_test_that_accepted_early_does_not_block_the_other_from_rejecting():
    d = sq.design(0.05, 0.1)
    t = sq.PairedSprt(d)
    for _ in range(8):  # eight wins: the minus test (candidate worse) reaches its lower line, and is done
        t.update(False, True)
    assert t.result().decision == "continue" and t._done_minus == "accept"
    for _ in range(12):
        res = t.update(False, True)
    assert (res.decision, res.pairs_used) == ("candidate_better", 20)


def test_stop_is_final():
    d = sq.design(0.05, 0.1)
    t = sq.PairedSprt(d)
    res = None
    for _ in range(40):
        res = t.update(False, True)
    assert res.decision == "candidate_better" and res.pairs_used == 20
    assert t.update(True, False) is res


def test_array_form_matches_scalar_form():
    d = sq.design(0.05, 0.1)
    rng = np.random.default_rng(1)
    for _ in range(300):
        q = rng.uniform(0.2, 0.8)
        n = 150
        differs = rng.random(n) < 0.6
        wins = rng.random(n) < q
        pairs = [((not w) if x else True, w if x else True) for x, w in zip(differs, wins)]
        sp = np.array([(d.step_win if w else d.step_loss) if x else 0.0 for x, w in zip(differs, wins)])
        sm = np.array([(d.step_loss if w else d.step_win) if x else 0.0 for x, w in zip(differs, wins)])
        a, b = sq.run(d, pairs), sq._first_stop(d, sp, sm)
        assert (a.decision, a.pairs_used) == (b.decision, b.pairs_used)


def test_false_alarm_rate_under_the_null_is_within_alpha():
    d = sq.design(0.05, 0.1)
    for psi in (0.15, 0.5, 0.9):  # the bound does not depend on the discordance
        r = sq.simulate(d, q=0.5, discordance=psi, n_max=600, reps=3000, seed=11)
        assert r["candidate_better"] + r["candidate_worse"] <= 0.05 + 0.015, (psi, r)


def test_power_at_the_design_effect_and_against_a_worse_candidate():
    d = sq.design(0.05, 0.1)
    up = sq.simulate(d, q=d.q1, discordance=0.5, n_max=800, reps=3000, seed=5)
    assert up["candidate_better"] >= 0.8 - 0.05, up
    assert up["candidate_worse"] <= 0.01
    down = sq.simulate(d, q=1 - d.q1, discordance=0.5, n_max=800, reps=3000, seed=6)
    assert down["candidate_worse"] >= 0.8 - 0.05, down
    big = sq.simulate(d, q=0.8, discordance=0.5, n_max=800, reps=1000, seed=7)
    assert big["candidate_better"] > 0.97 and big["mean_pairs"] < up["mean_pairs"]


def test_no_difference_is_accepted_often_when_there_is_none_and_the_budget_is_long():
    d = sq.design(0.05, 0.1)
    r = sq.simulate(d, q=0.5, discordance=0.5, n_max=2000, reps=1500, seed=9)
    assert r["no_difference"] >= 0.7, r


def test_power_falls_when_true_discordance_is_above_the_assumed_one():
    d = sq.design(0.05, 0.1)  # assumes discordance 0.5
    power = {}
    for psi in (0.2, 0.5, 0.8, 1.0):
        q = 0.5 + 0.1 / (2 * psi)  # a true difference of 0.1 at that discordance
        power[psi] = sq.simulate(d, q=q, discordance=psi, n_max=5000, reps=2000, seed=9)["candidate_better"]
    assert power[0.2] > 0.95 and abs(power[0.5] - 0.82) < 0.05
    assert power[0.8] < 0.6 and power[1.0] < 0.4  # what the docs say
    assert power[0.2] > power[0.5] > power[0.8] > power[1.0]
