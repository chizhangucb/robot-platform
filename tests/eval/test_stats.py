"""Stats against hand-worked values and scipy."""

import math

import numpy as np
import pytest
from scipy import stats as st

from rplat.eval import stats


def test_wilson_hand_worked():
    # k=8, n=10, z=1.959964: centre (0.8 + z^2/20)/(1 + z^2/10) = 0.99207/1.38415 = 0.71675... half = z*sqrt(0.016+z^2/400)/1.38415
    lo, hi = stats.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)


@pytest.mark.parametrize("n", [1, 7, 30, 200, 5000])
@pytest.mark.parametrize("level", [0.9, 0.95, 0.99])
def test_wilson_matches_scipy(n, level):
    for k in sorted({0, 1, n // 3, n // 2, n - 1, n}):
        ref = st.binomtest(k, n).proportion_ci(confidence_level=level, method="wilson")
        lo, hi = stats.wilson(k, n, level)
        assert lo == pytest.approx(ref.low, abs=1e-9) and hi == pytest.approx(ref.high, abs=1e-9)


def test_wilson_no_trials_says_nothing():
    assert stats.wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.wilson(5, 3)


def test_rule_of_three():
    assert stats.rule_of_three(100) == pytest.approx(0.03, abs=1e-3)  # 3 / n
    assert stats.rule_of_three(100) == pytest.approx(-math.log(0.05) / 100)
    exact = 1 - 0.05 ** (1 / 100)  # exact upper bound for 0 in 100
    assert stats.rule_of_three(100) == pytest.approx(exact, rel=0.02)
    assert stats.rule_of_three(0) == 1.0
    assert stats.rule_of_three(2) == 1.0  # capped


def test_tally_and_paired_counts():
    p = stats.tally([1, 1, 0, 0, 1, 0], [1, 0, 1, 0, 1, 1])
    assert (p.n11, p.n10, p.n01, p.n00) == (2, 1, 2, 1)
    assert p.p_baseline == 0.5 and p.p_candidate == pytest.approx(4 / 6)
    with pytest.raises(ValueError):
        stats.tally([1], [1, 0])


def test_paired_diff_hand_worked():
    # n=100: both 50, baseline only 10, candidate only 25, neither 15. pA=.6 pB=.75 D=.15
    p = stats.Pairs(n11=50, n10=10, n01=25, n00=15)
    d, lo, hi = stats.paired_diff_interval(p)
    assert d == pytest.approx(0.15)
    # phi = (50*15 - 10*25 - 100/2)/sqrt(60*40*75*25) = 450/2121.32 = 0.21213 (continuity corrected)
    # Wilson(60,100) = (0.5020, 0.6906); Wilson(75,100) = (0.6570, 0.8245)
    la, ua = stats.wilson(60, 100)
    lb, ub = stats.wilson(75, 100)
    assert (la, ua) == pytest.approx((0.5020, 0.6906), abs=1e-3)
    assert (lb, ub) == pytest.approx((0.6570, 0.8245), abs=1e-3)
    phi = 450 / math.sqrt(60 * 40 * 75 * 25)
    assert phi == pytest.approx(0.2121, abs=1e-4)
    lo_ref = 0.15 - math.sqrt((0.75 - lb) ** 2 + (ua - 0.6) ** 2 - 2 * phi * (0.75 - lb) * (ua - 0.6))
    hi_ref = 0.15 + math.sqrt((ub - 0.75) ** 2 + (0.6 - la) ** 2 - 2 * phi * (ub - 0.75) * (0.6 - la))
    assert lo == pytest.approx(lo_ref) and hi == pytest.approx(hi_ref)
    assert (lo, hi) == pytest.approx((0.0347, 0.2598), abs=2e-3)  # worked by hand above


def test_paired_diff_degenerate_cases():
    assert stats.paired_diff_interval(stats.Pairs()) == (0.0, -1.0, 1.0)
    d, lo, hi = stats.paired_diff_interval(stats.Pairs(n11=30))  # everyone succeeds on both: no spread to speak of
    assert d == 0 and lo <= 0 <= hi and hi < 0.15
    d, lo, hi = stats.paired_diff_interval(stats.Pairs(n01=40, n00=0))
    assert d == 1.0 and hi == 1.0 and lo > 0.8


def test_paired_interval_covers_true_difference_in_simulation():
    rng = np.random.default_rng(3)
    n, reps, cover = 60, 1500, 0
    # joint truth: P(both)=.4, baseline only=.1, candidate only=.25, neither=.25 -> true D = .15
    probs = [0.4, 0.1, 0.25, 0.25]
    for _ in range(reps):
        c = rng.multinomial(n, probs)
        d, lo, hi = stats.paired_diff_interval(stats.Pairs(*map(int, c)))
        cover += lo <= 0.15 <= hi
    assert 0.92 <= cover / reps <= 0.99


def test_mcnemar_matches_scipy_and_hand():
    p = stats.Pairs(n11=10, n10=2, n01=8, n00=5)
    # exact two-sided: 2 * P(X <= 2), X ~ Bin(10, .5) = 2 * 56/1024
    assert stats.mcnemar_p(p) == pytest.approx(2 * 56 / 1024)
    assert stats.mcnemar_p(p) == pytest.approx(st.binomtest(8, 10, 0.5).pvalue)
    assert stats.mcnemar_p(stats.Pairs(n11=3, n00=3)) == 1.0


def test_pairs_needed_hand_worked():
    # Connor: psi=.3, d=.15: (1.96*sqrt(.3) + .8416*sqrt(.3 - .0225))^2 / .0225
    n = stats.pairs_needed(0.15, 0.05, 0.8, discordance=0.3)
    ref = (1.959964 * math.sqrt(0.3) + 0.841621 * math.sqrt(0.3 - 0.0225)) ** 2 / 0.0225
    assert n == math.ceil(ref)
    assert stats.pairs_needed(0.05) > stats.pairs_needed(0.2)
    with pytest.raises(ValueError):
        stats.pairs_needed(0)


# Newcombe 1998 (Stat Med 17:2635), Table III, method 10. Cells as in the paper: a both, b first only, c second only,
# d neither; the paper's difference is first minus second, here baseline minus candidate.
NEWCOMBE_TABLE_III = [
    ((36, 12, 2, 0), 0.0569, 0.3404),
    ((20, 12, 2, 16), 0.0562, 0.3292),
    ((35, 14, 0, 1), 0.1461, 0.4175),
    ((18, 14, 0, 18), 0.1441, 0.3963),
    ((1, 97, 1, 1), 0.8736, 0.9850),
    ((1, 98, 0, 1), 0.9171, 0.9916),
]


@pytest.mark.parametrize(("cells", "lo", "hi"), NEWCOMBE_TABLE_III)
def test_paired_interval_matches_newcombe_table_three_method_10(cells, lo, hi):
    a, b, c, d = cells
    diff, low, high = stats.paired_diff_interval(stats.Pairs(n11=a, n10=b, n01=c, n00=d))
    assert diff == pytest.approx(-(b - c) / (a + b + c + d))
    assert (-high, -low) == pytest.approx((lo, hi), abs=1e-4)


def test_paired_interval_when_every_pair_agrees_is_not_zero_width():
    # method 8 gives [0, 0] here; the continuity correction on phi gives Wilson-like width
    for cells, half in (((27, 0, 0, 27), 0.0351), ((15, 0, 0, 15), 0.0615)):
        d, lo, hi = stats.paired_diff_interval(stats.Pairs(*cells))
        assert d == 0
        assert (lo, hi) == pytest.approx((-half, half), abs=5e-4)
