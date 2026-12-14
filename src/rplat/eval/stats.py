"""Binary-outcome statistics for trials: Wilson intervals, paired difference, rule of three, power.

All written from the textbook formulas (Wilson 1927; Newcombe 1998, Stat Med 17:2635, method 10 for paired proportions; McNemar's exact
test). Checked against scipy and against hand-worked values in ``tests/eval/test_stats.py``.

Vocabulary: a *pair* is two trials on the same initial condition, one per contender. ``n10`` pairs have only the
baseline succeed, ``n01`` only the candidate. Difference is candidate minus baseline.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from scipy import stats as _st


def _z(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    return float(_st.norm.ppf(0.5 + level / 2))


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials. With no trials it is (0, 1)."""
    if n < 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return 0.0, 1.0
    z = _z(level)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def rule_of_three(n: int, level: float = 0.95) -> float:
    """Upper bound on a failure (or success) rate when none was seen in ``n`` trials: ``-ln(1 - level) / n``,
    which is about ``3 / n`` at 95%. The honest thing to say about 0 failures in ``n``."""
    if n < 1:
        return 1.0
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    return min(1.0, -math.log(1 - level) / n)


@dataclass(frozen=True)
class Pairs:
    """Counts of paired outcomes. ``n11`` both succeed, ``n10`` baseline only, ``n01`` candidate only, ``n00`` neither."""

    n11: int = 0
    n10: int = 0
    n01: int = 0
    n00: int = 0

    def __post_init__(self) -> None:
        if min(self.n11, self.n10, self.n01, self.n00) < 0:
            raise ValueError("pair counts cannot be negative")

    @property
    def n(self) -> int:
        return self.n11 + self.n10 + self.n01 + self.n00

    @property
    def k_baseline(self) -> int:
        return self.n11 + self.n10

    @property
    def k_candidate(self) -> int:
        return self.n11 + self.n01

    @property
    def p_baseline(self) -> float:
        return self.k_baseline / self.n if self.n else 0.0

    @property
    def p_candidate(self) -> float:
        return self.k_candidate / self.n if self.n else 0.0

    @property
    def diff(self) -> float:
        return self.p_candidate - self.p_baseline

    @property
    def discordance(self) -> float:
        return (self.n10 + self.n01) / self.n if self.n else 0.0


def tally(baseline: Sequence[bool], candidate: Sequence[bool]) -> Pairs:
    """Pair counts from two equal-length outcome lists (pair i is ``baseline[i]``, ``candidate[i]``)."""
    if len(baseline) != len(candidate):
        raise ValueError("a paired comparison needs equal numbers of outcomes on both sides")
    n11 = n10 = n01 = n00 = 0
    for a, b in zip(baseline, candidate):
        if a and b:
            n11 += 1
        elif a:
            n10 += 1
        elif b:
            n01 += 1
        else:
            n00 += 1
    return Pairs(n11, n10, n01, n00)


def paired_diff_interval(pairs: Pairs, level: float = 0.95) -> tuple[float, float, float]:
    """``(difference, low, high)`` for candidate minus baseline, Newcombe's method 10: Wilson intervals for each
    side, combined with the correlation (phi) the pairing gives, with phi's numerator continuity corrected
    (``max(ad - bc - n/2, 0)`` when ``ad > bc``). Without the correction (method 8) a run where every pair agrees
    would get a zero-width interval. With no pairs: ``(0, -1, 1)``. Checked against Newcombe's Table III."""
    n = pairs.n
    if n == 0:
        return 0.0, -1.0, 1.0
    pa, pb = pairs.p_baseline, pairs.p_candidate
    la, ua = wilson(pairs.k_baseline, n, level)
    lb, ub = wilson(pairs.k_candidate, n, level)
    denom = (pairs.k_baseline * (n - pairs.k_baseline) * pairs.k_candidate * (n - pairs.k_candidate)) ** 0.5
    num = pairs.n11 * pairs.n00 - pairs.n10 * pairs.n01
    if num > 0:
        num = max(num - n / 2, 0.0)
    phi = num / denom if denom > 0 else 0.0
    phi = max(-1.0, min(1.0, phi))
    d = pb - pa
    lo_term = (pb - lb) ** 2 + (ua - pa) ** 2 - 2 * phi * (pb - lb) * (ua - pa)
    hi_term = (ub - pb) ** 2 + (pa - la) ** 2 - 2 * phi * (ub - pb) * (pa - la)
    return d, max(-1.0, d - math.sqrt(max(0.0, lo_term))), min(1.0, d + math.sqrt(max(0.0, hi_term)))


def mcnemar_p(pairs: Pairs) -> float:
    """Exact two-sided McNemar p-value: only pairs where the contenders differ say anything."""
    m = pairs.n10 + pairs.n01
    if m == 0:
        return 1.0
    return float(_st.binomtest(pairs.n01, m, 0.5).pvalue)


def pairs_needed(min_effect: float, alpha: float = 0.05, power: float = 0.8, discordance: float = 0.5) -> int:
    """Pairs a fixed-size paired test needs to see a difference of ``min_effect`` (Connor 1987, normal approximation
    to McNemar) when ``discordance`` of the pairs differ between the contenders. Discordance is at least
    ``min_effect`` by construction."""
    if not 0 < min_effect < 1:
        raise ValueError("min_effect must be in (0, 1)")
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError("alpha and power must be in (0, 1)")
    psi = min(1.0, max(discordance, min_effect))
    za, zb = _z(1 - alpha), float(_st.norm.ppf(power))
    rest = max(0.0, psi - min_effect**2)
    return math.ceil((za * math.sqrt(psi) + zb * math.sqrt(rest)) ** 2 / min_effect**2)
