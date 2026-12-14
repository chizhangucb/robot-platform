"""A sequential test for paired trials: Wald's SPRT on the pairs where the contenders differ.

STEP (Snyder et al. 2025) is CC BY-NC with a patent warning (docs/research/04-step-sequential-test.md), so this is
Wald's 1945 test written from its formulas. Behind ``PairedSprt``, so another test can replace it.

Only discordant pairs carry information. Given one, the candidate is the one that succeeded with probability
``q``. No difference means ``q = 0.5`` whatever the discordance, so the false-alarm bound holds without knowing it.
Two one-sided tests run side by side, each with level ``alpha / 2``:

- plus: ``q = 0.5`` against ``q = q1 > 0.5``, where ``q1 = 0.5 + min_effect / (2 * discordance)`` is the share of
  wins a difference of ``min_effect`` gives at the design discordance. Reaching the upper line says better.
- minus: the mirror, ``q = 1 - q1``. Reaching the upper line says worse.

A test that reaches its lower line has accepted "no difference" against its alternative and stops. One test
rejecting decides at once. Both accepting says no difference of ``min_effect`` or more. Otherwise: continue.
What "no difference" means: the test looks for the win share ``q1`` that a difference of ``min_effect`` gives at an
ASSUMED discordance (the share of pairs where the contenders differ, default 0.5). So ``no_difference`` says "no
difference of ``min_effect`` or more, if about that share of pairs differ". The false-alarm rate does not depend on the
assumption. Power does: if more pairs differ in truth, a difference of ``min_effect`` is a smaller win share than
``q1`` (``0.5 + min_effect / (2 * discordance)``), so the test finds it less often and accepts "no difference" more
often. Simulated at min_effect 0.1, alpha 0.05, beta 0.2: power 0.82 at true discordance 0.5, 0.48 at 0.8, 0.32 at 1.0
(and 1.0 at 0.2). Pass the discordance you expect (``rplat eval compare --discordance``) and keep it with the result.

Wald's bounds are approximate for discrete steps (they overshoot a little); ``simulate`` measures the real error
rates, and ``tests/eval/test_sequential.py`` checks them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_DISCORDANCE = 0.5
DEFAULT_BETA = 0.2


@dataclass(frozen=True)
class SprtDesign:
    alpha: float  # two-sided false-alarm level: each one-sided test runs at alpha / 2
    beta: float  # miss rate at the design effect
    q1: float  # share of candidate wins among differing pairs at the design effect

    def __post_init__(self) -> None:
        if not (0 < self.alpha < 1 and 0 < self.beta < 1 and 0.5 < self.q1 < 1):
            raise ValueError("need 0 < alpha < 1, 0 < beta < 1, 0.5 < q1 < 1")
        if self.beta >= 1 - self.alpha / 2:
            raise ValueError("beta must be below 1 - alpha/2, or the upper line falls below the lower one")

    @property
    def upper(self) -> float:
        return math.log((1 - self.beta) / (self.alpha / 2))

    @property
    def lower(self) -> float:
        return math.log(self.beta / (1 - self.alpha / 2))

    @property
    def step_win(self) -> float:  # plus test, candidate-only pair
        return math.log(2 * self.q1)

    @property
    def step_loss(self) -> float:  # plus test, baseline-only pair
        return math.log(2 * (1 - self.q1))


def design(alpha: float, min_effect: float, discordance: float = DEFAULT_DISCORDANCE,
           beta: float = DEFAULT_BETA) -> SprtDesign:
    """The test for a plan's ``alpha`` and ``min_effect``."""
    if not 0 < min_effect < 1:
        raise ValueError("min_effect must be in (0, 1)")
    psi = min(1.0, max(discordance, min_effect * 1.01))  # q1 stays below 1
    if not 0 < psi <= 1:
        raise ValueError("discordance must be in (0, 1]")
    return SprtDesign(alpha=alpha, beta=beta, q1=0.5 + min_effect / (2 * psi))


@dataclass(frozen=True)
class SprtResult:
    decision: str  # candidate_better | candidate_worse | no_difference | continue
    pairs_used: int  # pairs read up to the stop (all of them when it continues)
    llr_plus: float
    llr_minus: float


class PairedSprt:
    """Feed pairs in plan order with ``update``; ``result`` says where it stands."""

    def __init__(self, d: SprtDesign):
        self.d = d
        self.n = 0
        self.plus = 0.0
        self.minus = 0.0
        self._done_plus: str | None = None  # "reject" | "accept"
        self._done_minus: str | None = None
        self._stop: SprtResult | None = None

    def update(self, baseline_ok: bool, candidate_ok: bool) -> SprtResult:
        if self._stop is not None:
            return self._stop
        self.n += 1
        if baseline_ok != candidate_ok:
            win = candidate_ok
            if self._done_plus is None:
                self.plus += self.d.step_win if win else self.d.step_loss
                self._done_plus = self._terminal(self.plus)
            if self._done_minus is None:
                self.minus += self.d.step_loss if win else self.d.step_win
                self._done_minus = self._terminal(self.minus)
        decision = None
        if self._done_plus == "reject":
            decision = "candidate_better"
        elif self._done_minus == "reject":
            decision = "candidate_worse"
        elif self._done_plus == "accept" and self._done_minus == "accept":
            decision = "no_difference"
        if decision:
            self._stop = SprtResult(decision, self.n, self.plus, self.minus)
            return self._stop
        return self.result()

    def _terminal(self, llr: float) -> str | None:
        if llr >= self.d.upper:
            return "reject"
        if llr <= self.d.lower:
            return "accept"
        return None

    def result(self) -> SprtResult:
        return self._stop or SprtResult("continue", self.n, self.plus, self.minus)


def run(d: SprtDesign, outcomes) -> SprtResult:
    """Run over ``(baseline_ok, candidate_ok)`` pairs in order; stops at the first decision."""
    t = PairedSprt(d)
    for a, b in outcomes:
        t.update(bool(a), bool(b))
    return t.result()


def simulate(d: SprtDesign, *, q: float, discordance: float, n_max: int, reps: int = 4000, seed: int = 0) -> dict:
    """Error rates by simulation. Each pair differs with probability ``discordance``, and then the candidate wins
    with probability ``q``. Returns the share of runs that decided better, worse, no difference, or ran out of
    pairs (``continue``), and the mean pairs used. ``q = 0.5`` is the null: ``candidate_better + candidate_worse``
    is the false-alarm rate. ``q = d.q1`` at design discordance is the design alternative: ``candidate_better`` is
    the power."""
    rng = np.random.default_rng(seed)
    differs = rng.random((reps, n_max)) < discordance
    wins = rng.random((reps, n_max)) < q
    step_p = np.where(differs, np.where(wins, d.step_win, d.step_loss), 0.0)
    step_m = np.where(differs, np.where(wins, d.step_loss, d.step_win), 0.0)
    out = {"candidate_better": 0, "candidate_worse": 0, "no_difference": 0, "continue": 0}
    used = 0
    for i in range(reps):
        res = _first_stop(d, step_p[i], step_m[i])
        out[res.decision] += 1
        used += res.pairs_used
    return {**{k: v / reps for k, v in out.items()}, "mean_pairs": used / reps}


def _first_stop(d: SprtDesign, sp: np.ndarray, sm: np.ndarray) -> SprtResult:
    """The same rule as ``PairedSprt`` over whole arrays: each side stops at its own first line."""
    def terminal(steps):
        c = np.cumsum(steps)
        up, lo = np.flatnonzero(c >= d.upper), np.flatnonzero(c <= d.lower)
        u = int(up[0]) + 1 if up.size else None
        a = int(lo[0]) + 1 if lo.size else None
        if u is not None and (a is None or u <= a):  # a step lands on one line only; ties never occur
            return "reject", u
        if a is not None:
            return "accept", a
        return None, None

    (kp, tp), (km, tm) = terminal(sp), terminal(sm)
    rej = [(t, name) for k, t, name in ((kp, tp, "candidate_better"), (km, tm, "candidate_worse")) if k == "reject"]
    if rej:
        t, name = min(rej)
        return SprtResult(name, t, 0.0, 0.0)
    if kp == "accept" and km == "accept":
        return SprtResult("no_difference", max(tp, tm), 0.0, 0.0)
    return SprtResult("continue", len(sp), 0.0, 0.0)
