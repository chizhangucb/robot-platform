# 04: STEP sequential test (Snyder et al., RSS 2025)

## Summary

- STEP is a sequential test for comparing two policies on binary success/failure, with Type-I error control and a pre-set max trial count.
- Reference code exists (TRI-ML, pip package) but is CC BY-NC 4.0, non-commercial only. Re-implementing from the paper means solving per-step linear programs, not trivial.
- Wald SPRT is simple (a few lines) but needs a fixed effect size and is not a drop-in for "is B better than A".
- Lean: ship SPRT (or a simpler fixed-horizon plan) first, treat STEP as a later option pending licence and effect-size decisions. See Recommendation.

## Findings

- **Paper**: "Is Your Imitation Learning Policy Better than Mine? Policy Comparison with Near-Optimal Stopping", Snyder, Hancock, Badithela, Dixon, Miller, Ambrus, Majumdar, Itkina, Nishimura. RSS XXI, [proceedings page](https://roboticsproceedings.org/rss21/p077.html), [arXiv 2503.10966](https://arxiv.org/abs/2503.10966). Project page: [tri-ml.github.io/step](https://tri-ml.github.io/step).
- **Setup** ([arXiv v4](https://arxiv.org/html/2503.10966v4)):
  - Each trial is binary, z ~ Bernoulli(p) per policy, outcomes paired by trial index, trials i.i.d.
  - H0: p1 <= p0 vs H1: p1 > p0. Test is bidirectional (can also AcceptNull).
- **Statistic and stopping rule** ([v4](https://arxiv.org/html/2503.10966v4)):
  - No scalar statistic. State is (successes of policy 0, successes of policy 1, n).
  - Decision regions (Reject / Accept / Continue) are precomputed offline for each n up to a pre-specified N_max.
  - Regions come from one linear program per step, with a "risk budget" f(n) (uniform alpha/N_max in the paper) spending Type-I error over time. User must choose f.
- **Guarantees** ([v4](https://arxiv.org/html/2503.10966v4)): Type-I error held at alpha over a discretised set of worst-case nulls. No closed-form power guarantee, power is shown empirically. Near-optimality is measured against an oracle SPRT that needs the true parameters.
- **Numbers** ([abstract](https://roboticsproceedings.org/rss21/p077.html)): up to 32% fewer trials than state-of-the-art baselines, more than 160 saved sim rollouts in a multitask case. Per [Table I in v4](https://arxiv.org/html/2503.10966v4), STEP is not always best: e.g. EggplantInBasket (alpha 0.01) stops at 131 vs Lai 125 and SAVI 192; StackCube 225 vs 417 (Lai), 329 (SAVI).
- **Outcome types** ([v4](https://arxiv.org/html/2503.10966v4), [project page](https://tri-ml.github.io/step)): binary only. Partial credit is called a "direct in theory" extension but not implemented. A 2026 follow-up, [N-SCORE, arXiv 2603.13616](https://arxiv.org/abs/2603.13616), targets continuous progress metrics (only the search snippet was read, not the paper).
- **Code** ([repo](https://github.com/TRI-ML/sequentialized_barnard_tests), via `gh api`): Python, `pip install sequentialized_barnard_tests`. README says CC BY-NC 4.0, royalty free for non-commercial use only, "may be covered by patents", contact TRI for commercial licence. [PyPI](https://pypi.org/project/sequentialized-barnard-tests/) lists version 0.0.11 and deps numpy, scipy, matplotlib, tqdm, plus `statistical-comparison-core` and `binomial_cis`. GitHub API reports licence as "Other" (NOASSERTION).
- **Practicality**: README says for n_max above 500 the factory falls back to a Lai baseline because STEP synthesis "can take longer". Implementing the LP-based synthesis from scratch is a real project (discretised nulls, forward propagation, boundary compression per [v4](https://arxiv.org/html/2503.10966v4) Eq. 8-10, Algorithm 1). Estimate: days, plus validation of Type-I control by simulation. Using the repo as a dependency is easy but the licence needs a decision.
- **SPRT fallback** (generic formulas from [Wikipedia SPRT](https://en.wikipedia.org/wiki/Sequential_probability_ratio_test), a secondary source that cites Wald 1945, Ann. Math. Stat. 16(2):117-186. NOT verified against Wald or a textbook; check before building A08):
  - Simple hypotheses H0: theta = theta0 vs H1: theta = theta1. Running sum S_i = S_{i-1} + log Lambda_i, S_0 = 0.
  - Thresholds (approximate, discrete case can overshoot): a = log(beta / (1 - alpha)), b = log((1 - beta) / alpha).
  - Continue while a < S < b. S >= b accepts H1, S <= a accepts H0.
  - Bernoulli form (my substitution of the Bernoulli pmf into the generic formula, not from a source): per-trial log Lambda = x log(q1/q0) + (1 - x) log((1 - q1)/(1 - q0)).
  - Limit: both hypotheses are point values, so you must fix the effect size up front. If the true gap is smaller than the alternative, behaviour is not covered by the guarantee above.
- **Two-policy SPRT, paired, mSPRT**: I did not find a source for a two-sample/paired Bernoulli SPRT or mSPRT form in this pass, so no formulas given. The STEP repo README names [SAVI](https://www.sciencedirect.com/science/article/pii/S0167715223000597) (anytime-valid, Turner and Grunwald) and [Lai 1988](https://projecteuclid.org/journals/annals-of-statistics/volume-16/issue-2/Nearly-Optimal-Sequential-Tests-of-Composite-Hypotheses/10.1214/aos/1176350840.full) as baselines. Not read directly.

## Recommendation

- Ship a simple sequential rule first in A08 (SPRT on a declared effect size, or an anytime-valid test once sourced), behind an interface that can swap in STEP later.
- Do not vendor STEP code without a licence decision (CC BY-NC 4.0, possible patents). If rplat stays non-commercial internal, using the pip package may be fine, but Chi should decide.
- Trial plans should require n_max, alpha, and effect size as explicit fields so either method plugs in.

## Still unknown

- Whether a correct two-sample Bernoulli SPRT (paired or unpaired) can be sourced, and its Type-I behaviour when the true gap differs from the design gap.
- Exact SAVI and Lai formulas (not read).
- Whether TRI would grant a commercial licence, and what the patent note covers.
- Whether the paper's partial-credit remark or N-SCORE fits rplat episodes (N-SCORE paper not read).
- Last 37k characters of the arXiv v4 HTML (appendix) were not read.

## Links

- https://arxiv.org/abs/2503.10966
- https://arxiv.org/html/2503.10966v4
- https://roboticsproceedings.org/rss21/p077.html
- https://tri-ml.github.io/step
- https://github.com/TRI-ML/sequentialized_barnard_tests
- https://pypi.org/project/sequentialized-barnard-tests/
- https://en.wikipedia.org/wiki/Sequential_probability_ratio_test
- https://arxiv.org/abs/2603.13616
- https://www.sciencedirect.com/science/article/pii/S0167715223000597
- https://projecteuclid.org/journals/annals-of-statistics/volume-16/issue-2/Nearly-Optimal-Sequential-Tests-of-Composite-Hypotheses/10.1214/aos/1176350840.full
