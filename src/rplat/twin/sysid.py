"""System identification: fit a twin's physics values to real outcomes, and say honestly how far off it still is.

The fit takes a twin scene, a simulator (a function from scene values and one trial to one outcome number; it lives
in an adapter, this package imports no simulator), the real outcome of every trial, and the parameters to fit with
their bounds. The trials are split once, by a seeded shuffle, into a fit set and a held-out set. Only the fit set is
ever shown to the optimizer or scored while fitting. The held-out set is simulated once, after the fit, with the
fitted values, and its residual is the number that says how good the twin is. A trial whose numbers appear in both
sets is refused, since a copy would leak the answer.

What the result reports, all derived from its own numbers and never stored as a flag:

* ``fit_rms`` and ``heldout_rms``: root mean square residual, outcome units.
* per parameter a status: ``ok``; ``at_bound`` (the fit stopped on a bound, so the true value may lie beyond it);
  ``collinear`` (its estimate correlates more than ``MAX_CORRELATION`` with another parameter's: the trials only
  fix a combination of the two); ``unidentifiable`` (the trials cannot pin it down: its standard error is above
  ``MAX_REL_STD_ERR`` of its allowed range, or the trials do not vary it at all); ``imprecise`` (pinned against its
  range, but its standard error is above ``MAX_REL_VALUE_ERR`` of ``max(|value|, scale)``: see ``ParamSpec.scale``,
  which keeps the rule meaningful for a value at or near 0). A blocker names the rule with the error bar, the value
  and the limit.
* ``converged``: the optimizer's own exit status.
* ``starts_ok`` and ``scatter_n``: how many starts finished, and how many independent starts reached the winning cost
  (the error bar's restart scatter spans them). Both must be at least ``MIN_STARTS``: one start has no scatter, and an
  error bar from the Jacobian alone was too small to trust (review round 1).
* ``sim_config``: what the simulator really ran (time step, gravity, every physics value), when it can say
  (``identify(sim_config=...)``). It is part of the run id, and evidence built on the fit is checked against it.

A fit with any parameter not ``ok``, an optimizer that did not converge or too few starts is not usable: ``apply``
refuses to write it into the scene and ``contact_check`` refuses to make contact evidence from it. A usable fit that
is still too far off on the held-out trials is written, and fails the contact gate: the gate, not this module, judges
the residual. ``check_calibrated`` says whether a scene is still the one a fit made (values, sources, digest, physics).
What a fit writes into the scene carries the source tag ``identified`` and a ref naming the run (``sysid:<run id>``),
the digest of the inputs, so the value can be traced to the result file that holds its residuals.

A run is capped in time (``MAX_SECONDS``, 5 minutes): over it, the run fails with ``SysIdTimeout``.

A saved result is re-checked on load: the residuals, the split, the run id and the pass are recomputed from its numbers.
The run id hashes the fit's own numbers too (fitted values, error bars, predictions, the optimizer's status and the
starts), so a result file edited by hand is refused on load; ``verify`` runs the simulator again to check that the
stored predictions are what the fitted values give, which the file alone cannot show.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from rplat.twin._num import finite, is_whole, whole
from rplat.twin.gates import MAX_TOLERANCE, MIN_CONTACT_SAMPLES, GateError, GateResult, contact_gate
from rplat.twin.scene import Scene, SceneError, check_value

__all__ = ["SysIdError", "SysIdTimeout", "SysIdRefused", "ParamSpec", "SysIdResult", "identify", "apply", "contact_check",
           "check_calibrated", "MAX_SECONDS", "MAX_REL_STD_ERR", "MAX_REL_VALUE_ERR", "MAX_CORRELATION",
           "AT_BOUND_FRACTION", "SOURCE_TAG", "DIFF_STEP", "FTOL", "RESTARTS", "MIN_STARTS", "SCALE_SHARE", "MIN_NOISE_FLOOR"]

MAX_SECONDS = 300.0
MAX_CORRELATION = 0.999  # two parameters whose estimates correlate more than this cannot be told apart: collinear
DIFF_STEP = 0.02  # finite-difference step as a share of a parameter's range; the outcome is only smooth at about this scale
#: a start stops when an accepted step cuts its cost by less than this share. SciPy's 1e-8 kept a start crawling along
#: the mass-friction valley for about 65 evaluations, most of them moving the fit far less than its error bar; at 1e-2
#: a start takes about 40 and the fitted values stay within 0.02 error bars of the old ones (seeds 0 to 5, CHI-996).
#: A start stopped short is still caught: the local search around the winner must find nothing cheaper.
FTOL = 1e-2
RESTARTS = 3  # extra fits from seeded random starts; the best cost wins, and their scatter floors the error bars
MIN_STARTS = 2  # a usable fit needs this many finished starts, and this many reaching its cost: one start has no scatter
MAX_REL_STD_ERR = 0.10  # a standard error above this share of the allowed range means the trials cannot pin it down
MAX_REL_VALUE_ERR = 0.05  # ...and above this share of max(|value|, scale) it is imprecise: two error bars stay inside 10 percent
SCALE_SHARE = 0.1  # a parameter's default scale: this share of its bounds' width (see ParamSpec.scale)
MIN_NOISE_FLOOR = math.sqrt(sys.float_info.min)  # about 1.5e-154: its square is still a normal float, never 0
AT_BOUND_FRACTION = 1e-3  # within this share of the range of a bound counts as on the bound
SOURCE_TAG = "identified"
_CONVERGED = (1, 2, 3, 4)  # scipy least_squares exit statuses that mean converged
Simulator = Callable[[Mapping[str, Any], Mapping[str, float]], float]


class SysIdError(ValueError):
    """Inputs or numbers system ID cannot use: not finite, the wrong type, leaked, out of range."""


class SysIdTimeout(SysIdError):
    """A run went over its time cap."""


class SysIdRefused(RuntimeError):
    """A fit that is not usable (not converged, a parameter on a bound or unidentifiable) asked to write the scene or
    make gate evidence."""


def _num(x: Any, what: str) -> float:
    f = finite(x)
    if f is None:
        raise SysIdError(f"{what} must be a finite number (an int or a float), got {x!r:.60}")
    return f


@dataclass(frozen=True)
class ParamSpec:
    """One value to fit: a scene key (and, for a list value, which element), its bounds and its scale. The start
    point is the scene's own value, which must lie strictly inside the bounds.

    ``scale`` is the parameter's typical magnitude, in its own units, for the precision rule: a fit is ``imprecise``
    when its standard error is above ``MAX_REL_VALUE_ERR`` of ``max(|value|, scale)``. Without it a value of 0 could
    never pass (5 percent of 0 is 0) and a value near 0 would need an error bar near 0. It defaults to ``SCALE_SHARE``
    of the bounds' width (0.0095 kg for a 0.005 to 0.1 kg mass); give it when the parameter's natural size is known."""

    key: str
    lower: float
    upper: float
    index: int | None = None
    scale: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.startswith("physics."):
            raise SysIdError(f"system ID fits physics values only, got {self.key!r}")
        lo, hi = _num(self.lower, f"{self.key} lower bound"), _num(self.upper, f"{self.key} upper bound")
        if not lo < hi:
            raise SysIdError(f"{self.key}: lower bound must be below the upper bound, got {self.lower!r} and {self.upper!r}")
        if self.index is not None and (not is_whole(self.index) or int(self.index) < 0):
            raise SysIdError(f"{self.key}: index must be a whole number of 0 or more, got {self.index!r}")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)
        if self.index is not None:
            object.__setattr__(self, "index", int(self.index))
        sc = SCALE_SHARE * (hi - lo) if self.scale is None else finite(self.scale)
        if sc is None or not sc > 0 or not math.isfinite(sc):
            raise SysIdError(f"{self.key}: scale must be a finite number above 0, got {self.scale!r}")
        object.__setattr__(self, "scale", sc)
        for edge in (lo, hi):  # a bound the scene would refuse as a value (negative mass, ...) is refused here
            try:
                check_value(self.key, edge if self.index is None else [edge])
            except ValueError as e:
                raise SysIdError(f"bound {e}") from None

    @property
    def name(self) -> str:
        return self.key if self.index is None else f"{self.key}[{self.index}]"

    @property
    def span(self) -> float:
        return self.upper - self.lower

    def read(self, scene: Scene) -> float:
        v = scene.get(self.key)
        if self.index is None:
            if isinstance(v, (tuple, list)):
                raise SysIdError(f"{self.key} holds a list: give the index of the element to fit")
            return _num(v, self.key)
        if not isinstance(v, (tuple, list)) or self.index >= len(v):
            raise SysIdError(f"{self.key} has no element {self.index}")
        return _num(v[self.index], self.name)

    def write(self, values: dict[str, Any], x: float) -> None:
        if self.index is None:
            values[self.key] = x
        else:
            cur = list(values[self.key])
            cur[self.index] = x
            values[self.key] = tuple(cur)

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "lower": self.lower, "upper": self.upper, "index": self.index, "scale": self.scale}


def _trial(t: Any, what: str) -> dict[str, float]:
    if not isinstance(t, Mapping) or not t:
        raise SysIdError(f"{what} must be a non-empty mapping of name to number, got {t!r:.60}")
    out = {}
    for k, v in t.items():
        if not isinstance(k, str) or not k:
            raise SysIdError(f"{what}: trial names must be text, got {k!r}")
        out[k] = _num(v, f"{what} {k!r}") + 0.0  # + 0.0 turns -0.0 into 0.0: one number, one fingerprint
    return out


def _fingerprint(t: Mapping[str, float]) -> str:
    return json.dumps(t, sort_keys=True, separators=(",", ":"))


def _rms(x: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        r = float(np.sqrt(np.mean(a ** 2)))
    if not math.isfinite(r):
        raise SysIdError("residual is not finite")
    return r


def _config(cfg: Any) -> dict[str, Any] | None:
    """A simulator's own account of what it ran, as plain JSON (so a saved one compares equal to a fresh one), or
    None. Refused when it is not a non-empty mapping of finite JSON values."""
    if cfg is None:
        return None
    if not isinstance(cfg, Mapping) or not cfg:
        raise SysIdError(f"a sim config is a non-empty mapping, got {cfg!r:.60}")
    try:
        return json.loads(json.dumps(cfg, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise SysIdError(f"a sim config must be plain finite JSON values ({e})") from None


def _outcome(initial: Sequence[float], fitted: Sequence[float], std_err: Sequence[float], max_corr: Sequence[float],
             fit_predicted: Sequence[float], heldout_predicted: Sequence[float], optimizer_status: int, starts_ok: int,
             scatter_n: int, failures: Sequence[str]) -> dict[str, Any]:
    """What a fit found, as plain JSON for the run id: every stored number the usable verdict and the contact gate read
    (values, error bars, correlations, predictions, the optimizer's status, the starts). An inf error bar is None."""
    return {"initial": [float(x) for x in initial], "fitted": [float(x) for x in fitted],
            "std_err": [None if math.isinf(x) else float(x) for x in std_err], "max_corr": [float(x) for x in max_corr],
            "fit_predicted": [float(x) for x in fit_predicted], "heldout_predicted": [float(x) for x in heldout_predicted],
            "optimizer_status": int(optimizer_status), "starts_ok": int(starts_ok), "scatter_n": int(scatter_n),
            "failures": list(failures)}


def _run_id(scene_digest: str, params: Sequence[Mapping[str, Any]], trials: Sequence[Mapping[str, float]],
            observed: Sequence[float], seed: int, holdout: Sequence[int], settings: Sequence[float],
            sim_config: Mapping[str, Any] | None, outcome: Mapping[str, Any]) -> str:
    """The digest of everything that decides the result and everything it found: scene, parameters, trials, outcomes,
    seed, split, the settings (tolerance, noise floor, evaluation cap, restarts), the physics the simulator ran, and the
    fit itself (``_outcome``: fitted values, error bars, predictions, ...). A result file with any of them edited by
    hand no longer matches its run id and is refused on load. Only ``elapsed_s`` is left out: it is the clock, not the
    fit (a run over the cap returns nothing), and the same inputs give the same run id."""
    body = {"scene": scene_digest, "params": list(params), "trials": list(trials), "observed": list(observed),
            "seed": seed, "holdout": sorted(holdout), "settings": list(settings), "sim_config": sim_config,
            "outcome": dict(outcome)}
    return "sysid-" + hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                                allow_nan=False).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class SysIdResult:
    """One system ID run. Checked on construction (and so on load): every number finite, the fit and held-out trials
    disjoint, predictions and observations the same length, fitted values inside their bounds, the held-out set big
    enough for the contact gate, the run id the digest of its own inputs. The residuals, per-parameter status and
    pass are computed from these numbers, never stored."""

    scene_digest: str
    params: tuple[ParamSpec, ...]
    initial: tuple[float, ...]
    fitted: tuple[float, ...]
    std_err: tuple[float, ...]  # one per parameter, outcome-derived (see ``_std_err``); inf when the trials do not vary it
    fit_trials: tuple[Mapping[str, float], ...]
    fit_observed: tuple[float, ...]
    fit_predicted: tuple[float, ...]
    heldout_trials: tuple[Mapping[str, float], ...]
    heldout_observed: tuple[float, ...]
    heldout_predicted: tuple[float, ...]
    optimizer_status: int
    seed: int
    tolerance: float
    run_id: str
    heldout_index: tuple[int, ...]  # which of the caller's trials were held out
    noise_floor: float
    max_evals: int
    restarts: int
    max_corr: tuple[float, ...]  # per parameter: its largest absolute correlation with another fitted parameter
    starts_ok: int  # how many of the ``restarts + 1`` starts (the scene's own plus the random ones) finished
    failures: tuple[str, ...]  # why each failed start, or failed probe, failed (an unstable sim under extreme values)
    scatter_n: int  # how many independent starts reached the winning cost: the error bars' restart scatter spans them
    elapsed_s: float = 0.0
    sim_config: Mapping[str, Any] | None = None  # what the simulator ran at the fitted values, when it can say

    def __post_init__(self) -> None:
        if len(self.params) == 0 or not all(isinstance(p, ParamSpec) for p in self.params):
            raise SysIdError("a result needs at least one fitted parameter")
        if len({p.name for p in self.params}) != len(self.params):
            raise SysIdError("a parameter is fitted twice")
        n = len(self.params)
        for what in ("initial", "fitted", "std_err", "max_corr"):
            vals = getattr(self, what)
            if len(vals) != n:
                raise SysIdError(f"{what} needs {n} numbers, got {len(vals)}")
        object.__setattr__(self, "initial", tuple(_num(x, "initial") for x in self.initial))
        object.__setattr__(self, "fitted", tuple(_num(x, "fitted") for x in self.fitted))
        se = []
        for x in self.std_err:  # inf is a real answer (the trials do not vary the parameter); NaN, 0 and text are not
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) \
                    or math.isnan(float(x)) or not float(x) > 0:
                raise SysIdError(f"std_err must be a number above 0 (inf allowed): an error bar of 0 claims a precision "
                                 f"no fit has, got {x!r}")
            se.append(float(x))
        object.__setattr__(self, "std_err", tuple(se))
        mc = tuple(_num(x, "max_corr") for x in self.max_corr)
        if not all(0 <= x <= 1 + 1e-9 for x in mc):
            raise SysIdError("max_corr must be numbers from 0 to 1")
        object.__setattr__(self, "max_corr", mc)
        nf = _num(self.noise_floor, "noise_floor")
        me, rs = whole(self.max_evals), whole(self.restarts)
        if not nf >= MIN_NOISE_FLOOR or me is None or me < 1 or rs is None or not 0 <= rs <= 20:
            raise SysIdError(f"noise_floor must be {MIN_NOISE_FLOOR:.3g} or more, max_evals a whole number of 1 or more, "
                             "restarts from 0 to 20")
        object.__setattr__(self, "noise_floor", nf)
        object.__setattr__(self, "max_evals", me)
        object.__setattr__(self, "restarts", rs)
        ok = whole(self.starts_ok)
        if ok is None or not 1 <= ok <= rs + 1:
            raise SysIdError(f"starts_ok must be from 1 to {rs + 1}, got {self.starts_ok!r}")
        if isinstance(self.failures, (str, bytes)) or not all(isinstance(f, str) for f in self.failures) \
                or len(self.failures) < rs + 1 - ok:
            raise SysIdError("failures must list a reason for every failed start")
        object.__setattr__(self, "starts_ok", ok)
        object.__setattr__(self, "failures", tuple(self.failures))
        sn = whole(self.scatter_n)
        if sn is None or not 1 <= sn <= ok:
            raise SysIdError(f"scatter_n must be from 1 to starts_ok ({ok}), got {self.scatter_n!r}")
        object.__setattr__(self, "scatter_n", sn)
        object.__setattr__(self, "sim_config", _config(self.sim_config))
        for p, x in zip(self.params, self.fitted):
            if not p.lower <= x <= p.upper:
                raise SysIdError(f"fitted {p.name} = {x!r} is outside its bounds {p.lower}..{p.upper}")
        for side in ("fit", "heldout"):
            trials = tuple(_trial(t, f"{side} trial") for t in getattr(self, f"{side}_trials"))
            obs = tuple(_num(x, f"{side} observed") for x in getattr(self, f"{side}_observed"))
            pred = tuple(_num(x, f"{side} predicted") for x in getattr(self, f"{side}_predicted"))
            if not trials or not len(trials) == len(obs) == len(pred):
                raise SysIdError(f"{side}: trials, observed and predicted must be non-empty and the same length")
            object.__setattr__(self, f"{side}_trials", trials)
            object.__setattr__(self, f"{side}_observed", obs)
            object.__setattr__(self, f"{side}_predicted", pred)
        if len(self.fit_trials) <= n:
            raise SysIdError(f"{len(self.fit_trials)} fit trials cannot fit {n} parameters; need more trials than parameters")
        if len(self.heldout_trials) < MIN_CONTACT_SAMPLES:
            raise SysIdError(f"the held-out set has {len(self.heldout_trials)} trials; the contact gate needs "
                             f"{MIN_CONTACT_SAMPLES}")
        shared = {_fingerprint(t) for t in self.fit_trials} & {_fingerprint(t) for t in self.heldout_trials}
        if shared:
            raise SysIdError("a trial is in both the fit set and the held-out set, so the held-out check is not held out")
        if len({_fingerprint(t) for t in self.fit_trials}) != len(self.fit_trials) or \
                len({_fingerprint(t) for t in self.heldout_trials}) != len(self.heldout_trials):
            raise SysIdError("the same trial is listed twice")
        idx = tuple(whole(i) for i in self.heldout_index)
        if None in idx or len(idx) != len(self.heldout_trials) or len(set(idx)) != len(idx) or min(idx) < 0:
            raise SysIdError("heldout_index must name each held-out trial once")
        object.__setattr__(self, "heldout_index", idx)
        st, seed = whole(self.optimizer_status), whole(self.seed)
        if st is None or seed is None or seed < 0:
            raise SysIdError("optimizer_status and seed must be whole numbers (seed 0 or more)")
        object.__setattr__(self, "optimizer_status", st)
        object.__setattr__(self, "seed", seed)
        tol = _num(self.tolerance, "tolerance")
        if not 0 < tol <= MAX_TOLERANCE["contact"]:
            raise SysIdError(f"tolerance must be above 0 and up to {MAX_TOLERANCE['contact']}, got {self.tolerance!r}")
        object.__setattr__(self, "tolerance", tol)
        el = _num(self.elapsed_s, "elapsed_s")
        if el < 0:
            raise SysIdError("elapsed_s must be 0 or more")
        object.__setattr__(self, "elapsed_s", el)
        if not isinstance(self.scene_digest, str) or len(self.scene_digest) != 64:
            raise SysIdError("scene digest must be a sha256 hex digest")
        # the run id is the digest of the inputs, in the caller's trial order
        total = len(idx) + len(self.fit_trials)
        trials = [None] * total
        obs = [None] * total
        fit_slots = [i for i in range(total) if i not in set(idx)]
        if len(fit_slots) != len(self.fit_trials):
            raise SysIdError("heldout_index is out of range")
        for i, t, o in zip(fit_slots, self.fit_trials, self.fit_observed):
            trials[i], obs[i] = t, o
        for i, t, o in zip(idx, self.heldout_trials, self.heldout_observed):
            trials[i], obs[i] = t, o
        found = _outcome(self.initial, self.fitted, self.std_err, self.max_corr, self.fit_predicted,
                         self.heldout_predicted, st, ok, sn, self.failures)
        want = _run_id(self.scene_digest, [p.as_dict() for p in self.params], trials, obs, seed, idx,
                       (tol, nf, me, rs), self.sim_config, found)
        if self.run_id != want:
            raise SysIdError(f"run id {self.run_id!r} does not match the inputs it should name ({want})")

    # ------------------------------------------------------------ derived, never stored

    @property
    def fit_residuals(self) -> tuple[float, ...]:
        return tuple(p - o for p, o in zip(self.fit_predicted, self.fit_observed))

    @property
    def heldout_residuals(self) -> tuple[float, ...]:
        return tuple(p - o for p, o in zip(self.heldout_predicted, self.heldout_observed))

    @property
    def fit_rms(self) -> float:
        return _rms(self.fit_residuals)

    @property
    def heldout_rms(self) -> float:
        return _rms(self.heldout_residuals)

    @property
    def converged(self) -> bool:
        return self.optimizer_status in _CONVERGED

    def status(self, i: int) -> str:
        return self._judge(i)[0]

    def _judge(self, i: int) -> tuple[str, str]:
        """A parameter's status and, when it is not ``ok``, the rule it broke with its numbers."""
        p, x, se = self.params[i], self.fitted[i], self.std_err[i]
        if min(x - p.lower, p.upper - x) <= AT_BOUND_FRACTION * p.span:  # first: on a bound the error bar means nothing
            return "at_bound", (f"fitted {x:.5g} is within {AT_BOUND_FRACTION:g} of its range of a bound "
                                f"({p.lower:g}..{p.upper:g}); the true value may lie beyond it")
        if self.max_corr[i] > MAX_CORRELATION:  # before the error bar: the cause is the news, and it inflates it anyway
            return "collinear", (f"its estimate correlates {self.max_corr[i]:.4f} with another parameter's (over "
                                 f"MAX_CORRELATION {MAX_CORRELATION}); the trials fix only a combination of the two")
        if not math.isfinite(se):
            return "unidentifiable", "the trials do not move it (error bar inf)"
        if not se <= MAX_REL_STD_ERR * p.span:
            return "unidentifiable", (f"error bar {se:.3g} is over MAX_REL_STD_ERR ({MAX_REL_STD_ERR:g}) of its range "
                                      f"{p.span:.4g}, a limit of {MAX_REL_STD_ERR * p.span:.3g}")
        limit = MAX_REL_VALUE_ERR * max(abs(x), p.scale)
        if not se <= limit:
            return "imprecise", (f"error bar {se:.3g} is over MAX_REL_VALUE_ERR ({MAX_REL_VALUE_ERR:g}) of "
                                 f"max(|value| {abs(x):.4g}, scale {p.scale:.4g}), a limit of {limit:.3g}")
        return "ok", ""

    @property
    def statuses(self) -> dict[str, str]:
        return {p.name: self.status(i) for i, p in enumerate(self.params)}

    @property
    def blockers(self) -> tuple[str, ...]:
        """Why this fit cannot be used as evidence; empty when it can."""
        out = []
        for i, p in enumerate(self.params):
            s, why = self._judge(i)
            if s != "ok":
                out.append(f"{p.name} is {s}: {why}")
        if not self.converged:
            out.append(f"the optimizer did not converge (status {self.optimizer_status})")
        if self.starts_ok < MIN_STARTS:
            out.append(f"not usable: needs at least {MIN_STARTS} finished starts, so the error bars hold the scatter "
                       f"between starts ({self.starts_ok} of {self.restarts + 1} finished)")
        elif self.scatter_n < MIN_STARTS:
            out.append(f"not usable: needs at least {MIN_STARTS} starts reaching the best fit for the error bars' "
                       f"restart scatter; {self.scatter_n} did")
        if 2 * self.starts_ok < self.restarts + 1:
            out.append(f"only {self.starts_ok} of {self.restarts + 1} starts finished (fewer than half): the error bars and "
                       "the check against a worse minimum rest on too little")
        if self.elapsed_s > MAX_SECONDS:
            out.append(f"the run took {self.elapsed_s:.0f} s, over the {MAX_SECONDS:.0f} s cap")
        return tuple(out)

    @property
    def usable(self) -> bool:
        """Whether the fit is trustworthy as a fit: converged, every parameter identified and off its bounds. Not
        whether the twin is good enough: that is ``within_tolerance``, and the contact gate decides it."""
        return not self.blockers

    @property
    def within_tolerance(self) -> bool:
        return self.heldout_rms <= self.tolerance

    def values(self) -> dict[str, float]:
        return {p.name: x for p, x in zip(self.params, self.fitted)}

    def verify(self, scene: Scene, simulate: Simulator, atol: float = 1e-9) -> None:
        """Run the simulator again on every trial with the fitted values and refuse (``SysIdError``) a result whose
        stored predictions are not what the simulator gives: the one check a saved result's own numbers cannot make.
        ``scene`` must be the scene the fit was made on."""
        if scene.digest() != self.scene_digest:
            raise SysIdError("verify needs the scene the fit was made on (digest differs)")
        vals = _values(scene, self.params, self.fitted)
        for side in ("fit", "heldout"):
            for t, stored in zip(getattr(self, f"{side}_trials"), getattr(self, f"{side}_predicted")):
                y = finite(simulate(vals, t))
                if y is None or abs(y - stored) > atol:
                    raise SysIdError(f"a stored {side} prediction ({stored!r}) is not what the simulator gives ({y!r})")

    def text(self) -> str:
        lines = [f"system ID {self.run_id}: fit {'usable' if self.usable else 'NOT USABLE'}, "
                 f"held-out residual {'within' if self.within_tolerance else 'OVER'} tolerance",
                 f"fit residual (rms, {len(self.fit_trials)} trials): {self.fit_rms:.4g}",
                 f"held-out residual (rms, {len(self.heldout_trials)} trials): {self.heldout_rms:.4g} "
                 f"(tolerance {self.tolerance:.4g})",
                 f"starts finished: {self.starts_ok} of {self.restarts + 1} ({self.scatter_n} reached the best fit)"]
        for i, p in enumerate(self.params):
            lines.append(f"  {p.name}: {self.initial[i]:.5g} -> {self.fitted[i]:.5g} +/- {self.std_err[i]:.2g} "
                         f"({self.status(i)})")
        lines += [f"blocked: {b}" for b in self.blockers]
        return "\n".join(lines)

    # ------------------------------------------------------------ files

    def to_json(self) -> str:
        body = {"scene_digest": self.scene_digest, "params": [p.as_dict() for p in self.params],
                "initial": list(self.initial), "fitted": list(self.fitted),
                "std_err": [None if math.isinf(x) else x for x in self.std_err], "max_corr": list(self.max_corr),
                "noise_floor": self.noise_floor, "max_evals": self.max_evals, "restarts": self.restarts,
                "starts_ok": self.starts_ok, "failures": list(self.failures), "scatter_n": self.scatter_n,
                "sim_config": self.sim_config,
                "fit_trials": list(self.fit_trials), "fit_observed": list(self.fit_observed),
                "fit_predicted": list(self.fit_predicted), "heldout_trials": list(self.heldout_trials),
                "heldout_observed": list(self.heldout_observed), "heldout_predicted": list(self.heldout_predicted),
                "optimizer_status": self.optimizer_status, "seed": self.seed, "tolerance": self.tolerance,
                "run_id": self.run_id, "heldout_index": list(self.heldout_index), "elapsed_s": self.elapsed_s}
        return json.dumps(body, indent=2, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "SysIdResult":
        def no_constant(name: str) -> None:
            raise SysIdError(f"result file holds {name}, which is not a number")

        try:
            d = json.loads(text, parse_constant=no_constant)
        except json.JSONDecodeError as e:
            raise SysIdError(f"result file is not JSON: {e}") from None
        keys = {"scene_digest", "params", "initial", "fitted", "std_err", "fit_trials", "fit_observed", "fit_predicted",
                "heldout_trials", "heldout_observed", "heldout_predicted", "optimizer_status", "seed", "tolerance",
                "run_id", "heldout_index", "elapsed_s", "max_corr", "noise_floor", "max_evals", "restarts", "starts_ok",
                "failures", "scatter_n", "sim_config"}
        if not isinstance(d, dict) or set(d) != keys:
            raise SysIdError("result file does not hold exactly the fields of a system ID result")
        if not isinstance(d["failures"], list):
            raise SysIdError("result file: failures is a list")
        try:
            params = tuple(ParamSpec(**p) for p in d["params"])
            seq = lambda k: tuple(d[k])  # noqa: E731
            return cls(scene_digest=d["scene_digest"], params=params, initial=seq("initial"), fitted=seq("fitted"),
                       std_err=tuple(math.inf if x is None else x for x in d["std_err"]),
                       fit_trials=seq("fit_trials"), fit_observed=seq("fit_observed"), fit_predicted=seq("fit_predicted"),
                       heldout_trials=seq("heldout_trials"), heldout_observed=seq("heldout_observed"),
                       heldout_predicted=seq("heldout_predicted"), optimizer_status=d["optimizer_status"], seed=d["seed"],
                       tolerance=d["tolerance"], run_id=d["run_id"], heldout_index=seq("heldout_index"),
                       elapsed_s=d["elapsed_s"], max_corr=seq("max_corr"), noise_floor=d["noise_floor"],
                       max_evals=d["max_evals"], restarts=d["restarts"], starts_ok=d["starts_ok"],
                       failures=seq("failures"), scatter_n=d["scatter_n"], sim_config=d["sim_config"])
        except (TypeError, KeyError) as e:
            raise SysIdError(f"result file is malformed ({type(e).__name__}: {e})") from None


# ---------------------------------------------------------------------------------------------------- the fit


def _values(scene: Scene, specs: Sequence[ParamSpec], xs: Sequence[float]) -> dict[str, Any]:
    vals: dict[str, Any] = {k: v.value for k, v in scene.values.items()}
    for p, x in zip(specs, xs):
        p.write(vals, float(x))
    return vals


def identify(scene: Scene, simulate: Simulator, params: Sequence[ParamSpec], trials: Sequence[Mapping[str, float]],
             observed: Sequence[float], *, seed: int, tolerance: float, holdout: int | None = None,
             noise_floor: float = 1e-4, max_seconds: float = MAX_SECONDS, max_evals: int = 200,
             restarts: int = RESTARTS, clock: Callable[[], float] = time.monotonic,
             sim_config: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None) -> SysIdResult:
    """Fit ``params`` of ``scene`` so ``simulate`` reproduces ``observed`` on the fit share of ``trials``, then score
    the rest (the held-out set, ``holdout`` trials, a quarter of them by default and at least the contact gate's
    minimum) with the fitted values. The split is a seeded shuffle: the same seed splits the same way.

    The fit is made honest three ways. The finite-difference step is ``DIFF_STEP`` of each range, the scale at which a
    simulator's outcome is smooth. ``restarts`` more fits start from seeded random points and the lowest cost wins, so
    a poor local minimum loses to a better one. And a small local search around the winner must find nothing cheaper
    before the fit counts as converged. The error bars are the larger of the Jacobian's and the scatter of every fit
    that cost about as little as the winner (within the noise).

    ``noise_floor`` is the least outcome noise to assume when judging identifiability and equivalence (a perfect fit
    must not claim infinite precision). It must be at least ``MIN_NOISE_FLOOR``, so its square never underflows to 0,
    and the error bars are worked out in standard deviations, never variances. The cap ``max_seconds`` is checked
    after every simulator call and at the end: a run over it raises ``SysIdTimeout`` and returns nothing.

    ``sim_config``, when given, is the simulator's own account of what it runs for a set of scene values (time step,
    gravity, ...). It is asked first, on the scene's values, so a scene the simulator cannot honour is refused before
    any trial runs, and again at the fitted values, which the result records."""
    t0 = clock()
    limit = _num(max_seconds, "max_seconds")
    floor = _num(noise_floor, "noise_floor")
    if limit <= 0:
        raise SysIdError("max_seconds must be above 0")
    if not floor >= MIN_NOISE_FLOOR:  # 0, negative, subnormal or so small its square is 0: the error bars would be 0
        raise SysIdError(f"noise_floor must be {MIN_NOISE_FLOOR:.3g} or more (its square must not underflow to 0), "
                         f"got {noise_floor!r}")
    if limit > MAX_SECONDS:
        raise SysIdError(f"a system ID run may take at most {MAX_SECONDS} seconds, got {max_seconds!r}")
    sd, evals, rst = whole(seed), whole(max_evals), whole(restarts)
    if sd is None or sd < 0 or evals is None or evals < 1 or rst is None or not 0 <= rst <= 20:
        raise SysIdError("seed must be a whole number of 0 or more, max_evals 1 or more and restarts from 0 to 20")
    if not callable(simulate):
        raise SysIdError("simulate must be a function (values, trial) -> outcome")
    if sim_config is not None and not callable(sim_config):
        raise SysIdError("sim_config must be a function (values) -> what the simulator runs")
    if trials is None or observed is None or isinstance(trials, (str, bytes, Mapping)) or isinstance(observed, (str, bytes, Mapping)):
        raise SysIdError("give trials and observed outcomes as lists")
    try:
        trials, observed = list(trials), list(observed)
    except TypeError:
        raise SysIdError("give trials and observed outcomes as lists") from None
    specs = tuple(params) if params is not None else ()
    if not specs or not all(isinstance(p, ParamSpec) for p in specs):
        raise SysIdError("give at least one ParamSpec to fit")
    if len({p.name for p in specs}) != len(specs):
        raise SysIdError("a parameter is listed twice")
    tr = [_trial(t, f"trial {i}") for i, t in enumerate(trials)]
    if len(observed) != len(tr):
        raise SysIdError(f"need one observed outcome per trial: {len(tr)} trials, {len(observed)} outcomes")
    obs = [_num(x, f"observed outcome {i}") + 0.0 for i, x in enumerate(observed)]
    if len({_fingerprint(t) for t in tr}) != len(tr):
        raise SysIdError("two trials are identical; a copy in the held-out set would leak the fit set")
    n = len(tr)
    k = max(MIN_CONTACT_SAMPLES, n // 4) if holdout is None else whole(holdout)
    if k is None or k < MIN_CONTACT_SAMPLES or n - k <= len(specs):
        raise SysIdError(f"{n} trials cannot give {k} held-out trials (at least {MIN_CONTACT_SAMPLES}) and more than "
                         f"{len(specs)} fit trials")
    tol = _num(tolerance, "tolerance")
    if not 0 < tol <= MAX_TOLERANCE["contact"]:
        raise SysIdError(f"tolerance must be above 0 and up to {MAX_TOLERANCE['contact']}, got {tolerance!r}")
    def describe(vals: Mapping[str, Any], what: str) -> dict[str, Any]:
        try:
            return _config(sim_config(vals))
        except (ValueError, RuntimeError, ArithmeticError) as e:
            raise SysIdError(f"the simulator cannot run {what} as given: {type(e).__name__}: {e}") from None

    x0 = np.array([p.read(scene) for p in specs])
    for p, x in zip(specs, x0):
        if not p.lower < x < p.upper:
            raise SysIdError(f"the scene's {p.name} = {x} is not strictly inside its bounds {p.lower}..{p.upper}")
    if sim_config is not None:
        describe(_values(scene, specs, x0), "the scene")  # a scene the simulator cannot honour: refused before any trial
    order = np.random.default_rng([sd, 7]).permutation(n)
    held = sorted(int(i) for i in order[:k])
    fit = [i for i in range(n) if i not in set(held)]
    spans = np.array([p.span for p in specs])
    lows = np.array([p.lower for p in specs])

    def over() -> None:
        if clock() - t0 > limit:
            raise SysIdTimeout(f"system ID ran over {limit:g} seconds")

    def predict(xs: Sequence[float], idx: Sequence[int]) -> list[float]:
        vals = _values(scene, specs, xs)
        out = []
        for i in idx:
            over()
            try:
                y = finite(simulate(vals, tr[i]))
            except (ArithmeticError, ValueError, RuntimeError) as e:  # a diverged sim is no outcome: fail, never fill in
                raise SysIdError(f"the simulator failed on trial {i}: {type(e).__name__}: {e}") from None
            over()  # a call that itself runs past the cap is caught here, not at the next call
            if y is None:
                raise SysIdError(f"the simulator returned a value that is not a finite number for trial {i}")
            out.append(y)
        return out

    fit_obs = np.array([obs[i] for i in fit])

    def residual(u: np.ndarray) -> np.ndarray:
        return np.asarray(predict(lows + u * spans, fit)) - fit_obs  # only fit trials are ever simulated here

    def cost(u: np.ndarray) -> float:
        return 0.5 * float(np.sum(residual(np.clip(u, 0.0, 1.0)) ** 2))

    def solve(u_start: np.ndarray):
        try:
            return least_squares(residual, u_start, bounds=(0.0, 1.0), diff_step=DIFF_STEP, x_scale=1.0, max_nfev=evals,
                                 ftol=FTOL)
        except SysIdError:
            raise  # a timeout or a failed simulator call, already worded
        except (ValueError, FloatingPointError) as e:
            raise SysIdError(f"the optimizer failed: {e}") from None

    u0 = (x0 - lows) / spans
    rng = np.random.default_rng([sd, 11])
    starts = [u0] + [rng.uniform(0.1, 0.9, size=len(specs)) for _ in range(rst)]  # all drawn first: a failure moves nothing
    sols, failures, origin = [], [], []  # origin[i]: which start solution i comes from (a polish keeps its start's)
    for k, us in enumerate(starts):
        try:
            sols.append(solve(us))
            origin.append(k)
        except SysIdTimeout:
            raise
        except SysIdError as e:  # an unstable sim under extreme values: record it, skip the start, never hide it
            failures.append(f"start {k}: {e}")
    if not sols:
        raise SysIdError("every start failed: " + "; ".join(failures))
    starts_ok = len(sols)
    best_i = min(range(len(sols)), key=lambda i: sols[i].cost)
    best = sols[best_i]
    margin = 0.1 * 0.5 * len(fit) * floor ** 2  # a probe must beat the winner by more than the noise can explain

    def cheaper(u: np.ndarray) -> np.ndarray | None:
        """A point near ``u`` that costs clearly less, or None. Steps of 0.5 and 2 percent of each range, each way."""
        base, found = best.cost if u is best.x else cost(u), None
        for d in (0.005, 0.02):
            for j in range(len(specs)):
                for sgn in (-1.0, 1.0):
                    q = u.copy()
                    q[j] = min(1.0, max(0.0, q[j] + sgn * d))
                    try:
                        c = cost(q)
                    except SysIdTimeout:
                        raise
                    except SysIdError as e:
                        failures.append(f"probe: {e}")
                        continue
                    if c < base - margin:
                        base, found = c, q
        return found

    status = int(best.status)
    for _ in range(4):
        q = cheaper(best.x)
        if q is None:
            break
        try:
            again = solve(q)
        except SysIdTimeout:
            raise
        except SysIdError as e:
            failures.append(f"polish: {e}")
            status = 0  # something cheaper exists and the fit could not get there
            break
        sols.append(again)
        origin.append(origin[best_i])
        if again.cost < best.cost:
            best, best_i = again, len(sols) - 1
            status = int(best.status)
        else:
            status = 0  # something cheaper exists and the fit did not get there: not converged
            break
    else:
        status = 0
    equal = [i for i, r in enumerate(sols) if r.cost <= best.cost + 0.5 * len(fit) * floor ** 2]
    scatter = (np.max([sols[i].x for i in equal], axis=0) - np.min([sols[i].x for i in equal], axis=0)) / 2.0
    scatter_n = len({origin[i] for i in equal})  # independent starts that reached the winning cost
    xs = lows + best.x * spans
    fit_pred = predict(xs, fit)
    held_pred = predict(xs, held)  # the first and only time the held-out trials are simulated
    se_unit, corr = _std_err(best.jac, np.asarray(fit_pred) - fit_obs, floor)
    se = np.maximum(se_unit, scatter) * spans
    zero = [p.name for p, s in zip(specs, se) if not s > 0]
    if zero:
        raise SysIdError(f"the error bar of {', '.join(zero)} came out 0: the outcomes are too large or too small for "
                         "the noise floor to give a real uncertainty; rescale the outcomes or raise the noise floor")
    cfg = describe(_values(scene, specs, xs), "the fitted values") if sim_config is not None else None
    over()
    found = _outcome(x0, xs, se, corr, fit_pred, held_pred, status, starts_ok, scatter_n, failures)
    return SysIdResult(
        scene_digest=scene.digest(), params=specs, initial=tuple(float(x) for x in x0), fitted=tuple(float(x) for x in xs),
        std_err=tuple(float(s) for s in se), fit_trials=tuple(tr[i] for i in fit), fit_observed=tuple(obs[i] for i in fit),
        fit_predicted=tuple(fit_pred), heldout_trials=tuple(tr[i] for i in held),
        heldout_observed=tuple(obs[i] for i in held), heldout_predicted=tuple(held_pred), optimizer_status=status,
        seed=sd, tolerance=tol,
        run_id=_run_id(scene.digest(), [p.as_dict() for p in specs], tr, obs, sd, held, (tol, floor, evals, rst), cfg,
                       found),
        heldout_index=tuple(held), noise_floor=floor, max_evals=evals, restarts=rst,
        max_corr=tuple(float(c) for c in corr), starts_ok=starts_ok, failures=tuple(failures), scatter_n=scatter_n,
        elapsed_s=clock() - t0, sim_config=cfg)


def _std_err(jac_unit: np.ndarray, resid: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Standard error of each parameter as a share of its allowed range (the unit coordinate), from the Jacobian at the
    solution and the residual noise (never below ``floor``), and each parameter's largest absolute correlation with
    another. The error is inf when the trials do not vary a parameter or the parameters cannot be told apart
    (singular); the correlation is 1 then."""
    n, p = jac_unit.shape
    sigma = max(floor, float(np.sqrt(np.sum(resid ** 2) / max(n - p, 1))))
    out, corr = np.full(p, math.inf), np.zeros(p)
    if not np.all(np.isfinite(jac_unit)):
        return out, np.ones(p)
    norms = np.linalg.norm(jac_unit, axis=0)
    active = norms > 1e-9 * max(float(norms.max()), 1e-300)  # a column of zeros: the trials do not move that parameter
    if not active.any():
        return out, corr
    sub = jac_unit[:, active]
    gram = sub.T @ sub
    if np.linalg.matrix_rank(gram, tol=1e-12 * max(1.0, float(np.max(np.abs(gram))))) < gram.shape[0]:
        corr[active] = 1.0
        return out, corr
    inv = np.linalg.inv(gram)
    d = np.diag(inv)
    # in standard deviations, never variances: sigma ** 2 underflows to 0 for a tiny floor, sqrt(d) * sigma does not
    out[active] = np.where(d >= 0, np.sqrt(np.abs(d)) * sigma, math.inf)  # in unit coordinates: a share of the range
    if gram.shape[0] > 1:
        sd = np.sqrt(np.abs(np.diag(inv)))
        c = np.abs(inv / np.outer(sd, sd))
        np.fill_diagonal(c, 0.0)
        corr[active] = np.minimum(np.max(c, axis=0), 1.0)
    return out, corr


# ---------------------------------------------------------------------------------------------------- using it


def _write(scene: Scene, result: SysIdResult) -> Scene:
    """The scene with the fitted values written in, each tagged ``identified`` with ref ``sysid:<run id>``. A fitted
    element of a list value gets its own source and its neighbours keep theirs, so the value's source is the weakest of
    them: fitting one friction element never promotes the others."""
    out = scene
    for p, x in zip(result.params, result.fitted):
        try:
            if p.index is None:
                out = out.with_value(p.key, x, SOURCE_TAG, f"sysid:{result.run_id}")
            else:
                out = out.with_element(p.key, p.index, x, SOURCE_TAG, f"sysid:{result.run_id}")
        except SceneError as e:
            raise SysIdRefused(f"the scene refused the fitted {p.name}: {e}") from None
    return out


def apply(scene: Scene, result: SysIdResult) -> Scene:
    """The scene with the fitted values written in (see ``_write``). Refused when the scene is not the one the fit was
    made on, the fit is not usable (``result.blockers``), or its held-out residual is over the tolerance."""
    if not isinstance(result, SysIdResult):
        raise SysIdRefused(f"need a SysIdResult, got {type(result).__name__}")
    if scene.digest() != result.scene_digest:
        raise SysIdRefused("the fit was made on another scene (its digest differs); fit again")
    if not result.usable:
        raise SysIdRefused("this fit is not usable: " + "; ".join(result.blockers))
    if not result.within_tolerance:
        raise SysIdRefused(f"held-out residual {result.heldout_rms:.4g} is over the tolerance {result.tolerance:.4g}")
    return _write(scene, result)


def check_calibrated(result: SysIdResult, base: Scene, scene: Scene,
                     describe: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None) -> None:
    """Refuse (``SysIdRefused``, naming what differs) a ``scene`` that is not the one ``result`` made of ``base``.
    Everything is recomputed from the scenes and the fit, nothing read from a claim:

    * ``base`` is the scene the fit was made on (its digest is the fit's);
    * every fitted value in ``scene`` is the fit's value, and its source (or its element's) is ``identified`` with
      ref ``sysid:<run id>``;
    * ``scene`` is, digest for digest, what applying the fit to ``base`` gives, so nothing else changed either;
    * when the fit recorded what the simulator ran (``result.sim_config``), ``describe`` on ``scene``'s values gives
      the same again. A fit with a recorded config checked without ``describe``, or the other way round, is refused."""
    if not isinstance(result, SysIdResult):
        raise SysIdRefused(f"need a SysIdResult, got {type(result).__name__}")
    if base.digest() != result.scene_digest:
        raise SysIdRefused(f"the base scene {base.digest()[:12]} is not the one run {result.run_id} was fitted on "
                           f"({result.scene_digest[:12]})")
    ref = f"sysid:{result.run_id}"
    for p, x in zip(result.params, result.fitted):
        try:
            now = p.read(scene)
        except (SysIdError, SceneError) as e:
            raise SysIdRefused(f"this scene has no fitted {p.name}: {e}") from None
        if now != x:
            raise SysIdRefused(f"{p.name} is {now!r} in this scene; run {result.run_id} fitted {x!r}")
        sv = scene.values[p.key]
        src = sv.source if p.index is None else sv.element_source(p.index)
        if (src.tag, src.ref) != (SOURCE_TAG, ref):
            raise SysIdRefused(f"{p.name} comes from {src.tag} ({src.ref}) in this scene, not from run {result.run_id} "
                               f"({SOURCE_TAG}, {ref})")
    made = _write(base, result)
    if scene.digest() != made.digest():
        raise SysIdRefused(f"this scene ({scene.digest()[:12]}) is not the one run {result.run_id} makes of its base "
                           f"({made.digest()[:12]}): a value or a source changed since apply")
    if result.sim_config is None and describe is None:
        return
    if result.sim_config is None or describe is None:
        raise SysIdRefused(f"run {result.run_id} {'does not say' if result.sim_config is None else 'says'} what physics "
                           f"its trials ran and the check {'has' if describe is not None else 'has no'} simulator to "
                           "compare with; both are needed")
    try:
        now_cfg = _config(describe({k: v.value for k, v in scene.values.items()}))
    except (ValueError, RuntimeError, ArithmeticError) as e:
        raise SysIdRefused(f"the simulator cannot run this scene as given: {type(e).__name__}: {e}") from None
    if now_cfg != result.sim_config:
        diff = _diff(result.sim_config, now_cfg)
        raise SysIdRefused(f"run {result.run_id}'s trials ran other physics than this scene gives: {diff}")


def _diff(a: Any, b: Any, path: str = "") -> str:
    """The first place two JSON values differ, as ``where: a -> b``."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if a.get(k, "<missing>") != b.get(k, "<missing>"):
                return _diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}{k}/")
    return f"{path.rstrip('/') or 'config'}: {a!r:.60} -> {b!r:.60}"


def contact_check(result: SysIdResult, base: Scene, calibrated: Scene | None = None,
                  describe: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None) -> GateResult:
    """The contact gate on the held-out trials: the fitted values' predictions against the real outcomes, on the scene
    the fit makes of ``base`` (the scene it was fitted on). If ``calibrated`` is given it must be exactly that scene
    (``check_calibrated``: the fitted values, their sources, the digest and, with ``describe``, the physics the trials
    ran): a scene changed after ``apply`` is refused, since the stored predictions say nothing about it.
    Refused (``SysIdRefused``) for a fit that is not usable: such a fit is no evidence, whatever its residual. A usable
    fit whose held-out residual is over the tolerance gives a failed gate result (on the scene it would have made, which
    ``apply`` will not write), not an error. The result's ``source`` is ``sysid:<run id>`` of this fit, so it can only
    be recorded as this fit's evidence."""
    if not isinstance(result, SysIdResult):
        raise SysIdRefused(f"need a SysIdResult, got {type(result).__name__}")
    if base.digest() != result.scene_digest:
        raise SysIdRefused("the fit was made on another scene (its digest differs)")
    if not result.usable:
        raise SysIdRefused("this fit is not usable as contact evidence: " + "; ".join(result.blockers))
    made = _write(base, result)
    if calibrated is not None:
        check_calibrated(result, base, calibrated, describe)
    try:
        gate = contact_gate(made, result.heldout_predicted, result.heldout_observed, result.tolerance)
        return replace(gate, source=f"sysid:{result.run_id}")  # the fit it was checked with travels with it
    except GateError as e:
        raise SysIdRefused(str(e)) from None
