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
  ``unidentifiable`` (the trials cannot pin it down: its standard error is above ``MAX_REL_STD_ERR`` of its
  allowed range, or the trials do not vary it at all).
* ``converged``: the optimizer's own exit status.

A fit with any parameter not ``ok`` or an optimizer that did not converge is not usable: ``apply`` refuses to write it
into the scene and ``contact_check`` refuses to make contact evidence from it. A usable fit that is still too far off
on the held-out trials is written, and fails the contact gate: the gate, not this module, judges the residual.
What a fit writes into the scene carries the source tag ``identified`` and a ref naming the run (``sysid:<run id>``),
the digest of the inputs, so the value can be traced to the result file that holds its residuals.

A run is capped in time (``MAX_SECONDS``, 5 minutes): over it, the run fails with ``SysIdTimeout``.

A saved result is re-checked on load: the residuals, the split, the run id and the pass are recomputed from its numbers.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from rplat.twin._num import finite, is_whole, whole
from rplat.twin.gates import MAX_TOLERANCE, MIN_CONTACT_SAMPLES, GateError, GateResult, contact_gate
from rplat.twin.scene import Scene, SceneError, check_value

__all__ = ["SysIdError", "SysIdTimeout", "SysIdRefused", "ParamSpec", "SysIdResult", "identify", "apply", "contact_check",
           "MAX_SECONDS", "MAX_REL_STD_ERR", "AT_BOUND_FRACTION", "SOURCE_TAG"]

MAX_SECONDS = 300.0
MAX_REL_STD_ERR = 0.10  # a standard error above this share of the allowed range means the trials cannot pin it down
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
    """One value to fit: a scene key (and, for a list value, which element), its bounds, and nothing else. The start
    point is the scene's own value, which must lie strictly inside the bounds."""

    key: str
    lower: float
    upper: float
    index: int | None = None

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
        return {"key": self.key, "lower": self.lower, "upper": self.upper, "index": self.index}


def _trial(t: Any, what: str) -> dict[str, float]:
    if not isinstance(t, Mapping) or not t:
        raise SysIdError(f"{what} must be a non-empty mapping of name to number, got {t!r:.60}")
    out = {}
    for k, v in t.items():
        if not isinstance(k, str) or not k:
            raise SysIdError(f"{what}: trial names must be text, got {k!r}")
        out[k] = _num(v, f"{what} {k!r}")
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


def _run_id(scene_digest: str, params: Sequence[Mapping[str, Any]], trials: Sequence[Mapping[str, float]],
            observed: Sequence[float], seed: int, holdout: Sequence[int]) -> str:
    body = {"scene": scene_digest, "params": list(params), "trials": list(trials), "observed": list(observed),
            "seed": seed, "holdout": sorted(holdout)}
    return "sysid-" + hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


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
    elapsed_s: float = 0.0

    def __post_init__(self) -> None:
        if len(self.params) == 0 or not all(isinstance(p, ParamSpec) for p in self.params):
            raise SysIdError("a result needs at least one fitted parameter")
        if len({p.name for p in self.params}) != len(self.params):
            raise SysIdError("a parameter is fitted twice")
        n = len(self.params)
        for what in ("initial", "fitted", "std_err"):
            vals = getattr(self, what)
            if len(vals) != n:
                raise SysIdError(f"{what} needs {n} numbers, got {len(vals)}")
        object.__setattr__(self, "initial", tuple(_num(x, "initial") for x in self.initial))
        object.__setattr__(self, "fitted", tuple(_num(x, "fitted") for x in self.fitted))
        se = []
        for x in self.std_err:  # inf is a real answer here (the trials do not vary the parameter); NaN and text are not
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) or math.isnan(float(x)) or float(x) < 0:
                raise SysIdError(f"std_err must be a number of 0 or more (inf allowed), got {x!r}")
            se.append(float(x))
        object.__setattr__(self, "std_err", tuple(se))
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
        want = _run_id(self.scene_digest, [p.as_dict() for p in self.params], trials, obs, seed, idx)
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
        p, x, se = self.params[i], self.fitted[i], self.std_err[i]
        if not se <= MAX_REL_STD_ERR * p.span:
            return "unidentifiable"
        if min(x - p.lower, p.upper - x) <= AT_BOUND_FRACTION * p.span:
            return "at_bound"
        return "ok"

    @property
    def statuses(self) -> dict[str, str]:
        return {p.name: self.status(i) for i, p in enumerate(self.params)}

    @property
    def blockers(self) -> tuple[str, ...]:
        """Why this fit cannot be used as evidence; empty when it can."""
        out = [f"{k} is {s}" for k, s in self.statuses.items() if s != "ok"]
        if not self.converged:
            out.append(f"the optimizer did not converge (status {self.optimizer_status})")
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
                 f"(tolerance {self.tolerance:.4g})"]
        for i, p in enumerate(self.params):
            lines.append(f"  {p.name}: {self.initial[i]:.5g} -> {self.fitted[i]:.5g} +/- {self.std_err[i]:.2g} "
                         f"({self.status(i)})")
        lines += [f"blocked: {b}" for b in self.blockers]
        return "\n".join(lines)

    # ------------------------------------------------------------ files

    def to_json(self) -> str:
        body = {"scene_digest": self.scene_digest, "params": [p.as_dict() for p in self.params],
                "initial": list(self.initial), "fitted": list(self.fitted),
                "std_err": [None if math.isinf(x) else x for x in self.std_err],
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
                "run_id", "heldout_index", "elapsed_s"}
        if not isinstance(d, dict) or set(d) != keys:
            raise SysIdError("result file does not hold exactly the fields of a system ID result")
        try:
            params = tuple(ParamSpec(**p) for p in d["params"])
            seq = lambda k: tuple(d[k])  # noqa: E731
            return cls(scene_digest=d["scene_digest"], params=params, initial=seq("initial"), fitted=seq("fitted"),
                       std_err=tuple(math.inf if x is None else x for x in d["std_err"]),
                       fit_trials=seq("fit_trials"), fit_observed=seq("fit_observed"), fit_predicted=seq("fit_predicted"),
                       heldout_trials=seq("heldout_trials"), heldout_observed=seq("heldout_observed"),
                       heldout_predicted=seq("heldout_predicted"), optimizer_status=d["optimizer_status"], seed=d["seed"],
                       tolerance=d["tolerance"], run_id=d["run_id"], heldout_index=seq("heldout_index"),
                       elapsed_s=d["elapsed_s"])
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
             clock: Callable[[], float] = time.monotonic) -> SysIdResult:
    """Fit ``params`` of ``scene`` so ``simulate`` reproduces ``observed`` on the fit share of ``trials``, then score
    the rest (the held-out set, ``holdout`` trials, a quarter of them by default and at least the contact gate's
    minimum) with the fitted values. The split is a seeded shuffle: the same seed splits the same way.

    ``noise_floor`` is the least outcome noise to assume when judging identifiability (a perfect fit must not claim
    infinite precision). Raises ``SysIdTimeout`` when the run is over ``max_seconds``."""
    t0 = clock()
    limit = _num(max_seconds, "max_seconds")
    floor = _num(noise_floor, "noise_floor")
    if limit <= 0 or floor <= 0:
        raise SysIdError("max_seconds and noise_floor must be above 0")
    if limit > MAX_SECONDS:
        raise SysIdError(f"a system ID run may take at most {MAX_SECONDS} seconds, got {max_seconds!r}")
    sd, evals = whole(seed), whole(max_evals)
    if sd is None or sd < 0 or evals is None or evals < 1:
        raise SysIdError("seed must be a whole number of 0 or more and max_evals a whole number of 1 or more")
    if not callable(simulate):
        raise SysIdError("simulate must be a function (values, trial) -> outcome")
    specs = tuple(params)
    if not specs or not all(isinstance(p, ParamSpec) for p in specs):
        raise SysIdError("give at least one ParamSpec to fit")
    if len({p.name for p in specs}) != len(specs):
        raise SysIdError("a parameter is listed twice")
    tr = [_trial(t, f"trial {i}") for i, t in enumerate(trials)]
    if isinstance(observed, (str, bytes)) or len(observed) != len(tr):
        raise SysIdError(f"need one observed outcome per trial: {len(tr)} trials, {len(observed)} outcomes")
    obs = [_num(x, f"observed outcome {i}") for i, x in enumerate(observed)]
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
    x0 = np.array([p.read(scene) for p in specs])
    for p, x in zip(specs, x0):
        if not p.lower < x < p.upper:
            raise SysIdError(f"the scene's {p.name} = {x} is not strictly inside its bounds {p.lower}..{p.upper}")
    order = np.random.default_rng([sd, 7]).permutation(n)
    held = sorted(int(i) for i in order[:k])
    fit = [i for i in range(n) if i not in set(held)]
    spans = np.array([p.span for p in specs])
    lows = np.array([p.lower for p in specs])

    def predict(xs: Sequence[float], idx: Sequence[int]) -> list[float]:
        vals = _values(scene, specs, xs)
        out = []
        for i in idx:
            if clock() - t0 > limit:
                raise SysIdTimeout(f"system ID ran over {limit:g} seconds")
            try:
                y = finite(simulate(vals, tr[i]))
            except (ArithmeticError, ValueError, RuntimeError) as e:  # a diverged sim is no outcome: fail, never fill in
                raise SysIdError(f"the simulator failed on trial {i}: {type(e).__name__}: {e}") from None
            if y is None:
                raise SysIdError(f"the simulator returned a value that is not a finite number for trial {i}")
            out.append(y)
        return out

    fit_obs = np.array([obs[i] for i in fit])

    def residual(u: np.ndarray) -> np.ndarray:
        return np.asarray(predict(lows + u * spans, fit)) - fit_obs  # only fit trials are ever simulated here

    u0 = (x0 - lows) / spans
    try:
        sol = least_squares(residual, u0, bounds=(0.0, 1.0), diff_step=1e-3, x_scale=1.0, max_nfev=evals)
    except (ValueError, FloatingPointError) as e:
        if isinstance(e, SysIdError):
            raise
        raise SysIdError(f"the optimizer failed: {e}") from None
    xs = lows + sol.x * spans
    fit_pred = predict(xs, fit)
    held_pred = predict(xs, held)  # the first and only time the held-out trials are simulated
    se = _std_err(sol.jac, np.asarray(fit_pred) - fit_obs, floor) * spans
    return SysIdResult(
        scene_digest=scene.digest(), params=specs, initial=tuple(float(x) for x in x0), fitted=tuple(float(x) for x in xs),
        std_err=tuple(float(s) for s in se), fit_trials=tuple(tr[i] for i in fit), fit_observed=tuple(obs[i] for i in fit),
        fit_predicted=tuple(fit_pred), heldout_trials=tuple(tr[i] for i in held),
        heldout_observed=tuple(obs[i] for i in held), heldout_predicted=tuple(held_pred), optimizer_status=int(sol.status),
        seed=sd, tolerance=tol, run_id=_run_id(scene.digest(), [p.as_dict() for p in specs], tr, obs, sd, held),
        heldout_index=tuple(held), elapsed_s=clock() - t0)


def _std_err(jac_unit: np.ndarray, resid: np.ndarray, floor: float) -> np.ndarray:
    """Standard error of each parameter as a share of its allowed range (the unit coordinate), from the Jacobian at the
    solution and the residual noise (never below ``floor``). inf when the trials do not vary a parameter or the
    parameters cannot be told apart (singular)."""
    n, p = jac_unit.shape
    sigma = max(floor, float(np.sqrt(np.sum(resid ** 2) / max(n - p, 1))))
    out = np.full(p, math.inf)
    if not np.all(np.isfinite(jac_unit)):
        return out
    norms = np.linalg.norm(jac_unit, axis=0)
    active = norms > 1e-9 * max(float(norms.max()), 1e-300)  # a column of zeros: the trials do not move that parameter
    if not active.any():
        return out
    sub = jac_unit[:, active]
    gram = sub.T @ sub
    if np.linalg.matrix_rank(gram, tol=1e-12 * max(1.0, float(np.max(np.abs(gram))))) < gram.shape[0]:
        return out
    d = np.diag(np.linalg.inv(gram)) * sigma ** 2
    out[active] = np.where(d >= 0, np.sqrt(np.abs(d)), math.inf)  # in unit coordinates: a share of the range
    return out


# ---------------------------------------------------------------------------------------------------- using it


def apply(scene: Scene, result: SysIdResult) -> Scene:
    """The scene with the fitted values written in, each tagged ``identified`` with ref ``sysid:<run id>``. Refused when
    the scene is not the one the fit was made on, or the fit is not usable (``result.blockers``)."""
    if not isinstance(result, SysIdResult):
        raise SysIdRefused(f"need a SysIdResult, got {type(result).__name__}")
    if scene.digest() != result.scene_digest:
        raise SysIdRefused("the fit was made on another scene (its digest differs); fit again")
    if not result.usable:
        raise SysIdRefused("this fit is not usable: " + "; ".join(result.blockers))
    out, vals = scene, {k: v.value for k, v in scene.values.items()}
    for p, x in zip(result.params, result.fitted):
        p.write(vals, x)
        try:
            out = out.with_value(p.key, vals[p.key], SOURCE_TAG, f"sysid:{result.run_id}")
        except SceneError as e:
            raise SysIdRefused(f"the scene refused the fitted {p.name}: {e}") from None
        vals = {k: v.value for k, v in out.values.items()}
    return out


def contact_check(result: SysIdResult, calibrated: Scene) -> GateResult:
    """The contact gate on the held-out trials: the fitted values' predictions against the real outcomes, on the
    calibrated scene (the one ``apply`` made, checked here: every fitted value present with this run's source).
    Refused (``SysIdRefused``) for a fit that is not usable: such a fit is no evidence, whatever its residual. A usable
    fit whose held-out residual is over the tolerance gives a failed gate result, not an error."""
    if not isinstance(result, SysIdResult):
        raise SysIdRefused(f"need a SysIdResult, got {type(result).__name__}")
    if not result.usable:
        raise SysIdRefused("this fit is not usable as contact evidence: " + "; ".join(result.blockers))
    for p, x in zip(result.params, result.fitted):
        try:
            sv = calibrated.values[p.key]
        except KeyError:
            raise SysIdRefused(f"the scene has no {p.key}") from None
        v = sv.value[p.index] if p.index is not None else sv.value
        if sv.source.tag != SOURCE_TAG or sv.source.ref != f"sysid:{result.run_id}" or v != x:
            raise SysIdRefused(f"the scene's {p.name} is not the value this run fitted ({result.run_id}); use apply()")
    try:
        return contact_gate(calibrated, result.heldout_predicted, result.heldout_observed, result.tolerance)
    except GateError as e:
        raise SysIdRefused(str(e)) from None
