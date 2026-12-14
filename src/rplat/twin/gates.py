"""Three evidence gates, in order: geometry, contact, image match.

A gate compares the twin with the real station and passes or fails with the numbers on record. Gates run in order
because each one is only worth trusting once the one before it holds: a contact result on wrong geometry, or an image
match on wrong contact, proves nothing. ``TwinState.record`` refuses a gate whose predecessors have not passed on the
same scene, and a gate result belongs to one scene digest: change the scene and every gate is stale.

The evaluators are pure functions of the evidence the caller brings (measurements, real and simulated outcomes,
images). Where that evidence comes from is the caller's job: B09 fits contact and reports the residual, B11 supplies
the image pairs.

Bad numbers fail closed. Evidence that is empty, not finite, the wrong type or out of range is refused (GateError)
where it enters, and every reduction over per-item errors refuses a non-finite one instead of skipping it (Python's
``max`` and NumPy's ``nanmax`` both skip a NaN). A ``GateResult`` cannot hold a pass its own numbers contradict, and a
gate record read from disk is checked the same way.
"""
from __future__ import annotations

import json
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.twin.scene import Scene, check_value

__all__ = ["GATES", "GateError", "GateOrderError", "GateResult", "TwinState", "geometry_gate", "contact_gate", "image_gate"]

GATES = ("geometry", "contact", "image")
MIN_CONTACT_SAMPLES = 5


class GateError(ValueError):
    """Evidence that cannot be judged: empty, the wrong shape, not finite."""


class GateOrderError(RuntimeError):
    """A gate run before the ones it depends on have passed."""


#: the largest tolerance each gate accepts, so a caller cannot pass a gate by widening it. Units are the gate's own
#: (meters for geometry, outcome units for contact, 0 to 1 pixel error for image). B09 owns the contact limit.
MAX_TOLERANCE = {"geometry": 0.01, "contact": 0.05, "image": 0.1}
#: what each gate's value measures
METRICS = {"geometry": "max abs error", "contact": "rms residual", "image": "mean abs difference"}
#: pixel types the image gate reads; the dtype is the bit depth, so a wider integer type holding 8-bit data would
#: shrink every error toward 0
IMAGE_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _is_count(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_real(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@dataclass(frozen=True)
class GateResult:
    """One gate's outcome. Checked on construction: the value, n and pass are re-derived from the per-item detail by
    the gate's own rule and any mismatch is refused, as is a tolerance the gate does not accept or a per-item error
    that is not finite. A result read back from a gate record goes through the same check, so a hand-edited or
    corrupt record cannot hold a pass its numbers do not support."""

    gate: str
    scene_digest: str  # the scene this was computed on; it can only be recorded against that scene
    passed: bool
    metric: str  # what was measured
    value: float  # the worst or overall number
    tolerance: float
    n: int  # how many comparisons it rests on
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gate not in GATES:
            raise GateError(f"unknown gate {self.gate!r}")
        if not isinstance(self.scene_digest, str) or not _DIGEST.fullmatch(self.scene_digest):
            raise GateError(f"{self.gate} result: scene digest must be a sha256 hex digest")
        if not isinstance(self.passed, bool):
            raise GateError(f"{self.gate} result: passed must be true or false, got {self.passed!r}")
        if not _is_real(self.value) or not math.isfinite(self.value) or self.value < 0:
            raise GateError(f"{self.gate} result: value must be a finite number of 0 or more, got {self.value!r}")
        if not _is_real(self.tolerance) or not math.isfinite(self.tolerance) or not 0 < self.tolerance <= MAX_TOLERANCE[self.gate]:
            raise GateError(f"{self.gate} result: tolerance must be above 0 and up to {MAX_TOLERANCE[self.gate]}, "
                            f"got {self.tolerance!r}")
        if not _is_count(self.n) or self.n < 1:
            raise GateError(f"{self.gate} result: n must be a whole number of 1 or more, got {self.n!r}")
        if self.metric != METRICS[self.gate]:
            raise GateError(f"{self.gate} result: metric must be {METRICS[self.gate]!r}, got {self.metric!r}")
        value, n, passed = self._derive()
        if (value, n, passed) != (self.value, self.n, self.passed):
            raise GateError(f"{self.gate} result does not match its own detail: it says value {self.value!r}, n={self.n}, "
                            f"passed={self.passed}; the detail gives value {value!r}, n={n}, passed={passed}")

    def _derive(self) -> tuple[float, int, bool]:
        """Value, n and pass re-derived from the per-item detail, by the gate's own rule. Every per-item error must be
        a finite number; one that is not is refused, never skipped."""
        d, gate = self.detail, self.gate
        keys = {"geometry": {"errors", "missing", "uncovered"}, "image": {"errors", "missing"},
                "contact": {"min_samples", "enough_samples"}}[gate]
        if not isinstance(d, dict) or set(d) != keys:
            raise GateError(f"{gate} result: detail must hold exactly {', '.join(sorted(keys))}")
        if gate == "contact":
            ms, enough = d["min_samples"], d["enough_samples"]
            if not _is_count(ms) or ms < MIN_CONTACT_SAMPLES or not isinstance(enough, bool) or enough != (self.n >= ms):
                raise GateError(f"{gate} result: min_samples {ms!r} and enough_samples {enough!r} do not fit n={self.n}")
            return self.value, self.n, enough and self.value <= self.tolerance
        lists = [d[k] for k in keys - {"errors"}]
        if not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in lists):
            raise GateError(f"{gate} result: missing and uncovered are lists of names")
        errors = d["errors"]
        if not isinstance(errors, dict) or not all(isinstance(k, str) for k in errors):
            raise GateError(f"{gate} result: errors map a name to a number")
        top = 1.0 if gate == "image" else math.inf
        for k, e in errors.items():
            if not _is_real(e) or not math.isfinite(e) or not 0 <= e <= top:
                raise GateError(f"{gate} result: error for {k!r} must be a finite number in 0..{top}, got {e!r}")
        if gate == "image":
            if not errors:
                raise GateError("image result: no view was compared")
            worst = max(errors.values())
            return worst, len(errors), not d["missing"] and worst <= self.tolerance
        worst = max(errors.values()) if errors else 0.0
        return (worst, len(errors) + len(d["missing"]),
                bool(errors) and not d["missing"] and not d["uncovered"] and worst <= self.tolerance)

    def text(self) -> str:
        return (f"{self.gate}: {'pass' if self.passed else 'FAIL'} ({self.metric} {self.value:.4g}, "
                f"tolerance {self.tolerance:.4g}, n={self.n})")


def _tol(gate: str, tol: float) -> float:
    if not _is_real(tol) or not math.isfinite(tol) or tol <= 0:
        raise GateError(f"tolerance must be a positive number, got {tol!r}")
    if tol > MAX_TOLERANCE[gate]:
        raise GateError(f"the {gate} gate accepts a tolerance up to {MAX_TOLERANCE[gate]}, got {tol}")
    return float(tol)


def _strict(x: Any, what: str) -> None:
    """Every number in ``x`` is a real number as given: a bool (Python's or NumPy's) or text anywhere, including
    inside lists and NumPy object arrays, is refused before anything converts it (``np.asarray([False, 0])`` is an
    int array, ``np.asarray("NaN", dtype=float)`` a NaN)."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind in "iuf":
            return
        if x.dtype.kind != "O":
            raise GateError(f"{what}: must be numbers, got {x.dtype}")
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        for item in x:
            _strict(item, what)
    elif isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        raise GateError(f"{what}: must be numbers, got {x!r:.60}")


def _numbers(x: Any, what: str) -> np.ndarray:
    """Evidence as a non-empty float array of finite numbers, its types checked before conversion (``_strict``)."""
    _strict(x, what)
    try:
        a = np.asarray(x, dtype=float)
    except (ValueError, TypeError) as e:
        raise GateError(f"{what}: not a list of numbers ({e})") from None
    if a.size == 0:
        raise GateError(f"{what}: is empty")
    if not np.all(np.isfinite(a)):
        raise GateError(f"{what}: must be finite")
    return a


def _worst(errors: Mapping[str, float], what: str) -> float:
    """The largest error, refusing (never skipping) one that is not finite. ``max`` skips a NaN that is not first."""
    if not errors:
        raise GateError(f"{what}: nothing was compared")
    bad = sorted(k for k, e in errors.items() if not math.isfinite(e))
    if bad:
        raise GateError(f"{what}: error is not finite for {', '.join(bad)}")
    return max(errors.values())


def geometry_gate(scene: Scene, reference: Mapping[str, Any], tolerance: float) -> GateResult:
    """Real measurements (key -> number or list of numbers, in the scene's units) against the scene. Every geometry
    value whose source is measured, scanned or better (rank 2+) must be in the reference, so the gate cannot pass on
    a handful of easy keys. A key the scene lacks fails the gate; an empty reference, a key from another section, and
    a measurement that is not finite or out of its unit's range are refused."""
    tol = _tol("geometry", tolerance)
    if not isinstance(reference, Mapping) or not reference:
        raise GateError("the geometry gate needs real measurements (key -> number) to compare with")
    required = sorted(k for k, v in scene.section("geometry").items() if v.source.rank >= 2)
    uncovered = [k for k in required if k not in reference]
    errors, missing = {}, []
    for key, real in reference.items():
        if not isinstance(key, str) or not key.startswith("geometry."):
            raise GateError(f"the geometry gate compares geometry values only, got {key!r}")
        if hasattr(real, "tolist"):  # a NumPy array or scalar
            real = real.tolist()
        try:
            check_value(key, real)
        except ValueError as e:
            raise GateError(f"measurement {e}") from None
        if key not in scene.values:
            missing.append(key)
            continue
        a = np.atleast_1d(_numbers(scene.get(key), f"scene value {key!r}"))
        b = np.atleast_1d(_numbers(real, f"measurement {key!r}"))
        if a.shape != b.shape:
            raise GateError(f"measurement {key!r} has shape {b.shape}, the scene has {a.shape}")
        errors[key] = float(np.max(np.abs(a - b)))
    worst = _worst(errors, "geometry gate") if errors else 0.0  # only missing keys: the gate fails on them
    passed = bool(errors) and not missing and not uncovered and worst <= tol
    return GateResult("geometry", scene.digest(), passed, METRICS["geometry"], worst, tol, len(reference),
                      {"errors": errors, "missing": missing, "uncovered": uncovered})


def contact_gate(scene: Scene, predicted: Sequence[float], observed: Sequence[float], tolerance: float,
                 min_samples: int = MIN_CONTACT_SAMPLES) -> GateResult:
    """Simulated and real contact outcomes (final ball position, slip distance, settle time: one number per trial, the
    same trials in the same order). Passes when the RMS residual is within ``tolerance`` and there are enough pairs.
    ``min_samples`` can ask for more pairs than ``MIN_CONTACT_SAMPLES``, never fewer."""
    tol = _tol("contact", tolerance)
    if not _is_count(min_samples) or min_samples < MIN_CONTACT_SAMPLES:
        raise GateError(f"min_samples must be a whole number of {MIN_CONTACT_SAMPLES} or more, got {min_samples!r}")
    p, o = _numbers(predicted, "predicted"), _numbers(observed, "observed")
    if p.ndim != 1 or o.ndim != 1 or p.size != o.size:
        raise GateError(f"the contact gate needs two flat lists of the same length, got shapes {p.shape} and {o.shape}")
    with np.errstate(over="ignore", invalid="ignore"):  # an overflow is refused just below
        rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    if not math.isfinite(rmse):
        raise GateError("contact residual is not finite (outcomes too large to compare)")
    enough = p.size >= min_samples
    return GateResult("contact", scene.digest(), enough and rmse <= tol, METRICS["contact"], rmse, tol, int(p.size),
                      {"min_samples": min_samples, "enough_samples": enough})


def _unit(img: Any, view: str) -> np.ndarray:
    """Pixels scaled to 0..1 by the dtype's range (uint8 by 255, uint16 by 65535), never by the pixels themselves.
    Only uint8, uint16 and float in 0..1 are read; an empty image is refused."""
    a = np.asarray(img)
    if a.ndim not in (2, 3) or a.size == 0:
        raise GateError(f"view {view!r}: not an image (shape {a.shape}); need height x width [x channels], non-empty")
    if a.dtype in IMAGE_DTYPES:
        return a.astype(float) / float(np.iinfo(a.dtype).max)
    if np.issubdtype(a.dtype, np.floating):
        if not np.all(np.isfinite(a)):
            raise GateError(f"view {view!r}: pixels must be finite")
        if a.min() < 0.0 or a.max() > 1.0:
            raise GateError(f"view {view!r}: float pixels must be in 0..1")
        return a.astype(float)
    raise GateError(f"view {view!r}: pixels must be uint8, uint16 or float in 0..1, got {a.dtype}")


def image_gate(scene: Scene, pairs: Mapping[str, tuple[Any, Any]], tolerance: float,
               views: Sequence[str] | None = None) -> GateResult:
    """Per view, a simulated image and a real one of the same scene from the same pose (same shape and dtype). Passes
    when every required view is present and its mean absolute difference (0 to 1) is within ``tolerance``. The
    required views are the scene's cameras plus any ``views`` names: naming views adds to them, never replaces them,
    so no camera can be left out."""
    tol = _tol("image", tolerance)
    if not isinstance(pairs, Mapping) or not pairs:
        raise GateError("the image gate needs at least one view pair")
    if views is not None and (isinstance(views, str) or not all(isinstance(v, str) for v in views)):
        raise GateError(f"views must be a list of view names, got {views!r}")
    need = sorted({k.split(".")[1] for k in scene.section("cameras")} | set(views or ()))
    if not need:
        raise GateError("the image gate needs at least one required view: the scene has no cameras and none were named")
    errors, missing = {}, [v for v in need if v not in pairs]
    for view, pair in pairs.items():
        if not isinstance(view, str) or not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise GateError(f"view {view!r}: give a view name and a (sim, real) pair")
        sim, real = np.asarray(pair[0]), np.asarray(pair[1])
        if sim.dtype != real.dtype or sim.shape != real.shape:
            raise GateError(f"view {view!r}: images differ in shape or dtype")
        errors[view] = float(np.mean(np.abs(_unit(sim, view) - _unit(real, view))))
    worst = _worst(errors, "image gate")
    return GateResult("image", scene.digest(), not missing and worst <= tol, METRICS["image"], worst, tol, len(pairs),
                      {"errors": errors, "missing": missing})


@dataclass
class TwinState:
    """Which gates a twin has passed, each against one scene digest. Saved next to ``scene.yaml``."""

    results: dict[str, dict[str, Any]] = field(default_factory=dict)  # gate -> {"scene": digest, "result": {...}}

    def __post_init__(self) -> None:
        """Every entry is rebuilt as a ``GateResult``, so a record whose numbers do not support its pass (a NaN value,
        ``"passed": "false"`` as text, a value over its tolerance) is refused, not trusted."""
        if not isinstance(self.results, dict) or set(self.results) - set(GATES):
            raise GateError("twin state is not a gate record")
        for gate, entry in self.results.items():
            if not isinstance(entry, dict) or set(entry) != {"scene", "result"} or not isinstance(entry["result"], dict):
                raise GateError(f"twin state: the {gate} entry is not a gate result")
            try:
                r = GateResult(**entry["result"])
            except TypeError as e:
                raise GateError(f"twin state: the {gate} entry is not a gate result ({e})") from None
            if r.gate != gate or r.scene_digest != entry["scene"]:
                raise GateError(f"twin state: the {gate} entry names gate {r.gate!r} or another scene")

    def passed(self, gate: str, scene_digest: str) -> bool:
        r = self.results.get(gate)
        return bool(r and r["scene"] == scene_digest and r["result"]["passed"])

    def passed_gates(self, scene_digest: str) -> tuple[str, ...]:
        """Gates passed on this scene, counted only while every earlier gate also holds."""
        out = []
        for g in GATES:
            if not self.passed(g, scene_digest):
                break
            out.append(g)
        return tuple(out)

    def stale_gates(self, scene_digest: str) -> tuple[str, ...]:
        """Gates recorded against an older scene."""
        return tuple(g for g in GATES if g in self.results and self.results[g]["scene"] != scene_digest)

    def can_run(self, gate: str, scene_digest: str) -> None:
        if gate not in GATES:
            raise GateOrderError(f"unknown gate {gate!r}; gates, in order: {', '.join(GATES)}")
        for earlier in GATES[: GATES.index(gate)]:
            if not self.passed(earlier, scene_digest):
                raise GateOrderError(f"the {gate} gate needs the {earlier} gate passed on this scene first "
                                     f"(order: {', '.join(GATES)})")

    def record(self, result: GateResult, scene_digest: str) -> None:
        """Keep a result. Refused when an earlier gate has not passed on this scene. A re-run drops every later gate."""
        if not isinstance(result, GateResult):
            raise GateError(f"only a GateResult can be recorded, got {type(result).__name__}")
        if result.scene_digest != scene_digest:
            raise GateError(f"the {result.gate} result was computed on scene {result.scene_digest[:12]}, "
                            f"not on {scene_digest[:12]}")
        self.can_run(result.gate, scene_digest)
        for later in GATES[GATES.index(result.gate) + 1:]:
            self.results.pop(later, None)
        self.results[result.gate] = {"scene": scene_digest, "result": asdict(result)}

    def to_json(self) -> str:
        return json.dumps({"results": self.results}, indent=2, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "TwinState":
        """Read a gate record; its entries are checked as on construction."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise GateError(f"twin state file is not JSON: {e}") from None
        return cls(data.get("results", {}) if isinstance(data, dict) else None)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TwinState":
        return cls.from_json(path.read_text(encoding="utf-8")) if path.is_file() else cls()
