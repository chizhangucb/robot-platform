"""Three evidence gates, in order: geometry, contact, image match.

A gate compares the twin with the real station and passes or fails with the numbers on record. Gates run in order
because each one is only worth trusting once the one before it holds: a contact result on wrong geometry, or an image
match on wrong contact, proves nothing. ``TwinState.record`` refuses a gate whose predecessors have not passed on the
same scene, and a gate result belongs to one scene digest: change the scene and every gate is stale.

The evaluators are pure functions of the evidence the caller brings (measurements, real and simulated outcomes,
images). Where that evidence comes from is the caller's job: B09 fits contact and reports the residual, B11 supplies
the image pairs.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.twin.scene import Scene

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


@dataclass(frozen=True)
class GateResult:
    gate: str
    scene_digest: str  # the scene this was computed on; it can only be recorded against that scene
    passed: bool
    metric: str  # what was measured
    value: float  # the worst or overall number
    tolerance: float
    n: int  # how many comparisons it rests on
    detail: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        return (f"{self.gate}: {'pass' if self.passed else 'FAIL'} ({self.metric} {self.value:.4g}, "
                f"tolerance {self.tolerance:.4g}, n={self.n})")


def _tol(gate: str, tol: float) -> float:
    if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not math.isfinite(tol) or tol <= 0:
        raise GateError(f"tolerance must be a positive number, got {tol!r}")
    if tol > MAX_TOLERANCE[gate]:
        raise GateError(f"the {gate} gate accepts a tolerance up to {MAX_TOLERANCE[gate]}, got {tol}")
    return float(tol)


def geometry_gate(scene: Scene, reference: Mapping[str, Any], tolerance: float) -> GateResult:
    """Real measurements (key -> number or list of numbers, in the scene's units) against the scene. Every geometry
    value whose source is measured, scanned or better (rank 2+) must be in the reference, so the gate cannot pass on
    a handful of easy keys. A key the scene lacks fails the gate; an empty reference is refused."""
    tol = _tol("geometry", tolerance)
    if not reference:
        raise GateError("the geometry gate needs real measurements to compare with")
    required = sorted(k for k, v in scene.section("geometry").items() if v.source.rank >= 2)
    uncovered = [k for k in required if k not in reference]
    worst, errors, missing = 0.0, {}, []
    for key, real in reference.items():
        if key not in scene.values:
            missing.append(key)
            continue
        a = np.atleast_1d(np.asarray(scene.get(key), dtype=float))
        b = np.atleast_1d(np.asarray(real, dtype=float))
        if a.shape != b.shape or not np.all(np.isfinite(b)):
            raise GateError(f"measurement {key!r} has shape {b.shape}, the scene has {a.shape}, or it is not finite")
        errors[key] = float(np.max(np.abs(a - b)))
        worst = max(worst, errors[key])
    passed = not missing and not uncovered and worst <= tol
    return GateResult("geometry", scene.digest(), passed, "max abs error", worst, tol, len(reference),
                      {"errors": errors, "missing": missing, "uncovered": uncovered})


def contact_gate(scene: Scene, predicted: Sequence[float], observed: Sequence[float], tolerance: float,
                 min_samples: int = MIN_CONTACT_SAMPLES) -> GateResult:
    """Simulated and real contact outcomes (final ball position, slip distance, settle time: one number per trial, the
    same trials in the same order). Passes when the RMS residual is within ``tolerance`` and there are enough pairs."""
    tol = _tol("contact", tolerance)
    p, o = np.asarray(predicted, dtype=float).ravel(), np.asarray(observed, dtype=float).ravel()
    if p.size != o.size or p.size == 0:
        raise GateError(f"the contact gate needs equal, non-empty predicted and observed lists, got {p.size} and {o.size}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(o))):
        raise GateError("contact evidence must be finite")
    rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    enough = p.size >= min_samples
    return GateResult("contact", scene.digest(), enough and rmse <= tol, "rms residual", rmse, tol, int(p.size),
                      {"min_samples": min_samples, "enough_samples": enough})


def _unit(img: Any, view: str) -> np.ndarray:
    """Pixels scaled to 0..1 by the dtype's range (uint8 by 255), never by the pixels themselves."""
    a = np.asarray(img)
    if a.ndim < 2:
        raise GateError(f"view {view!r}: not an image")
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(float) / float(np.iinfo(a.dtype).max)
    if np.issubdtype(a.dtype, np.floating):
        if not np.all(np.isfinite(a)):
            raise GateError(f"view {view!r}: pixels must be finite")
        if a.min() < 0.0 or a.max() > 1.0:
            raise GateError(f"view {view!r}: float pixels must be in 0..1")
        return a.astype(float)
    raise GateError(f"view {view!r}: pixels must be integer or float, got {a.dtype}")


def image_gate(scene: Scene, pairs: Mapping[str, tuple[Any, Any]], tolerance: float,
               views: Sequence[str] | None = None) -> GateResult:
    """Per view, a simulated image and a real one of the same scene from the same pose (same shape and dtype). Passes
    when every required view is present and its mean absolute difference (0 to 1) is within ``tolerance``. The
    required views are the scene's cameras unless ``views`` names others, so leaving them out cannot skip a camera."""
    tol = _tol("image", tolerance)
    if not pairs:
        raise GateError("the image gate needs at least one view pair")
    need = tuple(views) if views is not None else tuple(sorted({k.split(".")[1] for k in scene.section("cameras")}))
    errors, missing = {}, [v for v in need if v not in pairs]
    for view, (sim, real) in pairs.items():
        if np.asarray(sim).dtype != np.asarray(real).dtype or np.asarray(sim).shape != np.asarray(real).shape:
            raise GateError(f"view {view!r}: images differ in shape or dtype")
        errors[view] = float(np.mean(np.abs(_unit(sim, view) - _unit(real, view))))
    worst = max(errors.values())
    return GateResult("image", scene.digest(), not missing and worst <= tol, "mean abs difference", worst, tol, len(pairs),
                      {"errors": errors, "missing": missing})


@dataclass
class TwinState:
    """Which gates a twin has passed, each against one scene digest. Saved next to ``scene.yaml``."""

    results: dict[str, dict[str, Any]] = field(default_factory=dict)  # gate -> {"scene": digest, "result": {...}}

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
        if result.scene_digest != scene_digest:
            raise GateError(f"the {result.gate} result was computed on scene {result.scene_digest[:12]}, "
                            f"not on {scene_digest[:12]}")
        self.can_run(result.gate, scene_digest)
        for later in GATES[GATES.index(result.gate) + 1:]:
            self.results.pop(later, None)
        self.results[result.gate] = {"scene": scene_digest, "result": asdict(result)}

    def to_json(self) -> str:
        return json.dumps({"results": self.results}, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "TwinState":
        data = json.loads(text)
        results = data.get("results", {})
        if not isinstance(results, dict) or set(results) - set(GATES):
            raise GateError("twin state file is not a gate record")
        return cls(results)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TwinState":
        return cls.from_json(path.read_text(encoding="utf-8")) if path.is_file() else cls()
