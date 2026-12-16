"""Three evidence gates, in order: geometry, contact, image match.

A gate compares the twin with the real station and passes or fails with the numbers on record. Gates run in order
because each one is only worth trusting once the one before it holds: a contact result on wrong geometry, or an image
match on wrong contact, proves nothing. ``TwinState.record`` refuses a gate whose predecessors have not passed on the
same scene, and a gate result belongs to one scene digest: change the scene and every gate is stale.

The evaluators are pure functions of the evidence the caller brings (measurements, real and simulated outcomes,
images). Where that evidence comes from is the caller's job: B09 fits contact and reports the residual, B11 supplies
the image pairs.

Bad numbers fail closed. Evidence that is empty, not finite, the wrong type or out of range is refused (GateError)
where it enters, every number through the one shared check (``rplat.twin._num``), and every reduction over per-item
errors refuses a non-finite one instead of skipping it (Python's ``max`` and NumPy's ``nanmax`` both skip a NaN). A
``GateResult`` cannot hold a pass its own numbers contradict, and a gate record read from disk is checked the same way.

Coverage is derived, never stored. What a gate must compare on a scene (``required``) comes from the scene and the
station's pinned base manifest: every geometry value of the manifest and every measured one, every camera of the
manifest and the scene. The evaluators use it, and so does ``TwinState.held_gates``, which is what the level counts:
a saved result whose compared items do not cover it does not hold, whatever its stored lists say.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.twin._num import MAX_EXACT_INT, finite, is_number, whole
from rplat.twin.scene import Scene, base_shapes, check_value, write_whole

__all__ = ["GATES", "GateError", "GateOrderError", "GateResult", "TwinState", "geometry_gate", "contact_gate", "image_gate",
           "required", "covers", "HAND_WRITTEN", "check_source"]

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
#: where a gate result's evidence came from, carried by the result itself (``GateResult.source``) so it can only be
#: recorded against the fit it was checked with. ``hand-written``: the caller's own file, judged as given (B08's path).
#: ``sysid:<run id>``: a contact result made by ``sysid.contact_check`` from that saved fit and the scene it made (B09).
HAND_WRITTEN = "hand-written"
_SYSID_SOURCE = re.compile(r"sysid:sysid-[0-9a-f]{12}")


def check_source(gate: str, source: Any) -> str:
    """A gate record's evidence source, or GateError: ``hand-written`` for any gate, ``sysid:<run id>`` for contact."""
    if source == HAND_WRITTEN or (gate == "contact" and isinstance(source, str) and _SYSID_SOURCE.fullmatch(source)):
        return source
    raise GateError(f"the {gate} gate's evidence source must be {HAND_WRITTEN!r}"
                    + (" or sysid:<run id>" if gate == "contact" else "") + f", got {source!r:.60}")


def required(gate: str, scene: Scene) -> frozenset[str]:
    """What ``gate`` must compare on ``scene``, from the scene and the station's pinned base manifest only: for
    geometry, every geometry key of the manifest and every geometry value of rank 2 or better; for image, every camera
    named in the manifest or the scene. Contact compares outcomes, not keys (its floor is ``MIN_CONTACT_SAMPLES``)."""
    keys = set(base_shapes(scene.twin_of)) | set(scene.values)
    if gate == "geometry":
        return frozenset({k for k in base_shapes(scene.twin_of) if k.startswith("geometry.")}
                         | {k for k, v in scene.section("geometry").items() if v.source.rank >= 2})
    if gate == "image":
        return frozenset(k.split(".")[1] for k in keys if k.startswith("cameras."))
    if gate == "contact":
        return frozenset()
    raise GateError(f"unknown gate {gate!r}")


def covers(result: GateResult, scene: Scene) -> bool:
    """Whether a result compared everything ``required`` asks on this scene, read from the items it actually compared
    (its per-item errors), never from its stored missing or uncovered lists."""
    if result.gate == "contact":
        return result.n >= MIN_CONTACT_SAMPLES
    compared = set(result.detail["errors"])
    if result.gate == "geometry" and not compared <= set(scene.section("geometry")):
        return False
    return required(result.gate, scene) <= compared


@dataclass(frozen=True)
class GateResult:
    """One gate's outcome. Checked on construction: the value, n and pass are re-derived from the per-item detail by
    the gate's own rule and any mismatch is refused, as is a tolerance the gate does not accept or a per-item error
    that is not finite. A result read back from a gate record goes through the same check, so a hand-edited or
    corrupt record cannot hold a pass its numbers do not support.

    ``source`` says where the evidence came from (``HAND_WRITTEN`` unless ``sysid.contact_check`` made the result from a
    saved fit) and travels with the result: ``TwinState.record`` reads it from here, never from a separate argument, so
    a result checked against one fit cannot be recorded as another's."""

    gate: str
    scene_digest: str  # the scene this was computed on; it can only be recorded against that scene
    passed: bool
    metric: str  # what was measured
    value: float  # the worst or overall number
    tolerance: float
    n: int  # how many comparisons it rests on
    detail: dict[str, Any] = field(default_factory=dict)
    source: str = HAND_WRITTEN

    def __post_init__(self) -> None:
        if self.gate not in GATES:
            raise GateError(f"unknown gate {self.gate!r}")
        check_source(self.gate, self.source)
        if not isinstance(self.scene_digest, str) or not _DIGEST.fullmatch(self.scene_digest):
            raise GateError(f"{self.gate} result: scene digest must be a sha256 hex digest")
        if not isinstance(self.passed, bool):
            raise GateError(f"{self.gate} result: passed must be true or false, got {self.passed!r}")
        value, tol, n = finite(self.value), finite(self.tolerance), whole(self.n)
        if value is None or value < 0:
            raise GateError(f"{self.gate} result: value must be a finite number of 0 or more, got {self.value!r}")
        if tol is None or not 0 < tol <= MAX_TOLERANCE[self.gate]:
            raise GateError(f"{self.gate} result: tolerance must be above 0 and up to {MAX_TOLERANCE[self.gate]}, "
                            f"got {self.tolerance!r}")
        if n is None or n < 1:
            raise GateError(f"{self.gate} result: n must be a whole number of 1 or more, got {self.n!r}")
        # NumPy numbers are numbers; the record keeps plain Python ones so it saves as JSON
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "n", n)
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
            ms, enough = whole(d["min_samples"]), d["enough_samples"]
            if ms is None or ms < MIN_CONTACT_SAMPLES or not isinstance(enough, bool) or enough != (self.n >= ms):
                raise GateError(f"{gate} result: min_samples {d['min_samples']!r} and enough_samples {enough!r} do not "
                                f"fit n={self.n}")
            object.__setattr__(self, "detail", {"min_samples": ms, "enough_samples": enough})
            return self.value, self.n, enough and self.value <= self.tolerance
        lists = [d[k] for k in keys - {"errors"}]
        if not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in lists):
            raise GateError(f"{gate} result: missing and uncovered are lists of names")
        errors = d["errors"]
        if not isinstance(errors, dict) or not all(isinstance(k, str) for k in errors):
            raise GateError(f"{gate} result: errors map a name to a number")
        top = 1.0 if gate == "image" else math.inf
        clean = {}
        for k, e in errors.items():
            clean[k] = finite(e)
            if clean[k] is None or not 0 <= clean[k] <= top:
                raise GateError(f"{gate} result: error for {k!r} must be a finite number in 0..{top}, got {e!r}")
        object.__setattr__(self, "detail", {**d, "errors": clean, **{k: list(d[k]) for k in keys - {"errors"}}})
        errors = clean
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
    t = finite(tol)
    if t is None or t <= 0:
        raise GateError(f"tolerance must be a positive number, got {tol!r}")
    if t > MAX_TOLERANCE[gate]:
        raise GateError(f"the {gate} gate accepts a tolerance up to {MAX_TOLERANCE[gate]}, got {tol}")
    return t


def _strict(x: Any, what: str) -> None:
    """Every number in ``x`` is a real number as given: a bool (Python's or NumPy's) or text anywhere, including
    inside lists and NumPy object arrays, is refused before anything converts it (``np.asarray([False, 0])`` is an
    int array, ``np.asarray("NaN", dtype=float)`` a NaN)."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind == "f":
            return
        if x.dtype.kind in "iu":
            if x.size and (int(x.max()) > MAX_EXACT_INT or int(x.min()) < -MAX_EXACT_INT):
                raise GateError(f"{what}: integers beyond 2**53 cannot be compared exactly as floats")
            return
        if x.dtype.kind != "O":
            raise GateError(f"{what}: must be numbers, got {x.dtype}")
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        for item in x:
            _strict(item, what)
    elif not is_number(x):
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
    """Real measurements (key -> number or list of numbers, in the scene's units) against the scene. Everything
    ``required`` names (the manifest's geometry and every measured geometry value) must be in the reference, so the
    gate cannot pass on a handful of easy keys. A key the scene lacks fails the gate; an empty reference, a key from
    another section, and a measurement that is not finite or out of its unit's range are refused."""
    tol = _tol("geometry", tolerance)
    if not isinstance(reference, Mapping) or not reference:
        raise GateError("the geometry gate needs real measurements (key -> number) to compare with")
    uncovered = sorted(k for k in required("geometry", scene) if k not in reference)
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
    ms = whole(min_samples)
    if ms is None or ms < MIN_CONTACT_SAMPLES:
        raise GateError(f"min_samples must be a whole number of {MIN_CONTACT_SAMPLES} or more, got {min_samples!r}")
    min_samples = ms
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


def _pixels(img: Any, view: str) -> np.ndarray:
    """An image as an array, its elements checked before conversion like any other evidence: a bool or object array,
    or a list holding a bool or text anywhere (``[[False, 0.0]]`` would become a float array), is refused."""
    if isinstance(img, np.ndarray):
        if img.dtype.kind not in "uif":
            raise GateError(f"view {view!r}: pixels must be numbers, got {img.dtype}")
        a = img
    else:
        _strict(img, f"view {view!r}")
        try:
            a = np.asarray(img)
        except (ValueError, TypeError) as e:
            raise GateError(f"view {view!r}: not an image ({e})") from None
    # byte order is storage, not depth: a big-endian uint16 (">u2") is the same 16-bit image
    return a.astype(a.dtype.newbyteorder("="), copy=False)


def _unit(a: np.ndarray, view: str) -> np.ndarray:
    """Pixels scaled to 0..1 by the dtype's range (uint8 by 255, uint16 by 65535), never by the pixels themselves.
    Only uint8, uint16 and float in 0..1 are read; an empty image is refused."""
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
    required views are ``required`` (every camera of the manifest and the scene) plus any ``views`` names: naming views
    adds to them, never replaces them, so no camera can be left out."""
    tol = _tol("image", tolerance)
    if not isinstance(pairs, Mapping) or not pairs:
        raise GateError("the image gate needs at least one view pair")
    if views is not None and (isinstance(views, str) or not all(isinstance(v, str) for v in views)):
        raise GateError(f"views must be a list of view names, got {views!r}")
    need = sorted(required("image", scene) | set(views or ()))
    if not need:
        raise GateError("the image gate needs at least one required view: the scene has no cameras and none were named")
    errors, missing = {}, [v for v in need if v not in pairs]
    for view, pair in pairs.items():
        if not isinstance(view, str) or not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise GateError(f"view {view!r}: give a view name and a (sim, real) pair")
        sim, real = _pixels(pair[0], view), _pixels(pair[1], view)
        if sim.dtype != real.dtype or sim.shape != real.shape:
            raise GateError(f"view {view!r}: images differ in shape or dtype")
        errors[view] = float(np.mean(np.abs(_unit(sim, view) - _unit(real, view))))
    worst = _worst(errors, "image gate")
    return GateResult("image", scene.digest(), not missing and worst <= tol, METRICS["image"], worst, tol, len(pairs),
                      {"errors": errors, "missing": missing})


@dataclass
class TwinState:
    """Which gates a twin has passed, each against one scene digest. Saved next to ``scene.yaml``."""

    #: gate -> {"scene": digest, "result": {...}, "source": where the evidence came from}. The source is the result's
    #: own (``GateResult.source``), kept beside it in the file; a copy inside "result" is refused. A record written
    #: before sources were kept has no "source"; ``source`` reads it as None and status shows "not recorded".
    results: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Every entry is rebuilt as a ``GateResult``, so a record whose numbers do not support its pass (a NaN value,
        ``"passed": "false"`` as text, a value over its tolerance) is refused, not trusted."""
        if not isinstance(self.results, dict) or set(self.results) - set(GATES):
            raise GateError("twin state is not a gate record")
        for gate, entry in self.results.items():
            if not isinstance(entry, dict) or set(entry) - {"source"} != {"scene", "result"} \
                    or not isinstance(entry["result"], dict):
                raise GateError(f"twin state: the {gate} entry is not a gate result")
            if "source" in entry:
                check_source(gate, entry["source"])
            if "source" in entry["result"]:  # one place only: two copies could disagree
                raise GateError(f"twin state: the {gate} entry keeps its source beside the result, not inside it")
            try:
                r = GateResult(**entry["result"], source=entry.get("source", HAND_WRITTEN))
            except TypeError as e:
                raise GateError(f"twin state: the {gate} entry is not a gate result ({e})") from None
            if r.gate != gate or r.scene_digest != entry["scene"]:
                raise GateError(f"twin state: the {gate} entry names gate {r.gate!r} or another scene")

    def source(self, gate: str) -> str | None:
        """Where the recorded ``gate`` result's evidence came from (``HAND_WRITTEN`` or ``sysid:<run id>``); None
        when no result is recorded or the record predates sources."""
        r = self.results.get(gate)
        return r.get("source") if r else None

    def passed(self, gate: str, scene_digest: str) -> bool:
        r = self.results.get(gate)
        return bool(r and r["scene"] == scene_digest and r["result"]["passed"])

    def held_gates(self, scene: Scene) -> tuple[str, ...]:
        """Gates that hold on this scene, in order: recorded as passed on its digest and covering what ``required``
        derives from the scene and its manifest. This, not the stored pass alone, is what a level counts."""
        digest, out = scene.digest(), []
        for g in GATES:
            if not self.passed(g, digest) or not covers(GateResult(**self.results[g]["result"]), scene):
                break
            out.append(g)
        return tuple(out)

    def passed_gates(self, scene_digest: str) -> tuple[str, ...]:
        """Gates recorded as passed on this digest, in order (what ``can_run`` checks). The level counts
        ``held_gates``, which also checks coverage against the scene."""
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
        """Keep a result and where its evidence came from, read from the result (``GateResult.source``) and never
        given beside it, so a result checked against one fit cannot be kept as another's. Refused when an earlier gate
        has not passed on this scene. A re-run drops every later gate."""
        if not isinstance(result, GateResult):
            raise GateError(f"only a GateResult can be recorded, got {type(result).__name__}")
        check_source(result.gate, result.source)
        if result.scene_digest != scene_digest:
            raise GateError(f"the {result.gate} result was computed on scene {result.scene_digest[:12]}, "
                            f"not on {scene_digest[:12]}")
        self.can_run(result.gate, scene_digest)
        for later in GATES[GATES.index(result.gate) + 1:]:
            self.results.pop(later, None)
        body = asdict(result)
        source = body.pop("source")  # kept beside the result, as gates.json has held it since B09
        self.results[result.gate] = {"scene": scene_digest, "result": body, "source": source}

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
        """Write the record whole or not at all (a temp file, then one rename). Callers hold the twin's
        ``scene_lock`` from reading the scene to this write."""
        path.parent.mkdir(parents=True, exist_ok=True)
        write_whole(path, self.to_json().encode("utf-8"))

    @classmethod
    def load(cls, path: Path) -> "TwinState":
        return cls.from_json(path.read_text(encoding="utf-8")) if path.is_file() else cls()
