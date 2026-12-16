"""Scale and frame alignment: from the pose solver's frame to the station's frame, through its calibrated cameras.

A pose solver (structure from motion) returns camera poses and points in a frame of its own: any origin, any
rotation, any scale. The splat it trains lives in that frame too. The station's calibrated cameras (overhead, front,
wrist, ...) are also in the capture, as anchor frames, and their poses in the station frame are known from
calibration. Their centres in both frames fix the similarity between the two (scale, rotation, translation):
``x_station = scale * R @ x_solver + t``.

Data shape
----------

- ``Similarity(scale, rotation, translation)``: a proper rotation (det +1), a scale above 0, all finite.
- ``Alignment``: the similarity, and per anchor camera the position error (meters, station frame) and the rotation
  error (degrees) between where the similarity puts the solver's camera and where calibration says it is. It passes
  only when every anchor is within both tolerances. ``passed`` is derived from the numbers on construction, so a
  record that says pass with an error above its tolerance is refused (as ``GateResult`` does).

Fails closed: fewer than ``MIN_ANCHORS`` anchors, anchors whose centres are (nearly) on one line (the rotation about
that line is then free), a non-finite number, a reflection, a scale of 0 or less. Each is refused by name.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["AlignError", "Alignment", "MIN_ANCHORS", "Similarity", "align_to_cameras", "umeyama", "rotation_angle_deg",
           "check_tolerance", "DEFAULT_TOL_M", "DEFAULT_TOL_DEG", "MAX_TOL_M", "MAX_TOL_DEG"]

MIN_ANCHORS = 3
#: the smallest spread of anchor centres off their best line, as a share of their overall spread
MIN_SPREAD = 0.05
DEFAULT_TOL_M = 0.005
DEFAULT_TOL_DEG = 1.0
#: the loosest tolerances accepted, so an alignment cannot pass by widening them
MAX_TOL_M = 0.02
MAX_TOL_DEG = 5.0


class AlignError(ValueError):
    """Alignment that cannot be computed or trusted: too few anchors, degenerate, not finite."""


def _array(x: Any, shape: tuple[int, ...], what: str) -> np.ndarray:
    if isinstance(x, (bool, np.bool_, str)):
        raise AlignError(f"{what}: must be numbers, got {x!r:.40}")
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as e:
        raise AlignError(f"{what}: not numbers ({e})") from None
    if a.shape != shape:
        raise AlignError(f"{what}: expected shape {shape}, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise AlignError(f"{what}: must be finite")
    return a


def check_rotation(r: Any, what: str) -> np.ndarray:
    """A proper rotation matrix (orthonormal within 1e-6, det +1), or AlignError."""
    a = _array(r, (3, 3), what)
    if not np.allclose(a.T @ a, np.eye(3), atol=1e-6) or abs(np.linalg.det(a) - 1.0) > 1e-6:
        raise AlignError(f"{what}: not a rotation (orthonormal with determinant +1)")
    return a


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """The angle of the rotation taking ``b`` to ``a``, in degrees."""
    m = a @ b.T
    c = (np.trace(m) - 1.0) / 2.0
    sn = float(np.linalg.norm([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])) / 2.0
    return float(math.degrees(math.atan2(sn, c)))  # atan2 keeps small angles exact, where acos(1 - e) does not


@dataclass(frozen=True)
class Similarity:
    """``x -> scale * rotation @ x + translation``."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        s = self.scale
        if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(s)) or float(s) <= 0:
            raise AlignError(f"scale must be a finite number above 0, got {s!r}")
        object.__setattr__(self, "scale", float(s))
        object.__setattr__(self, "rotation", check_rotation(self.rotation, "rotation"))
        object.__setattr__(self, "translation", _array(self.translation, (3,), "translation"))

    @classmethod
    def identity(cls) -> "Similarity":
        return cls(1.0, np.eye(3), np.zeros(3))

    def points(self, x: Any) -> np.ndarray:
        """Map points (N, 3) or one point (3,)."""
        a = np.asarray(x, dtype=float)
        return self.scale * a @ self.rotation.T + self.translation

    def rotate(self, r: np.ndarray) -> np.ndarray:
        """Map an orientation (a camera's axes as columns)."""
        return self.rotation @ r

    def inverse(self) -> "Similarity":
        rt = self.rotation.T
        return Similarity(1.0 / self.scale, rt, -(rt @ self.translation) / self.scale)

    def then(self, other: "Similarity") -> "Similarity":
        """``other`` after ``self``."""
        return Similarity(other.scale * self.scale, other.rotation @ self.rotation,
                          other.scale * other.rotation @ self.translation + other.translation)

    def to_dict(self) -> dict[str, Any]:
        return {"scale": self.scale, "rotation": self.rotation.tolist(), "translation": self.translation.tolist()}

    @classmethod
    def from_dict(cls, d: Any) -> "Similarity":
        if not isinstance(d, Mapping) or set(d) != {"scale", "rotation", "translation"}:
            raise AlignError("a similarity is {scale, rotation, translation}")
        return cls(d["scale"], d["rotation"], d["translation"])


def umeyama(src: Any, dst: Any) -> Similarity:
    """The similarity that best maps ``src`` points onto ``dst`` points in least squares (Umeyama 1991), with no
    reflection. Refuses fewer than ``MIN_ANCHORS`` pairs and points (nearly) on one line."""
    a, b = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if a.ndim != 2 or a.shape[1:] != (3,) or a.shape != b.shape:
        raise AlignError(f"need two (N, 3) point sets of the same size, got {a.shape} and {b.shape}")
    if len(a) < MIN_ANCHORS:
        raise AlignError(f"need at least {MIN_ANCHORS} anchor cameras to fix scale and rotation, got {len(a)}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise AlignError("anchor centres must be finite")
    for pts, what in ((a, "solver"), (b, "station")):
        sv = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
        if sv[0] <= 1e-9 or sv[1] / sv[0] < MIN_SPREAD:
            raise AlignError(f"the anchor centres are (nearly) on one line in the {what} frame: the rotation about "
                             "it is not fixed; add an anchor camera off that line")
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    xa, xb = a - mu_a, b - mu_b
    var_a = float(np.mean(np.sum(xa * xa, axis=1)))
    cov = xb.T @ xa / len(a)
    u, d, vt = np.linalg.svd(cov)
    s = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u) * np.linalg.det(vt))) or 1.0])
    rot = u @ s @ vt
    scale = float(np.trace(np.diag(d) @ s) / var_a)
    if not (math.isfinite(scale) and scale > 0):
        raise AlignError(f"the fitted scale is not a number above 0 ({scale!r})")
    return Similarity(scale, rot, mu_b - scale * rot @ mu_a)


def check_tolerance(x: Any, top: float, what: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise AlignError(f"{what} must be a number, got {x!r}")
    f = float(x)
    if not (math.isfinite(f) and 0 < f <= top):
        raise AlignError(f"{what} must be above 0 and at most {top}, got {x!r}")
    return f


@dataclass(frozen=True)
class Alignment:
    """A similarity and how well it puts each anchor camera where calibration says it is."""

    transform: Similarity
    position_errors_m: dict[str, float]
    rotation_errors_deg: dict[str, float]
    tolerance_m: float
    tolerance_deg: float
    passed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.transform, Similarity):
            raise AlignError("transform must be a Similarity")
        tm = check_tolerance(self.tolerance_m, MAX_TOL_M, "position tolerance (m)")
        td = check_tolerance(self.tolerance_deg, MAX_TOL_DEG, "rotation tolerance (deg)")
        object.__setattr__(self, "tolerance_m", tm)
        object.__setattr__(self, "tolerance_deg", td)
        pe, re_ = self.position_errors_m, self.rotation_errors_deg
        if not isinstance(pe, Mapping) or not isinstance(re_, Mapping) or set(pe) != set(re_):
            raise AlignError("position and rotation errors must name the same anchor cameras")
        if len(pe) < MIN_ANCHORS:
            raise AlignError(f"an alignment rests on at least {MIN_ANCHORS} anchors, got {len(pe)}")
        clean_p, clean_r = {}, {}
        for k in sorted(pe):
            for src, dst, what in ((pe, clean_p, "position"), (re_, clean_r, "rotation")):
                v = src[k]
                if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) \
                        or not math.isfinite(float(v)) or float(v) < 0:
                    raise AlignError(f"anchor {k!r}: {what} error must be a finite number of 0 or more, got {v!r}")
                dst[k] = float(v)
        object.__setattr__(self, "position_errors_m", clean_p)
        object.__setattr__(self, "rotation_errors_deg", clean_r)
        want = self.max_position_error_m <= tm and self.max_rotation_error_deg <= td
        if self.passed is not want:
            raise AlignError(f"alignment says passed={self.passed!r} but its numbers give {want}")

    @property
    def max_position_error_m(self) -> float:
        return max(self.position_errors_m.values())

    @property
    def max_rotation_error_deg(self) -> float:
        return max(self.rotation_errors_deg.values())

    def text(self) -> str:
        return (f"alignment: {'pass' if self.passed else 'FAIL'} (worst anchor {self.max_position_error_m * 1000:.2f} mm,"
                f" {self.max_rotation_error_deg:.3f} deg; tolerance {self.tolerance_m * 1000:.2f} mm, "
                f"{self.tolerance_deg:.3f} deg; scale {self.transform.scale:.6g}, n={len(self.position_errors_m)})")

    def to_dict(self) -> dict[str, Any]:
        return {"transform": self.transform.to_dict(), "position_errors_m": dict(self.position_errors_m),
                "rotation_errors_deg": dict(self.rotation_errors_deg), "tolerance_m": self.tolerance_m,
                "tolerance_deg": self.tolerance_deg, "passed": self.passed,
                "max_position_error_m": self.max_position_error_m,
                "max_rotation_error_deg": self.max_rotation_error_deg}

    @classmethod
    def from_dict(cls, d: Any) -> "Alignment":
        keys = {"transform", "position_errors_m", "rotation_errors_deg", "tolerance_m", "tolerance_deg", "passed",
                "max_position_error_m", "max_rotation_error_deg"}
        if not isinstance(d, Mapping) or set(d) != keys:
            raise AlignError("not an alignment record")
        a = cls(Similarity.from_dict(d["transform"]), dict(d["position_errors_m"]), dict(d["rotation_errors_deg"]),
                d["tolerance_m"], d["tolerance_deg"], d["passed"])
        if (d["max_position_error_m"], d["max_rotation_error_deg"]) != (a.max_position_error_m,
                                                                        a.max_rotation_error_deg):
            raise AlignError("alignment record: its worst errors do not match its per-anchor errors")
        return a


def align_to_cameras(solver_poses: Mapping[str, tuple[Any, Any]], station_poses: Mapping[str, tuple[Any, Any]],
                     tolerance_m: float = DEFAULT_TOL_M, tolerance_deg: float = DEFAULT_TOL_DEG) -> Alignment:
    """Fit the similarity from the solver frame to the station frame on the anchor cameras' centres, then check every
    anchor's centre and orientation against calibration.

    ``solver_poses`` and ``station_poses`` map an anchor camera name to ``(centre (3,), rotation (3, 3))`` with the
    camera's axes as columns. Every station anchor must have a solver pose (a missing one is refused by name: the
    pose solver failed to register a calibrated camera, and an alignment that skips it is not checked against it)."""
    tm = check_tolerance(tolerance_m, MAX_TOL_M, "position tolerance (m)")
    td = check_tolerance(tolerance_deg, MAX_TOL_DEG, "rotation tolerance (deg)")
    if not isinstance(station_poses, Mapping) or not station_poses:
        raise AlignError("no calibrated anchor cameras to align to")
    missing = sorted(set(station_poses) - set(solver_poses))
    if missing:
        raise AlignError(f"the pose solver has no pose for anchor cameras {missing}")
    names = sorted(station_poses)
    src = np.stack([_array(solver_poses[n][0], (3,), f"solver centre of {n}") for n in names])
    dst = np.stack([_array(station_poses[n][0], (3,), f"station centre of {n}") for n in names])
    src_r = {n: check_rotation(solver_poses[n][1], f"solver rotation of {n}") for n in names}
    dst_r = {n: check_rotation(station_poses[n][1], f"station rotation of {n}") for n in names}
    sim = umeyama(src, dst)
    mapped = sim.points(src)
    pos = {n: float(np.linalg.norm(mapped[i] - dst[i])) for i, n in enumerate(names)}
    rot = {n: rotation_angle_deg(sim.rotate(src_r[n]), dst_r[n]) for n in names}
    passed = max(pos.values()) <= tm and max(rot.values()) <= td
    return Alignment(sim, pos, rot, tm, td, passed)
