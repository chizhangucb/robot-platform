"""Pose solve: where every capture frame was taken, and points on the scene, in the solver's own frame.

Data shape
----------

``PoseSolution``: per frame name a ``(centre (3,), rotation (3, 3))`` with the camera's axes as columns, looking down
its own -z axis with +y up (sim6's convention); sparse points (N, 3) on the scene's surfaces; the solver's name. All
in the solver's frame: any origin, rotation and scale. ``rplat.twin.align`` maps it to the station frame through the
anchor cameras; nothing here knows that frame.

Solvers
-------

- ``fake``: for sim captures. It reads the capture's sim truth and hands it back in a frame of its own (a seeded
  random rotation, scale and offset: the gauge a real solver would pick), optionally with noise. The gauge is kept on
  the solution (``truth_gauge``) only so a test or the live proof can check alignment recovered it; the pipeline
  never reads it. A real capture has no truth and is refused.
- ``colmap_text``: reads a COLMAP sparse model in text form (``cameras.txt``, ``images.txt``, ``points3D.txt``), the
  common output of COLMAP and of the solvers F04 lists as exporting COLMAP format. Only pinhole models with square
  pixels and a centred principal point are read, and each must agree with the frame's own field of view and size
  (within 1 percent): a distorted model would put the splat in the wrong place without saying so.

Fails closed: an anchor frame with no pose, or fewer than ``MIN_REGISTERED`` of the guide frames posed, is refused by
name. So is any pose that is not finite or not a rotation.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rplat.twin.align import AlignError, Similarity, check_rotation
from rplat.twin.capture import Capture

__all__ = ["PoseError", "PoseSolution", "SOLVERS", "solve", "fake_solve", "read_colmap_text", "MIN_REGISTERED"]

MIN_REGISTERED = 0.9  # share of guide frames that must get a pose
SOLVERS = ("fake", "colmap_text")
_FLIP = np.diag([1.0, -1.0, -1.0])  # COLMAP's camera (x right, y down, z forward) to ours (y up, looking down -z)


class PoseError(ValueError):
    """A pose solve that failed or cannot be trusted."""


@dataclass
class PoseSolution:
    solver: str
    poses: dict[str, tuple[np.ndarray, np.ndarray]]
    points: np.ndarray
    truth_gauge: Similarity | None = None  # fake only: station frame to solver frame. Checks read it, the pipeline never
    detail: dict[str, Any] = field(default_factory=dict)

    def check(self, capture: Capture) -> None:
        """Refuse a solution the pipeline cannot use on ``capture`` (see the module doc)."""
        unknown = sorted(set(self.poses) - set(capture.frames))
        if unknown:
            raise PoseError(f"{self.solver}: poses for frames the capture does not have: {unknown[:5]}")
        for name, (c, r) in self.poses.items():
            c = np.asarray(c, dtype=float)
            if c.shape != (3,) or not np.all(np.isfinite(c)):
                raise PoseError(f"{self.solver}: frame {name}: centre is not 3 finite numbers")
            try:
                check_rotation(r, f"frame {name} rotation")
            except AlignError as e:
                raise PoseError(f"{self.solver}: {e}") from None
        anchors = sorted(f.name for f in capture.of_role("anchor") if f.name not in self.poses)
        if anchors:
            raise PoseError(f"{self.solver}: anchor frames not posed: {anchors}; alignment needs every calibrated camera")
        guides = [f.name for f in capture.of_role("guide")]
        posed = [n for n in guides if n in self.poses]
        if len(posed) < MIN_REGISTERED * len(guides):
            missing = sorted(set(guides) - set(posed))
            raise PoseError(f"{self.solver}: only {len(posed)} of {len(guides)} guide frames posed (need "
                            f"{MIN_REGISTERED:.0%}); not posed: {missing[:10]}")
        p = np.asarray(self.points, dtype=float)
        if p.ndim != 2 or p.shape[1:] != (3,) or len(p) == 0 or not np.all(np.isfinite(p)):
            raise PoseError(f"{self.solver}: sparse points must be a non-empty (N, 3) array of finite numbers")


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _small_rotation(rng: np.random.Generator, deg: float) -> np.ndarray:
    if deg <= 0:
        return np.eye(3)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    a = math.radians(rng.normal(0.0, deg))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def fake_solve(capture: Capture, *, seed: int = 0, noise_m: float = 0.0, noise_deg: float = 0.0) -> PoseSolution:
    """The sim truth, handed back in a seeded random frame (see the module doc)."""
    if capture.truth is None:
        raise PoseError("the fake pose solver reads a sim capture's truth; this capture has none (use a real solver)")
    for v, what in ((noise_m, "noise_m"), (noise_deg, "noise_deg")):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v >= 0):
            raise PoseError(f"{what} must be a finite number of 0 or more, got {v!r}")
    rng = np.random.default_rng(seed)
    gauge = Similarity(float(rng.uniform(0.5, 2.0)), _random_rotation(rng), rng.uniform(-2.0, 2.0, size=3))
    t = capture.truth
    poses = {}
    for i, name in enumerate(map(str, t["names"])):
        c = gauge.points(t["centers"][i]) + gauge.scale * rng.normal(0.0, noise_m, size=3) if noise_m else \
            gauge.points(t["centers"][i])
        poses[name] = (c, _small_rotation(rng, noise_deg) @ gauge.rotate(t["rotations"][i]))
    return PoseSolution("fake", poses, gauge.points(t["points"]), gauge,
                        {"seed": seed, "noise_m": noise_m, "noise_deg": noise_deg})


def _qvec_to_rotation(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        raise PoseError("COLMAP model: an image's qvec is zero, not a rotation")
    w, x, y, z = q / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _lines(path: Path) -> list[list[str]]:
    if not path.is_file():
        raise PoseError(f"COLMAP model: {path.name} is missing")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise PoseError(f"COLMAP model: cannot read {path.name}: {e}") from None
    return [ln.split() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def _floats(parts: list[str], what: str) -> np.ndarray:
    try:
        a = np.array([float(x) for x in parts])
    except ValueError:
        raise PoseError(f"COLMAP model: {what} must be numbers") from None
    if not np.all(np.isfinite(a)):
        raise PoseError(f"COLMAP model: {what} must be finite")
    return a


def read_colmap_text(model_dir: str | Path, capture: Capture) -> PoseSolution:
    """Poses and points from a COLMAP text model, each image matched to a capture frame by file name."""
    d = Path(model_dir)
    cams: dict[str, tuple[str, int, int, np.ndarray]] = {}
    for parts in _lines(d / "cameras.txt"):
        if len(parts) < 5:
            raise PoseError("COLMAP model: a camera line is CAMERA_ID MODEL WIDTH HEIGHT PARAMS")
        model = parts[1]
        if model not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise PoseError(f"COLMAP model: camera {parts[0]} is {model}; only PINHOLE and SIMPLE_PINHOLE are read "
                            "(undistort first)")
        try:
            w, h = int(parts[2]), int(parts[3])
        except ValueError:
            raise PoseError(f"COLMAP model: camera {parts[0]} size must be whole numbers") from None
        params = _floats(parts[4:], f"camera {parts[0]} parameters")
        if len(params) != (4 if model == "PINHOLE" else 3):
            raise PoseError(f"COLMAP model: camera {parts[0]} has {len(params)} parameters for {model}")
        fx, fy, cx, cy = (params if model == "PINHOLE" else [params[0], params[0], params[1], params[2]])
        cams[parts[0]] = (model, w, h, np.array([fx, fy, cx, cy]))
    lines = _lines(d / "images.txt")
    by_file = {Path(f["file"]).name: f["name"] for f in capture.manifest["frames"]}
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    # images.txt holds two lines per image: the pose, then its 2D points (which may be empty and so be skipped above,
    # so pose lines are told apart by their shape: ten fields, the last a file name)
    for parts in lines:
        if len(parts) != 10 or parts[9] not in by_file:
            continue
        name = by_file[parts[9]]
        if name in poses:
            raise PoseError(f"COLMAP model: frame {name} is posed twice")
        q, t = _floats(parts[1:5], f"image {parts[9]} qvec"), _floats(parts[5:8], f"image {parts[9]} tvec")
        if parts[8] not in cams:
            raise PoseError(f"COLMAP model: image {parts[9]} names unknown camera {parts[8]}")
        _, w, h, (fx, fy, cx, cy) = cams[parts[8]]
        fr = capture.frames[name]
        want_f = (h / 2) / math.tan(math.radians(fr.fovy_deg) / 2)
        if (w, h) != (fr.image.shape[1], fr.image.shape[0]) or abs(fy - want_f) > 0.01 * want_f \
                or abs(fx - fy) > 0.01 * fy or abs(cx - w / 2) > 0.01 * w or abs(cy - h / 2) > 0.01 * h:
            raise PoseError(f"COLMAP model: camera of {parts[9]} (f {fx:.1f}, {fy:.1f}; centre {cx:.1f}, {cy:.1f}; "
                            f"{w}x{h}) does not match the frame ({fr.image.shape[1]}x{fr.image.shape[0]}, focal "
                            f"{want_f:.1f} from fovy {fr.fovy_deg:g})")
        r_cw = _qvec_to_rotation(q)
        poses[name] = (-r_cw.T @ t, r_cw.T @ _FLIP)
    pts = [_floats(parts[1:4], f"point {parts[0]}") for parts in _lines(d / "points3D.txt") if len(parts) >= 4]
    if not pts:
        raise PoseError("COLMAP model: points3D.txt holds no points")
    return PoseSolution("colmap_text", poses, np.stack(pts), None, {"model": str(d)})


def solve(capture: Capture, solver: str, options: Mapping[str, Any] | None = None) -> PoseSolution:
    """Run ``solver`` on ``capture`` and check the result. Unknown solver or option: PoseError naming the known ones."""
    opts = dict(options or {})
    if solver == "fake":
        known = {"seed", "noise_m", "noise_deg"}
        if set(opts) - known:
            raise PoseError(f"the fake solver takes {sorted(known)}, got {sorted(set(opts) - known)}")
        sol = fake_solve(capture, **opts)
    elif solver == "colmap_text":
        if set(opts) != {"model_dir"}:
            raise PoseError("the colmap_text solver takes model_dir (a COLMAP text model directory)")
        sol = read_colmap_text(opts["model_dir"], capture)
    else:
        raise PoseError(f"unknown pose solver {solver!r}; known: {', '.join(SOLVERS)}")
    sol.check(capture)
    return sol
