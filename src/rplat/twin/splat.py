"""Capture to splat: pose solve, splat training as a job through the compute slot, alignment, image gate, promotion.

Data shape
----------

- **Splat**: N Gaussians, each a mean (3,), a scale (3,) in meters (above 0), a rotation (w, x, y, z, unit), an
  opacity (0..1) and a colour (RGB 0..1). Stored as the 3DGS ``.ply`` layout (binary little endian float32: ``x y z
  nx ny nz f_dc_0..2 [f_rest_*] opacity scale_0..2 rot_0..3``, opacity as a logit, scale as a log, colour as the
  degree-0 spherical harmonic), so brush and gsplat output reads here and ours reads there.
- **Job input** (``input.npz``, content addressed by its sha256): the guide frames (N, H, W, 3) uint8, their poses in
  the solver frame (centres, rotations), field of view, and the solver's sparse points. Anchor frames are never in it:
  they are held out for the image gate.
- **Job output**, in the job's checkpoint directory (``RPLAT_CHECKPOINT_DIR``), each written whole under a ``.``
  name then renamed: ``splat.ply`` (solver frame) and ``train.json`` (trainer, the input sha256 it checked, counts).
  The compute runner mirrors both to the blob store; the pipeline reads them back from the mirror, sha256 checked.
- **The twin's splat** (``<twin dir>/splats/<job run id>/``, written whole, never changed): ``splat.ply`` (station
  frame), ``alignment.json``, ``report.json`` (every stage, the job's run id, the capture digest, the gate per view)
  and ``evidence/`` (the splat's render and the captured frame per anchor camera, and ``image_evidence.json`` for
  ``rplat twin gate image``). The
  scene gets ``visual.splat.*`` values tagged ``capture`` naming the splat's sha256, so the scene says which splat it
  is, and the L3 rank rule can read it.

Stages, in order; each refuses by name, and nothing reaches the twin unless every one passes:

1. load the capture (every file hashed as read), then check every anchor the capture brings against the twin's own
   calibrated camera (``scene.camera_poses``: centre, rotation and field of view, from the scene alone). The
   capture's calibration is only checked, never used: a mismatch past the alignment tolerance is refused by name;
2. pose solve (``rplat.twin.poses``);
3. train: one compute job (``rplat.improve.jobs.run_job``: the ledger, the cap, the mirror, teardown);
4. align the solver frame to the twin's calibrated cameras (``rplat.twin.align``), so the recorded alignment error
   is measured against the scene's cameras;
5. image-equivalence gate per anchor view: the splat drawn at each of the twin's calibrated cameras against that
   camera's captured frame (``rplat.twin.gates.image_gate``), computed on the scene the splat will be recorded in;
6. promote: under the twin's scene lock (``scene.scene_lock``), refuse if the scene changed since stage 1, then put
   the splat directory in place and write the scene, which names it. Once the scene is replaced, the splat it names
   is never removed: cleanup reads the scene on disk and removes only a splat it does not name.

Trainers (inside the job): ``fake`` puts a Gaussian at every sparse point, sizes it from its neighbours' spacing (the
3DGS start) and colours it with the median of what the training views that see it show; no optimisation. It stands in
for brush or gsplat so the pipeline runs on any machine.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import secrets
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["Splat", "SplatError", "SplatRefused", "SplatRun", "TRAINERS", "read_ply", "ply_bytes", "parse_ply",
           "train_fake", "run_pipeline", "DEFAULT_IMAGE_TOL", "SCENE_KEYS"]

C0 = 0.28209479177387814  # the degree-0 spherical harmonic
TRAINERS = ("fake",)
DEFAULT_IMAGE_TOL = 0.05
OUTPUTS = ("splat.ply", "train.json")
SCENE_KEYS = ("visual.splat.sha256", "visual.splat.capture_sha256", "visual.splat.alignment_error_m")
_REQUIRED_PROPS = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0",
                   "rot_1", "rot_2", "rot_3")
_ORDER = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
          "rot_0", "rot_1", "rot_2", "rot_3")


class SplatError(ValueError):
    """A splat, a job input or a job output that cannot be used."""


class SplatRefused(SplatError):
    """Nothing started: ``stage`` says where it was refused."""

    def __init__(self, stage: str, reason: str):
        self.stage = stage
        super().__init__(f"{stage}: {reason}")


# ---------------------------------------------------------------- the splat


@dataclass(frozen=True)
class Splat:
    means: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray  # w, x, y, z
    opacities: np.ndarray
    colors: np.ndarray

    def __post_init__(self) -> None:
        arrs = {}
        for k, shape in (("means", 3), ("scales", 3), ("rotations", 4), ("opacities", None), ("colors", 3)):
            v = getattr(self, k)
            if not isinstance(v, np.ndarray) or v.dtype.kind not in "iuf":
                raise SplatError(f"splat {k}: must be a numeric array")
            a = np.asarray(v, dtype=float)
            if (shape is None and a.ndim != 1) or (shape is not None and (a.ndim != 2 or a.shape[1] != shape)):
                raise SplatError(f"splat {k}: wrong shape {a.shape}")
            if not np.all(np.isfinite(a)):
                raise SplatError(f"splat {k}: must be finite")
            arrs[k] = a
        n = len(arrs["means"])
        if n == 0 or any(len(a) != n for a in arrs.values()):
            raise SplatError("a splat holds at least one Gaussian and the same count in every array")
        if np.any(arrs["scales"] <= 0):
            raise SplatError("splat scales must be above 0")
        if np.any((arrs["opacities"] < 0) | (arrs["opacities"] > 1)) or np.any((arrs["colors"] < 0) | (arrs["colors"] > 1)):
            raise SplatError("splat opacities and colours must be in 0..1")
        norm = np.linalg.norm(arrs["rotations"], axis=1)
        if np.any(norm < 1e-9):
            raise SplatError("splat rotations must be non-zero quaternions")
        arrs["rotations"] = arrs["rotations"] / norm[:, None]
        for k, a in arrs.items():
            a.setflags(write=False)
            object.__setattr__(self, k, a)

    def __len__(self) -> int:
        return len(self.means)

    def transformed(self, sim: Any) -> "Splat":
        """The splat moved by a similarity (``rplat.twin.align.Similarity``): means mapped, scales scaled, rotations
        turned."""
        from rplat.twin.align import Similarity

        if not isinstance(sim, Similarity):
            raise SplatError("transformed takes a Similarity")
        return Splat(sim.points(self.means), self.scales * sim.scale, _quat_mul(_rot_to_quat(sim.rotation),
                                                                                  self.rotations),
                     self.opacities, self.colors)


def _rot_to_quat(r: np.ndarray) -> np.ndarray:
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a`` (4,) times every row of ``b`` (N, 4), w first."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=1)


def ply_bytes(s: Splat) -> bytes:
    """The splat as a 3DGS ``.ply`` (no higher-order colour terms)."""
    n = len(s)
    op = np.clip(s.opacities, 1e-6, 1 - 1e-6)
    cols = {"x": s.means[:, 0], "y": s.means[:, 1], "z": s.means[:, 2], "nx": np.zeros(n), "ny": np.zeros(n),
            "nz": np.zeros(n), "f_dc_0": (s.colors[:, 0] - 0.5) / C0, "f_dc_1": (s.colors[:, 1] - 0.5) / C0,
            "f_dc_2": (s.colors[:, 2] - 0.5) / C0, "opacity": np.log(op / (1 - op)),
            "scale_0": np.log(s.scales[:, 0]), "scale_1": np.log(s.scales[:, 1]), "scale_2": np.log(s.scales[:, 2]),
            "rot_0": s.rotations[:, 0], "rot_1": s.rotations[:, 1], "rot_2": s.rotations[:, 2],
            "rot_3": s.rotations[:, 3]}
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    head += [f"property float {k}" for k in _ORDER] + ["end_header"]
    body = np.stack([cols[k] for k in _ORDER], axis=1).astype("<f4").tobytes()
    return ("\n".join(head) + "\n").encode("ascii") + body


def parse_ply(data: bytes, what: str = "splat") -> Splat:
    """A 3DGS ``.ply`` (see the module doc). Any other layout, element or property is refused by name."""
    end = data.find(b"end_header\n")
    if not data.startswith(b"ply\n") or end < 0:
        raise SplatError(f"{what}: not a PLY file")
    try:
        lines = data[:end].decode("ascii").splitlines()[1:]
    except UnicodeDecodeError:
        raise SplatError(f"{what}: PLY header is not ASCII") from None
    body = data[end + len(b"end_header\n"):]
    n, props = None, []
    for ln in lines:
        p = ln.split()
        if not p or p[0] in ("comment", "obj_info"):
            continue
        if p[0] == "format":
            if p[1:] != ["binary_little_endian", "1.0"]:
                raise SplatError(f"{what}: only binary_little_endian 1.0 PLY is read, got {' '.join(p[1:])}")
        elif p[0] == "element":
            if n is not None or len(p) != 3 or p[1] != "vertex":
                raise SplatError(f"{what}: a splat PLY has one element, vertex")
            try:
                n = int(p[2])
            except ValueError:
                raise SplatError(f"{what}: vertex count is not a whole number") from None
        elif p[0] == "property":
            if n is None or len(p) != 3 or p[1] != "float":
                raise SplatError(f"{what}: every splat property is a float of the vertex element, got {ln!r}")
            name = p[2]
            if name not in _ORDER and not (name.startswith("f_rest_") and name[7:].isdigit()):
                raise SplatError(f"{what}: unknown splat property {name!r}")
            if name in props:
                raise SplatError(f"{what}: property {name!r} appears twice")
            props.append(name)
        else:
            raise SplatError(f"{what}: unexpected PLY header line {ln!r}")
    if n is None or n < 1:
        raise SplatError(f"{what}: no Gaussians")
    missing = [k for k in _REQUIRED_PROPS if k not in props]
    if missing:
        raise SplatError(f"{what}: missing splat properties {missing}")
    if len(body) != n * 4 * len(props):
        raise SplatError(f"{what}: body is {len(body)} bytes, {n} Gaussians of {len(props)} floats need "
                         f"{n * 4 * len(props)}")
    a = np.frombuffer(body, dtype="<f4").reshape(n, len(props)).astype(float)
    col = {k: a[:, i] for i, k in enumerate(props)}
    if not np.all(np.isfinite(a[:, [props.index(k) for k in _REQUIRED_PROPS]])):
        raise SplatError(f"{what}: splat values must be finite")
    with np.errstate(over="ignore"):
        op = 1.0 / (1.0 + np.exp(-col["opacity"]))
        scales = np.exp(np.stack([col["scale_0"], col["scale_1"], col["scale_2"]], axis=1))
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise SplatError(f"{what}: splat scales out of range")
    colors = np.clip(0.5 + C0 * np.stack([col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]], axis=1), 0.0, 1.0)
    rot = np.stack([col["rot_0"], col["rot_1"], col["rot_2"], col["rot_3"]], axis=1)
    return Splat(np.stack([col["x"], col["y"], col["z"]], axis=1), scales, rot, op, colors)


def read_ply(path: Path, sha256: str | None = None) -> Splat:
    """Read a splat file once; with ``sha256``, the bytes parsed must be the bytes named."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise SplatError(f"cannot read the splat {path}: {e}") from None
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise SplatError(f"{path}: does not match sha256 {sha256[:12]}")
    return parse_ply(data, str(path))


# ---------------------------------------------------------------- the fake trainer


def _project(points: np.ndarray, center: np.ndarray, rot: np.ndarray, fovy: float, w: int, h: int):
    f = (h / 2) / math.tan(math.radians(fovy) / 2)
    cam = (points - center) @ rot
    d = -cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = w / 2 + f * cam[:, 0] / d
        v = h / 2 - f * cam[:, 1] / d
    inside = (d > 0.01) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, d, inside


def train_fake(images: np.ndarray, centers: np.ndarray, rotations: np.ndarray, fovy: np.ndarray,
               points: np.ndarray, cell_px: int = 4) -> tuple[Splat, dict[str, Any]]:
    """The fake trainer (see the module doc). Visibility per view is a coarse depth buffer of the points themselves
    (``cell_px`` pixels a cell): a point counts as seen where it is within 2 percent of the nearest point in its cell."""
    from scipy.spatial import cKDTree

    n_views, h, w = images.shape[:3]
    m = len(points)
    samples = np.full((m, n_views, 3), np.nan, dtype=np.float32)
    gw, gh = -(-w // cell_px), -(-h // cell_px)
    for k in range(n_views):
        u, v, d, inside = _project(points, centers[k], rotations[k], float(fovy[k]), w, h)
        i = np.flatnonzero(inside)
        cell = (v[i] // cell_px).astype(int) * gw + (u[i] // cell_px).astype(int)
        zbuf = np.full(gw * gh, np.inf)
        np.minimum.at(zbuf, cell, d[i])
        seen = i[d[i] <= zbuf[cell] * 1.02]
        samples[seen, k] = images[k][v[seen].astype(int), u[seen].astype(int)] / 255.0
    count = np.sum(~np.isnan(samples[:, :, 0]), axis=1)
    keep = np.flatnonzero(count > 0)
    if keep.size < 4:
        raise SplatError(f"only {keep.size} sparse points are seen by any training view; nothing to train")
    with np.errstate(all="ignore"):
        colors = np.nanmedian(samples[keep], axis=1).astype(float)
    pts = points[keep]
    dist, _ = cKDTree(pts).query(pts, k=4)
    sigma = np.maximum(0.6 * dist[:, 1:].mean(axis=1), 1e-5)
    splat = Splat(pts, np.repeat(sigma[:, None], 3, axis=1), np.tile([1.0, 0.0, 0.0, 0.0], (len(pts), 1)),
                  np.full(len(pts), 0.95), np.clip(colors, 0.0, 1.0))
    return splat, {"points_in": int(m), "gaussians": int(len(pts)), "pruned_unseen": int(m - len(pts)),
                   "views": int(n_views), "median_views_per_gaussian": float(np.median(count[keep]))}


# ---------------------------------------------------------------- the job (runs through the compute slot)


INPUT_KEYS = ("names", "images", "centers", "rotations", "fovy", "points")


def input_bytes(names: list[str], images: np.ndarray, centers: np.ndarray, rotations: np.ndarray, fovy: np.ndarray,
                points: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, names=np.array(names), images=images.astype(np.uint8), centers=centers.astype(float),
             rotations=rotations.astype(float), fovy=fovy.astype(float), points=points.astype(float))
    return buf.getvalue()


def _check_input(z: Mapping[str, np.ndarray]) -> None:
    n = len(z["names"])
    ok = (n > 0 and z["images"].dtype == np.uint8 and z["images"].ndim == 4 and z["images"].shape[0] == n
          and z["images"].shape[3] == 3 and z["centers"].shape == (n, 3) and z["rotations"].shape == (n, 3, 3)
          and z["fovy"].shape == (n,) and z["points"].ndim == 2 and z["points"].shape[1:] == (3,)
          and len(z["points"]) > 0)
    if not ok:
        raise SplatError("job input: arrays have the wrong shapes or types")
    for k in ("centers", "rotations", "fovy", "points"):
        if not np.all(np.isfinite(z[k])):
            raise SplatError(f"job input: {k} must be finite")
    if np.any((z["fovy"] <= 0) | (z["fovy"] >= 180)):
        raise SplatError("job input: fovy must be between 0 and 180 degrees")


def _write_whole(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def job_main(argv: list[str]) -> int:
    """``python -m rplat.twin.splat train --input PATH --sha256 HEX --trainer NAME``: the job's own command."""
    import argparse

    from rplat.adapters.compute._paid import CHECKPOINT_ENV

    ap = argparse.ArgumentParser(prog="python -m rplat.twin.splat")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--input", required=True)
    t.add_argument("--sha256", required=True)
    t.add_argument("--trainer", required=True)
    args = ap.parse_args(argv)
    try:
        out = os.environ.get(CHECKPOINT_ENV, "")
        if not out or not Path(out).is_dir():
            raise SplatError(f"{CHECKPOINT_ENV} does not name a directory: run this through the compute slot")
        if args.trainer not in TRAINERS:
            raise SplatError(f"unknown trainer {args.trainer!r}; known: {', '.join(TRAINERS)}")
        data = Path(args.input).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != args.sha256:
            raise SplatError(f"job input {args.input} is {got[:12]}, not the {args.sha256[:12]} the job was given")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrs = {k: z[k] for k in INPUT_KEYS}
        _check_input(arrs)
        splat, metrics = train_fake(arrs["images"], arrs["centers"], arrs["rotations"], arrs["fovy"], arrs["points"])
        ply = ply_bytes(splat)
        try:
            _write_whole(Path(out) / "splat.ply", ply)
            _write_whole(Path(out) / "train.json", json.dumps(
                {"trainer": args.trainer, "input_sha256": got, "splat_sha256": hashlib.sha256(ply).hexdigest(),
                 **metrics}, sort_keys=True).encode())
        except BaseException:
            # both files or neither: a splat with no train.json is an output nobody can vouch for
            for name in ("splat.ply", "train.json"):
                (Path(out) / name).unlink(missing_ok=True)
            raise
    except (SplatError, OSError, KeyError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"trained {metrics['gaussians']} Gaussians from {metrics['views']} views")
    return 0


# ---------------------------------------------------------------- the pipeline


@dataclass
class SplatRun:
    state: str  # promoted, rejected (a stage failed its check), failed (the job did not succeed)
    reason: str
    stages: dict[str, Any] = field(default_factory=dict)
    splat_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"state": self.state, "reason": self.reason, "stages": self.stages,
                "splat_dir": str(self.splat_dir) if self.splat_dir else None}


class _Cameras:
    """The twin's calibrated cameras (``scene.camera_poses``), as a renderer reads a robot's."""

    def __init__(self, poses: Mapping[str, tuple[Any, Any, float]]):
        self._poses = dict(poses)

    def camera_poses(self) -> dict[str, tuple[Any, Any, float]]:
        return dict(self._poses)


#: how far an anchor frame's field of view may be from the twin's camera
FOVY_TOL_DEG = 0.01


def check_anchors(capture: Any, station: Mapping[str, tuple[Any, Any, float]], tolerance_m: float,
                  tolerance_deg: float) -> dict[str, dict[str, float]]:
    """Every anchor the capture brings (its calibrated centre and rotation, and its frame's field of view) against
    the twin's own camera of that name. The capture's calibration is never used for anything else: it is only
    checked, so a stale, foreign, rescaled or swapped calibration in ``capture.json`` cannot set the station frame.
    Returns the per-camera differences, or raises ``SplatRefused`` naming every camera past the tolerance."""
    from rplat.twin.align import rotation_angle_deg

    out, bad = {}, []
    for cam in sorted(capture.anchors):
        if cam not in station:
            bad.append(f"{cam}: the twin has no camera of that name")
            continue
        c, r, _ = capture.anchors[cam]
        sc, sr, sf = station[cam]
        diff = {"position_m": float(np.linalg.norm(np.asarray(c, dtype=float) - np.asarray(sc, dtype=float))),
                "rotation_deg": rotation_angle_deg(np.asarray(r, dtype=float), np.asarray(sr, dtype=float)),
                "fovy_deg": abs(float(capture.anchor_frame(cam).fovy_deg) - float(sf))}
        if not all(math.isfinite(v) for v in diff.values()):
            bad.append(f"{cam}: the difference is not a number")
        elif diff["position_m"] > tolerance_m or diff["rotation_deg"] > tolerance_deg or diff["fovy_deg"] > FOVY_TOL_DEG:
            bad.append(f"{cam}: {diff['position_m'] * 1000:.2f} mm, {diff['rotation_deg']:.3f} deg, fovy "
                       f"{diff['fovy_deg']:.3f} deg off")
        out[cam] = diff
    if bad:
        raise SplatRefused("capture", "the capture's anchor calibration is not the twin's cameras (tolerance "
                                      f"{tolerance_m * 1000:.2f} mm, {tolerance_deg:.3f} deg, fovy {FOVY_TOL_DEG} deg): "
                           + "; ".join(bad))
    return out


def truth_error(alignment: Any, solution: Any, capture: Any, within_m: float = 1.0) -> dict[str, float] | None:
    """For a fake pose solve only: how far the recovered alignment puts the scene from where the truth gauge says
    it is, over the sim truth's points within ``within_m`` of the guide's target (the cell, not the far dome)."""
    if solution.truth_gauge is None or capture.truth is None:
        return None
    from rplat.twin.align import rotation_angle_deg

    truth = solution.truth_gauge.inverse()
    pts = capture.truth["points"]
    pts = pts[np.linalg.norm(pts - np.asarray(capture.guide.target_m), axis=1) <= within_m]
    moved = alignment.transform.points(solution.truth_gauge.points(pts))
    t = alignment.transform
    return {"max_point_error_m": float(np.max(np.linalg.norm(moved - pts, axis=1))),
            "scale_error": abs(t.scale / truth.scale - 1.0),
            "rotation_error_deg": rotation_angle_deg(t.rotation, truth.rotation),
            "translation_error_m": float(np.linalg.norm(t.translation - truth.translation))}


def _mirrored(platform: Any, workspace_id: str, run_id: str) -> dict[str, bytes]:
    from rplat.improve.jobs import journal

    files = journal(platform.meta, workspace_id, run_id).mirror()
    out = {}
    for name in OUTPUTS:
        f = files.get(name)
        if f is None:
            raise SplatError(f"job {run_id} left no {name} in its mirror")
        data = platform.blob.get(f["key"])
        if hashlib.sha256(data).hexdigest() != f.get("sha256"):
            raise SplatError(f"job {run_id}: mirrored {name} does not match its recorded sha256")
        out[name] = data
    return out


def _stage_input(platform: Any, workspace_id: str, data: bytes) -> tuple[Path, str]:
    sha = hashlib.sha256(data).hexdigest()
    d = platform.workdir("splat_inputs", workspace_id)
    p = d / f"{sha}.npz"
    if not (p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == sha):
        _write_whole(p, data)
    return p, sha


def scene_with_splat(scene: Any, splat_sha: str, capture_digest: str, align_err: float, run_id: str) -> Any:
    ref = f"splat job {run_id}, capture {capture_digest[:12]}"
    s = scene.with_value("visual.splat.sha256", splat_sha, "capture", ref)
    s = s.with_value("visual.splat.capture_sha256", capture_digest, "capture", ref)
    return s.with_value("visual.splat.alignment_error_m", float(align_err), "capture", ref)


def run_pipeline(platform: Any, *, scene: Any, twin_dir: Path, scene_path: Path, capture_dir: str | Path, target: str,
                 workspace_id: str, member_id: str, solver: str = "fake", solver_options: Mapping[str, Any] | None = None,
                 trainer: str = "fake", image_tolerance: float = DEFAULT_IMAGE_TOL, align_tolerance_m: float | None = None,
                 align_tolerance_deg: float | None = None, max_seconds: float = 600.0, policy: Any = None,
                 request_id: str | None = None, settings: Any = None, adapter: Any = None,
                 transform_override: Any = None, run_kwargs: Mapping[str, Any] | None = None) -> SplatRun:
    """Every stage of the module doc. Raises ``SplatRefused`` (nothing started) or the job runner's ``JobsRefused``
    or ``ApprovalNeeded``; otherwise returns how it ended. ``transform_override`` replaces the fitted alignment (a
    test of the gate on a misaligned splat); ``adapter`` and ``run_kwargs`` go to the job runner (tests)."""
    from rplat.improve.jobs import run_job
    from rplat.twin import align as al
    from rplat.twin import gates
    from rplat.twin.capture import CaptureError, _png_bytes, load_capture
    from rplat.twin.poses import PoseError, solve
    from rplat.twin.scene import SceneError, camera_poses

    if trainer not in TRAINERS:
        raise SplatRefused("arguments", f"unknown trainer {trainer!r}; known: {', '.join(TRAINERS)}")
    tol = image_tolerance
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not (
            math.isfinite(tol) and 0 < tol <= gates.MAX_TOLERANCE["image"]):
        raise SplatRefused("arguments", f"image tolerance must be above 0 and at most "
                                        f"{gates.MAX_TOLERANCE['image']}, got {tol!r}")
    try:  # every tolerance is checked before anything runs, not after the paid job
        kw = {k: al.check_tolerance(v, top, what) for k, v, top, what in (
            ("tolerance_m", align_tolerance_m, al.MAX_TOL_M, "position tolerance (m)"),
            ("tolerance_deg", align_tolerance_deg, al.MAX_TOL_DEG, "rotation tolerance (deg)")) if v is not None}
    except al.AlignError as e:
        raise SplatRefused("arguments", str(e)) from None
    base_digest = scene.digest()
    try:
        cap = load_capture(capture_dir)
    except CaptureError as e:
        raise SplatRefused("capture", str(e)) from None
    if cap.station != scene.twin_of:
        raise SplatRefused("capture", f"the capture is of {cap.station!r}, the twin of {scene.twin_of!r}")
    cams = sorted(gates.required("image", scene))
    missing = [c for c in cams if c not in cap.anchors]
    if missing:
        raise SplatRefused("capture", f"the twin's cameras {missing} have no anchor frame; the image gate needs each")
    try:  # the station frame is the twin's calibrated cameras, read from the scene the splat will be recorded in
        station = camera_poses(scene)
    except SceneError as e:
        raise SplatRefused("scene", str(e)) from None
    anchor_check = check_anchors(cap, station, kw.get("tolerance_m", al.DEFAULT_TOL_M),
                                 kw.get("tolerance_deg", al.DEFAULT_TOL_DEG))
    anchors = {c: station[c] for c in sorted(cap.anchors)}
    stages: dict[str, Any] = {"capture": {"digest": cap.digest, "path": str(cap.path), "frames": len(cap.frames),
                                          "guide_frames": len(cap.of_role("guide")), "anchors": sorted(cap.anchors),
                                          "anchors_vs_twin": anchor_check}}
    try:
        sol = solve(cap, solver, solver_options)
    except PoseError as e:
        raise SplatRefused("poses", str(e)) from None
    stages["poses"] = {"solver": solver, "posed": len(sol.poses), "points": int(len(sol.points)), **sol.detail}
    train = [f for f in cap.of_role("guide") if f.name in sol.poses]
    data = input_bytes([f.name for f in train], np.stack([f.image for f in train]),
                       np.stack([sol.poses[f.name][0] for f in train]), np.stack([sol.poses[f.name][1] for f in train]),
                       np.array([f.fovy_deg for f in train]), sol.points)
    path, sha = _stage_input(platform, workspace_id, data)
    stages["input"] = {"sha256": sha, "path": str(path), "frames": len(train)}
    command = [sys.executable, "-m", "rplat.twin.splat", "train", "--input", str(path), "--sha256", sha,
               "--trainer", trainer]
    res = run_job(platform, target=target, name=f"splat {cap.station} {trainer}", command=command,
                  max_seconds=max_seconds, workspace_id=workspace_id, member_id=member_id, policy=policy,
                  request_id=request_id, settings=settings, adapter=adapter, **dict(run_kwargs or {}))
    stages["job"] = {"run_id": res.run_id, "state": res.state, "reason": res.reason,
                     "cost_usd": sum(a.cost_usd for a in res.attempts), "attempts": len(res.attempts)}
    if res.state != "succeeded":
        return SplatRun("failed", f"the training job {res.run_id} ended {res.state}: {res.reason}", stages)
    try:
        out = _mirrored(platform, workspace_id, res.run_id)
        info = json.loads(out["train.json"])
        if not isinstance(info, dict) or info.get("input_sha256") != sha or info.get("trainer") != trainer \
                or info.get("splat_sha256") != hashlib.sha256(out["splat.ply"]).hexdigest():
            raise SplatError("train.json does not name this job's input, trainer and splat")
        trained = parse_ply(out["splat.ply"], "trained splat")
    except (SplatError, ValueError, KeyError, OSError) as e:
        return SplatRun("failed", f"the training job's output cannot be used: {e}", stages)
    stages["train"] = {k: info[k] for k in sorted(info) if k != "input_sha256"}
    try:
        alignment = al.align_to_cameras({c: sol.poses[cap.anchor_frame(c).name] for c in anchors},
                                        {c: (p[0], p[1]) for c, p in anchors.items()}, **kw)
    except al.AlignError as e:
        stages["alignment"] = {"error": str(e)}
        return SplatRun("rejected", f"alignment: {e}", stages)
    stages["alignment"] = alignment.to_dict()
    truth = truth_error(alignment, sol, cap)
    if truth is not None:
        stages["alignment_vs_truth"] = truth
    if not alignment.passed:
        return SplatRun("rejected", alignment.text(), stages)
    transform = alignment.transform if transform_override is None else transform_override
    if transform_override is not None:
        stages["alignment"]["overridden_by"] = transform_override.to_dict()
    world = trained.transformed(transform)
    world_ply = ply_bytes(world)
    world_sha = hashlib.sha256(world_ply).hexdigest()
    try:
        new_scene = scene_with_splat(scene, world_sha, cap.digest, alignment.max_position_error_m, res.run_id)
    except SceneError as e:
        return SplatRun("rejected", f"the scene does not take the splat: {e}", stages)
    from rplat import slots

    renderer = slots.create("renderer", "splat", splat=world)
    cams_obj = _Cameras(anchors)
    renders, pairs = {}, {}
    for cam in sorted(anchors):
        real = cap.anchor_frame(cam).image
        sim = renderer.render(cams_obj, cam, real.shape[1], real.shape[0])
        renders[cam] = sim
        pairs[cam] = (sim, real)
    gate = gates.image_gate(new_scene, pairs, image_tolerance)
    stages["gate"] = {"passed": gate.passed, "metric": gate.metric, "value": gate.value, "tolerance": gate.tolerance,
                      "per_view": dict(gate.detail["errors"]), "missing": list(gate.detail["missing"]),
                      "scene_digest": new_scene.digest()}
    if not gate.passed:
        return SplatRun("rejected", gate.text(), stages)
    stages["splat"] = {"sha256": world_sha, "gaussians": len(world), "trained_sha256": info["splat_sha256"]}
    files = {"splat.ply": world_ply, "alignment.json": json.dumps(alignment.to_dict(), indent=1).encode()}
    for cam in sorted(renders):
        files[f"evidence/sim_{cam}.png"] = _png_bytes(renders[cam])
        files[f"evidence/real_{cam}.png"] = _png_bytes(cap.anchor_frame(cam).image)
    final = twin_dir / "splats" / res.run_id
    files["evidence/image_evidence.json"] = json.dumps(
        {"views": {c: {"sim": str(final / "evidence" / f"sim_{c}.png"), "real": str(final / "evidence" / f"real_{c}.png")}
                   for c in sorted(renders)}, "tolerance": image_tolerance}, indent=1).encode()
    files["report.json"] = json.dumps({"stages": stages, "base_scene_digest": base_digest}, indent=1,
                                      default=str).encode()
    try:
        promote(twin_dir, scene_path, base_digest, new_scene, res.run_id, files)
    except SplatError as e:
        return SplatRun("rejected", f"promotion: {e}", stages)
    except OSError as e:
        return SplatRun("failed", f"promotion could not write the splat: {e}", stages)
    stages["promoted"] = {"scene_digest": new_scene.digest(), "splat_dir": str(final)}
    return SplatRun("promoted", f"splat {world_sha[:12]} promoted: {alignment.text()}; {gate.text()}", stages, final)


def promote(twin_dir: Path, scene_path: Path, expected_digest: str, new_scene: Any, run_id: str,
            files: Mapping[str, bytes]) -> Path:
    """Put ``files`` at ``<twin dir>/splats/<run id>/`` and then write ``new_scene``, which names the splat's sha256,
    under the twin's scene lock and only while the scene on disk is still the one the pipeline started from.

    The scene is the record: a splat directory it does not name is never read (the renderer checks the sha256 the
    scene holds), so a crash between the two steps leaves an unused directory, never a splat in use without its
    record. On a refusal or failure before the scene is replaced, the new directory is removed and the scene is as it
    was. Whether the scene was replaced is read from the scene on disk, never from where an exception came from: a
    splat the scene on disk names (or a scene that cannot be read) is kept."""
    from rplat.twin.scene import SceneError, check_scene, scene_lock

    try:
        splat_sha = new_scene.get("visual.splat.sha256")
    except SceneError as e:
        raise SplatError(f"the new scene does not name a splat: {e}") from None
    tok = secrets.token_hex(4)
    root = twin_dir / "splats"
    root.mkdir(parents=True, exist_ok=True)
    staged, final = root / f".{run_id}.{tok}.tmp", root / run_id
    try:
        for rel, data in files.items():
            p = staged / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        with scene_lock(scene_path):
            try:
                check_scene(scene_path, expected_digest)
            except SceneError as e:
                raise SplatError(f"the twin's scene changed while the splat ran, or cannot be read: {e}") from None
            if final.exists():
                raise SplatError(f"{final} exists: run {run_id} was promoted already")
            try:  # final did not exist under the lock, so whatever is there now is this run's
                os.rename(staged, final)
                _write_whole(scene_path, new_scene.to_yaml().encode("utf-8"))
            except BaseException:
                if not _scene_names(scene_path, splat_sha):
                    shutil.rmtree(final, ignore_errors=True)
                raise
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    return final


def _scene_names(scene_path: Path, splat_sha: str) -> bool:
    """Whether the scene on disk names the splat ``splat_sha``. A scene that cannot be read counts as naming it: a
    reference that cannot be resolved means keep (an unused directory is harmless, a scene naming a missing splat is
    not)."""
    from rplat.twin.scene import Scene

    try:
        v = Scene.load(scene_path).values.get("visual.splat.sha256")
    except Exception:  # noqa: BLE001 - any failure to read the scene means keep
        return True
    return v is not None and v.value == splat_sha


if __name__ == "__main__":
    raise SystemExit(job_main(sys.argv[1:]))
