"""Gaussian splat renderer: a trained splat (3DGS ``.ply``) drawn at a station's calibrated cameras. Pure numpy.

Each Gaussian is projected to the image as a 2D Gaussian (its 3D covariance through the camera's Jacobian, plus the
usual 0.3 pixel low-pass), cut at 3 sigma, and the pixels are composited front to back by depth with the standard
splat rule: ``C = sum_i c_i a_i prod_{j<i} (1 - a_j)``, then the background shows through what is left. Colour is
the degree-0 term (``f_dc``) only: higher spherical harmonics in a file are read past and not drawn, so a splat's
view-dependent shine is lost. No depth image.

The splat is in the station frame (``rplat.twin.splat`` aligns it before it is saved). A camera comes from
``robot.camera_poses()`` (name -> centre, rotation with the camera's axes as columns looking down -z, vertical field of
view in degrees), sim6's convention; ``render_view`` draws any pose.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rplat.slots import Renderer, Robot, register

NEAR = 0.01  # meters: a Gaussian closer to the camera than this is not drawn
MAX_RADIUS = 48  # pixels: the largest footprint drawn (a Gaussian right at the lens would cover everything)
MIN_ALPHA = 1.0 / 255.0
MAX_ALPHA = 0.99
LOW_PASS = 0.3  # pixels squared added to every projected covariance (3DGS's anti-aliasing term)
GUARD = 1.3  # a centre further off-axis than this share of the half field of view is culled (3DGS)


def _quat_to_rot(q: Any, np: Any) -> Any:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def rasterize(splat: Any, center: Any, rotation: Any, fovy_deg: float, width: int, height: int,
              background: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Any:
    """The splat seen from a camera at ``center`` with axes ``rotation``: HxWx3 float64 in 0..1."""
    import numpy as np

    c = np.asarray(center, dtype=float)
    r = np.asarray(rotation, dtype=float)
    f = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    bg = np.asarray(background, dtype=float)
    cam = (splat.means - c) @ r  # camera frame: x right, y up, looking down -z
    d = -cam[:, 2]
    tx, ty = math.tan(math.radians(fovy_deg) / 2) * width / height, math.tan(math.radians(fovy_deg) / 2)
    keep = d > NEAR
    with np.errstate(divide="ignore", invalid="ignore"):
        keep &= (np.abs(cam[:, 0] / d) <= GUARD * tx) & (np.abs(cam[:, 1] / d) <= GUARD * ty)
    idx = np.flatnonzero(keep & (splat.opacities >= MIN_ALPHA))
    img = np.empty((height, width, 3))
    img[:] = bg
    if idx.size == 0:
        return img
    x, y, z = cam[idx, 0], cam[idx, 1], d[idx]
    u = width / 2 + f * x / z
    v = height / 2 - f * y / z
    rot = _quat_to_rot(splat.rotations[idx], np)
    m = rot * splat.scales[idx][:, None, :]  # R S
    cov = m @ np.transpose(m, (0, 2, 1))
    wc = r.T  # world to camera
    cov_c = wc[None] @ cov @ wc.T[None]
    j = np.zeros((idx.size, 2, 3))
    j[:, 0, 0] = f / z
    j[:, 0, 2] = f * x / z ** 2
    j[:, 1, 1] = -f / z
    j[:, 1, 2] = -f * y / z ** 2
    cov2 = j @ cov_c @ np.transpose(j, (0, 2, 1))
    a, b, cc = cov2[:, 0, 0] + LOW_PASS, cov2[:, 0, 1], cov2[:, 1, 1] + LOW_PASS
    det = a * cc - b * b
    good = det > 1e-12
    mid = (a + cc) / 2
    lam = mid + np.sqrt(np.maximum(mid * mid - det, 0.0))
    rad = np.minimum(np.ceil(3.0 * np.sqrt(lam)), MAX_RADIUS).astype(int)
    good &= (u + rad >= 0) & (u - rad < width) & (v + rad >= 0) & (v - rad < height)
    sel = np.flatnonzero(good)
    if sel.size == 0:  # everything in front of the lens misses the image
        return img
    ia, ib, ic = cc[sel] / det[sel], -b[sel] / det[sel], a[sel] / det[sel]  # the conic (inverse covariance)
    pix_l, dep_l, alp_l, gid_l = [], [], [], []
    for rr in np.unique(rad[sel]):
        k = np.flatnonzero(rad[sel] == rr)
        g = sel[k]
        off = np.arange(-rr, rr + 1)
        ox, oy = np.meshgrid(off, off)
        ox, oy = ox.ravel(), oy.ravel()
        px = np.floor(u[g])[:, None].astype(int) + ox[None]
        py = np.floor(v[g])[:, None].astype(int) + oy[None]
        dx, dy = px + 0.5 - u[g][:, None], py + 0.5 - v[g][:, None]
        power = -0.5 * (ia[k][:, None] * dx * dx + 2 * ib[k][:, None] * dx * dy + ic[k][:, None] * dy * dy)
        alpha = np.minimum(MAX_ALPHA, splat.opacities[idx[g]][:, None] * np.exp(np.minimum(power, 0.0)))
        ok = (alpha >= MIN_ALPHA) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        rows, cols = np.nonzero(ok)
        pix_l.append(py[rows, cols] * width + px[rows, cols])
        dep_l.append(z[g][rows])
        alp_l.append(alpha[rows, cols])
        gid_l.append(idx[g][rows])
    pix, dep, alp, gid = (np.concatenate(v_) for v_ in (pix_l, dep_l, alp_l, gid_l))
    if pix.size == 0:
        return img
    order = np.lexsort((dep, pix))
    pix, alp, gid = pix[order], alp[order], gid[order]
    lg = np.log1p(-alp)
    cs = np.cumsum(lg)
    start = np.ones(pix.size, dtype=bool)
    start[1:] = pix[1:] != pix[:-1]
    first = np.flatnonzero(start)
    group = np.cumsum(start) - 1
    before = (cs[first] - lg[first])[group]  # the running sum just before each pixel's first Gaussian
    weight = alp * np.exp(cs - lg - before)
    n = width * height
    out = np.empty((n, 3))
    for ch in range(3):
        out[:, ch] = np.bincount(pix, weights=weight * splat.colors[gid, ch], minlength=n)
    left = np.exp(np.bincount(pix, weights=lg, minlength=n))
    out += left[:, None] * bg[None]
    return np.clip(out.reshape(height, width, 3), 0.0, 1.0)


@register("renderer", "splat")
class SplatRenderer(Renderer):
    """Gaussian splat (3DGS .ply, degree-0 colour) at a station's calibrated cameras. Pure numpy, no GPU."""

    CAPABILITIES = frozenset({"photoreal"})
    REQUIRES = ("pkg:mujoco",)  # its example robot, whose cameras it draws, is sim6
    BLOCKS = "photoreal camera images from a captured splat (L3 twins)"

    def __init__(self, splat: Any = None, sha256: str | None = None,
                 background: tuple[float, float, float] = (0.0, 0.0, 0.0)):
        """``splat``: a path to a ``.ply`` (``sha256``, when given, must match its bytes) or a loaded ``Splat``."""
        from rplat.twin.splat import Splat, SplatError, read_ply

        if splat is None:
            raise SplatError("the splat renderer needs a splat (a .ply path or a Splat)")
        if isinstance(splat, Splat):
            if sha256 is not None:
                raise SplatError("sha256 checks a file; a loaded Splat has none")
            self.splat = splat
        else:
            self.splat = read_ply(Path(splat), sha256=sha256)
        bg = tuple(float(x) for x in background)
        if len(bg) != 3 or not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in bg):
            raise SplatError(f"background must be three numbers in 0..1, got {background!r}")
        self.background = bg

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["SplatRenderer"]:
        import numpy as np

        from rplat.twin.splat import Splat

        rng = np.random.default_rng(0)
        n = 400
        means = np.column_stack([rng.uniform(-0.3, 0.6, n), rng.uniform(-0.4, 0.5, n), rng.uniform(-0.02, 0.3, n)])
        yield cls(Splat(means, np.full((n, 3), 0.02), np.tile([1.0, 0, 0, 0], (n, 1)), np.full(n, 0.9),
                        rng.uniform(0, 1, (n, 3))))

    def example_robot(self) -> Robot:
        from rplat import slots

        r = slots.create("robot", "sim6")
        r.connect()
        return r

    @staticmethod
    def _poses(robot: Any) -> dict[str, Any]:
        poses = getattr(robot, "camera_poses", None)
        if not callable(poses):
            raise TypeError(f"the splat renderer draws at a robot's calibrated cameras; {type(robot).__qualname__} "
                            "reports none (no camera_poses)")
        return poses()

    def cameras(self, robot: Robot) -> tuple[str, ...]:
        return tuple(self._poses(robot))

    def render(self, robot: Robot, camera: str, width: int, height: int) -> Any:
        poses = self._poses(robot)
        if camera not in poses:
            raise KeyError(f"no camera {camera!r}; cameras: {sorted(poses)}")
        c, r, fovy = poses[camera]
        return self.render_view(c, r, fovy, width, height)

    def render_view(self, center: Any, rotation: Any, fovy_deg: float, width: int, height: int) -> Any:
        """HxWx3 uint8 from any camera pose (station frame)."""
        import numpy as np

        if not (isinstance(width, int) and isinstance(height, int) and 0 < width <= 4096 and 0 < height <= 4096):
            raise ValueError("width and height must be whole numbers from 1 to 4096")
        if isinstance(fovy_deg, bool) or not isinstance(fovy_deg, (int, float)) or not 0 < fovy_deg < 180:
            raise ValueError(f"fovy must be a number between 0 and 180 degrees, got {fovy_deg!r}")
        c, r = np.asarray(center, dtype=float), np.asarray(rotation, dtype=float)
        if c.shape != (3,) or r.shape != (3, 3) or not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
            raise ValueError("a camera pose is a finite centre (3,) and rotation (3, 3)")
        img = rasterize(self.splat, c, r, float(fovy_deg), width, height, self.background)
        return np.round(img * 255.0).astype(np.uint8)
