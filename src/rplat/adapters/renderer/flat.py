"""Flat-shaded renderer for the sim6 cell: pure numpy, no OpenGL, so it runs anywhere.

Every geom of the cell becomes a filled silhouette (a disc for a sphere, the convex hull of sampled points for a box,
cylinder or capsule), drawn far to near with one colour per part. It is what CI and headless servers use when the
MuJoCo renderer has no GL context. It draws what the cell's cameras would see, in the same pinhole geometry, so a
ball in view stays in view. No lighting, no shadows, no depth image.

The backdrop follows the camera too: each pixel's ray is tilted into the world, so the sky darkens toward a horizon
and a faint compass banding turns with the heading. A camera that moves or turns, the wrist camera above all, always
changes its picture, even when only sky is in view. (The integrity gate reads identical frames while the arm is
commanded to move as a frozen camera.)

Surfaces carry a faint texture fixed to the world: each pixel of a part is shaded by where its ray meets that part
(``_texture``), as a real surface has grain. A camera that pans or slides over one surface filling its whole view (the
wrist camera over the floor, CHI-984) therefore sees its picture change, where a single flat colour would repeat the
same frame while the arm moves. A still scene still draws identical frames.
"""
from __future__ import annotations

import math
from typing import Any

from rplat.adapters.robot.sim6 import Sim6Arm
from rplat.slots import Renderer, Robot, register

RING = 16
TEXTURE = 0.06  # surface texture depth: each pixel of a part within 6% of its flat colour
#: two world-fixed wave vectors (rad per metre): a pan or slide in any direction over any face crosses their ridges
_WAVES = ((2 * math.pi / 0.06) * 0.85, (2 * math.pi / 0.06) * 0.5, (2 * math.pi / 0.06) * 0.3,
          (2 * math.pi / 0.045) * -0.45, (2 * math.pi / 0.045) * 0.8, (2 * math.pi / 0.045) * 0.4)


def _corners(p: dict[str, Any], np: Any):
    """3D points whose projection covers the geom: box corners, or rings and tips for a cylinder or capsule."""
    pos, mat, size = p["pos"], p["mat"], p["size"]
    if p["kind"] == "box":
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        return pos + (signs * size[:3]) @ mat.T
    r, h = float(size[0]), float(size[1])
    a = np.linspace(0, 2 * math.pi, RING, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(RING)], axis=1)
    local = [ring + [0, 0, h], ring - [0, 0, h]]
    if p["kind"] == "capsule":
        local.append(np.array([[0, 0, h + r], [0, 0, -h - r]], dtype=float))
    return pos + np.concatenate(local) @ mat.T


def _hull(pts: Any, np: Any):
    """Convex hull of Nx2 points, counter-clockwise (monotone chain)."""
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    P = [tuple(pts[i]) for i in order]
    if len(P) < 3:
        return np.array(P)

    def half(seq):
        h: list[tuple[float, float]] = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h

    lower, upper = half(P), half(reversed(P))
    return np.array(lower[:-1] + upper[:-1])


def _cover(owner: Any, poly: Any, index: int, np: Any) -> None:
    """Mark the pixels a counter-clockwise polygon covers as drawn by part ``index`` (later parts paint over)."""
    h, w = owner.shape
    x0, x1 = max(int(math.floor(poly[:, 0].min())), 0), min(int(math.ceil(poly[:, 0].max())), w)
    y0, y1 = max(int(math.floor(poly[:, 1].min())), 0), min(int(math.ceil(poly[:, 1].max())), h)
    if x0 >= x1 or y0 >= y1:
        return
    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :]
    ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None]
    inside = np.ones((y1 - y0, x1 - x0), dtype=bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        inside &= (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0]) >= 0
    owner[y0:y1, x0:x1][inside] = index


def _texture(hit: Any, np: Any):
    """A factor per world point (N x 3, metres), within ``TEXTURE`` of 1: fixed to the world, so a surface keeps its
    grain where it is while the camera moves over it."""
    a = hit[:, 0] * _WAVES[0] + hit[:, 1] * _WAVES[1] + hit[:, 2] * _WAVES[2]
    b = hit[:, 0] * _WAVES[3] + hit[:, 1] * _WAVES[4] + hit[:, 2] * _WAVES[5]
    return 1.0 + np.float32(TEXTURE * 0.5) * (np.sin(a) + np.sin(b))


def _hit_box(p: dict[str, Any], cam_pos: Any, d: Any, np: Any):
    """Where each ray (N x 3, unit, world) from ``cam_pos`` first meets the part's box (a cylinder or capsule: its
    bounding box), in the world frame. A ray that misses (only at the very rim) is taken to the part's centre depth."""
    pos, mat, size = p["pos"], p["mat"], p["size"]
    if p["kind"] == "box":
        half = np.asarray(size[:3], dtype=np.float32)
    else:
        r, h = float(size[0]), float(size[1])
        half = np.array([r, r, h + (r if p["kind"] == "capsule" else 0.0)], dtype=np.float32)
    o = ((cam_pos - pos) @ mat).astype(np.float32)  # camera in the part's own frame
    dl = d @ mat.astype(np.float32)
    dl = np.where(np.abs(dl) < 1e-9, np.float32(1e-9), dl)  # a ray parallel to a face: its slab is never left
    t1, t2 = (-half - o) / dl, (half - o) / dl
    lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
    near = np.maximum(np.maximum(lo[:, 0], lo[:, 1]), lo[:, 2])
    far = np.minimum(np.minimum(hi[:, 0], hi[:, 1]), hi[:, 2])
    t = np.where(near > 0, near, far)
    t = np.where((near <= far) & (far > 0), t, np.float32(np.linalg.norm(pos - cam_pos)))
    return cam_pos.astype(np.float32) + d * t[:, None]


def _hit_sphere(p: dict[str, Any], cam_pos: Any, d: Any, np: Any):
    """Where each ray (N x 3, unit, world) first meets the sphere in front of the camera (from inside it: where the
    ray leaves); a ray that misses, at its closest approach."""
    o = (cam_pos - p["pos"]).astype(np.float32)
    b = d @ o
    root = np.sqrt(np.maximum(b * b - (o @ o - float(p["size"][0]) ** 2), 0.0))
    t = np.where(-b - root > 0, -b - root, -b + root)
    return cam_pos.astype(np.float32) + d * t[:, None]


@register("renderer", "flat")
class FlatRenderer(Renderer):
    """Flat shaded silhouettes of the sim6 cell, pure numpy. No depth. Runs with no GPU and no GL."""

    CAPABILITIES = frozenset()
    REQUIRES = ("pkg:mujoco",)  # the cell it draws comes from the sim6 robot
    BLOCKS = "simulated camera images without a GPU"

    def example_robot(self) -> Robot:
        r = Sim6Arm()
        r.connect()
        return r

    def cameras(self, robot: Robot) -> tuple[str, ...]:
        return self._cell(robot).camera_names()

    @staticmethod
    def _cell(robot: Robot) -> Sim6Arm:
        if not isinstance(robot, Sim6Arm):
            raise TypeError(f"the flat renderer draws the sim6 cell, not {type(robot).__qualname__}")
        return robot

    @staticmethod
    def _rays(cam_rot: Any, f: float, width: int, height: int, np: Any):
        """The unit world ray of each pixel (height x width x 3): cam_rot @ (dx, dy, -1), normalised; the camera
        looks down its own -z axis."""
        dx = ((np.arange(width, dtype=np.float32) + 0.5 - width / 2) / f)[None, :]
        dy = (-(np.arange(height, dtype=np.float32) + 0.5 - height / 2) / f)[:, None]
        cam_rot = cam_rot.astype(np.float32)
        w = np.stack([cam_rot[i, 0] * dx + cam_rot[i, 1] * dy - cam_rot[i, 2] for i in range(3)], axis=-1)
        return w / np.sqrt((w * w).sum(axis=-1, keepdims=True))

    @staticmethod
    def _backdrop(rays: Any, np: Any):
        """Sky above the horizon, floor below it, banded by compass heading, from each pixel's world ray (any shape
        ending in 3: a colour each)."""
        wx, wy, e = rays[..., 0], rays[..., 1], rays[..., 2]  # e: sine of the elevation, -1 down to 1 up
        shade = np.where(e >= 0, 0.78 + 0.22 * e, 1.1 + 0.3 * e)[..., None]
        base = np.where((e >= 0)[..., None], np.array([200, 214, 235], np.float32), np.array([78, 87, 107], np.float32))
        band = 7.0 * np.sin(9.0 * wx + 5.0 * wy)  # compass banding: slides and turns with the heading
        return np.clip(base * shade + band[..., None], 0, 255).astype(np.uint8)

    def render(self, robot: Robot, camera: str, width: int, height: int) -> Any:
        import numpy as np

        cell = self._cell(robot)
        poses = cell.camera_poses()
        if camera not in poses:
            raise KeyError(f"no camera {camera!r}; cameras: {sorted(poses)}")
        if not (isinstance(width, int) and isinstance(height, int) and 0 < width <= 4096 and 0 < height <= 4096):
            raise ValueError("width and height must be whole numbers from 1 to 4096")
        cam_pos, cam_rot, fovy = poses[camera]
        f = (height / 2) / math.tan(math.radians(fovy) / 2)
        rays = self._rays(cam_rot, f, width, height, np)
        prims = cell.primitives()
        dist = [float(np.linalg.norm(p["pos"] - cam_pos)) for p in prims]
        owner = np.full((height, width), -1, dtype=np.int32)  # which part each pixel shows; -1: the backdrop
        for i in sorted(range(len(prims)), key=lambda k: (-prims[k]["layer"], -dist[k])):
            p = prims[i]
            if p["kind"] == "sphere":
                c = (p["pos"] - cam_pos) @ cam_rot
                depth = -c[2]
                if depth <= 0.02:
                    continue
                u, v, rad = width / 2 + f * c[0] / depth, height / 2 - f * c[1] / depth, f * float(p["size"][0]) / depth
                a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
                _cover(owner, np.stack([u + rad * np.cos(a), v + rad * np.sin(a)], axis=1), i, np)
                continue
            c = (_corners(p, np) - cam_pos) @ cam_rot
            depth = -c[:, 2]
            if (depth <= 0.02).any():
                continue  # a part that reaches behind or into the camera is not drawn
            xy = np.stack([width / 2 + f * c[:, 0] / depth, height / 2 - f * c[:, 1] / depth], axis=1)
            hull = _hull(xy, np)
            if len(hull) >= 3:
                _cover(owner, hull, i, np)
        # colour only what shows: each part's flat colour times its surface texture where its rays meet it
        img = np.empty((height, width, 3), dtype=np.uint8)
        sky = owner < 0
        img[sky] = self._backdrop(rays[sky], np)  # the backdrop only where no part shows
        flat = owner.ravel()
        shown = np.flatnonzero(flat >= 0)
        if shown.size:
            shown = shown[np.argsort(flat[shown], kind="stable")]  # pixels grouped by the part they show
            parts, starts = np.unique(flat[shown], return_index=True)
            d = rays.reshape(-1, 3)[shown]
            out = np.empty((shown.size, 3), dtype=np.float32)
            for i, lo, hi in zip(parts, starts, [*starts[1:], shown.size], strict=True):
                p = prims[i]
                color = np.clip(p["rgba"][:3] * 255 * (1.0 - 0.07 * (i % 3)), 0, 255).astype(np.float32)
                hit = (_hit_sphere if p["kind"] == "sphere" else _hit_box)(p, cam_pos, d[lo:hi], np)
                out[lo:hi] = color * _texture(hit, np)[:, None]
            img.reshape(-1, 3)[shown] = np.clip(out, 0, 255).astype(np.uint8)
        return img
