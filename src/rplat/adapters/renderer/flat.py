"""Flat-shaded renderer for the sim6 cell: pure numpy, no OpenGL, so it runs anywhere.

Every geom of the cell becomes a filled silhouette (a disc for a sphere, the convex hull of sampled points for a box,
cylinder or capsule), drawn far to near with one colour per part. It is what CI and headless servers use when the
MuJoCo renderer has no GL context. It draws what the cell's cameras would see, in the same pinhole geometry, so a
ball in view stays in view. No lighting, no shadows, no depth image.

The backdrop follows the camera too: each pixel's ray is tilted into the world, so the sky darkens toward a horizon
and a faint compass banding turns with the heading. A camera that moves or turns, the wrist camera above all, always
changes its picture, even when only sky is in view. (The integrity gate reads identical frames while the arm is
commanded to move as a frozen camera.)
"""
from __future__ import annotations

import math
from typing import Any

from rplat.adapters.robot.sim6 import Sim6Arm
from rplat.slots import Renderer, Robot, register

RING = 16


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


def _fill_polygon(img: Any, poly: Any, color: Any, np: Any) -> None:
    h, w = img.shape[:2]
    x0, x1 = max(int(math.floor(poly[:, 0].min())), 0), min(int(math.ceil(poly[:, 0].max())), w)
    y0, y1 = max(int(math.floor(poly[:, 1].min())), 0), min(int(math.ceil(poly[:, 1].max())), h)
    if x0 >= x1 or y0 >= y1:
        return
    xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    inside = np.ones(xs.shape, dtype=bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        inside &= (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0]) >= 0
    img[y0:y1, x0:x1][inside] = color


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
    def _backdrop(cam_pos: Any, cam_rot: Any, f: float, width: int, height: int, np: Any):
        """Sky above the horizon, floor below it, banded by compass heading, from the camera's own orientation."""
        dx = ((np.arange(width, dtype=np.float32) + 0.5 - width / 2) / f)[None, :]
        dy = (-(np.arange(height, dtype=np.float32) + 0.5 - height / 2) / f)[:, None]
        cam_rot = cam_rot.astype(np.float32)
        # world ray of each pixel: cam_rot @ (dx, dy, -1); the camera looks down its own -z axis
        wx = cam_rot[0, 0] * dx + cam_rot[0, 1] * dy - cam_rot[0, 2]
        wy = cam_rot[1, 0] * dx + cam_rot[1, 1] * dy - cam_rot[1, 2]
        wz = cam_rot[2, 0] * dx + cam_rot[2, 1] * dy - cam_rot[2, 2]
        n = np.sqrt(wx * wx + wy * wy + wz * wz)
        e = wz / n  # sine of the elevation, -1 down to 1 up
        shade = np.where(e >= 0, 0.78 + 0.22 * e, 1.1 + 0.3 * e)[..., None]
        base = np.where((e >= 0)[..., None], np.array([200, 214, 235], np.float32), np.array([78, 87, 107], np.float32))
        band = 7.0 * np.sin(9.0 * wx / n + 5.0 * wy / n)  # compass banding: slides and turns with the heading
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
        img = self._backdrop(cam_pos, cam_rot, f, width, height, np)
        prims = cell.primitives()
        dist = [float(np.linalg.norm(p["pos"] - cam_pos)) for p in prims]
        for i in sorted(range(len(prims)), key=lambda k: (-prims[k]["layer"], -dist[k])):
            p = prims[i]
            color = np.clip(p["rgba"][:3] * 255 * (1.0 - 0.07 * (i % 3)), 0, 255).astype(np.uint8)
            if p["kind"] == "sphere":
                c = (p["pos"] - cam_pos) @ cam_rot
                depth = -c[2]
                if depth <= 0.02:
                    continue
                u, v, rad = width / 2 + f * c[0] / depth, height / 2 - f * c[1] / depth, f * float(p["size"][0]) / depth
                a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
                _fill_polygon(img, np.stack([u + rad * np.cos(a), v + rad * np.sin(a)], axis=1), color, np)
                continue
            c = (_corners(p, np) - cam_pos) @ cam_rot
            depth = -c[:, 2]
            if (depth <= 0.02).any():
                continue  # a part that reaches behind or into the camera is not drawn
            xy = np.stack([width / 2 + f * c[:, 0] / depth, height / 2 - f * c[:, 1] / depth], axis=1)
            hull = _hull(xy, np)
            if len(hull) >= 3:
                _fill_polygon(img, hull, color, np)
        return img
