"""Helpers shared by the sim6 camera, sensor and live tests."""

from __future__ import annotations

import numpy as np
import pytest

from rplat import slots

RENDERERS = ("flat", "mujoco")


def renderer(name: str):
    cls = slots.get("renderer", name)
    ok, why = cls.available()
    if not ok:
        pytest.skip(f"renderer:{name} skipped: {why}")
    return cls()


def ball_pixels(img) -> np.ndarray:
    """Pixels that read as the red ball (works for flat and lit colours)."""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    return (r > 110) & (r > 1.8 * g) & (r > 1.8 * b)


def ball_centroid(img):
    ys, xs = np.nonzero(ball_pixels(img))
    return (float(xs.mean()), float(ys.mean())) if len(xs) else None
