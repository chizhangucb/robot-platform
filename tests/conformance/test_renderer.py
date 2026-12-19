"""Renderer conformance: images of the asked size and type, unknown cameras refused, depth when declared."""

import numpy as np
import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import Unsupported

pytestmark = slot_targets("renderer")


@pytest.fixture
def robot(adapter):
    return adapter.example_robot()


def test_renders_every_camera(adapter, robot):
    cams = adapter.cameras(robot)
    assert cams
    for cam in cams:
        img = adapter.render(robot, cam, 64, 48)
        assert img.shape == (48, 64, 3) and img.dtype == np.uint8


def test_unknown_camera_is_refused(adapter, robot):
    with pytest.raises(KeyError):
        adapter.render(robot, "no-such-camera", 8, 8)


def test_depth(adapter, robot):
    needs(adapter, "depth")
    d = adapter.render_depth(robot, adapter.cameras(robot)[0], 32, 24)
    assert d.shape == (24, 32) and d.dtype == np.float32 and np.all(np.isfinite(d))


def test_no_depth_is_refused(adapter, robot):
    lacks(adapter, "depth")
    with pytest.raises(Unsupported):
        adapter.render_depth(robot, adapter.cameras(robot)[0], 8, 8)
