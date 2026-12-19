"""Lesson: OS indexes move with plug order, so a station bound by index reads the wrong camera or arm after a
replug. Bind by unique id: a camera by its unique id, an SO-101 bus by its USB adapter's serial number."""

import numpy as np
import pytest

from rplat.adapters.robot.so101 import SO101Robot
from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION
from rplat.adapters.sensors.uvc import FakeUVCBackend, FakeUVCCameras, UVCCameras

A, B = "usb-FAKE_Cam_A-video-index0", "usb-FAKE_Cam_B-video-index0"


def test_a_replug_in_another_order_reads_the_same_camera_per_role():
    one, two = FakeUVCCameras(backend=FakeUVCBackend(ids=(A, B))), FakeUVCCameras(backend=FakeUVCBackend(ids=(B, A)))
    one.open()
    two.open()
    first = {k: int(np.asarray(s.data)[0, 0, 0]) for k, s in one.read().items()}
    assert {k: int(np.asarray(s.data)[0, 0, 0]) for k, s in two.read().items()} == first


@pytest.mark.parametrize("uid", ["0", "/dev/video1", 2])
def test_an_index_is_never_accepted_for_a_camera(uid):
    with pytest.raises(ValueError, match="unique id"):
        UVCCameras({"cam_top": {"unique_id": uid, "size": [48, 64], "fps": 30.0}})


@pytest.mark.parametrize("usb_serial", ["", "  ", None])
def test_an_arm_needs_its_bus_serial_number(usb_serial):
    with pytest.raises(ValueError, match="USB serial number"):
        SO101Robot(usb_serial, FAKE_CALIBRATION)
