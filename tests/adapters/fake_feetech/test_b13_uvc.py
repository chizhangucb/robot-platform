"""UVC cameras are bound by unique id, never by index: listing order does not move a role, an index is refused, and
a missing or doubled id opens nothing."""

import sys

import numpy as np
import pytest

from rplat.adapters.sensors.uvc import FakeUVCBackend, FakeUVCCameras, UVCCameras, default_backend

A, B = "usb-FAKE_Cam_A-video-index0", "usb-FAKE_Cam_B-video-index0"


def cams(**over):
    c = {
        "cam_top": {"unique_id": A, "size": [48, 64], "fps": 30.0},
        "cam_wrist": {"unique_id": B, "size": [48, 64], "fps": 30.0},
    }
    c.update(over)
    return c


def marks(sensors):
    return {k: int(np.asarray(s.data)[0, 0, 0]) for k, s in sensors.read().items()}


def test_a_role_reads_the_same_camera_whatever_order_the_os_lists_them():
    first = FakeUVCCameras()
    first.open()
    before = marks(first)
    backend = FakeUVCBackend(ids=(B, A))  # plugged in the other way round
    second = FakeUVCCameras(backend=backend)
    second.open()
    assert marks(second) == before and before["cam_top"] != before["cam_wrist"]


@pytest.mark.parametrize("uid", ["0", "1", "/dev/video0", "video2", 0, None, ""])
def test_an_index_or_a_blank_is_refused(uid):
    with pytest.raises(ValueError, match="unique id"):
        UVCCameras(cams(cam_top={"unique_id": uid, "size": [48, 64], "fps": 30.0}))


def test_two_roles_on_one_camera_are_refused():
    with pytest.raises(ValueError, match="same camera"):
        UVCCameras(cams(cam_wrist={"unique_id": A, "size": [48, 64], "fps": 30.0}))


def test_a_camera_that_is_not_plugged_in_opens_nothing():
    backend = FakeUVCBackend(ids=(A,))
    s = FakeUVCCameras(backend=backend)
    with pytest.raises(RuntimeError, match=f"cam_wrist.*no camera with unique id '{B}'"):
        s.open()
    assert backend.opened == []


def test_two_cameras_with_one_id_are_ambiguous_and_open_nothing():
    backend = FakeUVCBackend(ids=(A, A, B))
    with pytest.raises(RuntimeError, match="ambiguous"):
        FakeUVCCameras(backend=backend).open()
    assert backend.opened == []


def test_a_frame_of_the_wrong_shape_is_refused_naming_the_camera():
    s = FakeUVCCameras()
    s.open()
    s.fake_backend.bad_shape.add(B)
    with pytest.raises(RuntimeError, match="'cam_wrist' .* frame"):
        s.read()


def test_a_capture_time_that_goes_back_is_refused():
    t = [5_000_000_000]
    s = FakeUVCCameras(backend=FakeUVCBackend(clock_ns=lambda: t[0]))
    s.open()
    s.read()
    t[0] -= 1
    with pytest.raises(RuntimeError, match="not after the last one"):
        s.read()


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="the Linux backend exists")
def test_with_no_backend_for_this_os_the_camera_is_refused_by_name():
    with pytest.raises(RuntimeError, match="no UVC backend"):
        default_backend()


@pytest.mark.parametrize(
    "uid",
    ["../../video0", "usb-Cam/../../../video0", "a/b", "..", ".hidden", "a\\b", "~", "~cam", "usb\x00Cam-video-index0"],
)
def test_a_unique_id_that_is_a_path_is_refused(uid):
    """Grok self-check finding: ``../../video0`` passed the index check and resolved to /dev/video0."""
    with pytest.raises(ValueError, match="unique id"):
        UVCCameras({"cam_top": {"unique_id": uid, "size": [48, 64], "fps": 30.0}})


def test_the_v4l2_backend_opens_only_a_name_it_listed(tmp_path, monkeypatch):
    from rplat.adapters.sensors.uvc import V4L2Backend

    monkeypatch.setattr(V4L2Backend, "BY_ID", tmp_path)
    with pytest.raises(ValueError, match="not a camera listed"):
        V4L2Backend().open("../../video0", 48, 64, 30.0)


def cv2_stub(monkeypatch):
    import types

    opened = []

    class Cap:
        def isOpened(self):
            return True

        def set(self, *a):
            pass

    stub = types.SimpleNamespace(
        CAP_V4L2=200,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        VideoCapture=lambda dev, api: (opened.append(dev), Cap())[1],
    )
    monkeypatch.setitem(sys.modules, "cv2", stub)
    return opened


@pytest.mark.parametrize("target", ["/etc/hosts", "/dev/null", "../../../../../../tmp", "/dev/video0x"])
def test_a_by_id_link_that_resolves_anywhere_but_a_v4l2_node_opens_nothing(tmp_path, monkeypatch, target):
    """B13 round 1: the backend handed /etc/hosts or a path outside /dev to the camera library."""
    from rplat.adapters.sensors.uvc import V4L2Backend

    opened = cv2_stub(monkeypatch)
    (tmp_path / "usb-Link-video-index0").symlink_to(target)
    monkeypatch.setattr(V4L2Backend, "BY_ID", tmp_path)
    with pytest.raises(ValueError, match="not a V4L2 device node"):
        V4L2Backend().open("usb-Link-video-index0", 48, 64, 30.0)
    assert opened == []


def test_a_by_id_link_to_a_v4l2_node_opens_that_node(tmp_path, monkeypatch):
    from rplat.adapters.sensors import uvc

    opened = cv2_stub(monkeypatch)
    (tmp_path / "usb-Cam-video-index0").symlink_to("/dev/video7")
    monkeypatch.setattr(uvc.V4L2Backend, "BY_ID", tmp_path)
    monkeypatch.setattr(uvc, "_is_char_device", lambda p: p == "/dev/video7")  # no camera on this machine
    uvc.V4L2Backend().open("usb-Cam-video-index0", 48, 64, 30.0)
    assert opened == ["/dev/video7"]
