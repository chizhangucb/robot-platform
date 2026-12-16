"""UVC cameras chosen by unique id (``uvc``), and the same adapter on a fake backend (``uvc_fake``).

Each role (``cam_top``, ``cam_wrist``) is bound to a camera's unique id: the stable id the OS gives the device, never
its index, which changes with plug order. At open every id must match exactly one camera the backend lists; none or
two is refused, naming the id and what was seen. An id that looks like an index (a number, ``/dev/videoN``) is refused
when the adapter is built. Two roles may not share a camera.

Every frame is checked against its modality (shape, uint8) and every capture time must not go back; anything else
raises, naming the camera. A backend lists cameras and opens one by unique id:

- ``V4L2Backend`` (Linux): ids are the names under ``/dev/v4l/by-id``; it opens the device path that link points to,
  only when that path is a V4L2 device node, ``/dev/videoN`` (a link that resolves anywhere else is refused).
- macOS (AVFoundation): not built. OpenCV opens AVFoundation cameras by index only, and mapping a unique id to that
  index needs an AVFoundation listing (pyobjc). Opening on macOS raises, naming this; see the B13 PR body.
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rplat.slots import ModalitySpec, SensorSample, Sensors, fake_backend, register

_INDEX_LIKE = re.compile(r"^(\d+|/dev/video\d+|video\d+)$")


@dataclass(frozen=True)
class CameraInfo:
    unique_id: str
    name: str = ""


class CameraHandle(Protocol):
    def grab(self) -> tuple[Any, int]:
        """(HxWx3 uint8 frame, capture time ns on the station monotonic clock)."""
    def close(self) -> None: ...


class UVCBackend(Protocol):
    def cameras(self) -> list[CameraInfo]: ...
    def open(self, unique_id: str, rows: int, cols: int, fps: float) -> CameraHandle: ...


class V4L2Backend:
    """Linux: cameras by their ``/dev/v4l/by-id`` names, opened by the device path the link resolves to (OpenCV,
    CAP_V4L2). Needs opencv (cv2)."""

    BY_ID = Path("/dev/v4l/by-id")

    def cameras(self) -> list[CameraInfo]:
        if not self.BY_ID.is_dir():
            return []
        return [CameraInfo(p.name, p.name) for p in sorted(self.BY_ID.iterdir()) if p.name.endswith("-video-index0")]

    def open(self, unique_id: str, rows: int, cols: int, fps: float) -> CameraHandle:
        if unique_id not in {c.unique_id for c in self.cameras()}:
            raise ValueError(f"{unique_id!r} is not a camera listed under {self.BY_ID} (bind by unique id)")
        dev = os.path.realpath(self.BY_ID / unique_id)
        if not _V4L2_NODE.match(dev) or not _is_char_device(dev):
            raise ValueError(f"{unique_id!r} links to {dev!r}, not a V4L2 device node (/dev/videoN): refused, "
                             "nothing opened")
        import cv2

        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"camera {unique_id!r} ({dev}) did not open")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cols)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, rows)
        cap.set(cv2.CAP_PROP_FPS, fps)
        return _CvHandle(cap, cv2, unique_id)


#: where a by-id link must land: a V4L2 camera's character device node
_V4L2_NODE = re.compile(r"^/dev/video[0-9]+$")


def _is_char_device(path: str) -> bool:
    import stat

    try:
        return stat.S_ISCHR(os.stat(path).st_mode)
    except OSError:
        return False


class _CvHandle:
    def __init__(self, cap: Any, cv2: Any, unique_id: str):
        self._cap, self._cv2, self.unique_id = cap, cv2, unique_id

    def grab(self) -> tuple[Any, int]:
        ok, frame = self._cap.read()
        t = time.monotonic_ns()
        if not ok or frame is None:
            raise RuntimeError(f"camera {self.unique_id!r} gave no frame")
        return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB), t

    def close(self) -> None:
        self._cap.release()


def default_backend() -> UVCBackend:
    if sys.platform.startswith("linux"):
        return V4L2Backend()
    raise RuntimeError(f"no UVC backend for {sys.platform}: opening a camera by unique id is built for Linux "
                       "(/dev/v4l/by-id) only; macOS needs an AVFoundation listing (not built)")


@dataclass(frozen=True)
class _Cam:
    role: str
    unique_id: str
    rows: int
    cols: int
    fps: float


def _cams(cameras: Mapping[str, Mapping[str, Any]]) -> tuple[_Cam, ...]:
    if not isinstance(cameras, Mapping) or not cameras:
        raise ValueError("cameras maps each role to {unique_id, size: [rows, cols], fps}")
    out = []
    for role, c in cameras.items():
        if not isinstance(role, str) or not role or any(ch.isspace() for ch in role):
            raise ValueError(f"camera role {role!r} must be a non-empty name with no spaces")
        if not isinstance(c, Mapping) or set(c) != {"unique_id", "size", "fps"}:
            raise ValueError(f"camera {role!r} needs exactly unique_id, size and fps")
        uid = c["unique_id"]
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError(f"camera {role!r}: unique_id must be the device's unique id string, got {uid!r}")
        if any(ch in uid for ch in "/\\~\0") or uid.startswith("."):
            raise ValueError(f"camera {role!r}: {uid!r} is a path, not a unique id (a unique id is one name, with no "
                             "slash, tilde or NUL and no leading dot)")
        if _INDEX_LIKE.match(uid.strip()):
            raise ValueError(f"camera {role!r}: {uid!r} is an OS index or device node, not a unique id (bind by "
                             "unique id, never by index)")
        size = c["size"]
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in size)):
            raise ValueError(f"camera {role!r}: size is [rows, cols], whole numbers > 0")
        fps = c["fps"]
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not (math.isfinite(fps) and fps > 0):
            raise ValueError(f"camera {role!r}: fps must be a finite number > 0")
        out.append(_Cam(role, uid, size[0], size[1], float(fps)))
    ids = [c.unique_id for c in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two roles name the same camera: {ids}")
    return tuple(out)


@register("sensors", "uvc")
class UVCCameras(Sensors):
    """USB (UVC) cameras, one per role, bound by unique id. ``cameras``: role -> {unique_id, size: [rows, cols],
    fps}. ``backend`` lists and opens cameras (Linux V4L2 by default)."""

    REQUIRES = ("hardware:uvc_camera", "pkg:cv2")
    BLOCKS = "real station cameras"

    def __init__(self, cameras: Mapping[str, Mapping[str, Any]], *, backend: UVCBackend | None = None):
        self._cams = _cams(cameras)
        self._backend = backend
        self._open: dict[str, CameraHandle] = {}
        self._last: dict[str, int] = {}

    def modalities(self) -> tuple[ModalitySpec, ...]:
        return tuple(ModalitySpec(c.role, "image", (c.rows, c.cols, 3), "uint8", c.fps, serial=c.unique_id,
                                  role=c.role) for c in self._cams)

    def open(self) -> None:
        if self._open:
            return
        backend = self._backend or default_backend()
        seen = backend.cameras()
        for c in self._cams:  # every id checked before anything opens
            hits = [s for s in seen if s.unique_id == c.unique_id]
            if not hits:
                raise RuntimeError(f"camera {c.role!r}: no camera with unique id {c.unique_id!r} is plugged in "
                                   f"(seen: {sorted(s.unique_id for s in seen)})")
            if len(hits) > 1:
                raise RuntimeError(f"camera {c.role!r}: {len(hits)} cameras report unique id {c.unique_id!r}: "
                                   "ambiguous, none opened")
        try:
            for c in self._cams:
                self._open[c.role] = backend.open(c.unique_id, c.rows, c.cols, c.fps)
        except BaseException:
            self.close()
            raise
        self._last = {}

    def close(self) -> None:
        handles, self._open = list(self._open.values()), {}
        for h in handles:
            h.close()

    def read(self) -> dict[str, SensorSample]:
        import numpy as np

        if not self._open:
            raise RuntimeError("cameras are not open")
        out = {}
        for c in self._cams:
            frame, t = self._open[c.role].grab()
            got = time.monotonic_ns()
            a = np.asarray(frame)
            if a.shape != (c.rows, c.cols, 3) or a.dtype != np.uint8:
                raise RuntimeError(f"camera {c.role!r} ({c.unique_id}) gave a {a.dtype} {a.shape} frame, expected "
                                   f"uint8 {(c.rows, c.cols, 3)}")
            if isinstance(t, bool) or not isinstance(t, int) or t <= 0 or t < self._last.get(c.role, 0):
                raise RuntimeError(f"camera {c.role!r} ({c.unique_id}) capture time {t!r} is not after the last one")
            self._last[c.role] = t
            out[c.role] = SensorSample(c.role, t, max(t, got), a)
        return out


class FakeUVCBackend:
    """Cameras in memory, listed in ``order`` (an OS may list them in any order). Each frame is filled with a byte
    that names the camera, so a test can tell which one a role reads."""

    def __init__(self, ids: tuple[str, ...] = ("usb-FAKE_Cam_A-video-index0", "usb-FAKE_Cam_B-video-index0"),
                 clock_ns: Callable[[], int] = time.monotonic_ns):
        self.order = list(ids)
        self.clock_ns = clock_ns
        self.opened: list[str] = []
        self.bad_shape: set[str] = set()

    def cameras(self) -> list[CameraInfo]:
        return [CameraInfo(i, i) for i in self.order]

    def open(self, unique_id: str, rows: int, cols: int, fps: float) -> CameraHandle:
        self.opened.append(unique_id)
        return _FakeHandle(self, unique_id, rows, cols)


class _FakeHandle:
    def __init__(self, backend: FakeUVCBackend, uid: str, rows: int, cols: int):
        self.b, self.uid, self.rows, self.cols = backend, uid, rows, cols

    def grab(self) -> tuple[Any, int]:
        import numpy as np

        rows = self.rows + (1 if self.uid in self.b.bad_shape else 0)
        mark = sum(self.uid.encode()) % 256
        return np.full((rows, self.cols, 3), mark, dtype=np.uint8), self.b.clock_ns()

    def close(self) -> None:
        pass


@register("sensors", "uvc_fake")
@fake_backend(lambda dev: _fake_cameras_problem(dev))
class FakeUVCCameras(UVCCameras):
    """The UVC adapter on ``FakeUVCBackend``: two 48x64 cameras. Tests only: it takes nothing but a
    ``FakeUVCBackend``, asked again whenever anyone asks if it is a fake."""

    FAKE = True  # stated here: FAKE is never inherited, and the real class above never states it
    REQUIRES = ()
    BLOCKS = ""

    def __init__(self, cameras: Mapping[str, Mapping[str, Any]] | None = None, *,
                 backend: FakeUVCBackend | None = None):
        backend = FakeUVCBackend() if backend is None else backend
        if type(backend) is not FakeUVCBackend:
            raise TypeError("uvc_fake runs only on a FakeUVCBackend")
        self.fake_backend = backend
        cams = cameras or {
            "cam_top": {"unique_id": "usb-FAKE_Cam_A-video-index0", "size": [48, 64], "fps": 30.0},
            "cam_wrist": {"unique_id": "usb-FAKE_Cam_B-video-index0", "size": [48, 64], "fps": 30.0},
        }
        super().__init__(cams, backend=self.fake_backend)


def _fake_cameras_problem(dev: Any) -> str:
    """"" when ``uvc_fake`` lists and opens through its ``FakeUVCBackend`` right now, and every open camera is one of
    that backend's, else why not."""
    d = getattr(dev, "__dict__", {})
    b = d.get("fake_backend")
    if type(b) is not FakeUVCBackend:
        return f"its backend is {type(b).__name__}, not a FakeUVCBackend"
    if d.get("_backend") is not b:
        return "it opens cameras through something other than its FakeUVCBackend"
    handles = d.get("_open")
    if not isinstance(handles, dict) or any(type(h) is not _FakeHandle or h.b is not b for h in handles.values()):
        return "it holds a camera that its FakeUVCBackend did not open"
    return ""
