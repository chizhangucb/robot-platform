"""In-memory renderer: flat images whose shade follows the joints."""
from __future__ import annotations

from typing import Any

from rplat.adapters.robot.fake import FakeArm
from rplat.slots import Renderer, Robot, register


@register("renderer", "fake")
class FakeRenderer(Renderer):
    """Flat shaded images and constant depth. Tests only."""

    CAPABILITIES = frozenset({"depth"})
    FAKE = True
    CAMERAS = ("cam_top", "cam_wrist")

    def example_robot(self) -> Robot:
        r = FakeArm()
        r.connect()
        return r

    def cameras(self, robot: Robot) -> tuple[str, ...]:
        return self.CAMERAS

    def _check(self, camera: str, width: int, height: int) -> None:
        if camera not in self.CAMERAS:
            raise KeyError(f"no camera {camera!r}")
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be > 0")

    def render(self, robot: Robot, camera: str, width: int, height: int) -> Any:
        import numpy as np

        self._check(camera, width, height)
        shade = int(abs(float(np.sum(robot.observe().joints))) * 40) % 256
        return np.full((height, width, 3), shade, dtype=np.uint8)

    def render_depth(self, robot: Robot, camera: str, width: int, height: int) -> Any:
        import numpy as np

        self._check(camera, width, height)
        return np.full((height, width), 0.8, dtype=np.float32)
