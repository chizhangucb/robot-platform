"""MuJoCo renderer for the sim6 cell: the engine's own offscreen OpenGL render, with depth.

Needs an OpenGL context. Where there is none (a headless CI box), ``available()`` says so and the flat renderer
(``renderer:flat``) draws the same cameras in pure numpy. Set ``MUJOCO_GL=egl`` or ``osmesa`` on a server.
"""
from __future__ import annotations

from typing import Any

from rplat.adapters.robot.sim6 import Sim6Arm
from rplat.slots import Renderer, Robot, register

MAX_W, MAX_H = 1280, 960  # the offscreen buffer the cell's MJCF asks for
_GL: list[tuple[bool, str]] = []  # the answer of the one GL probe per process


def _probe_gl() -> tuple[bool, str]:
    if not _GL:
        try:
            import mujoco

            xml = "<mujoco><worldbody><geom type='sphere' size='.1'/></worldbody></mujoco>"
            m = mujoco.MjModel.from_xml_string(xml)
            with mujoco.Renderer(m, 8, 8) as r:
                r.update_scene(mujoco.MjData(m))
                r.render()
            _GL.append((True, ""))
        except BaseException as e:  # noqa: BLE001  (GL setup fails in many ways: ImportError, FatalError, GLError)
            if isinstance(e, KeyboardInterrupt):
                raise
            _GL.append((False, f"no OpenGL context for MuJoCo ({type(e).__name__}); use renderer:flat or set MUJOCO_GL"))
    return _GL[0]


@register("renderer", "mujoco")
class MujocoRenderer(Renderer):
    """MuJoCo offscreen render of the sim6 cell: lit, shaded, with a depth image."""

    CAPABILITIES = frozenset({"depth"})
    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "lit simulated camera images and depth"

    def __init__(self):
        self._renderers: dict[tuple[int, int, int], Any] = {}

    @classmethod
    def available(cls) -> tuple[bool, str]:
        ok, why = super().available()
        return (ok, why) if not ok else _probe_gl()

    def example_robot(self) -> Robot:
        r = Sim6Arm()
        r.connect()
        return r

    def cameras(self, robot: Robot) -> tuple[str, ...]:
        return self._cell(robot).camera_names()

    @staticmethod
    def _cell(robot: Robot) -> Sim6Arm:
        if not isinstance(robot, Sim6Arm):
            raise TypeError(f"the mujoco renderer draws the sim6 cell, not {type(robot).__qualname__}")
        return robot

    def _engine(self, robot: Sim6Arm, camera: str, width: int, height: int) -> Any:
        import mujoco

        if camera not in robot.camera_names():
            raise KeyError(f"no camera {camera!r}; cameras: {sorted(robot.camera_names())}")
        if not (isinstance(width, int) and isinstance(height, int) and 0 < width <= MAX_W and 0 < height <= MAX_H):
            raise ValueError(f"width and height must be whole numbers within 1..{MAX_W} and 1..{MAX_H}")
        key = (id(robot.model), width, height)
        r = self._renderers.get(key)
        if r is None:
            r = self._renderers[key] = mujoco.Renderer(robot.model, height, width)
        return r

    def render(self, robot: Robot, camera: str, width: int, height: int) -> Any:
        cell = self._cell(robot)
        r = self._engine(cell, camera, width, height)
        r.update_scene(cell.data, camera=camera)
        return r.render().copy()

    def render_depth(self, robot: Robot, camera: str, width: int, height: int) -> Any:
        cell = self._cell(robot)
        r = self._engine(cell, camera, width, height)
        r.update_scene(cell.data, camera=camera)
        r.enable_depth_rendering()
        try:
            return r.render().astype("float32")
        finally:
            r.disable_depth_rendering()

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    def __del__(self) -> None:  # best effort: the GL contexts go with the adapter
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
