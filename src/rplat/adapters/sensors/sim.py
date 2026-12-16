"""Simulated sensors for the sim6 cell: three cameras (overhead, front, wrist) and the arm's joint state.

The cameras are drawn by a renderer adapter (``flat`` by default: no GL needed; ``mujoco`` where there is a GL
context). Each camera role is bound to a sim camera by ``cameras`` (role -> sim camera name, default each role to its
own camera); the modality's serial is the sim camera's, as a real device's is, so a station that swaps two roles in
config reads the other camera's picture under each role. ``reference_image`` is always the role's own camera on the
nominal, fresh cell, which is what the station's reference check compares a live view against.

Time. ``clock`` is the station monotonic clock in seconds (``time.monotonic`` by default, the sim clock on a station
running faster than real time). A sample's capture time is that clock when it was read, so times never go back.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Callable

from rplat.adapters.robot.sim6 import CAMERAS, Sim6Arm
from rplat.slots import ModalitySpec, SensorSample, Sensors, register

DEFAULT_SIZE = (120, 160)  # rows, columns


def _png(img: Any) -> bytes:
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(img).save(out, format="PNG")
    return out.getvalue()


@register("sensors", "sim")
class SimSensors(Sensors):
    """Three cameras and the joint state of a sim6 cell (any arm in it: sim6, sim7), read from the simulation. Sim
    only. A camera's serial is the arm model's (``<model>-cam-<camera>``): two stations with different arms never share
    a camera serial."""

    CAPABILITIES = frozenset({"reference_image"})
    #: it reads a simulation and nothing real (it needs a sim6 cell), as the sim arms it reads say of themselves.
    #: System 0 counts it when it decides whether every device on a station is a fake (``System0.rig_fake``)
    FAKE = True
    REQUIRES = ("pkg:mujoco", "pkg:PIL")
    BLOCKS = "simulated station cameras"

    def __init__(self, robot: Sim6Arm | None = None, renderer: str = "flat", size: tuple[int, int] = DEFAULT_SIZE,
                 cameras: Mapping[str, str] | None = None, rate_hz: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        from rplat import slots

        self._owns_robot = robot is None
        self._robot = Sim6Arm(clock=clock) if robot is None else robot
        if not isinstance(self._robot, Sim6Arm):
            raise TypeError("sim sensors read a sim6 cell")
        self._render = slots.create("renderer", renderer)
        rows, cols = size
        if not (isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0):
            raise ValueError("size is (rows, columns), both whole numbers > 0")
        self._rows, self._cols = rows, cols
        bound = {n: n for n in CAMERAS} if cameras is None else dict(cameras)
        if set(bound) != set(CAMERAS) or not set(bound.values()) <= set(CAMERAS):
            raise ValueError(f"cameras maps each of {list(CAMERAS)} to a sim camera in {list(CAMERAS)}")
        self._bound = bound
        self._rate = float(rate_hz)
        self._clock = clock
        self._open = False
        self._refs: dict[str, bytes] = {}

    def modalities(self) -> tuple[ModalitySpec, ...]:
        model = self._robot.MODEL
        cams = tuple(ModalitySpec(f"cam_{role}", "image", (self._rows, self._cols, 3), "uint8", self._rate,
                                  serial=f"{model}-cam-{src}", role=f"cam_{role}") for role, src in self._bound.items())
        arm = self._robot.equipment().arms[0]
        state = ModalitySpec(f"{arm.role}/joint_states", "joint_state", (len(arm.joints),), "float64", self._rate,
                             serial=arm.serial, role=arm.role)
        return cams + (state,)

    def open(self) -> None:
        if self._owns_robot:
            self._robot.connect()
        self._open = True

    def close(self) -> None:
        self._open = False
        if self._owns_robot:
            self._robot.disconnect()

    def _now_ns(self) -> int:
        return int(self._clock() * 1e9)

    def read(self) -> dict[str, SensorSample]:
        if not self._open:
            raise RuntimeError("sensors are not open")
        t = self._now_ns()
        out: dict[str, SensorSample] = {}
        for role, src in self._bound.items():
            img = self._render.render(self._robot, src, self._cols, self._rows)
            out[f"cam_{role}"] = SensorSample(f"cam_{role}", t, max(t, self._now_ns()), img)
        arm = self._robot.equipment().arms[0]
        out[f"{arm.role}/joint_states"] = SensorSample(f"{arm.role}/joint_states", t, max(t, self._now_ns()),
                                                       self._robot.observe().joints)
        return out

    def reference_image(self, key: str) -> bytes:
        """PNG of this camera role's own view of the nominal cell: arm at home, ball at its nominal spot."""
        roles = {f"cam_{r}": r for r in CAMERAS}
        if key not in roles:
            raise KeyError(f"{key!r} is not a camera; cameras: {sorted(roles)}")
        if key not in self._refs:
            cell = Sim6Arm()
            cell.connect()
            self._refs[key] = _png(self._render.render(cell, roles[key], self._cols, self._rows))
        return self._refs[key]
