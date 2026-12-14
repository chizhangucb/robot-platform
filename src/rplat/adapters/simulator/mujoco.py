"""MuJoCo simulator: builds the ``sim6`` ball into tray cell as a robot."""
from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Callable

from rplat.adapters.robot.sim6 import Sim6Arm
from rplat.slots import Robot, Simulator, register

SCENE_KEYS = frozenset({"robot", "arm", "control_hz"})


@register("simulator", "mujoco")
class MujocoSimulator(Simulator):
    """MuJoCo physics on CPU: the sim6 arm in a cell with a ball and a tray, with contacts and gravity.

    ``clock`` is the station monotonic clock in seconds every robot it builds reads (``time.monotonic`` by default).
    """

    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "MuJoCo simulation (sim6)"

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock

    def example_scene(self) -> Any:
        return {"robot": "sim6", "arm": "follower", "control_hz": 50.0}

    def build(self, scene: Any) -> Robot:
        if not isinstance(scene, Mapping) or scene.get("robot") != "sim6":
            raise ValueError("the mujoco simulator builds only {'robot': 'sim6', ...} scenes")
        unknown = set(scene) - SCENE_KEYS
        if unknown:
            raise ValueError(f"unknown scene keys {sorted(unknown)}; known: {sorted(SCENE_KEYS)}")
        kw = {"control_hz": scene["control_hz"]} if "control_hz" in scene else {}
        return Sim6Arm(role=scene.get("arm", "follower"), clock=self._clock, **kw)
