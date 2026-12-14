"""Kinematic simulator: builds pure numpy arms from a scene. No physics, no contacts, fast enough for any test."""
from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Callable

from rplat.adapters.robot.kinematic import SO101_JOINTS, KinematicArm
from rplat.slots import Robot, Simulator, register

SCENE_KEYS = frozenset({"robot", "arm", "joints", "lo", "hi", "max_velocity", "goal", "goal_tol"})


@register("simulator", "kinematic")
class KinematicSimulator(Simulator):
    """Pure numpy arms, any joint count, a joint-space goal as ground truth. No contacts.

    ``clock`` is the station monotonic clock in seconds every arm it builds reads (``time.monotonic`` by default).
    A station that runs faster than real time passes its sim clock here and the same clock to System 0.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock

    def example_scene(self) -> Any:
        return {"robot": "kinematic", "arm": "follower", "joints": list(SO101_JOINTS), "goal": [0.2] * 6}

    def build(self, scene: Any) -> Robot:
        if not isinstance(scene, Mapping) or scene.get("robot") != "kinematic":
            raise ValueError("the kinematic simulator builds only {'robot': 'kinematic', ...} scenes")
        unknown = set(scene) - SCENE_KEYS
        if unknown:
            raise ValueError(f"unknown scene keys {sorted(unknown)}; known: {sorted(SCENE_KEYS)}")
        kw = {k: scene[k] for k in ("joints", "lo", "hi", "max_velocity", "goal", "goal_tol") if k in scene}
        return KinematicArm(role=scene.get("arm", "follower"), clock=self._clock, **kw)
