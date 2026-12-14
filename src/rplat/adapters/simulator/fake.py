"""In-memory simulator: a first-order joint model with one gain parameter."""
from __future__ import annotations

from typing import Any

from rplat.adapters.robot.fake import FakeArm
from rplat.slots import Robot, Simulator, register


class SimArm(FakeArm):
    """The fake arm, with first-order joint lag: each command closes ``gain`` of the gap."""

    def __init__(self, gain: float = 1.0):
        super().__init__("follower")
        self.gain = gain

    def act(self, action: Any) -> None:
        t = self._target(action)
        self.sent.append(t.copy())
        self.q = self.q + self.gain * (t - self.q)


@register("simulator", "fake")
class FakeSimulator(Simulator):
    """First-order joints, no contacts. Tests only."""

    CAPABILITIES = frozenset({"params", "rollout"})
    FAKE = True
    PARAMS = ("gain",)

    def example_scene(self) -> Any:
        return {"robot": "fake6", "gain": 1.0}

    def build(self, scene: Any) -> Robot:
        if not isinstance(scene, dict) or scene.get("robot") != "fake6":
            raise ValueError("the fake simulator builds only {'robot': 'fake6'} scenes")
        return SimArm(float(scene.get("gain", 1.0)))

    def param_names(self, robot: Robot) -> tuple[str, ...]:
        return self.PARAMS

    def set_params(self, robot: Robot, params: dict[str, float]) -> None:
        unknown = set(params) - set(self.PARAMS)
        if unknown:
            raise KeyError(f"unknown parameters {sorted(unknown)}")
        if "gain" in params:
            g = float(params["gain"])
            if not 0 < g <= 1:
                raise ValueError("gain must be in (0, 1]")
            robot.gain = g  # type: ignore[attr-defined]

    def rollout_joints(self, scene: Any, params: dict[str, float], commands: Any, q0: Any, dt: float) -> Any:
        import numpy as np

        robot = self.build(scene)
        self.set_params(robot, params)
        robot.connect()
        robot.q = np.asarray(q0, dtype=float).copy()
        out = []
        for c in np.asarray(commands, dtype=float):
            robot.act(c)
            out.append(robot.q.copy())
        return np.asarray(out).reshape(len(out), robot.equipment().dof)
