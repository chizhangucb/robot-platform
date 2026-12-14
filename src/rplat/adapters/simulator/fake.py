"""In-memory simulator: a first-order joint model with one gain parameter."""
from __future__ import annotations

from typing import Any

from rplat.adapters.robot.fake import FakeArm, fake_equipment
from rplat.slots import Robot, Simulator, register


class SimArm(FakeArm):
    """The fake arm, with first-order joint lag: each command closes ``gain`` of the gap."""

    FAKE = True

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
        """Pure numpy on the simulator's own state: it builds no robot and writes to none."""
        import numpy as np

        if not isinstance(scene, dict) or scene.get("robot") != "fake6":
            raise ValueError("the fake simulator builds only {'robot': 'fake6'} scenes")
        unknown = set(params) - set(self.PARAMS)
        if unknown:
            raise KeyError(f"unknown parameters {sorted(unknown)}")
        gain = float(params.get("gain", scene.get("gain", 1.0)))
        if not 0 < gain <= 1:
            raise ValueError("gain must be in (0, 1]")
        q = np.asarray(q0, dtype=float).copy()
        cmds = np.asarray(commands, dtype=float)
        if cmds.ndim != 2 or cmds.shape[1] != q.shape[0]:
            raise ValueError(f"commands must be (steps, {q.shape[0]})")
        if not (np.all(np.isfinite(cmds)) and np.all(np.isfinite(q))):
            raise ValueError("commands and q0 must be finite")
        eq = fake_equipment()
        lo, hi = np.asarray(eq.lo), np.asarray(eq.hi)
        out = np.empty_like(cmds)
        for i, c in enumerate(cmds):
            q = np.clip(q + gain * (c - q), lo, hi)  # the joints stop at their limits
            out[i] = q
        return out
