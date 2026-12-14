"""In-memory teleop device: a scripted leader arm that follows a slow sine, and syncs on request."""
from __future__ import annotations

import math

from rplat.slots import Teleop, TeleopReading, register

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@register("teleop", "fake")
class FakeTeleop(Teleop):
    """A scripted six-joint leader for the arm ``follower``. Tests only."""

    CAPABILITIES = frozenset({"leader_sync"})
    FAKE = True

    def __init__(self, arm: str = "follower"):
        self.arm = arm
        self.connected = False
        self._n = 0
        self._values = (0.0,) * len(JOINTS)
        self.torque = False

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[
            ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                       components=JOINTS[:5]),
            ActionPart(arm=self.arm, space="gripper", reference="absolute", units="normalized",
                       components=JOINTS[5:]),
        ])

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def read(self) -> TeleopReading:
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        self._n += 1
        drift = 0.01 * math.sin(self._n / 10)
        vals = tuple(v + drift for v in self._values[:5]) + (self._values[5],)
        self._values = vals
        return TeleopReading(time_ns=1_000_000_000 + self._n * 10_000_000, values=vals, engaged=True)

    def torque_leader(self, on: bool) -> None:
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        self.torque = bool(on)

    def sync_to(self, values: tuple[float, ...]) -> None:
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        if not self.torque:
            raise RuntimeError("leader torque is off")
        vals = tuple(float(v) for v in values)
        if len(vals) != len(JOINTS) or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"sync_to takes {len(JOINTS)} finite values")
        self._values = vals
        self._n = 0  # the sine starts again from the synced pose
