"""Simulated leader arm: a person's hand on a leader, as a timed joint path with a little tremor. For sim stations."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from rplat.adapters.teleop._path import JOINTS, Stamper, Trajectory
from rplat.slots import Teleop, TeleopReading, register


@register("teleop", "sim_leader")
class SimLeader(Teleop):
    """A simulated six-joint leader arm for ``arm``. Moves along ``waypoints`` once a take begins, else holds its pose.

    Declares ``leader_sync``: with its torque on, ``sync_to`` puts it on a pose (a follower's) and the path starts
    again from there, as a real leader is brought to the follower before a person takes it. Only System 0 calls
    ``torque_leader`` and ``sync_to``. ``tremor`` is the standard deviation of the hand noise, radians, from
    ``seed``, so a take is the same every run.
    """

    CAPABILITIES = frozenset({"leader_sync"})
    FAKE = True  # moves no hardware: a stand-in for a leader arm

    def __init__(self, arm: str = "follower", waypoints: Sequence[Sequence[float]] = (), speed: float = 0.8,
                 tremor: float = 0.002, seed: int = 0, clock_ns: Callable[[], int] | None = None):
        if not (isinstance(tremor, (int, float)) and math.isfinite(tremor) and tremor >= 0):
            raise ValueError(f"tremor must be finite and >= 0, got {tremor!r}")
        self.arm = arm
        self.waypoints = tuple(tuple(float(x) for x in w) for w in waypoints)
        self.speed = speed
        self.tremor = float(tremor)
        self.seed = seed
        self.connected = False
        self.torque = False
        self._stamp = Stamper(clock_ns)
        self._pose = (0.0,) * len(JOINTS)
        self._path: Trajectory | None = None
        self._t0 = 0
        self._rng = None

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                                            components=JOINTS)])

    def connect(self) -> None:
        import random

        self._rng = random.Random(self.seed)
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def _need(self) -> None:
        if not self.connected:
            raise RuntimeError("teleop device is not connected")

    def begin(self, pose: Sequence[float]) -> None:
        """A take starts from ``pose`` (the follower's): the path runs from here. Not a motor write."""
        self._need()
        vals = tuple(float(v) for v in pose)
        if len(vals) != len(JOINTS) or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"begin takes {len(JOINTS)} finite values")
        self._pose = vals
        self._path = Trajectory(vals, self.waypoints, self.speed) if self.waypoints else None
        self._t0 = self._stamp.now()

    def read(self) -> TeleopReading:
        self._need()
        t = self._stamp.now()
        base = self._path.at((t - self._t0) / 1e9) if self._path is not None else self._pose
        vals = tuple(v + self._rng.gauss(0.0, self.tremor) for v in base) if self.tremor else tuple(base)
        return TeleopReading(time_ns=t, values=vals, engaged=True)

    def torque_leader(self, on: bool) -> None:
        self._need()
        self.torque = bool(on)

    def sync_to(self, values: tuple[float, ...]) -> None:
        self._need()
        if not self.torque:
            raise RuntimeError("leader torque is off")
        self.begin(values)
