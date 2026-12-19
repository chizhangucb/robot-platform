"""Simulated leader arm: a person's hand on a leader, as a timed joint path with a little tremor. For sim stations."""
from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Sequence
from typing import Any

import yaml

from rplat.adapters.teleop._path import JOINTS, Stamper, Trajectory
from rplat.slots import Teleop, TeleopReading, register

#: The keys of a leader path file (``read_path``), every one required.
PATH_KEYS = ("units", "joints", "speed", "waypoints")


def _real(x: object) -> bool:
    """A finite real number: an int or float (numpy's too), never a bool or a string, never NaN or infinite, never
    an int too large to be a float."""
    if not isinstance(x, numbers.Real) or isinstance(x, bool) or type(x).__name__ == "bool_":
        return False
    try:
        return math.isfinite(float(x))
    except (OverflowError, ValueError, TypeError):
        return False


def read_path(text: str) -> dict[str, Any]:
    """A leader path file (YAML or JSON) read into ``SimLeader`` arguments: ``waypoints``, ``speed`` and ``joints``.
    The file states all of them and its units, nothing else::

        units: rad              # the only unit taken; never assumed
        joints: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
        speed: 0.8              # rad/s along the path, max-norm, > 0
        waypoints:              # one or more poses, one value per joint, in ``joints`` order
          - [-0.58, 0.56, 0.76, 1.58, 0.0, 0.0]

    The joints are matched to the arm's by name when the device is used, so a path for another arm is refused then.
    Anything missing, unknown, blank or not a finite number is a ``ValueError`` that names it."""
    from rplat import yamlfile

    try:
        d = yamlfile.load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"not YAML: {' '.join(str(e).split())}") from None
    if not isinstance(d, dict):
        raise ValueError(f"must be a mapping with {list(PATH_KEYS)}, got {type(d).__name__}")
    keys = {str(k) for k in d}
    if keys - set(PATH_KEYS):
        raise ValueError(f"unknown keys {sorted(keys - set(PATH_KEYS))}; known: {list(PATH_KEYS)}")
    if set(PATH_KEYS) - keys:
        raise ValueError(f"missing {sorted(set(PATH_KEYS) - keys)}: a leader path states every one of "
                         f"{list(PATH_KEYS)}")
    if d["units"] != "rad":
        raise ValueError(f"units must be 'rad', got {d['units']!r}")
    joints = d["joints"]
    if not (isinstance(joints, list) and joints and all(isinstance(j, str) and j.strip() for j in joints)
            and len(set(joints)) == len(joints)):
        raise ValueError(f"joints must be a list naming each joint once, got {joints!r}")
    if not _real(d["speed"]) or d["speed"] <= 0:
        raise ValueError(f"speed must be a finite number > 0 (rad/s), got {d['speed']!r}")
    wps = d["waypoints"]
    if not (isinstance(wps, list) and wps):
        raise ValueError(f"waypoints must be a list of one or more poses, got {wps!r}")
    for i, w in enumerate(wps):
        if not (isinstance(w, list) and len(w) == len(joints) and all(_real(x) for x in w)):
            raise ValueError(f"waypoint {i} must be {len(joints)} finite numbers (rad), one per joint, got {w!r}")
    return {"waypoints": tuple(tuple(float(x) for x in w) for w in wps), "speed": float(d["speed"]),
            "joints": tuple(joints)}


@register("teleop", "sim_leader")
class SimLeader(Teleop):
    """A simulated leader arm for ``arm`` with ``joints`` (default the six SO-101 joints). Moves along ``waypoints``
    once a take begins, else holds its pose.

    Declares ``leader_sync``: with its torque on, ``sync_to`` puts it on a pose (a follower's) and the path starts
    again from there, as a real leader is brought to the follower before a person takes it. Only System 0 calls
    ``torque_leader`` and ``sync_to``. ``tremor`` is the standard deviation of the hand noise, radians, from
    ``seed``, so a take is the same every run.

    Declares ``engaged_signal``: every reading's ``engaged`` is ``engaged`` (True, the simulated person holds it,
    until a script lets go).
    """

    CAPABILITIES = frozenset({"leader_sync", "engaged_signal"})
    FAKE = True  # moves no hardware: a stand-in for a leader arm

    def __init__(self, arm: str = "follower", waypoints: Sequence[Sequence[float]] = (), speed: float = 0.8,
                 tremor: float = 0.002, seed: int = 0, clock_ns: Callable[[], int] | None = None,
                 joints: Sequence[str] = JOINTS):
        if not (_real(tremor) and tremor >= 0):
            raise ValueError(f"tremor must be finite and >= 0, got {tremor!r}")
        if not (_real(speed) and speed > 0):
            raise ValueError(f"speed must be finite and > 0, got {speed!r}")
        self.joints = tuple(str(j) for j in joints)
        if not self.joints or len(set(self.joints)) != len(self.joints) or not all(self.joints):
            raise ValueError(f"joints must name each joint once, got {list(joints)!r}")
        self.arm = arm
        wps = [tuple(w) for w in waypoints]
        if any(len(w) != len(self.joints) for w in wps):
            raise ValueError(f"every waypoint needs one value per joint {list(self.joints)}")
        if not all(_real(x) for w in wps for x in w):
            raise ValueError("every waypoint value must be a finite number (rad); a bool or a string is not")
        self.waypoints = tuple(tuple(float(x) for x in w) for w in wps)
        self.speed = float(speed)
        self.tremor = float(tremor)
        self.seed = seed
        self.connected = False
        self.torque = False
        self.engaged = True
        self._stamp = Stamper(clock_ns)
        self._pose = (0.0,) * len(self.joints)
        self._path: Trajectory | None = None
        self._t0 = 0
        self._rng = None

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                                            components=self.joints)])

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
        if len(vals) != len(self.joints) or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"begin takes {len(self.joints)} finite values")
        self._pose = vals
        self._path = Trajectory(vals, self.waypoints, self.speed) if self.waypoints else None
        self._t0 = self._stamp.now()

    def read(self) -> TeleopReading:
        self._need()
        t = self._stamp.now()
        base = self._path.at((t - self._t0) / 1e9) if self._path is not None else self._pose
        vals = tuple(v + self._rng.gauss(0.0, self.tremor) for v in base) if self.tremor else tuple(base)
        return TeleopReading(time_ns=t, values=vals, engaged=self.engaged)

    def torque_leader(self, on: bool) -> None:
        self._need()
        self.torque = bool(on)

    def sync_to(self, values: tuple[float, ...]) -> None:
        self._need()
        if not self.torque:
            raise RuntimeError("leader torque is off")
        self.begin(values)
