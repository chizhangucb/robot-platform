"""Safety limits: what System 0 lets through. Frozen, checked when built, narrower than the hardware only."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from rplat.slots import EquipmentProfile

#: a watchdog slower than this is no watchdog: an arm could run blind for longer than a person can react
MAX_WATCHDOG_S = 2.0


def _finite(xs: Sequence[float], what: str, positive: bool = False) -> tuple[float, ...]:
    out = tuple(float(x) for x in xs)
    for x in out:
        if not math.isfinite(x) or (positive and x <= 0):
            raise ValueError(f"{what} must be finite{' and > 0' if positive else ''}, got {x}")
    return out


def _per_joint(v: float | Sequence[float], n: int, what: str) -> tuple[float, ...]:
    vals = (v,) * n if isinstance(v, (int, float)) else tuple(v)
    if len(vals) != n:
        raise ValueError(f"{what}: {len(vals)} values for {n} joints")
    return _finite(vals, what, positive=True)


@dataclass(frozen=True)
class SafetyLimits:
    """Per-joint limits, in ``EquipmentProfile.joint_order``. ``watchdog_s`` is mandatory: there is no default.

    - ``lo``, ``hi``: joint limits, in the joint's units.
    - ``max_step``: how far one command may move a joint from the last applied command.
    - ``max_speed``: units per second, checked against the real time between commands.
    - ``workspace``: optional ``((x, y, z) lo, (x, y, z) hi)`` box in meters, checked through forward kinematics.
    - ``max_force``: optional, newtons, the largest force magnitude (either sign), checked through a force reading
      before every write.
    - ``safe_pose``: where torque may be turned off, within ``safe_pose_tol`` on every joint. None: never.
    """

    joint_order: tuple[str, ...]
    lo: tuple[float, ...]
    hi: tuple[float, ...]
    max_step: tuple[float, ...]
    max_speed: tuple[float, ...]
    watchdog_s: float
    workspace: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    max_force: float | None = None
    safe_pose: tuple[float, ...] | None = None
    safe_pose_tol: float = 0.05

    def __post_init__(self) -> None:
        n = len(self.joint_order)
        if n == 0 or len(set(self.joint_order)) != n:
            raise ValueError("joint_order must name each joint once")
        if self.watchdog_s is None:
            raise ValueError("the watchdog is mandatory: watchdog_s must be set")
        if not (isinstance(self.watchdog_s, (int, float)) and math.isfinite(self.watchdog_s)
                and 0 < self.watchdog_s <= MAX_WATCHDOG_S):
            raise ValueError(f"the watchdog is mandatory: watchdog_s must be in (0, {MAX_WATCHDOG_S}] s, "
                             f"got {self.watchdog_s!r}")
        for name in ("lo", "hi", "max_step", "max_speed"):
            v = getattr(self, name)
            if len(v) != n:
                raise ValueError(f"{name}: {len(v)} values for {n} joints")
            _finite(v, name, positive=name in ("max_step", "max_speed"))
        for j, lo, hi in zip(self.joint_order, self.lo, self.hi):
            if not lo < hi:
                raise ValueError(f"joint {j!r}: lo {lo} must be below hi {hi}")
        if self.workspace is not None:
            wlo, whi = self.workspace
            if len(wlo) != 3 or len(whi) != 3:
                raise ValueError("workspace is ((x, y, z), (x, y, z)) in meters")
            _finite((*wlo, *whi), "workspace")
            if not all(a < b for a, b in zip(wlo, whi)):
                raise ValueError("workspace lo must be below hi on every axis")
        if self.max_force is not None:
            _finite((self.max_force,), "max_force", positive=True)
        _finite((self.safe_pose_tol,), "safe_pose_tol", positive=True)
        if self.safe_pose is not None:
            if len(self.safe_pose) != n:
                raise ValueError(f"safe_pose: {len(self.safe_pose)} values for {n} joints")
            _finite(self.safe_pose, "safe_pose")
            if not all(lo <= q <= hi for q, lo, hi in zip(self.safe_pose, self.lo, self.hi)):
                raise ValueError("safe_pose must be inside the joint limits")

    @classmethod
    def from_equipment(cls, eq: "EquipmentProfile", *, watchdog_s: float, max_step: float | Sequence[float] = 0.15,
                       max_speed: float | Sequence[float] | None = None, default_speed: float = 3.0,
                       lo: Sequence[float] | None = None, hi: Sequence[float] | None = None,
                       workspace=None, max_force: float | None = None, safe_pose: Sequence[float] | None = None,
                       safe_pose_tol: float = 0.05) -> "SafetyLimits":
        """Limits for a robot's equipment profile. Given ``lo``, ``hi`` or ``max_speed`` may narrow what the
        hardware states, never widen it. ``max_speed`` defaults to each joint's stated max velocity, else
        ``default_speed``."""
        n = eq.dof
        joints = [j for a in eq.arms for j in a.joints]
        lo_ = _finite(eq.lo if lo is None else lo, "lo")
        hi_ = _finite(eq.hi if hi is None else hi, "hi")
        if len(lo_) != n or len(hi_) != n:
            raise ValueError(f"lo and hi need {n} values")
        if max_speed is None:
            speed = tuple(j.max_velocity if j.max_velocity is not None else default_speed for j in joints)
        else:
            speed = _per_joint(max_speed, n, "max_speed")
        limits = cls(joint_order=tuple(eq.joint_order), lo=lo_, hi=hi_, max_step=_per_joint(max_step, n, "max_step"),
                     max_speed=_finite(speed, "max_speed", positive=True), watchdog_s=watchdog_s,
                     workspace=None if workspace is None else (tuple(workspace[0]), tuple(workspace[1])),
                     max_force=max_force, safe_pose=None if safe_pose is None else tuple(safe_pose),
                     safe_pose_tol=safe_pose_tol)
        limits.check_within(eq)
        return limits

    def check_within(self, eq: "EquipmentProfile") -> None:
        """Refuse limits that do not fit this equipment, or that are wider than the hardware states."""
        if tuple(eq.joint_order) != self.joint_order:
            raise ValueError(f"limits are for joints {list(self.joint_order)}, the robot has {eq.joint_order}")
        joints = [j for a in eq.arms for j in a.joints]
        for j, lo, hi, speed in zip(joints, self.lo, self.hi, self.max_speed):
            if lo < j.lo or hi > j.hi:
                raise ValueError(f"joint {j.name!r}: limits [{lo}, {hi}] are wider than the hardware's "
                                 f"[{j.lo}, {j.hi}]")
            if j.max_velocity is not None and speed > j.max_velocity:
                raise ValueError(f"joint {j.name!r}: max_speed {speed} is above the hardware's {j.max_velocity}")
