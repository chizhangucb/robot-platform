"""A station's safety profile: what goes into its snapshot, and the System 0 limits built back from it.

The profile is the station's safety settings resolved against its equipment, written out in full so the snapshot
hash changes when any limit does, and so what a session ran under can be read from its snapshot alone. A run builds
System 0's limits from the snapshot's profile, never from settings it read itself: what is recorded is what is
enforced. Layout (``StationSnapshot.safety_profile``, ADR 0010 left it to the station):

- ``joint_order``, ``lo``, ``hi``, ``max_step``, ``max_speed``, ``watchdog_s``, ``workspace``, ``max_force``,
  ``safe_pose``, ``safe_pose_tol``: the ``SafetyLimits`` fields, per joint where they are per joint.
- ``start_pose``, ``start_pose_tol``: where every episode starts (``rplat.station.startpose``), in ``joint_order``.

Settings a station config may give (``safety:`` in the station YAML): ``watchdog_s``, ``max_step``, ``max_speed``
(one number or one per joint), ``lo``, ``hi``, ``safe_pose``, ``safe_pose_tol``, ``start_pose``, ``start_pose_tol``.
They may narrow what the hardware states, never widen it (``SafetyLimits.check_within``).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from rplat.safety import SafetyLimits

LIMIT_KEYS = ("joint_order", "lo", "hi", "max_step", "max_speed", "watchdog_s", "workspace", "max_force",
              "safe_pose", "safe_pose_tol")
PROFILE_KEYS = frozenset(LIMIT_KEYS) | {"start_pose", "start_pose_tol"}
SETTING_KEYS = frozenset({"watchdog_s", "max_step", "max_speed", "lo", "hi", "safe_pose", "safe_pose_tol",
                          "start_pose", "start_pose_tol"})

#: a station with no settings of its own: a short watchdog, a small step, the hardware's speed
DEFAULTS: dict[str, Any] = {"watchdog_s": 0.5, "max_step": 0.1, "safe_pose_tol": 0.05, "start_pose_tol": 0.05}


class ProfileError(ValueError):
    """Safety settings or a stored safety profile that cannot make System 0 limits."""


def check_settings(settings: Mapping[str, Any] | None, where: str = "safety") -> dict[str, Any]:
    """The settings as a plain dict, unknown keys refused (a typo must not drop a limit)."""
    s = dict(settings or {})
    unknown = set(map(str, s)) - SETTING_KEYS
    if unknown:
        raise ProfileError(f"{where}: unknown keys {sorted(unknown)}; known: {sorted(SETTING_KEYS)}")
    return s


def _pose(v: Any, n: int, what: str) -> tuple[float, ...]:
    try:
        out = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise ProfileError(f"{what} is a list of {n} numbers") from None
    if len(out) != n or not all(math.isfinite(x) for x in out):
        raise ProfileError(f"{what} is a list of {n} finite numbers, got {list(v)}")
    return out


def _tol(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise ProfileError(f"{what} must be a number > 0, got {v!r}")
    return float(v)


def safety_profile(eq: Any, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The full profile for this equipment (``EquipmentProfile``) under these settings (``DEFAULTS`` fill gaps).
    The start pose defaults to the safe pose, then to the middle of each joint's range."""
    s = {**DEFAULTS, **check_settings(settings)}
    try:
        lim = SafetyLimits.from_equipment(
            eq, watchdog_s=s["watchdog_s"], max_step=s["max_step"], max_speed=s.get("max_speed"),
            lo=s.get("lo"), hi=s.get("hi"), safe_pose=s.get("safe_pose"), safe_pose_tol=s["safe_pose_tol"])
    except (TypeError, ValueError) as e:
        raise ProfileError(f"safety settings do not fit {eq.model or 'the robot'}: {e}") from None
    n = len(lim.joint_order)
    if s.get("start_pose") is not None:
        start = _pose(s["start_pose"], n, "start_pose")
    elif lim.safe_pose is not None:
        start = lim.safe_pose
    else:
        start = tuple((a + b) / 2 for a, b in zip(lim.lo, lim.hi))
    if not all(a <= q <= b for q, a, b in zip(start, lim.lo, lim.hi)):
        raise ProfileError("start_pose must be inside the joint limits")
    return {"joint_order": list(lim.joint_order), "lo": list(lim.lo), "hi": list(lim.hi),
            "max_step": list(lim.max_step), "max_speed": list(lim.max_speed), "watchdog_s": lim.watchdog_s,
            "workspace": None if lim.workspace is None else [list(lim.workspace[0]), list(lim.workspace[1])],
            "max_force": lim.max_force, "safe_pose": None if lim.safe_pose is None else list(lim.safe_pose),
            "safe_pose_tol": lim.safe_pose_tol, "start_pose": list(start),
            "start_pose_tol": _tol(s["start_pose_tol"], "start_pose_tol")}


def limits_from_profile(profile: Mapping[str, Any], eq: Any) -> SafetyLimits:
    """System 0 limits from a snapshot's profile, checked against the robot's equipment. An empty profile (a
    snapshot from before profiles were recorded) or one with missing or unknown keys is refused: nothing guesses
    a limit."""
    if not profile:
        raise ProfileError("the station snapshot has no safety profile: enroll the station again "
                           "(`rplat station enroll --replace`) so its limits are recorded")
    keys = set(profile)
    missing, unknown = sorted(PROFILE_KEYS - keys), sorted(keys - PROFILE_KEYS)
    if missing or unknown:
        raise ProfileError(f"safety profile: missing {missing}, unknown {unknown}")

    def tup(v: Any) -> tuple | None:
        return None if v is None else tuple(v)

    ws = profile["workspace"]
    try:
        lim = SafetyLimits(joint_order=tuple(profile["joint_order"]), lo=tuple(profile["lo"]), hi=tuple(profile["hi"]),
                           max_step=tuple(profile["max_step"]), max_speed=tuple(profile["max_speed"]),
                           watchdog_s=profile["watchdog_s"], workspace=None if ws is None else (tuple(ws[0]), tuple(ws[1])),
                           max_force=profile["max_force"], safe_pose=tup(profile["safe_pose"]),
                           safe_pose_tol=profile["safe_pose_tol"])
        lim.check_within(eq)
    except (TypeError, ValueError) as e:
        raise ProfileError(f"safety profile does not make limits for this robot: {e}") from None
    return lim


def start_pose_of(profile: Mapping[str, Any]) -> tuple[tuple[float, ...], float]:
    """(pose in ``joint_order``, tolerance) from a profile."""
    n = len(profile["joint_order"])
    return _pose(profile["start_pose"], n, "start_pose"), _tol(profile["start_pose_tol"], "start_pose_tol")
