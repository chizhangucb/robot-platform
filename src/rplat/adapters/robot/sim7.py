"""sim7: a 7 joint arm in the sim6 cell (ball into tray), the second simulated arm.

Why it exists. ``sim6`` alone cannot show that nothing assumes one arm: the joint count, joint names, action width
and assets could all be baked in and every test would still pass. ``sim7`` is the same task in the same cell (table,
ball, tray, three cameras) with a different arm: one more joint, ``forearm_roll``, a roll about the forearm's own axis
at the elbow, so its joint state and its action space are 7 wide where sim6's are 6. A station runs it by config
(``robot: sim7`` in the station config, see ``rplat/assets/stations/sim7.yaml``), with no code that names it.

What it shares with sim6. Everything about the cell and the physics loop (``Sim6Arm``: the sim watchdog, seeded
balls, the settle rule, ground truth for the judge, what a renderer reads). What it states itself: its model name,
its MJCF (``assets/sim7/sim7_cell.xml``, pinned in ``assets/sim7/pins.json``), its joints, its rest pose and its
scripted path. At ``forearm_roll = 0`` the arm has sim6's geometry, so sim6's scripted ball into tray path with the
roll held at 0 is this arm's scripted path too (the baseline, and the simulated leader arm's path).

It declares ``FAKE = True`` on this class (``FAKE`` is never inherited): it moves nothing real, and a config that
picks it needs ``allow_fakes``. Real or not, every command still goes through System 0.
"""
from __future__ import annotations

from typing import Any

from rplat.adapters.robot.sim6 import HOME, SCRIPTED_SPEED, SCRIPTED_WAYPOINTS, Sim6Arm
from rplat.slots import register

ASSET = "sim7_cell.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "forearm_roll", "wrist_flex", "wrist_roll", "gripper")
ROLL_AT = JOINTS.index("forearm_roll")


def with_roll(pose: tuple[float, ...], roll: float = 0.0) -> tuple[float, ...]:
    """A sim6 pose (6 values, ``SO101_JOINTS`` order) as a sim7 pose: ``roll`` inserted at ``forearm_roll``."""
    if len(pose) != len(JOINTS) - 1:
        raise ValueError(f"a sim6 pose has {len(JOINTS) - 1} values, got {len(pose)}")
    return (*pose[:ROLL_AT], float(roll), *pose[ROLL_AT:])


HOME7 = with_roll(HOME)
SCRIPTED_WAYPOINTS7 = tuple(with_roll(w) for w in SCRIPTED_WAYPOINTS)


@register("robot", "sim7")
class Sim7Arm(Sim6Arm):
    """A 7 joint arm in the sim6 ball into tray cell: sim6 plus a forearm roll. Sim only."""

    CAPABILITIES = frozenset({"reset_scene", "success_signal"})
    FAKE = True  # stated on the class itself: FAKE is never inherited
    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "simulated station sim7"

    MODEL = "sim7"
    ASSET_FILE = ASSET
    JOINTS = JOINTS
    HOME_POSE = HOME7
    SCRIPTED_PATH = SCRIPTED_WAYPOINTS7
    SCRIPTED_PATH_SPEED = SCRIPTED_SPEED

    @classmethod
    def asset_pins(cls) -> dict[str, str]:
        import json

        from rplat import assets

        return json.loads((assets.HERE / "sim7" / "pins.json").read_text(encoding="utf-8"))

    @classmethod
    def asset_bytes(cls, pins: dict[str, str], asset_root: Any = None) -> bytes:
        from rplat import assets

        root = assets.HERE / "sim7" if asset_root is None else asset_root
        return assets.checked_bytes(cls.ASSET_FILE, root, pinned=pins)
