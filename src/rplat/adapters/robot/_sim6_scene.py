"""sim6's scene values, read from its pinned MJCF with MuJoCo (the twin package may not import the SDK itself).

``raw_scene_values()`` gives ``{key: {"value": .., "source": {"tag": .., "ref": ..}}}`` for ``rplat.twin.scene``.
Everything is read from the MJCF: geometry and camera poses are tagged ``asset`` (drawn by hand in that file). The
physics values (gravity, time step, masses, friction, joint damping, actuator gains) are the file's settings, set
by its author and never checked against a real arm, so they are tagged ``default``, whether they come from the
file's ``<default>`` block or from an explicit attribute.
"""
from __future__ import annotations

from typing import Any


def raw_scene_values() -> dict[str, Any]:
    import mujoco

    from rplat import assets
    from rplat.adapters.robot.sim6 import ASSET, SO101_JOINTS

    path = assets.asset_path(ASSET)
    ref = f"{ASSET}@{assets.sha256_of(path)[:12]}"
    m = mujoco.MjModel.from_xml_path(str(path))

    def v(value: Any, tag: str = "asset") -> dict[str, Any]:
        if hasattr(value, "tolist"):
            value = value.tolist()
        return {"value": tuple(round(float(x), 6) for x in value) if isinstance(value, list) else value,
                "source": {"tag": tag, "ref": ref}}

    raw: dict[str, Any] = {}
    for name in SO101_JOINTS:
        j = m.joint(name)
        raw[f"geometry.joint.{name}.range_rad"] = v(j.range)
    raw["geometry.table.half_extents_m"] = v(m.geom("table").size)
    raw["geometry.table.pos_m"] = v(m.geom("table").pos)
    raw["geometry.tray.pos_m"] = v(m.body("tray").pos)
    raw["geometry.tray.floor_half_extents_m"] = v(m.geom("tray_floor").size)
    raw["geometry.ball.radius_m"] = v(float(m.geom("ball_geom").size[0]))
    for body in ("upper_arm", "forearm", "wrist", "hand"):
        raw[f"geometry.link.{body}.offset_m"] = v(m.body(body).pos)
    for cam in ("overhead", "front", "wrist"):
        raw[f"cameras.{cam}.fovy_deg"] = v(float(m.camera(cam).fovy[0]))
        raw[f"cameras.{cam}.pos_m"] = v(m.camera(cam).pos)
    raw["physics.gravity_mps2"] = v(m.opt.gravity, "default")
    raw["physics.timestep_s"] = v(float(m.opt.timestep), "default")
    raw["physics.ball.mass_kg"] = v(float(m.body("ball").mass[0]), "default")
    raw["physics.ball.friction"] = v(m.geom("ball_geom").friction, "default")
    raw["physics.tray.friction"] = v(m.geom("tray_floor").friction, "default")
    raw["physics.jaw.friction"] = v(m.geom("jaw_fixed").friction, "default")
    for name in SO101_JOINTS:
        j = m.joint(name)
        raw[f"physics.joint.{name}.damping"] = v(float(m.dof_damping[j.dofadr[0]]), "default")
        raw[f"physics.joint.{name}.armature"] = v(float(m.dof_armature[j.dofadr[0]]), "default")
        raw[f"physics.joint.{name}.frictionloss"] = v(float(m.dof_frictionloss[j.dofadr[0]]), "default")
        a = m.actuator(name)
        raw[f"physics.actuator.{name}.kp"] = v(float(a.gainprm[0]), "default")
    return raw
