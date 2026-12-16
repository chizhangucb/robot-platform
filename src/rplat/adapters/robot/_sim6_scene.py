"""sim6's scene values, read from its pinned MJCF with MuJoCo (the twin package may not import the SDK itself).

``raw_scene_values()`` gives ``{key: {"value": .., "source": {"tag": .., "ref": ..}}}`` for ``rplat.twin.scene``.
Everything is read from the MJCF: geometry and camera poses are tagged ``asset`` (drawn by hand in that file). The
physics values (gravity, time step, masses, friction, joint damping, actuator gains) are the file's settings, set
by its author and never checked against a real arm, so they are tagged ``default``, whether they come from the
file's ``<default>`` block or from an explicit attribute.
"""
from __future__ import annotations

from collections.abc import Mapping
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


#: the scene values that place sim6's cameras: their own positions and fields of view, and the arm's link offsets
#: (the wrist camera rides on the hand)
CAMERA_LINKS = ("upper_arm", "forearm", "wrist", "hand")


def camera_poses(values: Mapping[str, Any]) -> dict[str, tuple[Any, Any, float]]:
    """Each sim6 camera's pose in the station frame as a scene places it: ``name -> (centre (3,), rotation (3, 3)
    with the camera's axes as columns, fovy degrees)``.

    The scene's ``cameras.<name>.pos_m`` and ``fovy_deg`` and ``geometry.link.<body>.offset_m`` are written into the
    pinned MJCF, the arm is put at HOME (where the anchor frames are taken), and MuJoCo poses the cameras: a fixed
    camera's orientation follows its ``look_at`` target, the wrist camera follows the hand. A missing value, a value
    of the wrong shape, or a camera the model does not have is refused (``ValueError``) by name."""
    import math

    import mujoco
    import numpy as np

    from rplat import assets
    from rplat.adapters.robot.sim6 import ASSET, CAMERAS, HOME, SO101_JOINTS

    def numbers(key: str, n: int) -> np.ndarray:
        if key not in values:
            raise ValueError(f"the scene has no {key}, so its cameras cannot be placed")
        raw = values[key]
        flat = raw if isinstance(raw, (list, tuple)) else [raw]
        if len(flat) != max(n, 1) or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in flat):
            raise ValueError(f"{key} must be {n or 'one'} number{'s' if n else ''}, got {raw!r:.60}")
        a = np.asarray(flat, dtype=float)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{key} must be finite")
        return a

    named = {k.split(".")[1] for k in values if isinstance(k, str) and k.startswith("cameras.")}
    unknown = sorted(named - set(CAMERAS))
    if unknown:
        raise ValueError(f"the scene names cameras {unknown} that sim6 does not have")
    m = mujoco.MjModel.from_xml_path(str(assets.asset_path(ASSET)))
    for body in CAMERA_LINKS:
        m.body_pos[m.body(body).id] = numbers(f"geometry.link.{body}.offset_m", 3)
    for cam in CAMERAS:
        cid = m.camera(cam).id
        m.cam_pos[cid] = numbers(f"cameras.{cam}.pos_m", 3)
        fovy = float(numbers(f"cameras.{cam}.fovy_deg", 0)[0])
        if not 0 < fovy < 180:
            raise ValueError(f"cameras.{cam}.fovy_deg must be between 0 and 180, got {fovy!r}")
        m.cam_fovy[cid] = fovy
    d = mujoco.MjData(m)
    for name, q in zip(SO101_JOINTS, HOME):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
    mujoco.mj_forward(m, d)
    out = {}
    for cam in CAMERAS:
        cid = m.camera(cam).id
        c, r = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy()
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(r)) and math.isfinite(float(m.cam_fovy[cid]))):
            raise ValueError(f"camera {cam}: the scene places it at a non-finite pose")
        out[cam] = (c, r, float(m.cam_fovy[cid]))
    return out
