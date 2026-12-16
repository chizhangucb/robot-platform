"""Sim data source: scripted episodes on sim6, driven only through System 0.

Each episode resets the cell to a seed and runs the scripted ball-into-tray policy for a fixed number of
control steps. A ``shift_joint`` adds a constant to that joint's commanded target before System 0 sees it, so a
shifted action distribution can be refused before the episodes are used. The applied action System 0 wrote is
kept on the frame as ``<role>/applied`` next to ``<role>/joint_states``.

This moves a fake arm only. A robot that is not a fake is refused before ``start``. System 0 is armed the control
loop's way (``rplat.stop_signals.armed``): one episode at a time, under the stop handler, never across a ``yield``,
and off the main thread only while a main thread scope has the stop path in place.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from rplat.slots import DataSource, SourceEpisode, SourceFrame, register

ROLE = "follower"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HZ = 50.0
# the scripted path fits in about 500 ticks at 50 Hz (sim6.SCRIPTED_SPEED). 700 leaves time for the ball to
# settle, so task_success can come back true. GEN_STEPS is a short prefix of the same policy, for fast tests.
GEN_STEPS = 40
FULL_STEPS = 700
#: a full episode, in seconds of control: the scripted path and the time the ball needs to settle. ``twin generate``
#: runs this long by default, at whatever rate it stamps (``full_steps``)
FULL_S = FULL_STEPS / HZ
START_NS = 1_000_000_000_000
# mean and std of commanded actions, radians. A 0.1 rad shift fails the mean; the same policy stays inside.
MEAN_TOL_RAD = 0.05
STD_TOL_RAD = 0.05


# The rights every generated episode carries. One source: the generator's episodes and the session file both use
# these.
GEN_LICENSE = "internal"
GEN_OWNER = "rplat"
GEN_CONSENT = "sim-generated"


class SimGenError(ValueError):
    """A generator setting or a rollout that cannot be used."""


def full_steps(hz: float) -> int:
    """Control steps of a full episode (``FULL_S``) at ``hz``."""
    return max(1, round(FULL_S * _hz(hz)))


def _whole(v: object, what: str, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise SimGenError(f"{what} must be a whole number >= {lo}, got {v!r}")
    return v


def _hz(v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise SimGenError(f"hz must be a finite number > 0, got {v!r}")
    period = round(1e9 / float(v))
    if period < 1:
        raise SimGenError(f"hz {v} is too high: the control period would be under 1 ns")
    return float(v)


def _shift(joint: str | None, rad: object) -> tuple[int | None, float]:
    if isinstance(rad, bool) or not isinstance(rad, (int, float)) or not math.isfinite(float(rad)):
        raise SimGenError(f"shift_rad must be a finite number, got {rad!r}")
    rad_f = float(rad)
    if joint is None or joint == "":
        if rad_f != 0.0:
            raise SimGenError("a non-zero shift_rad needs shift_joint")
        return None, 0.0
    if not isinstance(joint, str):
        raise SimGenError(f"shift_joint must be a joint name, got {joint!r}")
    bare = joint.split("/")[-1]
    full = f"{ROLE}/{bare}"
    if joint not in (bare, full) or bare not in JOINTS:
        raise SimGenError(f"unknown joint {joint!r}; joints: {', '.join(JOINTS)}")
    return JOINTS.index(bare), rad_f


def _digest(v: object, what: str) -> str:
    if not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
        raise SimGenError(f"{what} must be a sha256 hex digest, got {v!r}")
    return v


class NsClock:
    """A clock System 0 and sim6 share. It moves only when the rollout says so."""

    def __init__(self, ns: int) -> None:
        self.ns = ns

    def __call__(self) -> int:
        return self.ns

    def advance(self, dt_ns: int) -> int:
        if not isinstance(dt_ns, int) or isinstance(dt_ns, bool) or dt_ns < 1:
            raise SimGenError(f"a time step is a whole number of ns >= 1, got {dt_ns!r}")
        self.ns += dt_ns
        return self.ns


@dataclass(frozen=True)
class RolledFrame:
    time_ns: int
    state: tuple[float, ...]
    commanded: tuple[float, ...]
    applied: tuple[float, ...]
    velocity: tuple[float, ...] = ()  # the arm's joint velocities (rad/s), read from the model with the state


@dataclass(frozen=True)
class Rolled:
    seed: int
    frames: tuple[RolledFrame, ...]
    success: bool
    ball: tuple[float, float, float]
    # what the episode really started from, read back after the reset: seed, ball [x, y, z, qw, qx, qy, qz],
    # tray [x, y, z] and the arm. A reproduction starts from this, never from a seed drawn again.
    start: dict = field(default_factory=dict)
    scene_digest: str = ""  # the scene that ran: the one loaded and read back, with the start's tray written in
    loaded_scene_digest: str = ""  # the scene loaded and read back, before the start moved anything in it
    # the facts the outcome was read from at the end, in one read (``rplat.station.collect.judge_sim6``)
    end: dict = field(default_factory=dict)


#: how every generated episode's provenance starts (``provenance``): a stated marker that the episode was generated
GENERATED_PROVENANCE = "sim:twin:"


def provenance(twin_id: str, scene_digest: str, settings_digest: str) -> str:
    """The rights provenance of a generated episode: sim, the twin, the scene and the generator settings."""
    if not isinstance(twin_id, str) or not twin_id.strip():
        raise SimGenError(f"twin_id must be a non-blank id, got {twin_id!r}")
    return f"{GENERATED_PROVENANCE}{twin_id.strip()}:scene:{_digest(scene_digest, 'scene_digest')}:generator:{_digest(settings_digest, 'settings_digest')}"


# Cameras and visual values do not move the arm or the ball. Every other scene value is written and read
# back, or the scene is refused by name. A physics key with no place in the model is refused, never skipped.
# Provenance may name the scene only after that succeeds.
_ROLLOUT_SKIP = ("cameras", "visual")
# Friction the push-trial key list does not name, but which still changes how the ball rolls.
_EXTRA_FRICTION_GEOM = {"physics.table.friction": "table"}
SCENE_ATOL = 1e-6
# The integrator step stays this close to physics.timestep_s while a control gap is matched exactly.
TIMESTEP_FIT_ATOL_S = 2e-4
IC_READBACK_ATOL = 1e-5


def _scene_map(scene: Any):
    values = getattr(scene, "values", None)
    if not isinstance(values, dict) and not hasattr(values, "keys"):
        raise SimGenError("a twin scene is required, so the rollout runs that scene's physics and geometry")
    return values


def _scene_value(values: Any, key: str) -> Any:
    item = values[key]
    return item.value if hasattr(item, "value") else item


def _fit_step(hold_s: float, scene_dt: float, *, finer_ok: bool = False) -> tuple[int, float]:
    """``hold_s`` of sim time as whole steps near ``scene_dt``. The gap is exact; the step stays within
    ``TIMESTEP_FIT_ATOL_S`` of the scene, or the scene is refused.

    ``finer_ok`` (a recorded gap being replayed): a gap that whole scene steps do not fit, such as a late tick and
    the catch-up tick after it, runs as the fewest equal steps no longer than the scene's. The integrator then steps
    finer than the scene for that gap, never coarser."""
    if not (math.isfinite(hold_s) and hold_s > 0 and math.isfinite(scene_dt) and scene_dt > 0):
        raise SimGenError(f"physics.timestep_s {scene_dt} s cannot be applied across {hold_s} s")
    n = max(1, int(round(hold_s / scene_dt)))
    dt = hold_s / n
    if abs(dt - scene_dt) <= TIMESTEP_FIT_ATOL_S:
        return n, dt
    if finer_ok:
        n = max(1, math.ceil(hold_s / scene_dt - 1e-9))
        return n, hold_s / n
    raise SimGenError(f"physics.timestep_s {scene_dt} s cannot be applied across {hold_s:.6f} s "
                      f"(nearest step {dt:.6f} s, limit {TIMESTEP_FIT_ATOL_S} s)")


def _set_hold(robot: Any, hold_ns: int) -> None:
    """Hold the next command for ``hold_ns`` of sim time: a recorded gap, which may be any length (``finer_ok``)."""
    n, dt = _fit_step(hold_ns / 1e9, float(robot._scene_dt), finer_ok=True)
    robot.model.opt.timestep = dt
    robot._substeps = n


def _holds_from_times(times: Sequence[int]) -> list[int]:
    """How long each commanded action is held, in ns. The last action repeats the previous gap: the recording
    does not say how long it was held after the last sample."""
    if len(times) < 2:
        raise SimGenError("there is no gap between commanded actions, so the replay timing is unknown")
    deltas = [int(times[i] - times[i - 1]) for i in range(1, len(times))]
    if any(d < 1 for d in deltas):
        raise SimGenError("commanded action times are not increasing")
    return [*deltas, deltas[-1]]


def _listed(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]
    return float(value)


def _close_enough(key: str, got: Any, want: Any, atol: float) -> None:
    import numpy as np

    g = np.atleast_1d(np.asarray(got, dtype=float))
    w = np.atleast_1d(np.asarray(want if isinstance(want, (list, tuple)) else [want], dtype=float))
    if g.shape != w.shape or not np.allclose(g, w, rtol=0.0, atol=atol):
        raise SimGenError(f"{key} read back {_listed(got)}, not {_listed(want)} (limit {atol})")


def _write_geometry(model: Any, key: str, value: Any) -> None:
    """Write one geometry value into the model the rollout runs, or refuse it by name."""
    import numpy as np

    from rplat.adapters.robot._sim6_trials import SceneNotHonoured, _numbers

    try:
        if key == "geometry.ball.radius_m":
            gid = model.geom("ball_geom").id
            radius = float(_numbers(key, value, 0)[0])
            model.geom_size[gid, 0] = radius
            model.geom_rbound[gid] = radius
        elif key == "geometry.table.half_extents_m":
            gid = model.geom("table").id
            model.geom_size[gid] = _numbers(key, value, 3)
            model.geom_rbound[gid] = float(np.linalg.norm(model.geom_size[gid]))
        elif key == "geometry.table.pos_m":
            model.geom_pos[model.geom("table").id] = _numbers(key, value, 3)
        elif key == "geometry.tray.pos_m":
            model.body_pos[model.body("tray").id] = _numbers(key, value, 3)
        elif key == "geometry.tray.floor_half_extents_m":
            gid = model.geom("tray_floor").id
            model.geom_size[gid] = _numbers(key, value, 3)
            model.geom_rbound[gid] = float(np.linalg.norm(model.geom_size[gid]))
        elif key.startswith("geometry.joint.") and key.endswith(".range_rad"):
            name = key.split(".")[2]
            lo, hi = (float(x) for x in _numbers(key, value, 2))
            model.jnt_range[model.joint(name).id] = (lo, hi)
            model.actuator_ctrlrange[model.actuator(name).id] = (lo, hi)
        elif key.startswith("geometry.link.") and key.endswith(".offset_m"):
            body = key.split(".")[2]
            model.body_pos[model.body(body).id] = _numbers(key, value, 3)
        else:
            raise SimGenError(f"{key}: the rollout has no place for this geometry value")
    except SceneNotHonoured as e:
        raise SimGenError(str(e)) from None
    except KeyError as e:
        raise SimGenError(f"{key}: the rollout has no place for this geometry value ({e})") from None


def _read_geometry(model: Any, key: str) -> Any:
    if key == "geometry.ball.radius_m":
        return float(model.geom_size[model.geom("ball_geom").id, 0])
    if key == "geometry.table.half_extents_m":
        return [float(x) for x in model.geom_size[model.geom("table").id]]
    if key == "geometry.table.pos_m":
        return [float(x) for x in model.geom_pos[model.geom("table").id]]
    if key == "geometry.tray.pos_m":
        return [float(x) for x in model.body_pos[model.body("tray").id]]
    if key == "geometry.tray.floor_half_extents_m":
        return [float(x) for x in model.geom_size[model.geom("tray_floor").id]]
    if key.startswith("geometry.joint.") and key.endswith(".range_rad"):
        name = key.split(".")[2]
        return [float(x) for x in model.jnt_range[model.joint(name).id]]
    if key.startswith("geometry.link.") and key.endswith(".offset_m"):
        body = key.split(".")[2]
        return [float(x) for x in model.body_pos[model.body(body).id]]
    raise SimGenError(f"{key}: the rollout has no place for this geometry value")


def _refresh_arm(robot: Any) -> None:
    """Joint limits and the tray's home pose follow the model that was just written."""
    from rplat.adapters.robot.sim6 import MAX_JOINT_RATE, SO101_JOINTS
    from rplat.slots import ArmProfile, EquipmentProfile, JointSpec

    model = robot.model
    robot._lo = robot._np.array([float(model.jnt_range[i][0]) for i in robot._jid])
    robot._hi = robot._np.array([float(model.jnt_range[i][1]) for i in robot._jid])
    specs = tuple(JointSpec(name, float(lo), float(hi), max_velocity=MAX_JOINT_RATE)
                  for name, lo, hi in zip(SO101_JOINTS, robot._lo, robot._hi))
    robot._eq = EquipmentProfile(arms=(ArmProfile(
        role=robot.role, joints=specs, command_spaces=("joint_position",), rate_hz=robot.control_hz,
        serial=f"sim6-{robot.role}", model="sim6"),), model="sim6")
    robot._tray_home = model.body_pos[robot._tray_body].copy()


def _honour_scene(robot: Any, scene: Any) -> None:
    """Write every scene value that changes the rollout, then read it back.

    Physics and geometry are applied. A value with no place in the model, or one that does not read back within
    its tolerance, is refused by name. Cameras and visual values are not part of the rollout. The control gap is
    matched exactly, and the integrator step stays within ``TIMESTEP_FIT_ATOL_S`` of ``physics.timestep_s``.
    """
    import mujoco

    from rplat.adapters.robot._sim6_trials import SceneNotHonoured, _read, _write, physics_keys

    values = _scene_map(scene)
    model = robot.model
    written: dict[str, Any] = {}
    known_physics = set(physics_keys())
    for key in values:
        section = key.split(".", 1)[0] if isinstance(key, str) else ""
        if section in _ROLLOUT_SKIP:
            continue
        if section == "geometry":
            continue
        if section != "physics":
            raise SimGenError(f"scene key {key}: the rollout does not know this value, so it cannot run the scene")
        if key not in known_physics and key not in _EXTRA_FRICTION_GEOM:
            raise SimGenError(f"{key}: the rollout has no place for this physics value")
    for key in physics_keys():
        if key not in values:
            raise SimGenError(f"the scene has no {key}, so the twin's physics cannot be run")
        written[key] = _scene_value(values, key)
        if key == "physics.timestep_s":
            continue
        try:
            _write(model, key, written[key])
        except SceneNotHonoured as e:
            raise SimGenError(str(e)) from None
    for key in values:
        if isinstance(key, str) and key in _EXTRA_FRICTION_GEOM:
            want = _scene_value(values, key)
            _write_friction_geom(model, key, want)
            written[key] = want
        elif isinstance(key, str) and key.startswith("geometry."):
            want = _scene_value(values, key)
            _write_geometry(model, key, want)
            written[key] = want
    mujoco.mj_setConst(model, robot.data)
    scene_dt = float(written["physics.timestep_s"])
    robot._scene_dt = scene_dt
    n, dt = _fit_step(1.0 / robot.control_hz, scene_dt)
    model.opt.timestep = dt
    robot._substeps = n
    got = _read(model)
    for key, want in written.items():
        atol = TIMESTEP_FIT_ATOL_S if key == "physics.timestep_s" else SCENE_ATOL
        if key in _EXTRA_FRICTION_GEOM:
            geom = _EXTRA_FRICTION_GEOM[key]
            have = [float(x) for x in model.geom_friction[model.geom(geom).id]]
        elif key.startswith("physics."):
            have = got[key]
        else:
            have = _read_geometry(model, key)
        _close_enough(key, have, want, atol)
    _refresh_arm(robot)


def _write_friction_geom(model: Any, key: str, value: Any) -> None:
    """Write ``key`` onto the geom ``_EXTRA_FRICTION_GEOM`` names, or refuse the key."""
    from rplat.adapters.robot._sim6_trials import SceneNotHonoured, _numbers

    geom = _EXTRA_FRICTION_GEOM.get(key)
    if geom is None:
        raise SimGenError(f"{key}: the rollout has no place for this physics value")
    try:
        model.geom_friction[model.geom(geom).id] = _numbers(key, value, 3)
    except SceneNotHonoured as e:
        raise SimGenError(str(e)) from None
    except KeyError as e:
        raise SimGenError(f"{key}: the rollout has no place for this physics value ({e})") from None


def _read_back_ic(robot: Any, ic: dict) -> None:
    """Every physical initial-condition value must match the sim after the reset, or the reset is refused."""
    atol = IC_READBACK_ATOL
    problems = []
    arm_start = ic.get("arm_start") or {}
    arm = None
    if hasattr(arm_start, "items"):
        arm = dict(arm_start).get(robot.role)
    if arm is not None:
        got = [float(x) for x in robot.data.qpos[robot._qadr]]
        want = [float(x) for x in arm]
        if len(got) != len(want) or any(abs(a - b) > atol for a, b in zip(got, want)):
            problems.append(f"arm_start[{robot.role}] read back {got}, not {want}")
    objects = dict(ic.get("objects") or {})
    truth = robot.truth()
    radius = float(robot.model.geom("ball_geom").size[0])
    if "ball" in objects:
        raw = [float(v) for v in objects["ball"]]
        want = raw + [radius] if len(raw) == 2 else raw[:3]
        got = truth["ball_pos"]
        if any(abs(a - b) > atol for a, b in zip(got, want)):
            problems.append(f"ball read back {got}, not {want}")
        if len(raw) == 7:
            quat = [float(x) for x in robot.data.qpos[robot._ball_adr + 3:robot._ball_adr + 7]]
            if any(abs(a - b) > atol for a, b in zip(quat, raw[3:7])):
                problems.append(f"ball quaternion read back {quat}, not {raw[3:7]}")
    elif ic.get("seed") is not None:
        sx, sy = robot._seeded_ball(ic["seed"])
        got = truth["ball_pos"]
        want = [sx, sy, radius]
        if any(abs(a - b) > atol for a, b in zip(got, want)):
            problems.append(f"seed {ic['seed']} ball read back {got}, not {want}")
    if "tray" in objects:
        want = [float(v) for v in objects["tray"]]
        got = truth["tray_pos"]
        if any(abs(float(got[i]) - want[i]) > atol for i in range(len(want))):
            shown = [float(got[i]) for i in range(len(want))]
            problems.append(f"tray read back {shown}, not {want}")
    if problems:
        raise SimGenError("initial condition was not applied: " + "; ".join(problems))


def asset_scene() -> Any:
    """The scene of the pinned sim6 asset: what runs when no twin scene is given."""
    from rplat.twin.scene import scene_from_sim6

    return scene_from_sim6()


def _system0(robot: Any, clock: NsClock) -> Any:
    """System 0 for a connected sim6, not armed: the caller arms it per episode (``_armed``). Every device on this
    rig is a fake (the arm alone), so it gets the arm's stated joint limit slack, as a station of fakes does."""
    from rplat.safety.system0 import System0, grant_sim_slack
    from rplat.station.limits import limits_from_profile, safety_profile

    limits = limits_from_profile(safety_profile(robot.equipment()), robot.equipment())
    s0 = System0(robot, limits, clock_ns=clock)
    grant_sim_slack(s0, ())
    return s0


def _armed(s0: Any) -> Any:
    """Arm ``s0`` for one block under the stop handler (``rplat.stop_signals.armed``)."""
    from rplat import stop_signals

    return stop_signals.armed(s0, what="a sim rollout")


def _open(hz: float, clock: NsClock, scene: Any = None):
    """A connected sim6 and its System 0, not armed (``_armed``). The caller disconnects.

    The model runs ``scene`` (the pinned asset's own scene when it is None): every value is written and read back
    before anything moves (``_honour_scene``). ``robot.ran_scene_digest`` is that scene's digest, set after the read
    back, so a provenance built from it names what ran, never what a caller said.
    """
    from rplat.adapters.robot.sim6 import Sim6Arm
    from rplat.slots import is_fake

    ran = asset_scene() if scene is None else scene
    _scene_digest(ran)
    robot = Sim6Arm(role=ROLE, control_hz=hz, clock=lambda: clock.ns / 1e9)
    _honour_scene(robot, ran)  # every value written and read back, or refused by name
    robot.ran_scene_digest = _scene_digest(ran)  # the scene whose every value was just read back from the model
    robot.ran_scene = ran
    if not is_fake(type(robot)):
        raise SimGenError("sim6 is not a fake: refusing to move it")
    robot.connect()
    try:
        return robot, _system0(robot, clock)
    except BaseException:
        robot.disconnect()
        raise


def _scene_digest(scene: Any) -> str:
    """The digest of a twin ``Scene``, computed here from its values. Anything that is not a ``Scene`` is refused:
    a digest it reports about itself is never taken."""
    from rplat.twin.scene import Scene

    if not isinstance(scene, Scene):
        raise SimGenError(f"a twin scene is required, so the rollout runs that scene's physics and geometry; got "
                          f"{type(scene).__name__}")
    return _digest(Scene.digest(scene), "the scene digest")


def start_of(robot: Any, seed: Any = None) -> dict:
    """The start the model holds now, read back from it: the ball's pose, the tray's position and the arm."""
    truth = robot.truth()
    adr = robot._ball_adr
    ball = [float(x) for x in robot.data.qpos[adr:adr + 7]]
    out: dict = {"objects": {"ball": ball, "tray": [float(x) for x in truth["tray_pos"]]},
                 "arm_start": {robot.role: [float(x) for x in robot.data.qpos[robot._qadr]]}}
    if isinstance(seed, int) and not isinstance(seed, bool):
        out["seed"] = seed
    for part in (ball, out["objects"]["tray"], out["arm_start"][robot.role]):
        if not all(math.isfinite(x) for x in part):
            raise SimGenError(f"the start read back from the model is not finite: {out}")
    return out


#: how far one body may sit inside another at the start before the start is not physical (m)
PENETRATION_TOL = 0.001
TRAY_KEY = "geometry.tray.pos_m"


def physical_start(robot: Any) -> None:
    """The start the model holds is one the loaded scene can hold: no body sits inside another (a recorded ball
    pose for a smaller ball puts a larger one inside the table). Refused by name, before anything moves."""
    m, d, mj = robot.model, robot.data, robot._mj
    worst = []
    for i in range(int(d.ncon)):
        c = d.contact[i]
        if float(c.dist) < -PENETRATION_TOL:
            a = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom1)
            b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom2)
            worst.append(f"{a} is {-float(c.dist) * 1000:.1f} mm inside {b}")
    if worst:
        raise SimGenError("the start is not physically valid for the loaded scene: " + "; ".join(worst))


def scene_with_start(robot: Any, start: dict, ref: str) -> Any:
    """The scene that ran: the loaded scene, with the tray where the start put it when that is not the scene's
    own tray (an episode's recorded tray replaces the twin's). ``ref`` names where the start came from."""
    scene = robot.ran_scene
    tray = [float(x) for x in dict(start.get("objects") or {}).get("tray", ())]
    have = scene.values.get(TRAY_KEY)
    own = [float(x) for x in have.value] if have is not None else []
    if len(tray) == 3 and (len(own) != 3 or any(abs(a - b) > IC_READBACK_ATOL for a, b in zip(tray, own))):
        if not isinstance(ref, str) or not ref.strip():
            raise SimGenError("the start moves the tray and names no source for it")
        scene = scene.with_value(TRAY_KEY, tray, "capture", ref.strip())
    return scene


def _joint_velocity(robot: Any) -> tuple[float, ...]:
    """The arm's joint velocities as the model has them, one per joint, in joint order."""
    dof = robot.model.jnt_dofadr[robot._jid]
    return _finite(robot.data.qvel[dof], "joint velocity")


def _judged(robot: Any) -> tuple[bool, dict]:
    """The episode's outcome and the facts it was read from, the way a sim6 collect judges it."""
    from rplat.station.collect import judge_sim6

    ok, facts = judge_sim6(robot)
    return bool(ok), {"outcome": "success" if ok else "failure", **facts}


def _policy(hz: float):
    from rplat.adapters.policy.scripted import ScriptedPolicy
    from rplat.adapters.robot.sim6 import SCRIPTED_SPEED, SCRIPTED_WAYPOINTS

    return ScriptedPolicy(arm=ROLE, joints=JOINTS, waypoints=SCRIPTED_WAYPOINTS, speed=SCRIPTED_SPEED,
                          dt=1.0 / hz, horizon=1)


def _finite(xs: Sequence[float], what: str) -> tuple[float, ...]:
    out = tuple(float(x) for x in xs)
    if not out or not all(math.isfinite(x) for x in out):
        raise SimGenError(f"{what} must be finite numbers, got {xs!r}")
    return out


def iter_rollouts(seeds: Sequence[int], *, steps: int, hz: float = HZ, shift_joint: str | None = None,
                  shift_rad: float = 0.0, scene: Any = None, expect_scene: str | None = None) -> Iterator[Rolled]:
    """One scripted episode per seed, through System 0, armed for that episode only (``_armed``): it is stopped
    before the episode is yielded, so nothing is armed while the caller runs. The arm is closed when the iterator
    finishes or is closed. ``expect_scene``, when given, must be the digest of the scene read back from the model, or
    nothing moves."""
    from rplat.slots import PolicyInput

    steps = _whole(steps, "steps", 1)
    hz = _hz(hz)
    index, shift = _shift(shift_joint, shift_rad)
    clean = []
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, int) or s < 0:
            raise SimGenError(f"a seed is a whole number >= 0, got {s!r}")
        clean.append(s)
    if not clean:
        return
    period = round(1e9 / hz)
    clock = NsClock(START_NS)
    robot, s0 = _open(hz, clock, scene)
    ran = robot.ran_scene_digest
    policy = _policy(hz)
    try:
        _expected(expect_scene, ran)
        for n, seed in enumerate(clean):
            with _armed(s0):  # stopped before the yield: the caller's code never runs with System 0 armed
                s0.scene_reset({"seed": seed})
                _read_back_ic(robot, {"seed": seed})
                physical_start(robot)
                start = start_of(robot, seed)
                policy.reset()
                frames = []
                for _ in range(steps):
                    clock.advance(period)
                    obs = robot.observe()
                    state = _finite(obs.joints, "joint state")
                    velocity = _joint_velocity(robot)  # read with the state, before this step moves the arm
                    chunk = policy.infer(PolicyInput({f"{ROLE}/joint_states": obs.joints}, time_ns=clock.ns))
                    target = list(chunk.row(0))
                    if index is not None:
                        target[index] = target[index] + shift
                    commanded = _finite(target, "commanded action")
                    step = s0.command(commanded)
                    applied = _finite(step.applied, "applied action")
                    if len(commanded) != len(JOINTS) or len(applied) != len(JOINTS) or len(state) != len(JOINTS):
                        raise SimGenError(f"sim6 has {len(JOINTS)} joints")
                    frames.append(RolledFrame(clock.ns, state, commanded, applied, velocity))
                ball = _finite(robot.observe().extra["ball"][:3], "ball position")
                ok, end = _judged(robot)
            yield Rolled(seed, tuple(frames), ok, ball, start, ran, ran, end)
            if n + 1 < len(clean):
                clock.advance(period * 4)  # a gap, so the next episode's samples do not run into this one
    finally:
        robot.disconnect()


def _explicit_pose(value: Any, length: int) -> bool:
    """True when ``value`` is ``length`` finite numbers. A bool is not a number."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) != length:
        return False
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            return False
    return True


def _asset_robot(clock: NsClock):
    """sim6 on its pinned asset, exactly as a station built it (no twin scene written into it), and its System 0,
    not armed (``_armed``)."""
    from rplat.adapters.robot.sim6 import Sim6Arm
    from rplat.slots import is_fake

    robot = Sim6Arm(role=ROLE, control_hz=HZ, clock=lambda: clock.ns / 1e9)
    if not is_fake(type(robot)):
        raise SimGenError("sim6 is not a fake: refusing to move it")
    robot.connect()
    try:
        return robot, _system0(robot, clock)
    except BaseException:
        robot.disconnect()
        raise


def _same_asset(asset_pins: Any) -> None:
    """The asset the episode's station recorded (its snapshot's ``asset_pins``) must be the one pinned now, or the
    seed cannot be drawn where it ran."""
    from rplat import assets
    from rplat.adapters.robot.sim6 import ASSET

    if not hasattr(asset_pins, "get"):
        raise SimGenError("the episode's station snapshot records no sim6 asset pin, so its seed cannot be drawn "
                          "on the scene it ran on")
    recorded = asset_pins.get(ASSET)
    now = assets.pins().get(ASSET)
    if not isinstance(recorded, str) or not recorded:
        raise SimGenError(f"the episode's station snapshot records no pin for {ASSET}, so its seed cannot be drawn "
                          "on the scene it ran on")
    if recorded != now:
        raise SimGenError(f"the episode ran on {ASSET} pinned {recorded[:12]}, this build pins {str(now)[:12]}: "
                          "its seed cannot be drawn on the scene it ran on")


def recorded_start(ic: dict, *, scene: Any = None, scene_digest: str | None = None,
                   asset_pins: Any = None) -> dict:
    """The episode's own start: ball pose, tray position and arm. Nothing is filled in from a scene the episode
    did not run on.

    A pose the episode recorded is kept. A part it did not record is drawn from its seed, on exactly the scene the
    episode recorded: ``scene_digest`` (its ``scene:`` tag) means the episode ran on that scene, and ``scene`` must
    be it (its digest after the read back is compared); no tag means it ran on the station's sim6 asset, and
    ``asset_pins`` (what its station snapshot recorded) must be the asset pinned now. Anything else is refused by
    name. The drawn values are read back from the model they were drawn on.
    """
    if not isinstance(ic, dict):
        raise SimGenError(f"an initial condition is a mapping, got {type(ic).__name__}")
    objects = dict(ic.get("objects") or {})
    arm = dict(ic.get("arm_start") or {})
    ball = objects.get("ball")
    need_ball = not (_explicit_pose(ball, 3) or _explicit_pose(ball, 7))
    need_tray = not _explicit_pose(objects.get("tray"), 3)
    need_arm = not _explicit_pose(arm.get(ROLE), len(JOINTS))
    if not (need_ball or need_tray or need_arm):
        return ic
    seed = ic.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        missing = [n for n, need in (("ball", need_ball), ("tray", need_tray), ("arm", need_arm)) if need]
        raise SimGenError(f"the episode records no {', '.join(missing)} pose and no seed to draw it from")
    clock = NsClock(START_NS)
    if scene_digest is not None:
        if scene is None:
            raise SimGenError(f"the episode ran on scene {scene_digest[:12]}, which was not given: its seed cannot "
                              "be drawn on the scene it ran on")
        robot, s0 = _open(HZ, clock, scene)
        ran = robot.ran_scene_digest
        if ran != scene_digest:
            robot.disconnect()
            raise SimGenError(f"the episode ran on scene {scene_digest[:12]}, the scene given is {ran[:12]}: its "
                              "seed cannot be drawn on the scene it ran on")
    else:
        _same_asset(asset_pins)
        robot, s0 = _asset_robot(clock)
    try:
        with _armed(s0):
            try:
                s0.scene_reset(ic)
            except Exception as e:
                raise SimGenError(f"the recorded start could not be established: {e}") from None
            _read_back_ic(robot, ic)
            physical_start(robot)
            drawn = start_of(robot)
    finally:
        robot.disconnect()
    if need_ball:
        objects["ball"] = drawn["objects"]["ball"]
    if need_tray:
        objects["tray"] = drawn["objects"]["tray"]
    if need_arm:
        arm[ROLE] = drawn["arm_start"][ROLE]
    out = dict(ic)
    out["objects"] = objects
    out["arm_start"] = arm
    return out


def same_start(applied: dict, wanted: dict, atol: float = IC_READBACK_ATOL) -> list[str]:
    """Where the start a replay applied (read back) differs from the start it was asked for, one line each."""
    problems = []
    w_obj, a_obj = dict(wanted.get("objects") or {}), dict(applied.get("objects") or {})
    w_ball = [float(x) for x in w_obj.get("ball", ())]
    a_ball = [float(x) for x in a_obj.get("ball", ())]
    if len(w_ball) == 3:
        a_ball = a_ball[:3]
    for name, want, got in (("ball", w_ball, a_ball),
                            ("tray", [float(x) for x in w_obj.get("tray", ())],
                             [float(x) for x in a_obj.get("tray", ())]),
                            ("arm", [float(x) for x in dict(wanted.get("arm_start") or {}).get(ROLE, ())],
                             [float(x) for x in dict(applied.get("arm_start") or {}).get(ROLE, ())])):
        if not want or len(want) != len(got) or any(abs(a - b) > atol for a, b in zip(got, want)):
            problems.append(f"{name} started at {got}, the episode started at {want} (limit {atol})")
    return problems


def replay_actions(initial_condition: dict, actions: Sequence[Sequence[float]], *, hz: float = HZ,
                   scene: Any = None, times_ns: Sequence[int] | None = None,
                   start_ref: str = "replayed start") -> Rolled:
    """Replay commanded actions from ``initial_condition`` through System 0. One episode, one seed or ball pose.

    With ``times_ns``, each action is held for its recorded gap, and the first is issued one period of ``hz`` after
    the reset. Without them, every action is held for one period of ``hz``. ``Rolled.start`` is the start read back
    after the reset. A start the loaded scene cannot hold (one body inside another) is refused before anything moves. ``Rolled.scene_digest`` names the scene that
    ran: the loaded one, with the start's tray written in under ``start_ref`` when it moved the tray;
    ``Rolled.loaded_scene_digest`` is the scene as loaded.
    """
    hz = _hz(hz)
    if not isinstance(initial_condition, dict):
        raise SimGenError(f"an initial condition is a mapping, got {type(initial_condition).__name__}")
    if not actions:
        raise SimGenError("there are no actions to replay")
    period = round(1e9 / hz)
    if times_ns is None:
        holds = [period] * len(actions)
    else:
        if len(times_ns) != len(actions):
            raise SimGenError(f"{len(times_ns)} action times for {len(actions)} actions")
        holds = _holds_from_times(times_ns)
    clock = NsClock(START_NS)
    robot, s0 = _open(hz, clock, scene)
    ran = robot.ran_scene_digest
    try:
        with _armed(s0):
            try:
                s0.scene_reset(initial_condition)
            except Exception as e:
                raise SimGenError(f"initial condition was not applied: {e}") from None
            _read_back_ic(robot, initial_condition)
            physical_start(robot)
            start = start_of(robot, initial_condition.get("seed"))
            ran_with_start = _scene_digest(scene_with_start(robot, start, start_ref))
            frames = []
            for i, (raw, hold) in enumerate(zip(actions, holds)):
                # The hold is how long this command is simulated. The clock moves by the previous hold, so this
                # command is issued at its recorded time and System 0's speed limit sees that same gap. The first
                # command comes one nominal period after the reset, as a recording's first command did: issued at
                # the reset time itself, System 0's speed limit would hold it at the start and the replay would lag
                # the recording from its first step.
                if times_ns is None:
                    clock.advance(int(hold))
                elif i:
                    clock.advance(int(holds[i - 1]))
                else:
                    clock.advance(period)
                if times_ns is not None:
                    _set_hold(robot, int(hold))
                obs = robot.observe()
                state = _finite(obs.joints, "joint state")
                velocity = _joint_velocity(robot)  # read with the state, before this step moves the arm
                commanded = _finite(raw, "commanded action")
                if len(commanded) != len(JOINTS):
                    raise SimGenError(f"an action has {len(commanded)} values, sim6 has {len(JOINTS)} joints")
                step = s0.command(commanded)
                frames.append(RolledFrame(clock.ns, state, commanded, _finite(step.applied, "applied action"),
                                          velocity))
            ball = _finite(robot.observe().extra["ball"][:3], "ball position")
            seed = initial_condition.get("seed")
            ok, end = _judged(robot)
        return Rolled(seed if isinstance(seed, int) and not isinstance(seed, bool) else -1, tuple(frames),
                      ok, ball, start, ran_with_start, ran, end)
    finally:
        robot.disconnect()


def _expected(expected: str | None, ran: str) -> None:
    if expected is not None and expected != ran:
        raise SimGenError(f"scene_digest {expected[:12]} was given, the scene that runs is {ran[:12]}: provenance "
                          "names only the scene that ran, so nothing was rolled")


def _episode(rolled: Rolled, *, twin_id: str, settings_digest: str, task: str,
             expected_scene: str | None = None) -> SourceEpisode:
    """A generated episode. Its provenance names the scene that ran (``rolled.scene_digest``, read back from the
    model), never one a caller passed; an ``expected_scene`` that is not it is refused by name."""
    import numpy as np

    _expected(expected_scene, rolled.scene_digest)
    names = tuple(f"{ROLE}/{j}" for j in JOINTS)
    prov = provenance(twin_id, rolled.scene_digest, settings_digest)
    frames = []
    for f in rolled.frames:
        frames.append(SourceFrame(
            time_ns=f.time_ns,
            observations={f"{ROLE}/joint_states": np.asarray(f.state, dtype=np.float32),
                          f"{ROLE}/applied": np.asarray(f.applied, dtype=np.float32)},
            control_source="scripted_skill",
            action=f.commanded))
    return SourceEpisode(source="generated", frames=tuple(frames), action_names=names, task=task,
                         rights={"license": GEN_LICENSE, "origin": prov, "owner": GEN_OWNER, "consent": GEN_CONSENT})


@register("data_source", "sim_generator")
class SimGenerator(DataSource):
    """Scripted sim6 episodes for co-training. Tests and ``rplat twin generate`` both use this class.

    ``scene`` is what runs (the pinned asset's scene when None). ``scene_digest``, when given, is what the caller
    expects to run: a rollout whose read-back scene is another is refused, and provenance always names the scene
    that ran."""

    CAPABILITIES = frozenset({"actions", "rights"})
    FAKE = True
    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "generated sim episodes for co-training"

    def __init__(self, count: int = 2, steps: int = 4, seed: int = 1, hz: float = HZ,
                 shift_joint: str | None = None, shift_rad: float = 0.0,
                 twin_id: str = "tw_0000000000000001",
                 scene_digest: str | None = None, settings_digest: str = "cd" * 32,
                 task: str = "ball_into_tray", scene: Any = None):
        self.count = _whole(count, "count", 0)
        self.steps = _whole(steps, "steps", 1)
        self.seed = _whole(seed, "seed", 0)
        self.hz = _hz(hz)
        _shift(shift_joint, shift_rad)  # refuse a bad shift before any episode is asked for
        self.shift_joint, self.shift_rad = shift_joint or None, float(shift_rad)
        if self.shift_joint == "":
            self.shift_joint = None
        if not isinstance(twin_id, str) or not twin_id.strip():
            raise SimGenError(f"twin_id must be a non-blank id, got {twin_id!r}")
        self.twin_id = twin_id
        self.scene_digest = None if scene_digest is None else _digest(scene_digest, "scene_digest")
        self.settings_digest = _digest(settings_digest, "settings_digest")
        if not isinstance(task, str) or not task.strip():
            raise SimGenError(f"task must be non-blank text, got {task!r}")
        self.task = task.strip()
        if scene is not None:
            _scene_map(scene)
            _scene_digest(scene)
        self.scene = scene

    def rollouts(self, limit: int) -> Iterator[tuple[SourceEpisode, Rolled]]:
        """Each episode with the rollout it came from (its start read back, the scene that ran)."""
        n = _whole(limit, "limit", 0)
        n = min(n, self.count)
        if n <= 0:
            return
        seeds = [self.seed + i for i in range(n)]
        for rolled in iter_rollouts(seeds, steps=self.steps, hz=self.hz, shift_joint=self.shift_joint,
                                    shift_rad=self.shift_rad, scene=self.scene, expect_scene=self.scene_digest):
            yield _episode(rolled, twin_id=self.twin_id, settings_digest=self.settings_digest, task=self.task,
                           expected_scene=self.scene_digest), rolled

    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        for ep, _rolled in self.rollouts(limit):
            yield ep
