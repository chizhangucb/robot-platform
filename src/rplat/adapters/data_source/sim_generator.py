"""Sim data source: scripted episodes on sim6, driven only through System 0.

Each episode resets the cell to a seed and runs the scripted ball-into-tray policy for a fixed number of
control steps. A ``shift_joint`` adds a constant to that joint's commanded target before System 0 sees it, so a
shifted action distribution can be refused before the episodes are used. The applied action System 0 wrote is
kept on the frame as ``<role>/applied`` next to ``<role>/joint_states``.

This moves a fake arm only. A robot that is not a fake is refused before ``start``.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from rplat.slots import DataSource, SourceEpisode, SourceFrame, register

ROLE = "follower"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HZ = 50.0
# the scripted path fits in about 500 ticks at 50 Hz (sim6.SCRIPTED_SPEED). 700 leaves time for the ball to
# settle, so task_success can come back true. Generation uses a shorter prefix of the same policy.
GEN_STEPS = 40
FULL_STEPS = 700
START_NS = 1_000_000_000_000
# mean and std of commanded actions, radians. A 0.1 rad shift fails the mean; the same policy stays inside.
MEAN_TOL_RAD = 0.05
STD_TOL_RAD = 0.05


class SimGenError(ValueError):
    """A generator setting or a rollout that cannot be used."""


def _whole(v: object, what: str, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or isinstance(v, bool) or v < lo:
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


@dataclass(frozen=True)
class Rolled:
    seed: int
    frames: tuple[RolledFrame, ...]
    success: bool
    ball: tuple[float, float, float]


def provenance(twin_id: str, scene_digest: str, settings_digest: str) -> str:
    """The rights provenance of a generated episode: sim, the twin, the scene and the generator settings."""
    if not isinstance(twin_id, str) or not twin_id.strip():
        raise SimGenError(f"twin_id must be a non-blank id, got {twin_id!r}")
    return f"sim:twin:{twin_id.strip()}:scene:{_digest(scene_digest, 'scene_digest')}:generator:{_digest(settings_digest, 'settings_digest')}"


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


def _fit_step(hold_s: float, scene_dt: float) -> tuple[int, float]:
    """``hold_s`` of sim time as whole steps near ``scene_dt``. The gap is exact; the step stays within
    ``TIMESTEP_FIT_ATOL_S`` of the scene, or the scene is refused."""
    if not (math.isfinite(hold_s) and hold_s > 0 and math.isfinite(scene_dt) and scene_dt > 0):
        raise SimGenError(f"physics.timestep_s {scene_dt} s cannot be applied across {hold_s} s")
    n = max(1, int(round(hold_s / scene_dt)))
    dt = hold_s / n
    if abs(dt - scene_dt) > TIMESTEP_FIT_ATOL_S:
        raise SimGenError(f"physics.timestep_s {scene_dt} s cannot be applied across {hold_s:.6f} s "
                          f"(nearest step {dt:.6f} s, limit {TIMESTEP_FIT_ATOL_S} s)")
    return n, dt


def _set_hold(robot: Any, hold_ns: int) -> None:
    n, dt = _fit_step(hold_ns / 1e9, float(robot._scene_dt))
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


def _open(hz: float, clock: NsClock, scene: Any = None):
    """A connected sim6 and a System 0 that has passed its motion gate. The caller stops and disconnects.

    With a scene, the model runs that scene's physics and geometry before anything moves. Without one, it runs
    the asset.
    """
    from rplat.adapters.robot.sim6 import Sim6Arm
    from rplat.safety.system0 import System0
    from rplat.slots import is_fake
    from rplat.station.limits import limits_from_profile, safety_profile

    robot = Sim6Arm(role=ROLE, control_hz=hz, clock=lambda: clock.ns / 1e9)
    if scene is not None:
        _honour_scene(robot, scene)
    if not hasattr(robot, "_scene_dt"):
        robot._scene_dt = float(robot.model.opt.timestep)
    if not is_fake(type(robot)):
        raise SimGenError("sim6 is not a fake: refusing to move it")
    robot.connect()
    limits = limits_from_profile(safety_profile(robot.equipment()), robot.equipment())
    s0 = System0(robot, limits, clock_ns=clock)
    s0.start()
    return robot, s0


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
                  shift_rad: float = 0.0, scene: Any = None) -> Iterator[Rolled]:
    """One scripted episode per seed, through System 0. The arm is closed when the iterator finishes or is closed."""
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
    policy = _policy(hz)
    try:
        for n, seed in enumerate(clean):
            s0.scene_reset({"seed": seed})
            _read_back_ic(robot, {"seed": seed})
            policy.reset()
            frames = []
            for _ in range(steps):
                clock.advance(period)
                obs = robot.observe()
                state = _finite(obs.joints, "joint state")
                chunk = policy.infer(PolicyInput({f"{ROLE}/joint_states": obs.joints}, time_ns=clock.ns))
                target = list(chunk.row(0))
                if index is not None:
                    target[index] = target[index] + shift
                commanded = _finite(target, "commanded action")
                step = s0.command(commanded)
                applied = _finite(step.applied, "applied action")
                if len(commanded) != len(JOINTS) or len(applied) != len(JOINTS) or len(state) != len(JOINTS):
                    raise SimGenError(f"sim6 has {len(JOINTS)} joints")
                frames.append(RolledFrame(clock.ns, state, commanded, applied))
            ball = _finite(robot.observe().extra["ball"][:3], "ball position")
            yield Rolled(seed, tuple(frames), bool(robot.task_success()), ball)
            if n + 1 < len(clean):
                clock.advance(period * 4)  # a gap, so the next episode's samples do not run into this one
    finally:
        try:
            s0.stop()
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


def _system0_on_asset():
    """System 0 on the pinned asset, so a seed is drawn where the station ran it.

    This is not ``_open``: the replay opens the twin separately, and the asset draw must not be that open.
    """
    from rplat.adapters.robot.sim6 import Sim6Arm
    from rplat.safety.system0 import System0
    from rplat.slots import is_fake
    from rplat.station.limits import limits_from_profile, safety_profile

    clock = NsClock(START_NS)
    robot = Sim6Arm(role=ROLE, control_hz=HZ, clock=lambda: clock.ns / 1e9)
    if not is_fake(type(robot)):
        raise SimGenError("sim6 is not a fake: refusing to move it")
    robot.connect()
    limits = limits_from_profile(safety_profile(robot.equipment()), robot.equipment())
    s0 = System0(robot, limits, clock_ns=clock)
    s0.start()
    return robot, s0


def recorded_start(ic: dict) -> dict:
    """The episode's own ball, tray and arm, with nothing filled in by the twin.

    A pose the episode already records is kept. A seed with no pose is drawn on the pinned sim6 asset, which is
    the station a recorded episode ran on. The twin's model is never consulted, so its tray or ball radius cannot
    become the start. A pose the asset cannot apply is refused by name.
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
    robot, s0 = _system0_on_asset()
    try:
        try:
            s0.scene_reset(ic)
        except Exception as e:
            raise SimGenError(f"the recorded start could not be established: {e}") from None
        truth = robot.truth()
        drawn_ball = [float(x) for x in truth["ball_pos"]]
        drawn_tray = [float(x) for x in truth["tray_pos"]]
        drawn_arm = [float(x) for x in robot.data.qpos[robot._qadr]]
    finally:
        try:
            s0.stop()
        finally:
            robot.disconnect()
    if need_ball:
        objects["ball"] = drawn_ball
    if need_tray:
        objects["tray"] = drawn_tray
    if need_arm:
        arm = dict(arm)
        arm[ROLE] = drawn_arm
    out = dict(ic)
    out["objects"] = objects
    out["arm_start"] = arm
    return out


def replay_actions(initial_condition: dict, actions: Sequence[Sequence[float]], *, hz: float = HZ,
                   scene: Any = None, times_ns: Sequence[int] | None = None) -> Rolled:
    """Replay commanded actions from ``initial_condition`` through System 0. One episode, one seed or ball pose.

    With ``times_ns``, each action is held for its recorded gap. Without them, every action is held for one
    period of ``hz``.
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
    try:
        try:
            s0.scene_reset(initial_condition)
        except Exception as e:
            raise SimGenError(f"initial condition was not applied: {e}") from None
        _read_back_ic(robot, initial_condition)
        frames = []
        for i, (raw, hold) in enumerate(zip(actions, holds)):
            # The hold is how long this command is simulated. The clock moves by the previous hold, so this
            # command is issued at its recorded time and System 0's speed limit sees that same gap.
            if times_ns is None:
                clock.advance(int(hold))
            elif i:
                clock.advance(int(holds[i - 1]))
            if times_ns is not None:
                _set_hold(robot, int(hold))
            obs = robot.observe()
            state = _finite(obs.joints, "joint state")
            commanded = _finite(raw, "commanded action")
            if len(commanded) != len(JOINTS):
                raise SimGenError(f"an action has {len(commanded)} values, sim6 has {len(JOINTS)} joints")
            step = s0.command(commanded)
            frames.append(RolledFrame(clock.ns, state, commanded, _finite(step.applied, "applied action")))
        ball = _finite(robot.observe().extra["ball"][:3], "ball position")
        seed = initial_condition.get("seed")
        return Rolled(seed if isinstance(seed, int) and not isinstance(seed, bool) else -1, tuple(frames),
                      bool(robot.task_success()), ball)
    finally:
        try:
            s0.stop()
        finally:
            robot.disconnect()


def _episode(rolled: Rolled, *, twin_id: str, scene_digest: str, settings_digest: str, task: str) -> SourceEpisode:
    import numpy as np

    names = tuple(f"{ROLE}/{j}" for j in JOINTS)
    prov = provenance(twin_id, scene_digest, settings_digest)
    frames = []
    for f in rolled.frames:
        frames.append(SourceFrame(
            time_ns=f.time_ns,
            observations={f"{ROLE}/joint_states": np.asarray(f.state, dtype=np.float32),
                          f"{ROLE}/applied": np.asarray(f.applied, dtype=np.float32)},
            control_source="scripted_skill",
            action=f.commanded))
    return SourceEpisode(source="generated", frames=tuple(frames), action_names=names, task=task,
                         rights={"license": "internal", "origin": prov, "owner": "rplat", "consent": "sim-generated"})


@register("data_source", "sim_generator")
class SimGenerator(DataSource):
    """Scripted sim6 episodes for co-training. Tests and ``rplat twin generate`` both use this class."""

    CAPABILITIES = frozenset({"actions", "rights"})
    FAKE = True
    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "generated sim episodes for co-training"

    def __init__(self, count: int = 2, steps: int = 4, seed: int = 1, hz: float = HZ,
                 shift_joint: str | None = None, shift_rad: float = 0.0,
                 twin_id: str = "tw_0000000000000001",
                 scene_digest: str = "ab" * 32, settings_digest: str = "cd" * 32,
                 task: str = "ball_into_tray", scene: Any = None):
        self.count = _whole(count, "count", 0)
        self.steps = _whole(steps, "steps", 1)
        self.seed = _whole(seed, "seed", 0)
        self.hz = _hz(hz)
        _shift(shift_joint, shift_rad)  # refuse a bad shift before any episode is asked for
        self.shift_joint, self.shift_rad = shift_joint or None, float(shift_rad)
        if self.shift_joint == "":
            self.shift_joint = None
        self.twin_id = twin_id
        self.scene_digest = _digest(scene_digest, "scene_digest")
        self.settings_digest = _digest(settings_digest, "settings_digest")
        provenance(twin_id, self.scene_digest, self.settings_digest)
        if not isinstance(task, str) or not task.strip():
            raise SimGenError(f"task must be non-blank text, got {task!r}")
        self.task = task.strip()
        self.scene = scene

    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        n = _whole(limit, "limit", 0)
        n = min(n, self.count)
        if n <= 0:
            return
        seeds = [self.seed + i for i in range(n)]
        for rolled in iter_rollouts(seeds, steps=self.steps, hz=self.hz, shift_joint=self.shift_joint,
                                    shift_rad=self.shift_rad, scene=self.scene):
            yield _episode(rolled, twin_id=self.twin_id, scene_digest=self.scene_digest,
                           settings_digest=self.settings_digest, task=self.task)
