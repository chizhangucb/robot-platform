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


def _honour_scene(robot: Any, scene: Any) -> None:
    """Write the twin scene's physics into the model the rollout will run. The arm's control rate owns the
    integrator step, so ``physics.timestep_s`` is not copied over it. A missing or unusable value is refused."""
    import mujoco

    from rplat.adapters.robot._sim6_trials import SceneNotHonoured, _write, physics_keys

    values = getattr(scene, "values", None)
    if not isinstance(values, dict) and not hasattr(values, "keys"):
        raise SimGenError("a twin scene is required, so the rollout runs that scene's physics")
    for key in physics_keys():
        if key == "physics.timestep_s":
            continue
        if key not in values:
            raise SimGenError(f"the scene has no {key}, so the twin's physics cannot be run")
        try:
            _write(robot.model, key, values[key].value)
        except SceneNotHonoured as e:
            raise SimGenError(str(e)) from None
    mujoco.mj_setConst(robot.model, robot.data)


def _open(hz: float, clock: NsClock, scene: Any = None):
    """A connected sim6 and a System 0 that has passed its motion gate. The caller stops and disconnects.

    With a scene, the model runs that scene's physics before anything moves. Without one, it runs the asset.
    """
    from rplat.adapters.robot.sim6 import Sim6Arm
    from rplat.safety.system0 import System0
    from rplat.slots import is_fake
    from rplat.station.limits import limits_from_profile, safety_profile

    robot = Sim6Arm(role=ROLE, control_hz=hz, clock=lambda: clock.ns / 1e9)
    if scene is not None:
        _honour_scene(robot, scene)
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


def replay_actions(initial_condition: dict, actions: Sequence[Sequence[float]], *, hz: float = HZ,
                   scene: Any = None) -> Rolled:
    """Replay commanded actions from ``initial_condition`` through System 0. One episode, one seed or ball pose."""
    hz = _hz(hz)
    if not isinstance(initial_condition, dict):
        raise SimGenError(f"an initial condition is a mapping, got {type(initial_condition).__name__}")
    if not actions:
        raise SimGenError("there are no actions to replay")
    period = round(1e9 / hz)
    clock = NsClock(START_NS)
    robot, s0 = _open(hz, clock, scene)
    try:
        s0.scene_reset(initial_condition)
        frames = []
        for raw in actions:
            clock.advance(period)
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
