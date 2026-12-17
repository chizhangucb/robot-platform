"""sim6: a 6 joint SO-101-like arm in MuJoCo, in a cell with a ball and a tray (task: ball into tray).

Registered as a robot, so a station can name it (``slots.create("robot", "sim6")``), and built by the ``mujoco``
simulator. It declares ``FAKE = True`` on this class: it moves nothing real, so tests and tools may move it, and a
config that picks it needs ``allow_fakes``. Real motion still goes through System 0 like any other arm.

Selection. A station gets it by name: ``slots.create("robot", "sim6", role=..., control_hz=..., clock=...)``, or
``slots.create("simulator", "mujoco").build({"robot": "sim6"})`` (the simulator slot, same class). Both are the same
fake. ``robot`` is not one of the slots ``rplat.yaml`` chooses today (``config.CHOOSABLE``), so the station layer
(A05) names it in the station config and applies the fake rule itself: ``is_fake(cls)`` and ``allow_fakes``.
Nothing else is needed to move it: System 0 sees a fake and takes no start token (ADR 0005 is about real arms).

Time. One ``act`` is one control tick: the arm's position targets are set and physics runs ``_substeps`` of the
current timestep. That is ``1 / control_hz`` unless a replay has set the hold to a recorded gap. The settle clock
uses that same sim time. ``Observation.t`` is read from ``clock``
(seconds, ``time.monotonic`` by default), so a station running faster than real time passes its sim clock here and the
same clock to System 0.

Sim watchdog. After every control tick the physics state is checked: positions and velocities finite and bounded, no
MuJoCo warning raised. A failure latches ``fault``: ``act`` and ``observe`` raise ``Sim6Fault``, so a diverged
simulation can never feed numbers to a policy or a recording, and System 0's motion gate refuses to start on an arm
it cannot read. A station builds a new sim6 after a fault (it is cheap); ``reset_scene`` also clears the flag. (A
silent controller is System 0's watchdog, not this one.)

Seeds. ``reset_scene`` takes an ``InitialCondition`` (or a mapping with the same keys): ``arm_start[role]``,
``objects`` (``ball`` and ``tray`` poses, meters), ``seed``. Without a ball pose the seed draws it uniformly within
``BALL_JITTER`` of the nominal spot, so one seed is one episode: the same seed and the same commands give the same
trajectory. No seed gives the nominal spot. Lighting and sku are not varied here and are refused if set.
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from rplat.slots import ArmProfile, EquipmentProfile, JointSpec, Observation, Robot, register

ASSET = "sim6_cell.xml"
SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CAMERAS = ("overhead", "front", "wrist")

#: where the arm rests, and where torque may go off: upper arm vertical, forearm forward, gripper closed
HOME = (0.0, 0.0, 1.4, 0.3, 0.0, 0.0)
NOMINAL_BALL = (0.20, -0.08)
BALL_JITTER = 0.03  # meters either way on x and y for a seeded ball
BALL_RADIUS = 0.02
TRAY_INNER_FACE = 0.062  # meters from the tray centre to the inner face of a wall (cell: wall centre 0.066, half 0.004)
TRAY_INNER_HALF = TRAY_INNER_FACE - BALL_RADIUS / 2  # the ball's centre must be this far inside the face
TRAY_WALL_TOP = 0.014
TRAY_FLOOR_TOP = 0.004
REST_Z_TOL = 0.005  # the centre of a ball resting on the tray floor, plus or minus (a ball on a wall top is 1 cm higher)
REST_SPEED = 0.01  # m/s: slower than this the ball is at rest
SETTLE_S = 0.2  # sim seconds the ball must stay in the tray at rest before it counts
MAX_JOINT_RATE = 3.0  # rad/s the servos are stated to manage (the profile's max_velocity)
MAX_SPEED_SANITY = 200.0  # rad/s or m/s: faster than this anywhere is a diverged simulation
#: rad. MuJoCo's joint limits are soft constraints: a joint held at its limit (a gripper opened all the way) settles a
#: few mrad past it (measured up to 7 mrad on sim6 and sim7). System 0 lets a fake arm read this far past a limit at
#: its motion gate, so the next episode of a session starts (CHI-983); commands are still clipped to the limits
JOINT_LIMIT_SLACK = 0.01

#: what a drawing of the cell reads (``Sim6Arm.scene_state``): every pose MuJoCo computes for the cell's bodies,
#: geoms, sites, cameras and lights, and the joint positions
SCENE_DATA = ("qpos", "xpos", "xquat", "xmat", "xipos", "ximat", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat",
              "cam_xpos", "cam_xmat", "light_xpos", "light_xdir")
#: the model values a drawing reads that a scene may change at run time (the tray's place on a reset, a ball's size)
SCENE_MODEL = ("body_pos", "body_quat", "geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_rgba", "mat_rgba",
               "cam_pos", "cam_quat", "cam_fovy", "light_pos", "light_dir")

#: The scripted baseline for ball into tray: lower a closed gripper behind the ball, sweep it round the base so the
#: ball rolls ahead of it over the tray's low wall (the jaw tip passes above the wall), lift, go home. Found by inverse
#: kinematics on the nominal ball spot; it succeeds for balls near that spot and misses the rest (about 5 in 10
#: seeded balls, 108 of 200), which is what makes it a baseline. Joint poses in ``SO101_JOINTS`` order, radians. Use with
#: ``SCRIPTED_SPEED``.
SCRIPTED_WAYPOINTS = (
    (-0.5805, 0.5563, 0.7620, 1.5817, 0.0, 0.0),
    (-0.5805, 0.5609, 1.0467, 1.3424, 0.0, 0.0),
    (-0.5805, 0.6178, 1.0682, 1.3140, 0.0, 0.0),
    (-0.1703, 0.6178, 1.0682, 1.3140, 0.0, 0.0),
    (0.2398, 0.6178, 1.0682, 1.3140, 0.0, 0.0),
    (0.6500, 0.6178, 1.0682, 1.3140, 0.0, 0.0),
    (0.6500, 0.5563, 0.7620, 1.5817, 0.0, 0.0),
    HOME,  # then back to rest, clear of the tray
)
SCRIPTED_SPEED = 0.8  # rad/s along the path (max-norm): the whole path fits in 500 ticks at 50 Hz


class Sim6Fault(RuntimeError):
    """The simulation diverged (NaN, runaway speed or a MuJoCo warning). Latched until ``reset_scene``."""


def ball_in_tray(ball_pos: Sequence[float], tray_pos: Sequence[float], radius: float = BALL_RADIUS) -> bool:
    """Geometry only: the ball's centre is inside the tray's inner face (less half a radius) and at the height of a
    ball resting on the tray floor. A ball on a wall top, in the air, on the table beside it, or below the table is
    not. Whether it is also at rest is ``SETTLE_S`` and ``REST_SPEED`` (``Sim6Arm.task_success``)."""
    bx, by, bz = (float(v) for v in ball_pos[:3])
    tx, ty = float(tray_pos[0]), float(tray_pos[1])
    tz = float(tray_pos[2]) if len(tray_pos) > 2 else 0.0
    inside = abs(bx - tx) <= TRAY_INNER_FACE - radius / 2 and abs(by - ty) <= TRAY_INNER_FACE - radius / 2
    return inside and abs(bz - (tz + TRAY_FLOOR_TOP + radius)) <= REST_Z_TOL


def load_engine() -> None:
    """Import MuJoCo now (it is otherwise imported when the first arm is built). A command calls this while a stop
    signal is held (``rplat.stop_signals.held``), so a Ctrl-C never lands inside MuJoCo's native module init, which
    turns it into ``ImportError: initialization failed``."""
    import mujoco  # noqa: F401


def _positive(v: float, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a finite number > 0, got {v!r}")
    return float(v)


@register("robot", "sim6")
class Sim6Arm(Robot):
    """A 6 joint SO-101-like arm in a MuJoCo cell with a ball and a tray. Sim only."""

    CAPABILITIES = frozenset({"reset_scene", "success_signal"})
    FAKE = True  # stated on the class itself: FAKE is never inherited
    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "simulated station sim6"

    #: what an arm in this cell is, stated by the class: another arm in the same cell (``sim7``) states its own
    MODEL = "sim6"
    ASSET_FILE = ASSET
    #: how far past a joint limit this arm's physics may settle (``JOINT_LIMIT_SLACK``): read by System 0, fakes only
    JOINT_LIMIT_SLACK = JOINT_LIMIT_SLACK
    JOINTS: tuple[str, ...] = SO101_JOINTS
    HOME_POSE: tuple[float, ...] = HOME
    #: the scripted ball into tray path and its speed (the baseline, and the simulated leader arm's path)
    SCRIPTED_PATH: tuple[tuple[float, ...], ...] = SCRIPTED_WAYPOINTS
    SCRIPTED_PATH_SPEED = SCRIPTED_SPEED

    @classmethod
    def asset_pins(cls) -> dict[str, str]:
        """The pinned assets this arm is built from (file -> sha256), recorded in the station snapshot."""
        from rplat import assets

        return assets.pins()

    @classmethod
    def asset_bytes(cls, pins: dict[str, str], asset_root: Any = None) -> bytes:
        """This arm's MJCF, read once and checked against ``pins`` (the ones the arm records)."""
        from rplat import assets

        return assets.checked_bytes(cls.ASSET_FILE, assets.HERE if asset_root is None else asset_root, pinned=pins)

    def __init__(self, role: str = "follower", control_hz: float = 50.0,
                 clock: Callable[[], float] = time.monotonic, asset_root: Any = None,
                 initial_condition: Any | None = None):
        import mujoco
        import numpy as np

        self._np, self._mj = np, mujoco
        hz = _positive(control_hz, "control_hz")
        self._asset_pins = dict(self.asset_pins())  # read once: the pins checked are the pins recorded
        self.model = mujoco.MjModel.from_xml_string(self.asset_bytes(self._asset_pins, asset_root).decode("utf-8"))
        base_dt = float(self.model.opt.timestep)
        self._substeps = max(1, math.ceil(1.0 / (hz * base_dt) - 1e-9))
        self.model.opt.timestep = 1.0 / (hz * self._substeps)
        self.data = mujoco.MjData(self.model)
        self.control_hz = hz
        self.role = role
        joints = tuple(self.JOINTS)
        if len(self.HOME_POSE) != len(joints) or any(len(w) != len(joints) for w in self.SCRIPTED_PATH):
            raise ValueError(f"{self.MODEL}: HOME_POSE and every SCRIPTED_PATH pose need one value per joint {joints}")
        self.joint_names = list(joints)
        m = self.model
        self._jid = [m.joint(n).id for n in joints]
        self._qadr = np.array([m.jnt_qposadr[i] for i in self._jid])
        self._lo = np.array([m.jnt_range[i][0] for i in self._jid])
        self._hi = np.array([m.jnt_range[i][1] for i in self._jid])
        self._ball_adr = int(m.jnt_qposadr[m.joint("ball_free").id])
        self._ball_body = m.body("ball").id
        self._tray_body = m.body("tray").id
        self._tray_home = m.body_pos[self._tray_body].copy()
        self._cam_id = {n: m.camera(n).id for n in CAMERAS}
        specs = tuple(JointSpec(n, float(a), float(b), max_velocity=MAX_JOINT_RATE)
                      for n, a, b in zip(joints, self._lo, self._hi))
        arm = ArmProfile(role=role, joints=specs, command_spaces=("joint_position",), rate_hz=hz,
                         serial=f"{self.MODEL}-{role}", model=self.MODEL)
        self._eq = EquipmentProfile(arms=(arm,), model=self.MODEL)
        self._clock = clock
        self.connected = False
        self.fault: str | None = None
        self.sent: deque[Any] = deque(maxlen=100_000)  # recent targets received: tests count writes against System 0
        self.resets: list[Any] = []
        self._ball_dof = int(m.jnt_dofadr[m.joint("ball_free").id])
        self._settled_s = 0.0  # sim seconds the ball has been inside the tray and at rest, without a break
        self._reset(initial_condition)  # the scene it starts in: HOME, the nominal ball unless a condition says else
        self.resets.clear()

    # ------------------------------------------------------------ slot interface

    def equipment(self) -> EquipmentProfile:
        return self._eq

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False  # the arm keeps its pose and the physics state

    def devices(self) -> list[dict[str, Any]]:
        arm = self._eq.arms[0]
        return [{"role": arm.role, "kind": "arm", "serial": arm.serial, "adapter": self.MODEL,
                 "joint_names": list(self.joint_names), "command_space": "joint_position",
                 "asset_pins": dict(self._asset_pins)}]

    def _pose(self, values: Any, what: str) -> Any:
        np = self._np
        t = np.asarray(values, dtype=float)
        if t.shape != (self._eq.dof,):
            raise ValueError(f"{what} has shape {t.shape}, this arm takes ({self._eq.dof},)")
        if not np.all(np.isfinite(t)):
            raise ValueError(f"{what} holds NaN or infinity")
        return t

    def _need_ready(self) -> None:
        if not self.connected:
            raise RuntimeError("robot is not connected")
        if self.fault:
            raise Sim6Fault(f"simulation faulted: {self.fault} (reset_scene clears it)")

    def observe(self) -> Observation:
        self._need_ready()
        d = self.data
        ball = d.xpos[self._ball_body].copy()
        return Observation(t=self._clock(), joints=d.qpos[self._qadr].copy(),
                           extra={"ball": ball, "ball_speed": self.ball_speed(), "sim_time": float(d.time),
                                  "in_tray": self.task_success()})

    def act(self, action: Any) -> None:
        self._need_ready()
        target = self._np.clip(self._pose(action, "target"), self._lo, self._hi)  # servos stop at their limits
        self.sent.append(target.copy())
        d = self.data
        d.ctrl[:] = target
        for _ in range(self._substeps):
            self._mj.mj_step(self.model, d)
        why = self._health()
        if not why:
            radius = float(self.model.geom("ball_geom").size[0])
            inside = ball_in_tray(d.xpos[self._ball_body], d.xpos[self._tray_body], radius) and self.ball_speed() < REST_SPEED
            step_s = float(self._substeps) * float(self.model.opt.timestep)
            self._settled_s = self._settled_s + step_s if inside else 0.0
        if why:
            self.fault = why
            raise Sim6Fault(f"simulation faulted: {why}")

    def reset_scene(self, initial_condition: Any | None = None) -> None:
        """Arm to ``arm_start[role]`` (else HOME), ball and tray to ``objects`` (else the seed's draw, else nominal).
        Clears a fault. Any mistake in the condition raises before anything changes."""
        self._reset(initial_condition)

    @property
    def home_pose(self) -> tuple[float, ...]:
        """Where this arm rests and starts unless a station config says otherwise."""
        return tuple(self.HOME_POSE)

    def _reset(self, ic: Any | None) -> None:
        get = (lambda k, dflt=None: ic.get(k, dflt)) if isinstance(ic, Mapping) else (lambda k, dflt=None: getattr(ic, k, dflt))
        if ic is not None and (get("lighting") or get("sku")):
            raise ValueError(f"{self.MODEL} does not vary lighting or sku; leave them unset")
        raw_start = get("arm_start", {}) or {}
        if not isinstance(raw_start, Mapping):
            raw_start = {}
        extra = sorted(str(k) for k in raw_start if k != self.role)
        if extra:
            raise ValueError(f"arm_start has {extra}, which {self.MODEL} cannot apply")
        start = raw_start.get(self.role)
        q = self._pose(self.HOME_POSE if start is None else start, "arm_start")
        if (q < self._lo).any() or (q > self._hi).any():
            raise ValueError("arm_start is outside the joint limits")
        objects = dict(get("objects", {}) or {})
        unknown = set(objects) - {"ball", "tray"}
        if unknown:
            raise ValueError(f"{self.MODEL} has objects ball and tray, not {sorted(unknown)}")
        seed = get("seed")
        ball = objects.get("ball")
        if ball is None:
            ball = self._seeded_ball(seed)
        else:
            ball = tuple(float(v) for v in ball)
            if len(ball) not in (2, 3, 7) or not all(math.isfinite(v) for v in ball):
                raise ValueError("ball pose is [x, y], [x, y, z] or [x, y, z, qw, qx, qy, qz] in meters")
        tray = objects.get("tray")
        if tray is not None:
            tray = tuple(float(v) for v in tray)
            if len(tray) not in (2, 3) or not all(math.isfinite(v) for v in tray):
                raise ValueError(f"tray pose is [x, y] or [x, y, z] in meters; {self.MODEL} cannot apply a quaternion "
                                 "or a non-finite component")
        self._apply_scene(tuple(q), ball, tray)
        self.resets.append(ic)

    def ball_speed(self) -> float:
        """The ball's linear speed, m/s."""
        return float(self._np.linalg.norm(self.data.qvel[self._ball_dof:self._ball_dof + 3]))

    def task_success(self) -> bool:
        """The ball is in the tray (geometry) and has stayed there at rest for ``SETTLE_S``. A ball rolling over a
        wall, on a wall top or still moving is not a success yet. ``observe().extra["in_tray"]`` is this.
        The ball radius is the one in the model, so a scene that changed it is judged at that size."""
        return self._settled_s >= SETTLE_S - 1e-9

    # ------------------------------------------------------------ scene, truth, watchdog

    def _seeded_ball(self, seed: int | None) -> tuple[float, float]:
        if seed is None:
            return NOMINAL_BALL
        rng = self._np.random.default_rng(int(seed))
        dx, dy = rng.uniform(-BALL_JITTER, BALL_JITTER, size=2)
        return (NOMINAL_BALL[0] + float(dx), NOMINAL_BALL[1] + float(dy))

    def _apply_scene(self, q: Sequence[float], ball: Sequence[float], tray: Sequence[float] | None) -> None:
        m, d = self.model, self.data
        self._mj.mj_resetData(m, d)
        d.qpos[self._qadr] = q
        d.ctrl[:] = q  # the servos hold where the arm starts
        radius = float(m.geom("ball_geom").size[0])
        b = list(ball) + ([radius] if len(ball) == 2 else [])
        quat = list(ball[3:7]) if len(ball) == 7 else [1.0, 0.0, 0.0, 0.0]
        d.qpos[self._ball_adr:self._ball_adr + 3] = b[:3]
        d.qpos[self._ball_adr + 3:self._ball_adr + 7] = quat
        m.body_pos[self._tray_body] = self._tray_home
        if tray is not None:
            m.body_pos[self._tray_body][:len(tray)] = tray
        self._mj.mj_forward(m, d)
        self._settled_s = 0.0
        self.fault = None

    def _health(self) -> str | None:
        np, d = self._np, self.data
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            return "non-finite position or velocity"
        if np.abs(d.qvel).max() > MAX_SPEED_SANITY:
            return f"runaway velocity {float(np.abs(d.qvel).max()):.0f}"
        if d.warning.number.any():
            i = int(np.nonzero(d.warning.number)[0][0])
            return f"MuJoCo warning {self._mj.mjtWarning(i).name}"
        return None

    def truth(self) -> dict[str, Any]:
        """Ground-truth facts for the judge (``Evidence.facts``): the ball and the tray as the physics has them."""
        d = self.data
        ball = [float(v) for v in d.xpos[self._ball_body]]
        tray = [float(v) for v in d.xpos[self._tray_body]]
        return {"in_tray": self.task_success(), "ball_pos": ball, "tray_pos": tray,
                "ball_radius": float(self.model.geom("ball_geom").size[0]),
                "ball_speed": self.ball_speed(), "settled_s": self._settled_s, "sim_time": float(d.time)}

    # ------------------------------------------------------------ what a renderer needs (no vendor type leaves here)

    def scene_state(self) -> dict[str, Any]:
        """Everything a drawing of the cell reads, as plain copies taken now (microseconds): the poses MuJoCo last
        computed (``SCENE_DATA``), the model values a scene may change (``SCENE_MODEL``) and the sim time. A copy
        made by ``drawing`` and given it with ``show`` draws exactly what a renderer would draw from this cell now,
        byte for byte, while this cell moves on (the camera worker, ``rplat.adapters.sensors.sim``)."""
        d, m = self.data, self.model
        out: dict[str, Any] = {f"data.{n}": getattr(d, n).copy() for n in SCENE_DATA}
        out.update({f"model.{n}": getattr(m, n).copy() for n in SCENE_MODEL})
        out["time"] = float(d.time)
        return out

    @classmethod
    def drawing(cls, model: Any) -> "Sim6Arm":
        """A copy of a cell for drawing only: ``model`` (a copy of a live cell's, same class) with data of its own,
        set by ``show``. It never moves: ``act`` and ``observe`` raise (``fault``), and nothing on it is a device."""
        import mujoco
        import numpy as np

        self = cls.__new__(cls)
        self._np, self._mj = np, mujoco
        self.model, self.data = model, mujoco.MjData(model)
        self._cam_id = {n: model.camera(n).id for n in CAMERAS}
        self.connected = False
        self.fault = "a drawing copy of a cell: it never moves"
        return self

    def show(self, state: Mapping[str, Any]) -> None:
        """Put a ``scene_state`` of the live cell into this drawing copy. A state that does not fit (a key missing,
        a shape that differs) raises before anything is drawn from it."""
        want = {f"data.{n}" for n in SCENE_DATA} | {f"model.{n}" for n in SCENE_MODEL} | {"time"}
        if set(state) != want:
            raise ValueError(f"a scene state has keys {sorted(want)}, got {sorted(state)}")
        targets = [(getattr(self.data if k.startswith("data.") else self.model, k.split(".", 1)[1]), state[k])
                   for k in sorted(want - {"time"})]
        for dst, src in targets:
            if self._np.shape(src) != dst.shape:
                raise ValueError(f"a scene state does not fit this cell: {dst.shape} against {self._np.shape(src)}")
        for dst, src in targets:
            dst[...] = src
        self.data.time = float(state["time"])

    def camera_names(self) -> tuple[str, ...]:
        return CAMERAS

    def camera_poses(self) -> dict[str, tuple[Any, Any, float]]:
        """name -> (position (3,), rotation (3, 3) camera axes as columns, fovy degrees), in the world frame."""
        d, m = self.data, self.model
        return {n: (d.cam_xpos[i].copy(), d.cam_xmat[i].reshape(3, 3).copy(), float(m.cam_fovy[i]))
                for n, i in self._cam_id.items()}

    def primitives(self) -> list[dict[str, Any]]:
        """Every visible geom as a plain record: kind, centre, rotation, size, colour, layer (0 front, 2 far back)."""
        d, m = self.data, self.model
        kinds = {self._mj.mjtGeom.mjGEOM_SPHERE: "sphere", self._mj.mjtGeom.mjGEOM_BOX: "box",
                 self._mj.mjtGeom.mjGEOM_CAPSULE: "capsule", self._mj.mjtGeom.mjGEOM_CYLINDER: "cylinder"}
        out = []
        for g in range(m.ngeom):
            kind = kinds.get(self._mj.mjtGeom(m.geom_type[g]))
            rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
            if kind is None or rgba[3] <= 0:
                continue
            out.append({"kind": kind, "pos": d.geom_xpos[g].copy(), "mat": d.geom_xmat[g].reshape(3, 3).copy(),
                        "size": m.geom_size[g].copy(), "rgba": rgba.copy(), "layer": int(m.geom_group[g])})
        return out
