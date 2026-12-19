"""Builds a takeover loop on a sim6 arm in sim time, for the takeover tests. Not a test file."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from rplat import slots
from rplat.adapters.robot.sim6 import HOME, SCRIPTED_SPEED, SCRIPTED_WAYPOINTS
from rplat.adapters.teleop._path import JOINTS, Stamper
from rplat.data.session import SessionMeta, SessionReader, SessionWriter
from rplat.rescue.takeover import ScriptedOperator, Takeover, TakeoverLoop, TakeoverSettings
from rplat.safety import System0
from rplat.schema import ActionChunk, ActionPart, ActionSpec, ObservationPart, new_id
from rplat.slots import Policy, Teleop, TeleopReading, check_input
from rplat.station.limits import limits_from_profile, safety_profile
from rplat.station.loop import LoopSettings, SimClock, checkpoint_for

RATE = 50.0
ROLE = "follower"


class Hand(Teleop):
    """A leader with no motors, moved by a scripted hand: from ``start`` it moves toward ``goal`` (once given) at
    ``speed`` rad/s, every reading a fresh time. ``engaged`` and ``values`` can be overridden per reading
    (``script``: reading index -> dict) to feed bad readings. Not registered."""

    FAKE = True

    def __init__(self, clock_ns, start=(0.0,) * 6, speed: float = 1.0):
        self._stamp = Stamper(clock_ns)
        self.clock_ns = clock_ns
        self.pose = np.asarray(start, dtype=float)
        self.goal: np.ndarray | None = None
        self.speed = speed
        self.engaged = True
        self.script: dict[int, dict[str, Any]] = {}
        self.reads = 0
        self._t = None

    def action_spec(self):
        return ActionSpec(
            parts=[ActionPart(arm=ROLE, space="joint_position", reference="absolute", units="rad", components=JOINTS)]
        )

    def connect(self):
        pass

    def disconnect(self):
        pass

    def read(self) -> TeleopReading:
        t = self._stamp.now()
        if self._t is not None and self.goal is not None:
            dt = (t - self._t) / 1e9
            d = self.goal - self.pose
            self.pose = self.pose + np.clip(d, -self.speed * dt, self.speed * dt)
        self._t = t
        over = self.script.get(self.reads, {})
        self.reads += 1
        vals = over.get("values", tuple(float(x) for x in self.pose))
        return TeleopReading(time_ns=over.get("time_ns", t), values=vals, engaged=over.get("engaged", self.engaged))


class Holds(Policy):
    """A policy whose every row is ``pose``. Counts its resets."""

    CAPABILITIES = frozenset({"chunks"})

    def __init__(self, pose=HOME, horizon: int = 10):
        self.pose, self.horizon, self.dt = np.asarray(pose, float), horizon, 1 / RATE
        self.resets = 0
        self.calls = 0

    def observation_spec(self):
        return (ObservationPart(key=f"{ROLE}/joint_states", kind="joint_state", role=ROLE, shape=(6,)),)

    def action_spec(self):
        return ActionSpec(
            parts=[ActionPart(arm=ROLE, space="joint_position", reference="absolute", units="rad", components=JOINTS)]
        )

    def load(self, artifact_path):
        pass

    def reset(self):
        self.resets += 1

    def infer(self, inp):
        check_input(self.observation_spec(), inp)
        self.calls += 1
        return ActionChunk(
            names=self.action_spec().names,
            horizon=self.horizon,
            dt=self.dt,
            data=tuple(float(x) for _ in range(self.horizon) for x in self.pose),
        )


@dataclass
class Rig:
    loop: TakeoverLoop
    machine: Takeover
    robot: Any
    s0: System0
    writer: SessionWriter
    path: Any
    clock: SimClock
    limits: Any
    device: Any

    def run(self, n: int = 1):
        return [self.loop.run_episode() for _ in range(n)]

    def read(self) -> SessionReader:
        self.writer.close()
        return SessionReader(self.path)

    def steps(self) -> list[Any]:
        return [m.data for m in self.read().messages([f"/arm/{ROLE}/control_step"])]


def scripted(speed: float = SCRIPTED_SPEED):
    p = slots.create("policy", "scripted", arm=ROLE, waypoints=SCRIPTED_WAYPOINTS, speed=speed, horizon=10, dt=1 / RATE)
    p.load(None)
    return p


def rig(
    tmp_path,
    *,
    device: str = "sim_leader",
    leader_drive: bool = True,
    operator: ScriptedOperator | None = None,
    episode_s: float = 6.0,
    policy=None,
    sim_latency_s=0.0,
    settings: dict | None = None,
    leader_waypoints=((-0.5805, 0.5563, 0.7620, 1.5817, 0.0, 0.02),),
    on_cue=None,
    s0_teleop: bool = True,
    profile: dict | None = None,
) -> Rig:
    clock = SimClock()
    now_ns = lambda: clock.mono_ns() + clock.offset_ns  # noqa: E731
    robot = slots.create("robot", "sim6", role=ROLE, control_hz=RATE, clock=clock.seconds)
    robot.connect()
    prof = safety_profile(robot.equipment(), {"safe_pose": HOME, **(profile or {})})
    limits = limits_from_profile(prof, robot.equipment())
    if device == "sim_leader":
        dev = slots.create(
            "teleop", "sim_leader", arm=ROLE, waypoints=leader_waypoints, speed=0.8, seed=1, clock_ns=now_ns
        )
    else:
        dev = Hand(now_ns)
    dev.connect()
    if device == "sim_leader":  # resting at home, a little inside the gripper's lower limit (its tremor)
        dev.begin((*HOME[:5], 0.02))
    ses = new_id("ses")
    meta = SessionMeta(
        session_id=ses,
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        planner_adapter="none",
        started_at_ns=now_ns(),
    )
    path = tmp_path / f"{ses}.mcap"
    writer = SessionWriter(path, meta, clock_ns=now_ns)
    holder = {}
    s0 = System0(
        robot,
        limits,
        station_id=meta.station_id,
        workspace_id=meta.workspace_id,
        session_id=ses,
        teleop=dev if s0_teleop and dev.has("leader_sync") else None,
        clock_ns=clock.mono_ns,
        on_event=lambda e: holder["l"].on_system0_event(e) if "l" in holder else None,
    )
    pol = policy or scripted()
    ck = checkpoint_for(
        pol, "scripted" if policy is None else "test", 5, task_id=new_id("task"), workspace_id=meta.workspace_id
    )
    machine = Takeover(
        dev, TakeoverSettings(leader_drive=leader_drive, **(settings or {})), operator=operator, on_cue=on_cue
    )
    loop = TakeoverLoop(
        robot=robot,
        system0=s0,
        policy=pol,
        writer=writer,
        profile=prof,
        settings=LoopSettings(rate_hz=RATE, steps_per_call=5, episode_s=episode_s),
        clock=clock,
        checkpoint=ck,
        threaded=False,
        sim_latency_s=sim_latency_s,
        takeover=machine,
    )
    holder["l"] = loop
    loop.setup()
    return Rig(loop, machine, robot, s0, writer, path, clock, limits, dev)


# ---------------------------------------------------------------- reading a run back

FOLLOWER_WP0 = (-0.5805, 0.5563, 0.7620, 1.5817, 0.0, 0.02)  # the pre-position above the ball, gripper off its limit


def runs(seq) -> list:
    """Consecutive duplicates collapsed: the order things happened in."""
    out: list = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def states(machine: Takeover) -> list[str]:
    return [e["to"] for e in machine.log]


def events(reader: SessionReader, type_: str) -> list[dict]:
    return [e for e in reader.events() if e["type"] == type_]


def ticks(reader: SessionReader) -> list[dict]:
    """One row per control step: step, source, phase, flags, call id, commanded and applied (lists)."""
    cmd = {m.log_time_ns: list(m.data["position"]) for m in reader.messages([f"/arm/{ROLE}/action/commanded"])}
    app = {m.log_time_ns: list(m.data["position"]) for m in reader.messages([f"/arm/{ROLE}/action/applied"])}
    out = []
    for m in reader.messages([f"/arm/{ROLE}/control_step"]):
        d = m.data
        at = d["applied_time"]["sec"] * 1_000_000_000 + d["applied_time"]["nanosec"]
        out.append(
            {
                "step": d["step"],
                "source": d["control_source"],
                "phase": d["takeover_phase"],
                "flags": list(d["flags"]),
                "call": d["policy_call_id"],
                "t": m.log_time_ns,
                "commanded": cmd.get(m.log_time_ns),
                "applied": app.get(at) if at else None,
            }
        )
    return out


def worst_step(rows: list[dict], max_step, key: str = "commanded") -> float:
    """The largest per-joint move between two ticks next to each other where either is not autonomous, as a
    fraction of System 0's max step for that joint."""
    lim = np.asarray(max_step, dtype=float)
    worst = 0.0
    for a, b in zip(rows, rows[1:]):
        if a["phase"] == b["phase"] == "autonomous" or b["step"] != a["step"] + 1:
            continue
        if a[key] is None or b[key] is None:
            continue
        worst = max(worst, float((np.abs(np.asarray(b[key]) - np.asarray(a[key])) / lim).max()))
    return worst


# ---------------------------------------------------------------- the leader's torque


def engaged_when(r: Rig, holds) -> None:
    """Every leader reading says ``engaged`` is ``holds(machine)``: whether the person holds the leader now."""
    real = r.device.read
    r.device.read = lambda: replace(real(), engaged=bool(holds(r.machine)))


def watch_torque(r: Rig, monkeypatch) -> dict[str, list]:
    """Record every leader torque write through System 0 (``writes``: True or False, in order), and for every
    ``takeover_transition`` as it is written: (to, its ``leader_torque`` field, the leader's real torque then)
    (``at``)."""
    seen: dict[str, list] = {"writes": [], "at": []}
    real = System0.leader_torque
    monkeypatch.setattr(System0, "leader_torque", lambda self, on: (seen["writes"].append(on), real(self, on))[1])
    emit = r.machine._emit_raw

    def emit_raw(type_, data, t):
        if type_ == "takeover_transition":
            seen["at"].append((data["to"], data.get("leader_torque"), r.device.torque))
        return emit(type_, data, t)

    r.machine._emit_raw = emit_raw
    return seen
