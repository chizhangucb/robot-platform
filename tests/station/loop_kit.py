"""Builds a control loop on a sim6 arm in sim time, for the loop tests. Not a test file."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rplat import slots
from rplat.adapters.robot.sim6 import HOME, SCRIPTED_SPEED, SCRIPTED_WAYPOINTS
from rplat.data.session import SessionMeta, SessionReader, SessionWriter
from rplat.safety import System0
from rplat.schema import ActionChunk, ActionPart, ActionSpec, ObservationPart, new_id
from rplat.slots import Policy, check_input
from rplat.station.limits import limits_from_profile, safety_profile
from rplat.station.loop import ControlLoop, LoopSettings, SimClock, checkpoint_for

RATE = 50.0
ROLE = "follower"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def scripted(horizon: int = 10, speed: float = SCRIPTED_SPEED):
    p = slots.create(
        "policy", "scripted", arm=ROLE, waypoints=SCRIPTED_WAYPOINTS, speed=speed, horizon=horizon, dt=1 / RATE
    )
    p.load(None)
    return p


class Counting(Policy):
    """Holds a pose; counts its calls since the last reset and writes that count into every row's gripper column,
    so a recorded command shows whether state crossed an episode."""

    CAPABILITIES = frozenset({"chunks"})

    def __init__(self, pose=HOME, horizon: int = 10, space: str = "joint_position", reference: str = "absolute"):
        self.pose, self.horizon, self.dt = np.asarray(pose, float), horizon, 1 / RATE
        self.space, self.reference = space, reference
        self.calls = 0
        self.resets = 0
        self.inputs: list[Any] = []

    def observation_spec(self):
        return (ObservationPart(key=f"{ROLE}/joint_states", kind="joint_state", role=ROLE, shape=(6,)),)

    def action_spec(self):
        return ActionSpec(
            parts=[ActionPart(arm=ROLE, space=self.space, reference=self.reference, units="rad", components=JOINTS)]
        )

    def load(self, artifact_path):
        pass

    def reset(self):
        self.calls = 0
        self.resets += 1

    def row(self, i: int) -> np.ndarray:
        r = self.pose.copy()
        r[5] = 0.01 * self.calls
        return r

    def infer(self, inp):
        check_input(self.observation_spec(), inp)
        self.inputs.append(inp)
        self.calls += 1
        rows = [self.row(i) for i in range(self.horizon)]
        return ActionChunk(
            names=self.action_spec().names,
            horizon=self.horizon,
            dt=self.dt,
            data=tuple(float(x) for x in np.concatenate(rows)),
        )


@dataclass
class Rig:
    loop: ControlLoop
    robot: Any
    s0: System0
    writer: SessionWriter
    path: Any
    clock: SimClock
    profile: dict

    def read(self) -> SessionReader:
        return SessionReader(self.path)


def rig(
    tmp_path,
    policy=None,
    *,
    steps_per_call: int = 5,
    episode_s: float = 1.0,
    settings: dict | None = None,
    sim_latency_s=0.0,
    sensors: bool = False,
    auto_home: bool = True,
) -> Rig:
    clock = SimClock()
    robot = slots.create("robot", "sim6", role=ROLE, control_hz=RATE, clock=clock.seconds)
    robot.connect()
    sens = None
    if sensors:
        sens = slots.create("sensors", "sim", robot=robot, rate_hz=RATE, clock=clock.seconds)
        sens.open()
    profile = safety_profile(robot.equipment(), {"safe_pose": HOME, **(settings or {})})
    limits = limits_from_profile(profile, robot.equipment())
    path = tmp_path / f"{new_id('ses')}.mcap"
    ses = new_id("ses")
    meta = SessionMeta(
        session_id=ses,
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        planner_adapter="none",
        started_at_ns=clock.mono_ns() + clock.offset_ns,
    )
    writer = SessionWriter(path, meta, clock_ns=lambda: clock.mono_ns() + clock.offset_ns)
    holder = {}
    s0 = System0(
        robot,
        limits,
        station_id=meta.station_id,
        workspace_id=meta.workspace_id,
        session_id=ses,
        clock_ns=clock.mono_ns,
        on_event=lambda e: holder["l"].on_system0_event(e) if "l" in holder else None,
    )
    pol = policy or scripted()
    ck = checkpoint_for(
        pol,
        "scripted" if policy is None else "test",
        steps_per_call,
        task_id=new_id("task"),
        workspace_id=meta.workspace_id,
    )
    loop = ControlLoop(
        robot=robot,
        system0=s0,
        policy=pol,
        writer=writer,
        profile=profile,
        settings=LoopSettings(rate_hz=RATE, steps_per_call=steps_per_call, episode_s=episode_s, auto_home=auto_home),
        clock=clock,
        checkpoint=ck,
        sensors=sens,
        threaded=False,
        sim_latency_s=sim_latency_s,
    )
    holder["l"] = loop
    loop.setup()
    return Rig(loop, robot, s0, writer, path, clock, profile)


def control_steps(reader: SessionReader) -> list[Any]:
    return [m for m in reader.messages([f"/arm/{ROLE}/control_step"])]


def topic(reader: SessionReader, name: str) -> list[Any]:
    return list(reader.messages([name]))
