"""A small control loop for sim6 tests: scripted policy through System 0, sim clock, no recording."""

from __future__ import annotations

import numpy as np

from rplat import slots
from rplat.adapters.robot.sim6 import HOME, SCRIPTED_SPEED, SCRIPTED_WAYPOINTS
from rplat.safety import SafetyLimits, System0
from rplat.slots import PolicyInput

ARM = "follower"
HZ = 50.0
DT = 1 / HZ
STEPS_PER_CALL = 5
HORIZON = 10


class SimClock:
    """The station clock on sim time: the loop moves it one control period per tick."""

    def __init__(self, ns: int = 1_000_000_000):
        self.ns = ns

    def __call__(self) -> int:
        return self.ns

    def seconds(self) -> float:
        return self.ns / 1e9

    def tick(self, s: float) -> None:
        self.ns += round(s * 1e9)


def make_station(seed_clock: SimClock | None = None, control_hz: float = HZ):
    clock = seed_clock or SimClock()
    robot = slots.create("simulator", "mujoco", clock=clock.seconds).build(
        {"robot": "sim6", "arm": ARM, "control_hz": control_hz}
    )
    robot.connect()
    limits = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=0.5, max_step=0.1, max_speed=3.0, safe_pose=HOME)
    s0 = System0(robot, limits, clock_ns=clock)
    policy = slots.create(
        "policy",
        "scripted",
        arm=ARM,
        joints=robot.joint_names,
        waypoints=SCRIPTED_WAYPOINTS,
        speed=SCRIPTED_SPEED,
        horizon=HORIZON,
        dt=1 / control_hz,
    )
    return clock, robot, s0, policy


def run_scripted(robot, s0, policy, clock, ticks: int, initial_condition=None, on_tick=None, control_hz: float = HZ):
    """Reset the scene through System 0, then ``ticks`` control ticks of the scripted policy through System 0.
    Returns the list of applied actions. ``on_tick(i)`` runs after each command."""
    dt = 1 / control_hz
    applied = []
    with s0.running():
        policy.reset()
        s0.scene_reset(initial_condition)
        chunk, offset = None, 0
        for i in range(ticks):
            clock.tick(dt)
            if chunk is None or offset >= STEPS_PER_CALL:
                obs = robot.observe()
                chunk = policy.infer(PolicyInput({policy.state_key: obs.joints}, time_ns=clock()))
                offset = 0
            step = s0.command(np.asarray(chunk.row(offset)))
            applied.append(step.applied)
            offset += 1
            if on_tick:
                on_tick(i)
    return applied
