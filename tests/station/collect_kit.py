"""A control loop on sim6 in sim time with a teleop driver in place of a policy. Not a test file."""

from __future__ import annotations

import os

from loop_kit import RATE, ROLE, Rig

from rplat import slots
from rplat.adapters.robot.sim6 import HOME
from rplat.data.session import SessionMeta, SessionWriter
from rplat.safety import System0
from rplat.schema import new_id
from rplat.station.collect import TeleopDriver, teleop_checkpoint
from rplat.station.limits import limits_from_profile, safety_profile
from rplat.station.loop import ControlLoop, LoopSettings, SimClock

#: How long a stop signal may take to set the latch, in every latch test and stop sweep. 10 ms is the bound, and the
#: proof is measured on the builder's Mac with the load average under 8. GitHub's shared runners (2 vCPUs, noisy
#: neighbours) wake the stop thread late at times, so on CI (``CI`` or ``GITHUB_ACTIONS`` set) the bound is 50 ms
#: (coordinator ruling, approved by Chi). Every behaviour check stays as strict on CI.
CI = bool(os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))
LATCH_MS = 50.0 if CI else 10.0


def teleop_rig(
    tmp_path,
    device,
    *,
    episode_s: float = 1.0,
    stall_s: float = 0.5,
    steps_per_call: int = 2,
    horizon: int = 4,
    threaded: bool = False,
    real: bool = False,
    model: str = "sim6",
    settings: dict | None = None,
) -> Rig:
    from rplat.station.loop import RealClock

    clock = RealClock() if real else SimClock()
    robot = slots.create("robot", model, role=ROLE, control_hz=RATE, clock=clock.seconds)
    robot.connect()
    profile = safety_profile(
        robot.equipment(), {"safe_pose": HOME if model == "sim6" else robot.home_pose, **(settings or {})}
    )
    limits = limits_from_profile(profile, robot.equipment())
    ses = new_id("ses")
    path = tmp_path / f"{ses}.mcap"
    now = lambda: clock.mono_ns() + clock.offset_ns  # noqa: E731
    meta = SessionMeta(
        session_id=ses,
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="teleop",
        planner_adapter="none",
        started_at_ns=now(),
    )
    writer = SessionWriter(path, meta, clock_ns=now)
    holder = {}
    kw = {} if clock.real else {"clock_ns": clock.mono_ns}
    s0 = System0(
        robot,
        limits,
        station_id=meta.station_id,
        workspace_id=meta.workspace_id,
        session_id=ses,
        on_event=lambda e: holder["l"].on_system0_event(e) if "l" in holder else None,
        **kw,
    )
    if not real and hasattr(device, "_stamp"):
        device._stamp.clock_ns = now  # a device in sim time reads the loop's clock
    device.connect()
    max_step = {n.split("/", 1)[1]: s for n, s in zip(limits.joint_order, limits.max_step)}
    max_speed = {n.split("/", 1)[1]: s for n, s in zip(limits.joint_order, limits.max_speed)}
    driver = TeleopDriver(
        device,
        arm=ROLE,
        joints=[j.name for j in robot.equipment().arms[0].joints],
        horizon=horizon,
        dt=1 / RATE,
        clock_ns=now,
        stall_s=stall_s,
        max_step=max_step,
        max_speed=max_speed,
        steps_per_call=steps_per_call,
    )
    ck = teleop_checkpoint(driver, "test", steps_per_call, task_id=new_id("task"), workspace_id=meta.workspace_id)
    loop = ControlLoop(
        robot=robot,
        system0=s0,
        policy=driver,
        writer=writer,
        profile=profile,
        settings=LoopSettings(rate_hz=RATE, steps_per_call=steps_per_call, episode_s=episode_s),
        clock=clock,
        checkpoint=ck,
        threaded=threaded,
        control_source="human",
        record_checkpoint=False,
        tick_guard=driver.guard,
    )
    holder["l"] = loop
    loop.setup()
    r = Rig(loop, robot, s0, writer, path, clock, profile)
    r.driver = driver
    return r
