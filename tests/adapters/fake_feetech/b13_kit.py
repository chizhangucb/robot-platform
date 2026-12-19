"""Shared pieces for the B13 SO-101 tests: real-flagged adapters on the fake Feetech bus, start tokens, limits.

``BenchSO101`` and ``BenchLeader`` run the real adapters' code on ``FakeFeetechBus`` and do not state ``FAKE``, so
System 0 treats them exactly as real hardware: it needs a station, a workspace, the real clocks and a start token.
Not a test file.
"""

from __future__ import annotations

import time

from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION, FakeFeetechBus
from rplat.adapters.robot._feetech import FeetechBus
from rplat.adapters.robot.so101 import SO101Robot
from rplat.adapters.teleop.so101_leader import SO101Leader
from rplat.safety import SafetyLimits
from rplat.schema import StartToken, new_id


class BenchSO101(SO101Robot):
    """The real follower adapter on a fake bus. Not a fake: no ``FAKE = True`` of its own."""

    def __init__(self, bus: FakeFeetechBus, **kw):
        self.fake_bus = bus
        super().__init__(bus.usb_serial, FAKE_CALIBRATION, **kw)

    def _open_bus(self, on_event):
        return FeetechBus(self.fake_bus.reopen(), on_event=on_event)


class BenchLeader(SO101Leader):
    """The real leader adapter on a fake bus. Not a fake."""

    def __init__(self, bus: FakeFeetechBus, **kw):
        self.fake_bus = bus
        super().__init__(bus.usb_serial, FAKE_CALIBRATION, **kw)

    def _open_bus(self, on_event):
        return FeetechBus(self.fake_bus.reopen(), on_event=on_event)


class EveryStation(dict):
    """Station id -> store key, where every station names the same store (spent start tokens kept in one place)."""

    def __init__(self, key):
        super().__init__()
        self.key = key

    def get(self, station_id, default=None):
        return self.key


def token(station_id: str, workspace_id: str, session_id: str | None = None) -> StartToken:
    now = time.time_ns()
    return StartToken(
        workspace_id=workspace_id,
        station_id=station_id,
        member_id=new_id("mem"),
        session_id=session_id,
        method="station_button",
        issued_at_ns=now - 1,
        expires_at_ns=now + 60_000_000_000,
    )


def limits(robot, **kw) -> SafetyLimits:
    kw.setdefault("watchdog_s", 1.0)
    kw.setdefault("max_step", 0.05)
    kw.setdefault("max_speed", 2.0)
    return SafetyLimits.from_equipment(robot.equipment(), **kw)


def rad_per_tick() -> float:
    import math

    return 2 * math.pi / 4096


# ---------------------------------------------------------------- the takeover flow on two fake buses

RATE = 30.0
HOLD = (0.3, -0.2, 0.4, 0.1, 0.0, 0.3)  # where the policy keeps the follower
HAND = (0.1, 0.1, 0.2, -0.1, 0.1, 0.5)  # where the person's hand takes the leader once it is released
FULL = [
    "sync",
    "cued",
    "blend_in",
    "takeover_start",
    "correcting",
    "handback",
    "wait_policy",
    "policy_reset",
    "blend_out",
    "autonomous",
]


def holds_policy(role: str):
    """A policy whose every row is ``HOLD``."""
    from rplat.schema import ActionChunk, ActionPart, ActionSpec, ObservationPart
    from rplat.slots import Policy, check_input
    from rplat.adapters.robot._feetech import JOINTS

    class _Holds(Policy):
        CAPABILITIES = frozenset({"chunks"})

        def __init__(self):
            self.horizon, self.dt = 10, 1 / RATE

        def observation_spec(self):
            return (ObservationPart(key=f"{role}/joint_states", kind="joint_state", role=role, shape=(6,)),)

        def action_spec(self):
            return ActionSpec(
                parts=[
                    ActionPart(arm=role, space="joint_position", reference="absolute", units="rad", components=JOINTS)
                ]
            )

        def load(self, artifact_path):
            pass

        def reset(self):
            pass

        def infer(self, inp):
            check_input(self.observation_spec(), inp)
            return ActionChunk(
                names=self.action_spec().names,
                horizon=self.horizon,
                dt=self.dt,
                data=tuple(float(x) for _ in range(self.horizon) for x in HOLD),
            )

    return _Holds()


def ticks_of(pose):
    from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION
    from rplat.adapters.robot._feetech import parse_calibration

    return {j.servo: j.to_tick(v) for j, v in zip(parse_calibration(FAKE_CALIBRATION), pose)}


def _holding() -> bool:
    return True


def run_takeover(
    tmp_path,
    *,
    operator=(1.0, 1.5),
    episode_s: float = 7.0,
    max_step: float = 0.05,
    hand_speed_rad_s: float = 0.4,
    on_cue=None,
    script=None,
    pedal=_holding,
    leader_drive: bool = True,
    hand=HAND,
):
    """One episode on a real clock: the real-flagged SO-101 follower and leader adapters, each on its own fake bus,
    System 0 holding both (so a start token is needed), a policy holding ``HOLD``, and a scripted person taking the
    arm over ``operator[0]`` s in and handing back after ``operator[1]`` s of correcting. ``script(machine, leader)``
    runs once before the episode (a pedal, a request). The leader's ``pedal`` is held down throughout unless given
    (``None``: no pedal, so no engaged signal). The person's hand takes the leader toward ``hand``. Returns everything a test or the live proof reads."""
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.rescue.takeover import ScriptedOperator, Takeover, TakeoverLoop, TakeoverSettings, handover_report
    from rplat.safety import System0
    from rplat.station.limits import limits_from_profile, safety_profile
    from rplat.station.loop import LoopSettings, RealClock, checkpoint_for

    follower_bus = FakeFeetechBus.so101(torque=False, usb_serial="FAKE-FOLLOWER-0001")
    leader_bus = FakeFeetechBus.so101(torque=False, usb_serial="FAKE-LEADER-0001")
    leader_bus.hand_to(ticks_of(hand), hand_speed_rad_s / rad_per_tick())
    robot = BenchSO101(follower_bus, rate_hz=RATE)
    leader = BenchLeader(leader_bus, arm="follower", pedal=pedal)
    robot.connect()
    leader.connect()
    prof = safety_profile(
        robot.equipment(), {"safe_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.05], "max_step": max_step, "watchdog_s": 0.5}
    )
    lim = limits_from_profile(prof, robot.equipment())
    clock = RealClock()
    now_ns = lambda: clock.mono_ns() + clock.offset_ns  # noqa: E731
    sta, ws, ses = new_id("sta"), new_id("ws"), new_id("ses")
    meta = SessionMeta(
        session_id=ses,
        workspace_id=ws,
        station_id=sta,
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        planner_adapter="none",
        started_at_ns=now_ns(),
    )
    path = tmp_path / f"{ses}.mcap"
    writer = SessionWriter(path, meta, clock_ns=now_ns)
    holder = {}
    s0_log: list[dict] = []

    def on_event(e):
        s0_log.append(dict(e))
        if "loop" in holder:
            holder["loop"].on_system0_event(e)

    s0 = System0(robot, lim, station_id=sta, workspace_id=ws, session_id=ses, teleop=leader, on_event=on_event)
    pol = holds_policy("follower")
    ck = checkpoint_for(pol, "test", 5, task_id=new_id("task"), workspace_id=ws)
    machine = Takeover(
        leader, TakeoverSettings(leader_drive=leader_drive), operator=ScriptedOperator(*operator), on_cue=on_cue
    )
    tokens = []

    def token_for(i):
        tokens.append(token(sta, ws, ses))
        return tokens[-1]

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
        token_for=token_for,
        takeover=machine,
    )
    holder["loop"] = loop
    loop.setup()
    if script is not None:
        script(machine, leader)
    try:
        result = loop.run_episode()
    finally:
        writer.close()
    return {
        "result": result,
        "s0": s0,
        "s0_log": s0_log,
        "machine": machine,
        "robot": robot,
        "leader": leader,
        "follower_bus": follower_bus,
        "leader_bus": leader_bus,
        "limits": lim,
        "tokens": tokens,
        "report": handover_report(path, lim.max_step),
        "path": path,
    }
