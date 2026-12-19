"""PR 26 review round 2: every guard sits right before the action it guards. Each finding and probe as a test."""

import dataclasses
import inspect
import sys
import threading

import numpy as np
import pytest
from loop_kit import RATE, ROLE, Counting, rig, topic

from rplat.adapters.robot.sim6 import HOME
from rplat.safety import reset_stations
from rplat.schema import InitialCondition, PredictedStates
from rplat.slots import Observation
from rplat.station.executor import LoadRefused, PolicyError
from rplat.station.limits import safety_profile
from rplat.station.loop import ControlLoop
from rplat.station.startpose import StartPoseBlocked


def ic():
    return InitialCondition(seed=0, arm_start={ROLE: list(HOME)})


@pytest.fixture(autouse=True)
def clean():
    reset_stations()
    switch = sys.getswitchinterval()
    yield
    sys.setswitchinterval(switch)
    reset_stations()


# ---------------------------------------------------------------- 1. the deadline is the last check, strict


def test_a_row_exactly_at_its_deadline_is_held(tmp_path):
    # rows and ticks line up in sim time, so a row's deadline is its tick plus half a row (10 ms): jumping exactly
    # 10 ms between the pick and the command lands on the deadline itself
    r = rig(tmp_path, Counting(), episode_s=0.2)
    pick = r.loop.executor.pick

    def at_deadline(*a, **kw):
        pk = pick(*a, **kw)
        if pk.target is not None:
            r.clock.ns = pk.deadline_ns - r.clock.offset_ns
        return pk

    r.loop.executor.pick = at_deadline
    r.loop.run_episode(ic())
    r.writer.close()
    frames = [f for f in r.read().frames() if f.control_source == "policy"]
    assert frames and all("stale" in f.flags for f in frames)


def _force_rig(tmp_path, delays):
    """A loop whose System 0 reads a force sensor; ``delays(n)`` is how long the n-th force read takes (s).
    Returns the rig, the loop and the read counter (``n["reads"]``)."""
    from rplat.data.session import SessionWriter
    from rplat.safety import System0
    from rplat.schema import new_id
    from rplat.station.limits import limits_from_profile

    r = rig(tmp_path, Counting(), episode_s=0.4)
    r.loop.close()
    meta = r.writer.meta
    r.writer.close()
    r.path = tmp_path / "force.mcap"
    r.writer = SessionWriter(r.path, dataclasses.replace(meta, session_id=new_id("ses")), clock_ns=r.loop._now)
    profile = dict(r.profile, max_force=10.0)
    n = {"reads": 0}

    def force():
        n["reads"] += 1
        r.clock.tick(delays(n["reads"]))
        return 0.0

    s0 = System0(
        r.robot,
        limits_from_profile(profile, r.robot.equipment()),
        station_id=r.s0.station_id,
        workspace_id=r.s0.workspace_id,
        clock_ns=r.clock.mono_ns,
        force=force,
    )
    loop = ControlLoop(
        robot=r.robot,
        system0=s0,
        policy=Counting(),
        writer=r.writer,
        profile=profile,
        settings=r.loop.settings,
        clock=r.clock,
        checkpoint=r.loop.checkpoint,
        threaded=False,
    )
    loop.setup()
    return r, loop, n


def test_a_system0_that_is_slow_every_tick_gets_a_margin_and_rows_never_reach_the_arm_late(tmp_path):
    # every force read takes 12 ms: past half a row (10 ms). The loop measures System 0's cost and holds rows it
    # cannot deliver in time instead of sending them late
    r, loop, _ = _force_rig(tmp_path, lambda i: 0.012)
    loop.run_episode(ic())
    loop.close()
    r.writer.close()
    ev = r.read().events()
    assert not [e for e in ev if e["type"] == "row_sent_late"]
    frames = [f for f in r.read().frames() if f.control_source == "policy"]
    assert frames and all("stale" in f.flags for f in frames)  # held: System 0 is too slow for these rows
    cost = next(e for e in ev if e["type"] == "control_loop")["data"]["system0_ms"]
    assert cost["p50"] >= 12.0  # the measured cost is stored with the loop timing


def test_a_one_off_slow_check_inside_system0_cannot_land_a_row_late(tmp_path):
    # the first force read after the episode opens takes 15 ms, once, with nothing slow before it: the loop's own
    # check passes and its margin is near zero. System 0 checks the deadline again after the force read (API v2,
    # ADR 0014), holds, and the loop records the row as stale. Nothing reaches the arm late.
    state = {"n": None}

    def delays(i):
        return 0.015 if i == state["n"] else 0.0

    r, loop, reads = _force_rig(tmp_path, delays)
    pick = loop.executor.pick

    def arm(*a, **kw):
        pk = pick(*a, **kw)
        if pk.target is not None and state["n"] is None:
            state.update(n=reads["reads"] + 1, deadline=pk.deadline_ns, call=pk.call_id, offset=pk.offset)
        return pk

    loop.executor.pick = arm
    res = loop.run_episode(ic())
    loop.close()
    r.writer.close()
    rd = r.read()
    frames = [f for f in rd.frames() if f.control_source == "policy"]
    armed = [f for f in frames if f.policy_call_id == state["call"] and f.chunk_offset == state["offset"]]
    assert armed and "stale" in armed[0].flags  # refused inside System 0
    assert loop.s0.counts["stale"] >= 1
    assert not [e for e in rd.events() if e["type"] == "row_sent_late"] and "sent_late" not in res.flags
    sent = [f for f in armed if "stale" not in f.flags]
    assert all(f.applied_time_ns < state["deadline"] for f in sent)


def test_a_write_that_returns_past_its_deadline_is_recorded(tmp_path):
    # the backstop: System 0's deadline guards when the write starts; a bus write that itself takes 15 ms returns
    # late, and the loop records that with both times
    r = rig(tmp_path, Counting(), episode_s=0.2)
    pick, read_clock = r.loop.executor.pick, r.s0._clock_ns
    state = {"armed": False, "sent": None, "done": False}

    def arm(*a, **kw):
        pk = pick(*a, **kw)
        if pk.target is not None and not state["armed"]:
            state.update(armed=True, sent=len(r.robot.sent))
        return pk

    def slow_write_clock():
        if state["armed"] and not state["done"] and len(r.robot.sent) > state["sent"]:
            state["done"] = True
            r.clock.tick(0.015)  # the first clock read after the write: the write took 15 ms
        return read_clock()

    r.loop.executor.pick = arm
    r.s0._clock_ns = slow_write_clock
    res = r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    late = [e["data"] for e in r.read().events() if e["type"] == "row_sent_late"]
    assert len(late) == 1 and late[0]["written_ns"] > late[0]["deadline_ns"] > late[0]["issued_ns"]
    assert res.flags.get("sent_late") == 1


# ---------------------------------------------------------------- 2. the pose gate on the first executed row


def test_first_policy_command_after_a_stale_opening_tick_rechecks_the_pose(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.08)
    pick, observe = r.loop.executor.pick, r.robot.observe
    state = {"pushed": False, "delayed": False}

    def pushed_observe():
        obs = observe()
        q = np.array(obs.joints, float)
        if state["pushed"]:
            q[0] += 0.2
        return Observation(t=obs.t, joints=q, extra=obs.extra)

    def late_first_pick(*a, **kw):
        pk = pick(*a, **kw)
        if pk.target is not None:
            if not state["delayed"]:
                state["delayed"] = True
                r.clock.tick(0.015)  # the opening row misses its deadline and is held (stale)
            else:
                state["pushed"] = True  # the arm is pushed after that hold, before the next row goes out
        return pk

    r.robot.observe = pushed_observe
    r.loop.executor.pick = late_first_pick
    with pytest.raises(StartPoseBlocked):
        r.loop.run_episode(ic())
    r.writer.close()
    frames = [f for f in r.read().frames() if f.control_source == "policy"]
    assert len(frames) == 1 and "stale" in frames[0].flags  # the held opening tick; no policy row went out
    ends = [e["data"]["reason"] for e in r.read().events() if e["type"] == "episode_end"]
    assert ends == ["aborted"]


def test_a_push_before_the_opening_row_blocks_it(tmp_path):
    # the reviewer's probe as written: pushed while the opening row is picked; the gate in front of the command
    # catches it, so the episode's first policy row never goes out
    r = rig(tmp_path, Counting(), episode_s=0.08)
    pick, observe = r.loop.executor.pick, r.robot.observe
    state = {"pushed": False}

    def pushed_observe():
        obs = observe()
        q = np.array(obs.joints, float)
        if state["pushed"]:
            q[0] += 0.2
        return Observation(t=obs.t, joints=q, extra=obs.extra)

    def push_on_pick(*a, **kw):
        pk = pick(*a, **kw)
        if pk.target is not None:
            r.clock.tick(0.015)
            state["pushed"] = True
        return pk

    r.robot.observe = pushed_observe
    r.loop.executor.pick = push_on_pick
    with pytest.raises(StartPoseBlocked):
        r.loop.run_episode(ic())
    r.writer.close()
    assert not [f for f in r.read().frames() if f.control_source == "policy"]


# ---------------------------------------------------------------- 3. the switch interval always comes back


FAULTS = [
    "normal",
    "scene",
    "read",
    "command",
    "finish",
    "pose",
    "warmup",
    "reset",
    "start",
    "stop",
    "clock_before_try",
    "stop_clock",
]


@pytest.mark.parametrize("fault", FAULTS)
def test_the_switch_interval_is_restored_whatever_fails(tmp_path, fault):
    r = rig(tmp_path, Counting(), episode_s=0.06)
    before = sys.getswitchinterval()

    def fail(*a, **kw):
        raise RuntimeError("injected " + fault)

    if fault == "scene":
        r.s0.scene_reset = fail
    if fault == "read":
        read = r.loop._read
        r.loop._read = lambda record=True: fail() if record else read(record)
    if fault == "command":
        r.s0.command = fail
    if fault == "finish":
        r.loop._finish = fail
    if fault == "pose":
        r.loop.start_pose = dataclasses.replace(r.loop.start_pose, pose=tuple(np.array(HOME) + 0.3))
    if fault == "warmup":
        r.loop._warm_up = fail
    if fault == "reset":
        r.loop.settings = dataclasses.replace(r.loop.settings, warm_up=False)
        r.loop.executor.reset = fail
    if fault == "start":
        r.s0.start = fail
    mono = r.clock.mono_ns
    if fault == "clock_before_try":
        r.clock.mono_ns = lambda: fail() if sys.getswitchinterval() != before else mono()
    if fault == "stop_clock":
        s0_clock = r.s0._clock_ns
        r.s0._clock_ns = lambda: fail() if inspect.currentframe().f_back.f_code.co_name == "stop" else s0_clock()
    original_stop = r.s0.stop
    if fault == "stop":
        on_event = r.s0._user_event

        def bad_event(event):
            on_event(event)
            if event["type"] == "motion_stopped":
                fail()

        r.s0._user_event = bad_event
    try:
        try:
            r.loop.run_episode(ic())
        except (RuntimeError, StartPoseBlocked):
            pass
        assert sys.getswitchinterval() == before
    finally:
        r.clock.mono_ns = mono
        original_stop()
        r.loop.close()
        r.writer.close()


# ---------------------------------------------------------------- 4. every reply recorded, unused ones marked


def test_a_reply_that_arrives_after_the_episode_is_recorded_on_close_and_marked_unused(tmp_path):
    from rplat.data.session import SessionMeta, SessionReader, SessionWriter
    from rplat.safety import System0
    from rplat.schema import new_id
    from rplat.station.limits import limits_from_profile
    from rplat.station.loop import LoopSettings, RealClock, checkpoint_for
    from rplat import slots

    release, started = threading.Event(), threading.Event()

    class Slow(Counting):
        CAPABILITIES = Counting.CAPABILITIES | {"predicted_futures"}

        def infer(self, i):
            if self.calls == 1:  # the episode's second call runs past its last tick
                started.set()
                assert release.wait(5)
            ch = super().infer(i)
            return ch.model_copy(
                update={"predicted_states": PredictedStates(names=ch.names, horizon=ch.horizon, dt=ch.dt, data=ch.data)}
            )

    clock = RealClock()
    robot = slots.create("robot", "sim6", role=ROLE, control_hz=RATE, clock=clock.seconds)
    robot.connect()
    profile = safety_profile(robot.equipment(), {"safe_pose": HOME})
    sm = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        planner_adapter="none",
        started_at_ns=clock.mono_ns() + clock.offset_ns,
    )
    path = tmp_path / "s.mcap"
    writer = SessionWriter(path, sm, clock_ns=lambda: clock.mono_ns() + clock.offset_ns)
    s0 = System0(
        robot, limits_from_profile(profile, robot.equipment()), station_id=sm.station_id, workspace_id=sm.workspace_id
    )
    p = Slow()
    ck = checkpoint_for(p, "test", 5, task_id=new_id("task"), workspace_id=sm.workspace_id)
    loop = ControlLoop(
        robot=robot,
        system0=s0,
        policy=p,
        writer=writer,
        profile=profile,
        clock=clock,
        checkpoint=ck,
        settings=LoopSettings(rate_hz=RATE, steps_per_call=5, episode_s=0.2),
        threaded=True,
    )
    loop.setup()
    try:
        loop.run_episode(ic())
        assert started.wait(1)
        release.set()
        loop.close()
        calls = loop.executor._calls[:]
        writer.close()
        rd = SessionReader(path)
        chunks = {m.data["policy_call_id"] for m in rd.messages(["/policy/chunk"])}
        futures = {m.data["policy_call_id"] for m in rd.messages(["/policy/predicted_states"])}
        done = {c.call_id for c in calls if c.chunk is not None}
        assert done and done <= chunks and done <= futures
        assert all(c.recorded for c in calls if c.chunk is not None)
        unused = [e["data"] for e in rd.events() if e["type"] == "chunk_unused"]
        frames = list(rd.frames())
        ran = {f.policy_call_id for f in frames if f.control_source == "policy" and "stale" not in f.flags}
        assert {u["policy_call_id"] for u in unused} == chunks - ran
        assert calls[-1].call_id in {u["policy_call_id"] for u in unused}
    finally:
        release.set()
        loop.close()
        writer.close()


def test_replies_left_from_an_episode_are_recorded_before_the_next_reset(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.2, sim_latency_s=lambda i: 0.0)
    r.loop.run_episode(ic())
    # an extra reply that came back after the last tick (as a slow call would)
    from rplat.slots import PolicyInput

    r.loop.executor.request(
        PolicyInput(observations={f"{ROLE}/joint_states": np.zeros(6)}),
        obs_ns=r.loop._now(),
        anchor=np.zeros(6),
        consumed=(),
    )
    extra = r.loop.executor._calls[-1].call_id
    r.loop.run_episode(ic())
    r.writer.close()
    rd = r.read()
    assert extra in {m.data["policy_call_id"] for m in topic(rd, "/policy/chunk")}
    assert extra in {e["data"]["policy_call_id"] for e in rd.events() if e["type"] == "chunk_unused"}


# ---------------------------------------------------------------- 5. the first call's timeout before opening


def test_a_first_reply_after_its_timeout_never_opens_the_episode(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.04, sim_latency_s=0.12)
    r.loop.settings = dataclasses.replace(r.loop.settings, first_call_timeout_s=0.1)
    with pytest.raises(PolicyError, match="more than 0.1 s"):
        r.loop.run_episode(ic())
    r.writer.close()
    assert not [e for e in r.read().events() if e["type"] == "episode_start"]
    assert not [f for f in r.read().frames() if f.control_source == "policy"]


# ---------------------------------------------------------------- reviewer probes kept as tests


@pytest.mark.parametrize(
    "key,value", [("max_speed", 0.01), ("max_step", 0.001), ("watchdog_s", 0.2), ("safe_pose_tol", 0.001)]
)
def test_a_profile_other_than_system0s_is_refused(tmp_path, key, value):
    r = rig(tmp_path, Counting(), episode_s=0.06)
    profile = safety_profile(r.robot.equipment(), {"safe_pose": HOME, key: value})
    try:
        with pytest.raises(LoadRefused, match="other limits"):
            ControlLoop(
                robot=r.robot,
                system0=r.s0,
                policy=r.loop.policy,
                writer=r.writer,
                profile=profile,
                settings=r.loop.settings,
                clock=r.clock,
                checkpoint=r.loop.checkpoint,
                threaded=False,
            )
    finally:
        r.loop.close()
        r.writer.close()


def test_motor_writes_come_only_from_system0(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.08)
    writes = []
    for name in ("act", "reset_scene"):
        original = getattr(r.robot, name)

        def guard(*a, _name=name, _original=original, **kw):
            caller = inspect.currentframe().f_back.f_globals["__name__"]
            assert caller == "rplat.safety.system0", (_name, caller)
            writes.append(_name)
            return _original(*a, **kw)

        setattr(r.robot, name, guard)
    try:
        r.loop.run_episode(ic())
        assert "act" in writes and "reset_scene" in writes
    finally:
        r.loop.close()
        r.writer.close()
