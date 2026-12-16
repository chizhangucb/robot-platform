"""S2 (CHI-983): a session of several episodes on sim6 or sim7 keeps going when an episode ends with a joint a hair
past its limit (MuJoCo settles a joint held at its limit a few mrad past it). The motion gate lets a simulated arm
read up to its stated ``JOINT_LIMIT_SLACK`` past a limit; a real arm's limits are never loosened, commands are still
clipped to the limits, and the reset move (auto-home) asks System 0 for nothing faster than its speed limit."""
import math

import numpy as np
import pytest
from loop_kit import RATE, ROLE

from rplat import slots
from rplat.adapters.robot.sim6 import JOINT_LIMIT_SLACK, Sim6Arm
from rplat.data.index import Index
from rplat.data.session import SessionMeta, SessionReader, SessionWriter
from rplat.platform import Platform
from rplat.safety import GateRefused, SafetyLimits, SafetyPartMissing, System0, reset_stations
from rplat.safety.system0 import MAX_SIM_LIMIT_SLACK
from rplat.schema import ActionChunk, ActionPart, ActionSpec, InitialCondition, ObservationPart, new_id
from rplat.slots import Policy, TeleopReading, check_input
from rplat.station import snapshot as snap
from rplat.station.collect import collect_sim_session
from rplat.station.discovery import SimWiring
from rplat.station.limits import limits_from_profile, safety_profile
from rplat.station.loop import ControlLoop, LoopSettings, SimClock, checkpoint_for
from rplat.station.startpose import HOME_MAX_S, StartPose, StartPoseBlocked

WS = new_id("ws")


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


class Holds(Policy):
    """Holds one pose, whatever it reads."""

    CAPABILITIES = frozenset({"chunks"})

    def __init__(self, names, pose, horizon=10):
        self.names, self.pose, self.horizon, self.dt = tuple(names), np.asarray(pose, float), horizon, 1 / RATE

    def observation_spec(self):
        return (ObservationPart(key=f"{ROLE}/joint_states", kind="joint_state", role=ROLE, shape=(len(self.names),)),)

    def action_spec(self):
        return ActionSpec(parts=[ActionPart(arm=ROLE, space="joint_position", reference="absolute", units="rad",
                                            components=self.names)])

    def load(self, artifact_path):
        pass

    def reset(self):
        pass

    def infer(self, inp):
        check_input(self.observation_spec(), inp)
        return ActionChunk(names=self.action_spec().names, horizon=self.horizon, dt=self.dt,
                           data=tuple(float(x) for _ in range(self.horizon) for x in self.pose))


def bench(tmp_path, model, *, settings=None, policy=None, episode_s=1.5):
    clock = SimClock()
    robot = slots.create("robot", model, role=ROLE, control_hz=RATE, clock=clock.seconds)
    robot.connect()
    eq = robot.equipment()
    profile = safety_profile(eq, {"safe_pose": robot.home_pose, **(settings or {})})
    limits = limits_from_profile(profile, eq)
    meta = SessionMeta(session_id=new_id("ses"), workspace_id=WS, station_id=new_id("sta"), snapshot_id=new_id("snap"),
                       snapshot_digest="0" * 64, mode="sim", planner_adapter="none",
                       started_at_ns=clock.mono_ns() + clock.offset_ns)
    path = tmp_path / f"{model}.mcap"
    writer = SessionWriter(path, meta, clock_ns=lambda: clock.mono_ns() + clock.offset_ns)
    s0 = System0(robot, limits, station_id=meta.station_id, workspace_id=WS, clock_ns=clock.mono_ns)
    if policy is None:
        pose = list(robot.home_pose)
        j = robot.joint_names.index("elbow_flex")
        pose[j] = eq.lo[j]  # the elbow folded to its limit: MuJoCo settles it about 1.3 mrad past (sim6 and sim7)
        policy = Holds(robot.joint_names, pose)
    ck = checkpoint_for(policy, "open_gripper", 5, task_id=new_id("task"), workspace_id=WS)
    loop = ControlLoop(robot=robot, system0=s0, policy=policy, writer=writer, profile=profile, clock=clock,
                       checkpoint=ck, threaded=False, settings=LoopSettings(rate_hz=RATE, episode_s=episode_s))
    loop.setup()
    return robot, s0, loop, writer, path


def past_limit(robot):
    eq = robot.equipment()
    q = np.asarray(robot.observe().joints, dtype=float)
    return float(np.max(np.maximum(np.asarray(eq.lo) - q, q - np.asarray(eq.hi))))


def put(robot, q):
    """Place the simulated arm at ``q`` by hand (a test's push), past the limits if asked."""
    robot.data.qpos[robot._qadr] = q
    robot._mj.mj_forward(robot.model, robot.data)


@pytest.mark.parametrize("model", ["sim6", "sim7"])
def test_a_session_of_several_episodes_goes_on_when_an_episode_ends_a_hair_past_a_joint_limit(tmp_path, model):
    robot, s0, loop, writer, path = bench(tmp_path, model)
    ic = InitialCondition(seed=0, arm_start={ROLE: list(robot.home_pose)})
    over = []
    for i in range(3):
        res = loop.run_episode(ic, source="sim")
        assert res.end_reason == "finished", (i, res)
        over.append(past_limit(robot))
    loop.close()
    writer.close()
    assert 0 < min(over) and max(over) <= JOINT_LIMIT_SLACK  # the case itself: every episode ended past a limit
    lo, hi = np.asarray(robot.equipment().lo), np.asarray(robot.equipment().hi)
    applied = [np.asarray(f.applied) for f in SessionReader(path).frames() if f.applied is not None]
    assert applied and all(np.all((lo <= a) & (a <= hi)) for a in applied)  # nothing was ever sent past a limit
    assert len(robot.sent) == s0.arm_writes


def test_a_collect_session_of_several_episodes_on_sim6_runs_end_to_end(tmp_path):
    class Opener:
        """A leader that folds the elbow to its limit at 2.5 rad/s and holds it there."""

        names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

        def __init__(self):
            self.t, self.k, self.base = 0, 0, None

        def action_spec(self):
            return ActionSpec(parts=[ActionPart(arm=ROLE, space="joint_position", reference="absolute",
                                                units="rad", components=self.names)])

        def connect(self):
            pass

        def disconnect(self):
            pass

        def begin(self, pose):
            self.base, self.k = list(pose), 0

        def read(self):
            self.t, self.k = self.t + 1, self.k + 1
            v = list(self.base)
            v[2] = max(-1.69, v[2] - 0.1 * self.k)  # two ticks per call at 50 Hz: 2.5 rad/s
            return TeleopReading(time_ns=self.t, values=tuple(v), engaged=True)

    p = Platform.ephemeral(tmp_path / "home")
    out = collect_sim_session(p, SimWiring(control_hz=50.0), teleop=Opener(), episodes=3, episode_s=2.5,
                              workspace_id=snap.LOCAL_WORKSPACE_ID, allow_fakes=True, sim_time=True, threaded=False)
    assert out.stopped is None, out.stopped
    assert [e.end_reason for e in out.episodes] == ["finished"] * 3
    eps = Index(p.home / "index").episodes(out.session_id)
    assert len(eps) == 3 and out.gate_passed


def test_an_arm_further_past_a_limit_than_its_slack_is_still_refused(tmp_path):
    robot, s0, loop, writer, path = bench(tmp_path, "sim6")
    q = list(robot.home_pose)
    q[-1] = robot.equipment().hi[-1] + JOINT_LIMIT_SLACK * 1.5
    put(robot, q)
    with pytest.raises(GateRefused, match="outside its joint limits.*gripper"):
        s0.start()
    assert not s0.armed
    q[-1] = robot.equipment().hi[-1] + JOINT_LIMIT_SLACK * 0.5
    put(robot, q)
    s0.start()  # inside the slack: the gate passes
    s0.command(robot.home_pose)  # and the first command is clipped back inside the limits
    assert np.all(robot.sent[-1] <= np.asarray(robot.equipment().hi))
    s0.stop()


def test_a_real_arm_gets_no_slack(lim_real_arm):
    arm, s0 = lim_real_arm
    assert s0.real and s0.limit_slack == 0.0
    q = list(arm.home_pose)
    q[-1] = arm.equipment().hi[-1] + 0.001
    put(arm, q)
    assert any("outside its joint limits" in p for p in s0.gate_problems())


@pytest.fixture
def lim_real_arm():
    class BenchSim6(Sim6Arm):  # FAKE is not inherited: this counts as a real device, slack and all
        """Real."""

    arm = BenchSim6(role=ROLE, control_hz=RATE)
    arm.connect()
    lim = SafetyLimits.from_equipment(arm.equipment(), watchdog_s=0.5)
    return arm, System0(arm, lim, station_id=new_id("sta"), workspace_id=WS)


def test_a_fake_arm_with_a_real_teleop_device_gets_no_slack():
    class BenchLeader(type(slots.create("teleop", "fake"))):
        """A real leader arm."""

    arm = slots.create("robot", "sim6", role=ROLE, control_hz=RATE)
    arm.connect()
    lim = SafetyLimits.from_equipment(arm.equipment(), watchdog_s=0.5)
    s0 = System0(arm, lim, station_id=new_id("sta"), workspace_id=WS, teleop=BenchLeader())
    assert s0.real and s0.limit_slack == 0.0
    fake = System0(arm, lim)
    assert not fake.real and fake.limit_slack == JOINT_LIMIT_SLACK


@pytest.mark.parametrize("slack", [float("nan"), float("inf"), -0.001, MAX_SIM_LIMIT_SLACK * 2, True, "0.01", None])
def test_a_simulated_arm_stating_a_bad_slack_does_not_run(slack):
    class Odd(Sim6Arm):
        FAKE = True
        JOINT_LIMIT_SLACK = slack

    arm = Odd(role=ROLE, control_hz=RATE)
    arm.connect()
    with pytest.raises(SafetyPartMissing, match="slack"):
        System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=0.5))


# ---------------------------------------------------------------- the reset move obeys the speed limit


SP = StartPose(("a", "b"), (0.0, 0.0), 0.05)


def test_the_home_path_never_asks_a_joint_for_more_than_its_speed_limit():
    path = SP.path((1.0, 0.2), 0.5, 0.02, max_speed=(0.2, 3.0), max_step=(0.1, 0.1))
    steps = np.abs(np.diff(np.vstack([(1.0, 0.2), *path]), axis=0))
    assert np.all(steps[:, 0] <= 0.2 * 0.02 + 1e-12) and np.all(steps[:, 1] <= 0.5 * 0.02 + 1e-12)
    assert np.allclose(path[-1], (0.0, 0.0))


def test_the_home_path_never_asks_for_more_than_one_step_per_period():
    path = SP.path((1.0, 0.0), 10.0, 0.1, max_speed=(10.0, 10.0), max_step=(0.05, 0.05))
    steps = np.abs(np.diff(np.vstack([(1.0, 0.0), *path]), axis=0))
    assert np.all(steps <= 0.05 + 1e-12) and np.allclose(path[-1], (0.0, 0.0))


def test_the_home_path_stops_at_its_time_budget():
    path = SP.path((1.0, 0.0), 0.5, 0.02, max_speed=(0.01, 0.01), max_step=(0.1, 0.1))
    assert len(path) == math.floor(HOME_MAX_S / 0.02) and SP.problems(path[-1])


@pytest.mark.parametrize("kw", [dict(max_speed=(0.1,), max_step=(0.1, 0.1)),
                                dict(max_speed=(0.1, float("nan")), max_step=(0.1, 0.1)),
                                dict(max_speed=(0.1, 0.1), max_step=(0.0, 0.1)),
                                dict(max_speed=(0.1, 0.1), max_step=(0.1, 0.1), max_s=0.0)])
def test_a_home_path_without_limits_for_every_joint_is_refused(kw):
    with pytest.raises(ValueError):
        SP.path((1.0, 0.0), 0.5, 0.02, **kw)


@pytest.mark.parametrize("model", ["sim6", "sim7"])
def test_auto_home_on_a_slow_station_commands_nothing_faster_than_its_speed_limit_then_the_episode_starts(tmp_path,
                                                                                                         model):
    arm = slots.create("robot", model, role=ROLE, control_hz=RATE)
    holds = Holds(arm.joint_names, arm.home_pose)  # the episode holds the start pose: only the home move moves
    robot, s0, loop, writer, path = bench(tmp_path, model, settings={"max_speed": 0.3}, episode_s=0.3, policy=holds)
    off = list(robot.home_pose)
    off[0] += 0.4
    res = loop.run_episode(InitialCondition(seed=0, arm_start={ROLE: off}), source="sim")
    loop.close()
    writer.close()
    assert res.end_reason == "finished" and res.home_ticks > 60
    home = [f for f in SessionReader(path).frames() if f.control_source == "scripted_skill"]
    cmds = np.asarray([f.commanded for f in home])
    assert np.abs(np.diff(cmds, axis=0)).max() <= 0.3 / RATE + 1e-9  # the targets, not only what System 0 let out
    assert s0.counts["speed"] == 0  # so System 0 never had to clamp the home move


def test_an_off_start_pose_still_blocks_the_episode(tmp_path):
    robot, s0, loop, writer, path = bench(tmp_path, "sim6", settings={"max_speed": 0.01}, episode_s=0.3)
    off = list(robot.home_pose)
    off[0] += 0.4
    with pytest.raises(StartPoseBlocked):
        loop.run_episode(InitialCondition(seed=0, arm_start={ROLE: off}), source="sim")
    loop.close()
    writer.close()
    assert not [e for e in SessionReader(path).events() if e["type"] == "episode_start"]


# ---------------------------------------------------------------- Grok self-check findings


def slack_start(tmp_path, max_speed):
    """sim6 at its start pose with the gripper half the slack past its upper limit, then System 0 started."""
    robot, s0, loop, writer, path = bench(tmp_path, "sim6", settings={"max_speed": max_speed})
    q = list(robot.home_pose)
    hi = robot.equipment().hi[-1]
    q[-1] = hi + JOINT_LIMIT_SLACK / 2
    put(robot, q)
    s0.start()
    return robot, s0, hi


def test_a_start_inside_the_slack_counts_speed_from_a_pose_inside_the_limits(tmp_path):
    """The gripper reads 5 mrad past its stop. System 0 takes the stop itself as where the arm is (the sim's joint
    rests against it), so every command after counts its step and speed from inside the limits and the final clip
    adds no motion. Counting from the reading instead, the clip moved it 5 mrad where 0.1 rad/s allows 4."""
    robot, s0, hi = slack_start(tmp_path, 0.1)
    base = s0._prev.copy()
    assert base[-1] == hi
    target = np.asarray(robot.observe().joints, dtype=float)
    target[-1] = hi + 1.0  # asks further out: clipped to the limit
    s0._clock_ns = lambda: s0._prev_ns + 40_000_000  # the next command 40 ms on: 0.1 rad/s allows 0.004 rad
    st = s0.command(target)
    assert st.applied[-1] <= hi and abs(st.applied[-1] - base[-1]) <= 0.1 * 0.04 + 1e-12
    s0.stop()


def test_a_stale_hold_after_a_start_inside_the_slack_writes_nothing_past_a_limit(tmp_path):
    robot, s0, hi = slack_start(tmp_path, 3.0)
    st = s0.command(robot.home_pose, deadline_ns=0)  # the deadline is long gone: the hold writes the baseline
    assert st.stale and st.applied[-1] <= hi and robot.sent[-1][-1] <= hi
    s0.stop()


@pytest.mark.parametrize("kw", [dict(speed=True), dict(period_s=True), dict(max_s=True),
                                dict(max_speed=(True, 0.1)), dict(max_step=(0.1, True)), dict(max_speed=("1", 0.1))])
def test_a_home_path_refuses_a_bool_or_a_string_for_a_number(kw):
    args = dict(speed=0.5, period_s=0.02, max_speed=(0.1, 0.1), max_step=(0.1, 0.1), **{})
    args.update(kw)
    with pytest.raises(ValueError):
        SP.path((1.0, 0.0), args.pop("speed"), args.pop("period_s"), **args)


def test_the_home_path_builds_only_what_fits_its_budget():
    import time

    t0 = time.perf_counter()
    path = SP.path((1.0, 0.0), 0.5, 0.02, max_speed=(1e-9, 1e-9), max_step=(0.1, 0.1))  # 2e13 targets to arrive
    assert len(path) == math.floor(HOME_MAX_S / 0.02) and time.perf_counter() - t0 < 1.0
