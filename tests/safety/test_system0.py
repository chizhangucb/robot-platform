"""System 0 unit tests: parts, motion gate, limits, latch, watchdog, hold, start tokens, torque off, leader, line."""

import dataclasses
import time

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.robot.fake import FakeArm
from rplat.safety import (
    MAX_TOKEN_LIFETIME_NS,
    GateRefused,
    NotAtSafePose,
    NotStarted,
    SafetyError,
    SafetyLimits,
    SafetyPartMissing,
    StopLatched,
    System0,
    station_latch,
)
from rplat.schema import StartToken, new_id
from rplat.slots import Identity

PERSON = Identity(subject="person-1", kind="person")
AGENT = Identity(subject="agent-1", kind="agent")
WS = new_id("ws")


class BenchArm(FakeArm):
    """Stands in for a real arm: it does not state FAKE = True, so System 0 treats it as real."""


def token(station, issued=None, life_s=60.0, **kw):
    """On the real wall clock: with a real device System 0 reads no other."""
    issued = time.time_ns() - 1_000_000_000 if issued is None else issued
    return StartToken(
        workspace_id=kw.pop("workspace_id", WS),
        station_id=station,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=issued,
        expires_at_ns=issued + int(life_s * 1e9),
        **kw,
    )


def started(make, **kw):
    s0 = make(**kw)
    s0.start()
    return s0


# ---------------------------------------------------------------- parts


def test_no_limits_or_no_robot_refuses_construction(robot, lim):
    with pytest.raises(SafetyPartMissing, match="safety limits"):
        System0(robot, None)
    with pytest.raises(SafetyPartMissing, match="robot"):
        System0(None, lim())


def test_removing_the_watchdog_fails_construction(robot, lim):
    limits = lim()
    for bad in (None, 0, -1, float("inf"), float("nan"), 60.0):
        with pytest.raises(ValueError, match="watchdog is mandatory"):
            dataclasses.replace(limits, watchdog_s=bad)
    with pytest.raises(ValueError, match="watchdog is mandatory"):
        SafetyLimits.from_equipment(robot.equipment(), watchdog_s=None)
    with pytest.raises(TypeError):
        SafetyLimits.from_equipment(robot.equipment())  # no default: it has to be stated


def test_a_limit_with_no_reader_refuses_construction(robot, lim):
    with pytest.raises(SafetyPartMissing, match="forward kinematics"):
        System0(robot, lim(workspace=((-1, -1, -1), (1, 1, 1))))
    with pytest.raises(SafetyPartMissing, match="force reading"):
        System0(robot, lim(max_force=10.0))


def test_a_real_device_needs_a_station_id(lim):
    arm = BenchArm()
    arm.connect()
    with pytest.raises(SafetyPartMissing, match="station id"):
        System0(arm, lim(), workspace_id=WS)
    with pytest.raises(SafetyPartMissing, match="workspace id"):
        System0(arm, lim(), station_id=new_id("sta"))
    fake = slots.create("robot", "fake")
    fake.connect()

    class BenchPLC(type(slots.create("line_io", "fake"))):
        """A real PLC."""

    with pytest.raises(SafetyPartMissing, match="station id"):
        System0(fake, lim(), line=BenchPLC(), workspace_id=WS)


def test_a_real_device_runs_only_on_the_real_clocks(lim, monkeypatch):
    """F11 review: a fast clock stretches the watchdog and loosens the speed limit; a stopped wall clock keeps
    an expired start token good. Neither may stand in on a real arm."""
    from rplat.adapters.robot.kinematic import KinematicArm

    class RealKinematic(KinematicArm):  # FAKE is not inherited: this counts as a real device
        """Real."""

    t = [0]

    def fast():
        t[0] += 10**9  # one second per read
        return t[0]

    for arm in (BenchArm(), RealKinematic()):
        arm.connect()
        with pytest.raises(SafetyPartMissing, match="monotonic clock"):
            System0(
                arm,
                lim()
                if isinstance(arm, BenchArm)
                else SafetyLimits.from_equipment(arm.equipment(), watchdog_s=0.5, max_speed=1.0),
                station_id=new_id("sta"),
                workspace_id=WS,
                clock_ns=fast,
            )
    monkeypatch.setattr(time, "monotonic_ns", fast)  # a patched time module cannot stand in either
    arm = BenchArm()
    arm.connect()
    with pytest.raises(SafetyPartMissing, match="monotonic clock"):
        System0(arm, lim(), station_id=new_id("sta"), workspace_id=WS, clock_ns=time.monotonic_ns)
    monkeypatch.undo()
    assert System0(arm, lim(), station_id=new_id("sta"), workspace_id=WS).real  # the default clock is fine
    # the wall clock decides start token expiry: a frozen one would keep an expired token good forever
    with pytest.raises(SafetyPartMissing, match="wall clock"):
        System0(arm, lim(), station_id=new_id("sta"), workspace_id=WS, wall_ns=lambda: 1_800_000_000_000_000_000)
    monkeypatch.setattr(time, "time_ns", lambda: 1_800_000_000_000_000_000)
    with pytest.raises(SafetyPartMissing, match="wall clock"):
        System0(arm, lim(), station_id=new_id("sta"), workspace_id=WS, wall_ns=time.time_ns)
    monkeypatch.undo()
    fake = slots.create("robot", "fake")
    fake.connect()
    assert not System0(fake, lim(), clock_ns=fast, wall_ns=fast).real  # fakes and sim time may use any clock


def test_limits_cannot_be_wider_than_the_hardware(robot):
    eq = robot.equipment()
    with pytest.raises(ValueError, match="wider than the hardware"):
        SafetyLimits.from_equipment(eq, watchdog_s=0.5, hi=[h + 1 for h in eq.hi])
    with pytest.raises(ValueError, match="above the hardware"):
        SafetyLimits.from_equipment(eq, watchdog_s=0.5, max_speed=100.0)
    other = SafetyLimits(joint_order=("x/a",), lo=(-1.0,), hi=(1.0,), max_step=(0.1,), max_speed=(1.0,), watchdog_s=0.5)
    with pytest.raises(ValueError, match="limits are for joints"):
        System0(robot, other)


def test_limits_are_frozen(lim):
    with pytest.raises(dataclasses.FrozenInstanceError):
        lim().max_step = (99.0,) * 6


# ---------------------------------------------------------------- motion gate


def test_no_command_before_the_gate(make):
    with pytest.raises(NotStarted):
        make().command(np.zeros(6))


def test_gate_refuses_an_arm_outside_its_limits(make, robot):
    robot.q[0] = 10.0
    s0 = make()
    with pytest.raises(GateRefused, match="outside its joint limits"):
        s0.start()


def test_gate_refuses_a_latched_or_already_started_station(make):
    s0 = make()
    s0.start()
    with pytest.raises(GateRefused, match="already started"):
        s0.start()
    s0.hold("test")
    with pytest.raises(GateRefused, match="stop latch is set"):
        s0.start()


def test_gate_refuses_force_over_the_limit(make, lim):
    with pytest.raises(GateRefused, match="force"):
        make(lim(max_force=10.0), force=lambda: 25.0).start()


# ---------------------------------------------------------------- limits clamp model output


def test_joint_limit_clamps(make, clock):
    s0 = started(make)
    clock.tick(1.0)
    st = s0.command([0, 0, 0, 0, 0, 5.0])  # gripper is [0, 1]
    assert st.applied[5] == 1.0 and st.clamped == ("joint",) and st.commanded[5] == 5.0


def test_step_limit_clamps(make, lim, clock):
    s0 = started(make, limits=lim(max_step=0.1))
    clock.tick(1.0)
    st = s0.command([0.5, -0.5, 0.05, 0, 0, 0])
    assert np.allclose(st.applied, [0.1, -0.1, 0.05, 0, 0, 0]) and st.clamped == ("step",)


def test_speed_limit_clamps_on_real_time_between_commands(make, clock):
    s0 = started(make)  # 3 units/s on every joint
    clock.tick(0.01)
    st = s0.command([1.0, 0, 0, 0, 0, 0])
    assert np.isclose(st.applied[0], 0.03) and st.clamped == ("speed",)
    clock.tick(0.01)
    assert np.isclose(s0.command([1.0, 0, 0, 0, 0, 0]).applied[0], 0.06)


def test_workspace_limit_holds_the_last_applied_pose(make, lim, clock, robot):
    s0 = started(make, limits=lim(workspace=((-0.5, -1, -1), (0.5, 1, 1))), fk=lambda q: (q[0], 0.0, 0.0))
    clock.tick(1.0)
    assert s0.command([0.4, 0, 0, 0, 0, 0]).clamped == ()
    clock.tick(1.0)
    st = s0.command([0.9, 0, 0, 0, 0, 0])
    assert st.clamped == ("workspace",) and np.isclose(st.applied[0], 0.4) and np.isclose(robot.q[0], 0.4)


def test_force_over_the_limit_holds_and_sends_nothing(make, lim, clock, robot):
    f = [1.0]
    s0 = started(make, limits=lim(max_force=10.0), force=lambda: f[0])
    clock.tick(0.1)
    s0.command([0.1, 0, 0, 0, 0, 0])
    sent = len(robot.sent)
    f[0] = 30.0
    clock.tick(0.1)
    with pytest.raises(StopLatched, match="force"):
        s0.command([0.2, 0, 0, 0, 0, 0])
    assert len(robot.sent) == sent and s0.latched


def test_commanded_and_applied_are_both_returned_and_applied_is_what_was_sent(make, lim, clock, robot):
    s0 = started(make, limits=lim(max_step=0.05))
    clock.tick(0.1)
    st = s0.command([2.0, 0, 0, 0, 0, 0])
    assert st.commanded[0] == 2.0 and st.applied[0] == pytest.approx(0.05)
    assert np.array_equal(robot.sent[-1], st.applied)
    st.applied[0] = 9.0  # the caller's copy: changing it changes nothing in System 0 or the robot
    assert robot.sent[-1][0] == pytest.approx(0.05)
    clock.tick(0.1)
    assert s0.command([2.0, 0, 0, 0, 0, 0]).applied[0] == pytest.approx(0.10)


@pytest.mark.parametrize("bad", [[0.0] * 5, [0.0] * 7, [np.nan] + [0.0] * 5, [np.inf] + [0.0] * 5, "abc"])
def test_a_malformed_command_holds_and_sends_nothing(make, robot, bad):
    s0 = started(make)
    with pytest.raises(ValueError):
        s0.command(bad)
    assert robot.sent == [] and s0.latched and s0.holds


def test_a_failed_write_holds(make, robot, clock):
    s0 = started(make)
    robot.disconnect()
    clock.tick(0.1)
    with pytest.raises(RuntimeError):
        s0.command([0.1, 0, 0, 0, 0, 0])
    assert s0.latched and "write failed" in s0.latch.reason


# ---------------------------------------------------------------- stop latch


def test_latch_stays_set_until_a_person_clears_it(make, clock):
    s0 = started(make)
    s0.latch.set("operator pressed stop", by="console")
    clock.tick(0.1)
    with pytest.raises(StopLatched, match="operator pressed stop"):
        s0.command(np.zeros(6))
    s0.latch.set("a second reason")  # the first reason is kept
    assert s0.latch.reason == "operator pressed stop"
    with pytest.raises(PermissionError):
        s0.clear_latch(AGENT)
    with pytest.raises(PermissionError):
        s0.clear_latch("person-1")
    assert s0.latched
    s0.clear_latch(PERSON)
    assert not s0.latched
    with pytest.raises(NotStarted):
        s0.command(np.zeros(6))  # clearing is not starting
    s0.start()
    clock.tick(0.1)
    s0.command(np.zeros(6))
    assert [e["type"] for e in s0.events if e["type"].startswith("stop_latch")] == [
        "stop_latch_set",
        "stop_latch_cleared",
    ]


def test_a_latch_set_and_cleared_between_commands_still_ends_the_start(make, clock, robot):
    s0 = started(make)
    s0.latch.set("monitor: drift")
    s0.clear_latch(PERSON)
    clock.tick(0.1)
    with pytest.raises(NotStarted):
        s0.command([0.1, 0, 0, 0, 0, 0])
    assert robot.sent == [] and not s0.latched and s0.holds[-1]["reason"] == "monitor: drift"


def test_one_latch_is_shared_by_a_station_by_default(make, clock):
    sta = new_id("sta")
    a = make(station_id=sta)
    b = make(station_id=sta)
    assert a.latch is b.latch is station_latch(sta)
    assert make().latch is not make().latch  # fakes with no station id: one latch each
    a.start()
    station_latch(sta).set("stop button")
    clock.tick(0.1)
    with pytest.raises(StopLatched):
        a.command(np.zeros(6))


# ---------------------------------------------------------------- watchdog and hold


def test_watchdog_trips_on_a_hung_loop(robot, lim):
    s0 = System0(robot, lim(watchdog_s=0.05))
    s0.start()
    s0.command(np.zeros(6))
    sent = len(robot.sent)
    time.sleep(0.25)  # the loop hangs
    assert s0.latched and s0.latch.reason.startswith("watchdog")
    hold = s0.holds[0]
    assert hold["torque"] == "on" and 0.05 <= hold["silence_s"] < 0.2
    assert len(robot.sent) == sent and robot.torque_on
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))


def test_watchdog_trips_when_no_command_ever_comes(robot, lim):
    s0 = System0(robot, lim(watchdog_s=0.05))
    s0.start()
    time.sleep(0.25)
    assert s0.latched and robot.sent == []


def test_watchdog_stays_quiet_while_commands_flow(robot, lim):
    s0 = System0(robot, lim(watchdog_s=0.1))
    s0.start()
    for _ in range(30):
        s0.command(np.zeros(6))
        time.sleep(0.01)
    s0.stop()
    time.sleep(0.15)
    assert not s0.latched and not s0.holds


def test_a_dead_watchdog_stops_motion(make, clock):
    s0 = started(make)
    s0._watchdog.disarm()  # private: stands in for the thread dying
    clock.tick(0.1)
    with pytest.raises(StopLatched, match="watchdog is not running"):
        s0.command(np.zeros(6))


def test_abnormal_exit_holds_with_torque_on_and_sends_nothing(make, robot, clock):
    s0 = make()
    with pytest.raises(ZeroDivisionError):
        with s0.running():
            clock.tick(0.1)
            s0.command([0.1, 0, 0, 0, 0, 0])
            1 / 0
    sent = len(robot.sent)
    assert s0.latched and "abnormal exit: ZeroDivisionError" in s0.latch.reason
    assert s0.holds[-1]["torque"] == "on" and robot.torque_on and not s0.armed
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    assert len(robot.sent) == sent


def test_normal_exit_stops_without_latch(make):
    s0 = make()
    with s0.running():
        pass
    assert not s0.latched and not s0.armed


# ---------------------------------------------------------------- start tokens (ADR 0005)


@pytest.fixture
def sta():
    return new_id("sta")


@pytest.fixture
def bench(lim, sta):
    arm = BenchArm()
    arm.connect()
    built = []

    def build(**kw):
        built.append(System0(arm, lim(), station_id=sta, workspace_id=WS, **kw))
        return built[-1]

    yield build
    for s0 in built:
        s0.stop()


def test_a_real_robot_with_no_start_token_is_refused(bench):
    with pytest.raises(GateRefused, match="start token"):
        bench().start()


@pytest.mark.parametrize(
    "tok,needle",
    [
        (lambda sta: token(new_id("sta")), "is for station"),
        (lambda sta: token(sta, workspace_id=new_id("ws")), "is for workspace"),
        (lambda sta: token(sta, issued=time.time_ns() - 61_000_000_000), "expired"),
        (lambda sta: token(sta, issued=time.time_ns() + 10_000_000_000), "in the future"),
        (lambda sta: token(sta, life_s=MAX_TOKEN_LIFETIME_NS / 1e9 + 1), "more than"),
        (lambda sta: token(sta, session_id=new_id("ses")), "is for session"),
        (lambda sta: "a string", "must be a StartToken"),
    ],
)
def test_a_bad_start_token_is_refused(bench, sta, tok, needle):
    with pytest.raises(GateRefused, match=needle):
        bench(session_id=new_id("ses")).start(tok(sta))


def test_a_start_token_is_single_use(bench, sta):
    tok = token(sta)
    s0 = bench()
    s0.start(tok)
    s0.stop()
    with pytest.raises(GateRefused, match="already used"):
        s0.start(tok)
    with pytest.raises(GateRefused, match="already used"):
        bench().start(tok)  # another System 0 at the same station shares the ledger
    s0.start(token(sta))


def test_a_refused_gate_does_not_spend_the_token(bench, sta):
    tok = token(sta)
    s0 = bench()
    s0.robot.q[0] = 10.0
    with pytest.raises(GateRefused):
        s0.start(tok)
    s0.robot.q[0] = 0.0
    s0.start(tok)


def test_after_a_latch_a_real_station_needs_a_new_token(bench, sta):
    s0 = bench()
    s0.start(token(sta))
    s0.hold("monitor")
    s0.clear_latch(PERSON)
    with pytest.raises(GateRefused, match="start token"):
        s0.start()
    s0.start(token(sta))


# ---------------------------------------------------------------- torque off


def test_torque_off_only_at_the_verified_safe_pose(make, lim, robot, clock):
    s0 = make(lim(safe_pose=(0.0, -1.0, 1.0, 0.0, 0.0, 0.0), safe_pose_tol=0.05))
    s0.start()
    with pytest.raises(SafetyError, match="stop motion"):
        s0.torque_off()
    s0.stop()
    with pytest.raises(NotAtSafePose):
        s0.torque_off()
    assert robot.torque_on
    s0.start()
    for _ in range(5):
        clock.tick(0.5)
        s0.command([0.0, -1.0, 1.0, 0.0, 0.0, 0.0])
    s0.stop()
    s0.torque_off()
    assert not robot.torque_on
    s0.start()  # a start turns torque back on
    assert robot.torque_on


def test_torque_off_with_no_safe_pose_is_refused(make, robot):
    with pytest.raises(NotAtSafePose, match="no safe pose"):
        make().torque_off()
    assert robot.torque_on


def test_torque_off_after_a_hold_still_needs_the_safe_pose(make, lim, robot):
    s0 = make(lim(safe_pose=(0.0, -1.0, 1.0, 0.0, 0.0, 0.0)))
    s0.start()
    s0.hold("watchdog")
    with pytest.raises(NotAtSafePose):
        s0.torque_off()
    assert robot.torque_on


# ---------------------------------------------------------------- leader arm and line outputs


@pytest.fixture
def leader():
    t = slots.create("teleop", "fake")
    t.connect()
    return t


@pytest.fixture
def plc():
    p = slots.create("line_io", "fake")
    p.connect()
    return p


def test_leader_writes_go_through_the_latch_and_the_gate(make, leader, clock, robot):
    s0 = make(teleop=leader)
    with pytest.raises(NotStarted):
        s0.leader_torque(False)
    with pytest.raises(NotStarted):
        s0.sync_leader([0.0] * 6)
    s0.start()
    s0.leader_torque(True)
    for _ in range(20):
        clock.tick(0.5)
        s0.command(robot.q)  # the arm loop keeps running, so the watchdog stays fed
        sent = s0.sync_leader([9.0, 0.1, 0.1, 0.1, 0.1, 5.0])
    assert sent[0] == pytest.approx(np.pi) and sent[5] == 1.0  # clamped to the arm's joint limits
    with pytest.raises(ValueError):
        s0.sync_leader([0.0] * 5)
    s0.hold("test")
    with pytest.raises(StopLatched):
        s0.sync_leader([0.0] * 6)
    with pytest.raises(StopLatched):
        s0.leader_torque(False)


def test_a_leader_with_joints_the_limits_do_not_cover_is_refused(robot, lim, leader):
    leader.arm = "other_arm"
    with pytest.raises(SafetyPartMissing, match="leader joints"):
        System0(robot, lim(), teleop=leader)


def test_line_outputs_go_through_the_latch_and_the_gate(make, plc):
    s0 = make(line=plc)
    with pytest.raises(NotStarted):
        s0.line_output("done", True)
    s0.start()
    s0.line_output("done", True)
    assert plc.read("done") is True
    s0.hold("test")
    with pytest.raises(StopLatched):
        s0.line_output("done", False)
    assert plc.read("done") is True


def test_no_device_attached_is_refused(make):
    s0 = started(make)
    with pytest.raises(SafetyError, match="no teleop"):
        s0.leader_torque(True)
    with pytest.raises(SafetyError, match="no leader"):
        s0.sync_leader([0.0] * 6)
    with pytest.raises(SafetyError, match="no line"):
        s0.line_output("done", True)
