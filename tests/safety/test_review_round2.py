"""Review round 2 (Codex) regressions on PR 15, through public System 0 methods. In memory only.

Adapted from the review's own tests where System 0 now refuses outright: a baseline outside the workspace and a
leader outside the joint limits are refused or held, never written, so those tests accept the refusal too.
"""

import time

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.robot.fake import FakeArm
from rplat.adapters.teleop.fake import FakeTeleop
from rplat.safety import GateRefused, SafetyError, SafetyLimits, StopLatched, System0


def move(arm, target):
    t = arm._target(target)
    arm.sent.append(t.copy())
    arm.q = t.copy()


def build(**kw):
    robot = slots.create("robot", "fake")
    robot.connect()
    settings = kw.pop("settings", {})
    lim = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=2, max_step=0.05, **settings)
    return System0(robot, lim, clock_ns=lambda: 1_000_000_000, **kw)


# ---------------------------------------------------------------- 1. baseline outside the workspace


def test_torque_settling_outside_workspace_does_not_authorize_an_outside_write():
    class SettlesOutside(FakeArm):
        FAKE = True

        def set_torque(self, on):
            self.torque_on = bool(on)
            if on:
                self.q[0] = 0.8

    robot = SettlesOutside()
    robot.connect()
    system = System0(
        robot,
        SafetyLimits.from_equipment(
            robot.equipment(),
            watchdog_s=2,
            max_step=0.05,
            workspace=((-0.5, -1, -1), (0.5, 1, 1)),
        ),
        fk=lambda q: (q[0], 0, 0),
    )
    try:
        with pytest.raises(GateRefused, match="outside the workspace"):
            system.start()
        assert system.latched and not system.armed  # the token, if any, was spent: hold, a person looks
        with pytest.raises(StopLatched):
            system.command(np.zeros(6))
        assert robot.sent == []
    finally:
        system.stop()


def test_scene_reset_must_not_keep_pose_outside_workspace():
    s = build(settings={"workspace": ((0.2, -1.0, -1.0), (0.5, 1.0, 1.0))}, fk=lambda q: (q[0], 0, 0))
    s.robot.q[0] = 0.3
    try:
        s.start()
        with pytest.raises(StopLatched, match="outside the workspace"):
            s.scene_reset()  # the fake resets to 0.0, outside [0.2, 0.5]
        with pytest.raises(StopLatched):
            s.command([0.4, 0, 0, 0, 0, 0])
        assert s.latched and s.robot.sent == []
    finally:
        s.stop()


# ---------------------------------------------------------------- 2. slow fk is not speed budget


def test_speed_uses_elapsed_time_between_actual_writes_after_slow_fk():
    now = [1_000_000_000]
    slow = [False]
    written = []

    class TimedArm(FakeArm):
        FAKE = True

        def act(self, target):
            written.append(now[0])
            move(self, target)

    robot = TimedArm()
    robot.connect()

    def fk(q):
        if slow[0]:
            now[0] += 100_000_000
            slow[0] = False
        return (0, 0, 0)

    system = System0(
        robot,
        SafetyLimits.from_equipment(
            robot.equipment(),
            watchdog_s=2,
            max_step=0.15,
            max_speed=0.1,
            workspace=((-1, -1, -1), (1, 1, 1)),
        ),
        clock_ns=lambda: now[0],
        fk=fk,
    )
    try:
        system.start()
        slow[0] = True
        system.command(np.zeros(6))
        system.command(np.ones(6))
        delta = robot.sent[-1][0] - robot.sent[-2][0]
        allowed = 0.1 * (written[-1] - written[-2]) / 1e9
        assert delta <= allowed + 1e-12
    finally:
        system.stop()


# ---------------------------------------------------------------- 3. the leader's limits count from its real pose


def test_outside_leader_pose_cannot_jump_to_joint_boundary():
    leader = slots.create("teleop", "fake")
    leader.connect()
    leader._values = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    s = build(teleop=leader, settings={"lo": (-0.2,) * 5 + (0.0,), "hi": (0.2,) * 6})
    try:
        s.start()
        s.leader_torque(True)
        initial = leader._values[0]
        with pytest.raises(SafetyError, match="outside the arm's joint limits"):
            s.sync_leader((0.0,) * 6)
        assert abs(leader._values[0] - initial) <= 0.05  # nothing was written
    finally:
        s.stop()


def test_leader_steps_count_from_its_measured_pose():
    now = [1_000_000_000]
    leader = slots.create("teleop", "fake")
    leader.connect()
    leader._values = (0.15, 0.0, 0.0, 0.0, 0.0, 0.0)
    robot = slots.create("robot", "fake")
    robot.connect()
    s = System0(
        robot,
        SafetyLimits.from_equipment(robot.equipment(), watchdog_s=2, max_step=0.05),
        teleop=leader,
        clock_ns=lambda: now[0],
    )
    s.start()
    s.leader_torque(True)
    measured = None
    for _ in range(3):
        now[0] += 100_000_000
        s.command(robot.q)
        sent = s.sync_leader((-1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        if measured is None:
            measured = 0.15 + 0.01 * np.sin(1 / 10)  # the fake leader drifts once on the read
            assert abs(sent[0] - measured) <= 1e-9  # first sync: dt 0, no move, and no jump to a boundary
        measured = sent[0]
    assert sent[0] == pytest.approx(0.15 + 0.01 * np.sin(1 / 10) - 0.10)  # two steps of 0.05 after the first
    s.stop()


# ---------------------------------------------------------------- 4. any failed write holds the station


@pytest.mark.parametrize("path", ["leader_torque", "sync_leader", "line_output"])
def test_failed_auxiliary_write_holds_station(path):
    """The device's bus drops (the fakes raise when disconnected); the failed write holds the whole station."""
    leader = slots.create("teleop", "fake")
    line = slots.create("line_io", "fake")
    leader.connect()
    line.connect()
    s = build(teleop=leader, line=line)
    try:
        s.start()
        if path == "leader_torque":
            leader.disconnect()
            call = lambda: s.leader_torque(True)  # noqa: E731
        elif path == "sync_leader":
            s.leader_torque(True)
            s.sync_leader([0.0] * 6)  # reads the leader; the next sync only writes
            leader.disconnect()
            call = lambda: s.sync_leader([0.0] * 6)  # noqa: E731
        else:
            line.disconnect()
            call = lambda: s.line_output("done", True)  # noqa: E731
        with pytest.raises(RuntimeError, match="not connected"):
            call()
        assert {"leader_torque": "leader torque", "sync_leader": "leader sync", "line_output": "line output"}[
            path
        ] in s.holds[-1]["reason"]
        with pytest.raises(StopLatched):
            s.command([0.0] * 6)
        assert s.latched and not s.armed and s.robot.sent == []
    finally:
        s.stop()


# ---------------------------------------------------------------- Opus round 2: speed between received writes


def test_arm_speed_counts_between_when_the_robot_received_each_write():
    """n1force: a slow force read before one write must not lend speed to the next. Times are taken from the
    fake's own receipt of each write, not from ``Step.t_ns``."""
    now = [1_000_000_000]
    received = []

    class ReceiptArm(FakeArm):
        FAKE = True

        def act(self, target):
            received.append(now[0])
            move(self, target)

    robot = ReceiptArm()
    robot.connect()
    slow = [False]

    def force():
        if slow[0]:
            now[0] += 50_000_000  # a 50 ms force read, after System 0 took the command
        return 1.0

    lim = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=0.25, max_force=50.0)
    s0 = System0(robot, lim, force=force, clock_ns=lambda: now[0])
    s0.start()
    speed = np.asarray(lim.max_speed)
    for i in range(60):
        now[0] += 10_000_000
        slow[0] = i % 10 == 5
        s0.command(np.asarray(lim.hi) if (i // 10) % 2 == 0 else np.asarray(lim.lo))
    s0.stop()
    sent, t = np.asarray(robot.sent), np.asarray(received, dtype=float) / 1e9
    assert np.all(np.abs(np.diff(sent, axis=0)) <= speed * np.diff(t)[:, None] + 1e-12)


def test_leader_speed_counts_between_when_the_leader_received_each_write():
    now = [1_000_000_000]
    received = []

    class ReceiptLeader(FakeTeleop):
        """Stamps each write when the device takes it (its pose changes), and reads slowly."""

        FAKE = True
        reading = False

        def read(self):
            now[0] += 50_000_000
            self.reading = True
            try:
                return super().read()
            finally:
                self.reading = False

        @property
        def _values(self):
            return self._v

        @_values.setter
        def _values(self, v):
            if self.connected and not self.reading:
                received.append(now[0])  # a write landed
            self._v = v

    leader = ReceiptLeader()
    leader.connect()
    robot = slots.create("robot", "fake")
    robot.connect()
    lim = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=2, max_step=10.0)
    s = System0(robot, lim, teleop=leader, clock_ns=lambda: now[0])
    s.start()
    s.leader_torque(True)
    sent = []
    for _ in range(5):
        now[0] += 10_000_000
        s.command(robot.q)
        sent.append(s.sync_leader((3.0, 1.5, 1.5, 1.5, 1.5, 1.0)))
    s.stop()
    assert len(received) == len(sent)
    d = np.abs(np.diff(np.asarray(sent), axis=0))
    dt = np.diff(np.asarray(received, dtype=float) / 1e9)
    assert np.all(d <= np.asarray(lim.max_speed) * dt[:, None] + 1e-12)


# ---------------------------------------------------------------- Grok round 1 (f08_probe.py)


def test_arm_bumped_out_of_joint_limits_during_torque_on_holds():
    """The gate read an in-limit pose; the gripper is bumped to -1 while torque comes on. The baseline is the
    pose read after torque on, and it is outside [0, 1], so start holds and nothing is sent."""

    class Bumped(FakeArm):
        FAKE = True

        def set_torque(self, on):
            self.torque_on = bool(on)
            if on:
                self.q[5] = -1.0

    robot = Bumped()
    robot.connect()
    s = System0(robot, SafetyLimits.from_equipment(robot.equipment(), watchdog_s=2), clock_ns=lambda: 1_000_000_000)
    with pytest.raises(GateRefused, match="outside its joint limits"):
        s.start()
    assert s.latched and not s.armed
    with pytest.raises(StopLatched):
        s.command(np.zeros(6))
    assert robot.sent == []


@pytest.mark.parametrize("reading", [-1e6, -10.5, 1e6])
def test_force_limit_compares_magnitude(reading):
    f = [1.0]
    s = build(settings={"max_force": 10.0}, force=lambda: f[0])
    s.start()
    f[0] = reading
    with pytest.raises(StopLatched, match="over the limit"):
        s.command([0.05, 0, 0, 0, 0, 0])
    assert s.latched and s.robot.sent == []
    s.stop()


def test_negative_force_at_start_is_refused():
    s = build(settings={"max_force": 10.0}, force=lambda: -1e6)
    with pytest.raises(GateRefused, match="over the limit"):
        s.start()
    assert s.robot.sent == []


def test_arm_outside_the_workspace_at_start_is_refused():
    s = build(settings={"workspace": ((-0.5, -1.0, -1.0), (0.5, 1.0, 1.0))}, fk=lambda q: (float(q[0]), 0.0, 0.0))
    s.robot.q[0] = 1.0
    with pytest.raises(GateRefused, match="outside the workspace"):
        s.start()
    assert not s.armed and s.robot.sent == []


# ---------------------------------------------------------------- Codex round 3


def test_forget_station_and_reconnect_cannot_replay_a_spent_token():
    from rplat.safety import forget_station
    from rplat.schema import StartToken, new_id

    class BenchArm(FakeArm):  # real: FAKE is not stated on this class
        pass

    wall = time.time_ns()  # a real device: System 0 reads the real wall clock only
    sid, ws = new_id("sta"), new_id("ws")
    tok = StartToken(
        workspace_id=ws,
        station_id=sid,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=wall - 1_000_000_000,
        expires_at_ns=wall + 59_000_000_000,
    )

    def connect():
        r = BenchArm()
        r.connect()
        return System0(r, SafetyLimits.from_equipment(r.equipment(), watchdog_s=2), station_id=sid, workspace_id=ws)

    s = connect()
    s.start(tok)
    s.stop()
    forget_station(sid)
    s = connect()
    assert "start token was already used" in s.gate_problems(tok)
    with pytest.raises(GateRefused, match="already used"):
        s.start(tok)
    assert not s.armed


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_speed_between_receipts_holds_when_the_write_itself_is_slow(seed):
    """``act`` takes an irregular time; the robot takes the target at a random point inside the call. The gap
    between two receipts must allow the move under max_speed."""
    now = [1_000_000_000]
    rng = np.random.default_rng(seed)
    received = []

    class SlowBus(FakeArm):
        FAKE = True

        def act(self, target):
            before, after = (int(x) for x in rng.integers(0, 30_000_000, size=2))  # up to 30 ms either side
            now[0] += before
            received.append(now[0])
            move(self, target)
            now[0] += after

    robot = SlowBus()
    robot.connect()
    lim = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=2)  # default max_step 0.15, speed 3 rad/s
    s = System0(robot, lim, clock_ns=lambda: now[0])
    s.start()
    for i in range(200):
        now[0] += 10_000_000
        s.command(np.asarray(lim.hi) if (i // 20) % 2 == 0 else np.asarray(lim.lo))
    s.stop()
    sent, t = np.asarray(robot.sent), np.asarray(received, dtype=float) / 1e9
    v = np.abs(np.diff(sent, axis=0)) / np.diff(t)[:, None]
    assert v.max() <= np.max(lim.max_speed) + 1e-9
    assert np.all(np.abs(np.diff(sent, axis=0)) <= np.asarray(lim.max_speed) * np.diff(t)[:, None] + 1e-12)
