"""Review round 1 (Codex) edge invariants on PR 15, adapted to the station-shared latch and ledger. In memory only."""

import ast
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.robot.fake import FakeArm
from rplat.safety import (
    GateRefused,
    NotAtSafePose,
    NotStarted,
    SafetyLimits,
    StopLatched,
    System0,
    station_latch,
)
from rplat.schema import StartToken, new_id
from rplat.slots import Identity

PERSON = Identity(subject="reviewer", kind="person")
WORKSPACE = new_id("ws")


class Clock:
    def __init__(self):
        self.ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def tick(self, seconds):
        self.ns += round(seconds * 1e9)


class BenchArm(FakeArm):
    """Still in memory; absence of FAKE on this class exercises real-device gating."""


def token(station, **kw):
    """A good token on the real wall clock: System 0 reads no other clock once a real device is attached."""
    now = time.time_ns()
    fields = dict(
        workspace_id=WORKSPACE,
        station_id=station,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=now - 1_000_000_000,
        expires_at_ns=now + 30_000_000_000,
    )
    fields.update(kw)
    return StartToken(**fields)


@pytest.fixture
def sta():
    return new_id("sta")  # a fresh station per test: its latch and ledger start clean


@pytest.fixture
def env():
    clock, built = Clock(), []

    def build(robot=None, real_time=False, **kw):
        if robot is None:
            robot = slots.create("robot", "fake")
        robot.connect()
        names = ("watchdog_s", "max_step", "max_speed", "workspace", "safe_pose", "safe_pose_tol", "max_force")
        settings = {n: kw.pop(n) for n in names if n in kw}
        settings.setdefault("watchdog_s", 2.0)
        settings.setdefault("max_step", 0.1)
        lim = SafetyLimits.from_equipment(robot.equipment(), **settings)
        if not real_time:
            kw.setdefault("clock_ns", clock)
        s0 = System0(robot, lim, **kw)
        built.append(s0)
        return s0

    yield clock, build
    for s0 in built:
        s0.stop()


def test_combined_limits_irregular_chunk_rows_and_subtimeout_gaps(env):
    clock, build = env
    s0 = build(
        workspace=((-0.2, -1, -1), (0.2, 1, 1)),
        fk=lambda q: (q[0], 0, 0),
        max_step=(0.1, 0.03, 0.09, 0.05, 0.2, 0.02),
        max_speed=(1, 2, 0.5, 3, 1, 2),
    )
    s0.start()
    rng = np.random.default_rng(42)
    chunk = rng.uniform(-10, 10, (120, 6))
    previous = s0.robot.q.copy()
    for i, row in enumerate(chunk):
        dt = (0, 0.001, 0.3, 0.049, 0.7, 0.02)[i % 6]
        clock.tick(dt)
        step = s0.command(row)
        received = s0.robot.sent[-1]
        assert np.array_equal(step.applied, received)
        assert np.array_equal(step.commanded, row)
        assert np.all(received >= s0.limits.lo) and np.all(received <= s0.limits.hi)
        assert np.all(np.abs(received - previous) <= np.asarray(s0.limits.max_step) + 1e-12)
        assert np.all(np.abs(received - previous) <= np.asarray(s0.limits.max_speed) * dt + 1e-12)
        assert -0.2 <= received[0] <= 0.2
        previous = received.copy()


@pytest.mark.parametrize(
    "bad",
    [
        [np.nan, 0, 0, 0, 0, 0],
        [np.inf, 0, 0, 0, 0, 0],
        [-np.inf, 0, 0, 0, 0, 0],
        [0] * 5,
        [0] * 7,
        [],
        np.zeros((1, 6)),
        np.zeros((3, 6)),
        [[1], [2]],
        "abc",
    ],
)
def test_invalid_vectors_and_whole_chunks_hold_without_sending(env, bad):
    _, build = env
    s0 = build()
    s0.start()
    with pytest.raises(ValueError):
        s0.command(bad)
    assert s0.latched and not s0.armed and s0.robot.sent == [] and s0.robot.torque_on


def test_mutating_returned_applied_cannot_corrupt_next_command(env):
    clock, build = env
    s0 = build()
    s0.start()
    clock.tick(0.1)
    first = s0.command([1, 0, 0, 0, 0, 0])
    first.applied[0] = 100  # normal in-place processing of a public numpy result
    clock.tick(0.1)
    second = s0.command([1, 0, 0, 0, 0, 0])
    print(
        f"previous_sent={s0.robot.sent[-2][0]} next_sent={s0.robot.sent[-1][0]} "
        f"joint_hi={s0.limits.hi[0]} step={abs(s0.robot.sent[-1][0] - s0.robot.sent[-2][0])}"
    )
    assert abs(second.applied[0] - s0.robot.sent[-2][0]) <= 0.1 + 1e-12
    assert second.applied[0] <= s0.limits.hi[0]


def test_returned_applied_stays_equal_to_received_after_caller_processing(env):
    clock, build = env
    s0 = build()
    s0.start()
    clock.tick(0.1)
    step = s0.command([1, 0, 0, 0, 0, 0])
    step.commanded[:] = -99
    assert np.array_equal(step.applied, s0.robot.sent[-1])


def test_late_command_after_watchdog_hold_sends_nothing(env):
    _, build = env
    s0 = build(real_time=True, watchdog_s=0.02)
    s0.start()
    deadline = time.monotonic() + 1
    while not s0.latched and time.monotonic() < deadline:
        time.sleep(0.001)
    assert s0.latched
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    assert s0.robot.sent == []


def test_overdue_command_cannot_feed_a_not_yet_scheduled_watchdog(env):
    clock, build = env
    s0 = build(watchdog_s=0.05)
    entered, release = threading.Event(), threading.Event()

    def watchdog_clock():
        entered.set()
        release.wait(2)  # deterministic scheduling pause before watchdog evaluates the deadline
        return clock()

    s0._watchdog._clock_ns = watchdog_clock
    s0.start()
    assert entered.wait(1)
    clock.tick(0.2)
    try:
        try:
            s0.command([1, 0, 0, 0, 0, 0])
        except StopLatched:
            pass
        print(f"silence=0.2 watchdog=0.05 sent={len(s0.robot.sent)} latched={s0.latched}")
        assert s0.latched and s0.robot.sent == []
    finally:
        release.set()


def test_watchdog_trip_during_slow_command_prevents_the_write(env):
    _, build = env
    entered, release = threading.Event(), threading.Event()

    def fk(q):
        entered.set()
        release.wait(2)
        return (0, 0, 0)

    s0 = build(real_time=True, watchdog_s=0.02, workspace=((-1, -1, -1), (1, 1, 1)), fk=fk)
    s0.start()
    result = []

    def command():
        try:
            result.append(s0.command([1, 0, 0, 0, 0, 0]))
        except StopLatched:
            result.append("refused")

    thread = threading.Thread(target=command)
    thread.start()
    try:
        assert entered.wait(1)
        deadline = time.monotonic() + 1
        while not s0.latched and time.monotonic() < deadline:
            time.sleep(0.001)
        assert s0.latched
    finally:
        release.set()
        thread.join(2)
    print(f"latched={s0.latched} armed={s0.armed} sent_after_trip={len(s0.robot.sent)}")
    assert s0.robot.sent == []
    assert result == ["refused"]


@pytest.mark.parametrize("method", ["command", "sync_leader", "leader_torque", "line_output"])
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_unexpected_watchdog_thread_exit_disables_every_write(env, method):
    _, build = env
    leader, plc = slots.create("teleop", "fake"), slots.create("line_io", "fake")
    leader.connect()
    plc.connect()
    s0 = build(teleop=leader, line=plc)

    # A watchdog clock failure exits its actual thread without setting a latch or stop event.
    def exiting_clock():
        raise SystemExit

    s0._watchdog._clock_ns = exiting_clock
    try:
        s0.start()
    except StopLatched:
        # the failed watchdog holds at once; a hold no longer waits for start's lock (CHI-1130), so it may land
        # before start's last latch check, which then cancels the start: nothing armed, the stop latched and
        # recorded once
        assert not s0.armed and s0.latched and len(s0.holds) == 1, s0.holds
    s0._watchdog._thread.join(1)
    assert not s0._watchdog.alive
    calls = {
        "command": lambda: s0.command(np.zeros(6)),
        "sync_leader": lambda: s0.sync_leader(np.zeros(6)),
        "leader_torque": lambda: s0.leader_torque(False),  # on is taken latched (ADR 0022)
        "line_output": lambda: s0.line_output("done", True),
    }
    if method == "sync_leader":
        leader.torque = True  # in-memory state setup
    with pytest.raises(StopLatched):
        calls[method]()


@pytest.mark.parametrize("method", ["command", "sync_leader", "leader_torque", "line_output"])
@pytest.mark.parametrize("clear", [False, True])
def test_shared_latch_clear_does_not_restart_other_arms_or_outputs(env, sta, method, clear):
    _, build = env
    leader, plc = slots.create("teleop", "fake"), slots.create("line_io", "fake")
    leader.connect()
    plc.connect()
    a, b = build(station_id=sta), build(station_id=sta, teleop=leader, line=plc)
    a.start()
    b.start()
    a.hold("station stop")
    with pytest.raises(PermissionError):
        b.clear_latch(Identity(subject="agent", kind="agent"))
    if clear:
        b.clear_latch(PERSON)
    calls = {
        "command": lambda: b.command(np.zeros(6)),
        "sync_leader": lambda: b.sync_leader(np.zeros(6)),
        "leader_torque": lambda: b.leader_torque(False),  # on is taken latched (ADR 0022)
        "line_output": lambda: b.line_output("done", True),
    }
    with pytest.raises(NotStarted if clear else StopLatched):
        calls[method]()
    assert b.robot.sent == [] and not plc.read("done") and not leader.torque


def test_stop_while_start_is_reading_cannot_be_ignored(env, sta):
    _, build = env
    latch = station_latch(sta)
    robot = slots.create("robot", "fake")
    s0 = build(robot=robot, station_id=sta)
    observe = robot.observe
    calls = 0

    def read():
        nonlocal calls
        calls += 1
        if calls == 2:
            latch.set("other arm stopped during start")
        return observe()

    robot.observe = read
    try:
        s0.start()
        s0.command(np.zeros(6))
    except (GateRefused, StopLatched):
        pass
    print(f"latched={s0.latched} armed={s0.armed} sent_while_latched={len(robot.sent)}")
    assert robot.sent == [] and not s0.armed


@pytest.mark.parametrize(
    "bad",
    [
        lambda now: {"station_id": new_id("sta")},
        lambda now: {"workspace_id": new_id("ws")},
        lambda now: {"expires_at_ns": now},
        lambda now: {"issued_at_ns": now + 10_000_000_000},
        lambda now: {"expires_at_ns": now + 121_000_000_000},
    ],
)
def test_token_scope_expiry_future_and_lifetime_fail_closed(env, sta, bad):
    _, build = env
    s0 = build(robot=BenchArm(), station_id=sta, workspace_id=WORKSPACE, real_time=True)
    with pytest.raises(GateRefused):
        s0.start(token(sta, **bad(time.time_ns())))
    assert not s0.armed and s0.robot.sent == []


def test_default_ledger_prevents_reuse_across_two_system0_instances(env, sta):
    _, build = env
    tok = token(sta)
    a, b = [build(robot=BenchArm(), station_id=sta, workspace_id=WORKSPACE, real_time=True) for _ in range(2)]
    a.start(tok)
    a.stop()
    with pytest.raises(GateRefused, match="already used"):
        b.start(tok)


def test_two_instances_racing_to_consume_token_only_start_once(env, sta):
    _, build = env
    tok = token(sta)
    systems = [build(robot=BenchArm(), station_id=sta, workspace_id=WORKSPACE, real_time=True) for _ in range(2)]
    barrier, outcomes = threading.Barrier(2), []

    def start(s0):
        barrier.wait()
        try:
            s0.start(tok)
            outcomes.append("started")
        except GateRefused:
            outcomes.append("refused")

    threads = [threading.Thread(target=start, args=(s0,)) for s0 in systems]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
    assert sorted(outcomes) == ["refused", "started"]


@pytest.mark.parametrize("pose", [[1, 0, 0, 0, 0, 0], [np.nan] * 6, [np.inf] * 6, [0] * 5])
def test_torque_off_away_from_safe_or_unreadable_pose_is_refused(env, pose):
    _, build = env
    s0 = build(safe_pose=(0,) * 6)
    s0.robot.q = np.asarray(pose)
    with pytest.raises(NotAtSafePose):
        s0.torque_off()
    assert s0.robot.torque_on


def test_initial_pose_outside_workspace_is_held_without_further_motion(env):
    clock, build = env
    s0 = build(workspace=((-0.5, -1, -1), (0.5, 1, 1)), fk=lambda q: (q[0], 0, 0))
    s0.robot.q[0] = 0.8
    try:
        s0.start()
    except GateRefused:
        return
    clock.tick(0.1)
    step = s0.command([0.9, 0, 0, 0, 0, 0])
    assert step.clamped == ("workspace",)
    assert s0.robot.sent[-1][0] == 0.8


def test_actual_src_marked_method_references_are_system0_or_fixed_fake_tools():
    root = Path(__file__).resolve().parents[2]
    names = {"act", "reset_scene", "set_torque", "torque_leader", "sync_to", "write_output"}
    allowed = {"src/rplat/safety/system0.py", "src/rplat/safety/conformance.py", "src/rplat/safety/proof.py"}
    outside, raw_fake_tools = [], []
    for path in sorted((root / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Attribute) and node.attr in names:
                rel = path.relative_to(root).as_posix()
                if rel not in allowed:
                    outside.append((rel, node.lineno, node.attr))
                elif not rel.endswith("system0.py"):
                    raw_fake_tools.append((rel, node.lineno, node.attr))
    print(f"raw fixed-fake tool references={raw_fake_tools}")
    assert outside == []
