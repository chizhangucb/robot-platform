"""Review round 1 probes on PR 15, each kept as a test: writes outside limits or while latched, via the public API."""

import threading
import time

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
from rplat.schema import new_id


def fake_arm(cls=FakeArm, q=None, **kw):
    r = cls(**kw)
    r.connect()
    if q is not None:
        r.q[:] = q
    return r


def move(arm, target):
    """What FakeArm does on a write, for subclasses that add bus behaviour around it."""
    t = arm._target(target)
    arm.sent.append(t.copy())
    arm.q = t.copy()


def limits(r, **kw):
    kw.setdefault("watchdog_s", 2.0)
    kw.setdefault("max_step", 0.05)
    return SafetyLimits.from_equipment(r.equipment(), **kw)


def inside(r, lim):
    sent = np.asarray(r.sent)
    lo, hi = np.asarray(lim.lo), np.asarray(lim.hi)
    return bool(np.all((sent >= lo) & (sent <= hi)))


# ---------------------------------------------------------------- item 1: a stop during start


def test_a_hold_from_another_thread_during_a_slow_start_cancels_it():
    """probe2 R2: hold() gave up on the lock while start() was in bus I/O; 3 commands went out latched."""

    class SlowTorque(FakeArm):
        FAKE = True

        def set_torque(self, on):
            time.sleep(0.3)  # bus write
            self.torque_on = bool(on)

    r = fake_arm(SlowTorque)
    s0 = System0(r, limits(r, watchdog_s=0.4))
    th = threading.Thread(target=lambda: (time.sleep(0.05), s0.hold("monitor: collision detected")))
    th.start()
    with pytest.raises(StopLatched, match="collision"):
        s0.start()
    th.join()
    assert s0.latched and not s0.armed
    for _ in range(3):
        with pytest.raises(StopLatched):
            s0.command(np.asarray(r.q))
    assert r.sent == []


def test_a_stop_pressed_inside_start_io_cancels_it():
    """probe d1: a station latch set while start() is turning torque on."""
    sta = new_id("sta")

    class PressDuringTorque(FakeArm):
        FAKE = True

        def set_torque(self, on):
            station_latch(sta).set("person pressed stop on the station")
            self.torque_on = bool(on)

    r = fake_arm(PressDuringTorque)
    s0 = System0(r, limits(r), station_id=sta)
    with pytest.raises(StopLatched, match="pressed stop"):
        s0.start()
    with pytest.raises(StopLatched):
        s0.command(np.asarray(r.q))
    assert r.sent == [] and not s0.armed


def test_a_stop_from_a_real_thread_while_start_reads_the_arm():
    """probe d1b: the second observe in start() is slow and a button thread sets the shared latch meanwhile."""
    sta = new_id("sta")

    class SlowObserve(FakeArm):
        FAKE = True
        n = 0

        def observe(self):
            self.n += 1
            if self.n == 2:
                time.sleep(0.05)
            return super().observe()

    r = fake_arm(SlowObserve)
    s0 = System0(r, limits(r), station_id=sta)
    th = threading.Thread(target=lambda: (time.sleep(0.02), station_latch(sta).set("e-stop button")))
    th.start()
    with pytest.raises(StopLatched):
        s0.start()
    th.join()
    with pytest.raises(StopLatched):
        s0.command(np.asarray(r.q))
    assert r.sent == []


def test_a_hold_during_a_stuck_write_stops_every_later_write():
    """hold() cannot take the lock while a write is stuck: it sets the latch, and no write starts after it."""

    class StuckBus(FakeArm):
        FAKE = True
        stuck = False

        def act(self, target):
            if self.stuck:
                time.sleep(0.3)
            move(self, target)

    r = fake_arm(StuckBus)
    s0 = System0(r, limits(r, watchdog_s=0.2))
    s0.start()
    s0.command(np.asarray(r.q))
    r.stuck = True
    raised = []

    def stuck_command():
        try:
            s0.command(np.asarray(r.q))
        except StopLatched as e:
            raised.append(e)

    t = threading.Thread(target=stuck_command)
    t.start()
    time.sleep(0.05)
    s0.hold("monitor")  # gives up on the lock after watchdog_s / 4, sets the latch only
    assert s0.latched
    t.join()
    assert raised  # the write returned past the watchdog time (PR 26 round 3): it never feeds an expired watchdog
    sent = len(r.sent)
    assert not s0.armed  # the stuck write saw the stop when it returned
    with pytest.raises(StopLatched):
        s0.command(np.asarray(r.q))
    assert len(r.sent) == sent and len(s0.holds) == 1


# ---------------------------------------------------------------- item 2: one array shared by step, prev and robot


def test_step_arrays_are_the_callers_own_copies():
    """probe h1: a recorder mutating Step.applied moved the step reference, and the next write jumped."""
    r = fake_arm()
    s0 = System0(r, limits(r))
    s0.start()
    st = s0.command(np.zeros(6))
    st.applied[:] = 3.0  # a recorder normalizing in place
    st.commanded[:] = 3.0
    assert np.all(r.sent[-1] == 0.0)
    time.sleep(0.02)
    before = np.asarray(r.sent[-1])
    s0.command(np.asarray(s0.limits.hi))
    assert np.all(np.abs(np.asarray(r.sent[-1]) - before) <= 0.05 + 1e-12)
    s0.stop()


def test_an_adapter_converting_units_in_place_changes_nothing_in_system_0():
    """probe2 R3 and h2: rad to ticks in place inside act(); the next write went to 325 rad."""

    class TicksArm(FakeArm):
        FAKE = True

        def act(self, target):
            move(self, target)
            target *= 4096 / (2 * np.pi)

    r = fake_arm(TicksArm, q=0.5)
    lim = limits(r)
    s0 = System0(r, lim)
    s0.start()
    st1 = s0.command(np.full(6, 0.5))
    time.sleep(0.01)
    s0.command(np.full(6, 0.5))
    assert np.allclose(st1.applied, 0.5) and inside(r, lim)
    assert np.allclose(r.sent[-1], 0.5)
    s0.stop()


def test_the_callers_target_is_never_kept():
    r = fake_arm()
    s0 = System0(r, limits(r))
    s0.start()
    target = np.zeros(6)
    st = s0.command(target)
    target[:] = 9.0
    assert np.all(st.commanded == 0.0) and np.all(r.sent[-1] == 0.0)
    s0.stop()


@pytest.mark.parametrize("bad", [["0.1"] * 6, [True] * 6, np.zeros((2, 6)), [[0.0] * 3, [0.0]], None])
def test_non_numbers_and_wrong_shapes_hold(bad):
    """probe a3: strings were parsed as numbers."""
    r = fake_arm()
    s0 = System0(r, limits(r))
    s0.start()
    with pytest.raises(ValueError):
        s0.command(bad)
    assert s0.latched and r.sent == []


# ---------------------------------------------------------------- item 3: clock read outside the lock


def test_a_caller_preempted_after_reading_the_clock_cannot_go_past_a_limit():
    """probe2 R1: a stale timestamp gave a negative dt, the speed limit went negative, joints went past lo."""
    r = fake_arm()
    lim = limits(r)
    lo = np.asarray(lim.lo)
    r.q[:] = lo + 0.01

    def clock():
        t = time.monotonic_ns()
        if threading.current_thread().name == "late":
            time.sleep(0.2)
        return t

    s0 = System0(r, lim, clock_ns=clock)
    s0.start()
    late = threading.Thread(name="late", target=lambda: s0.command(lo + 0.02))
    late.start()
    time.sleep(0.05)
    s0.command(lo + 0.01)
    late.join()
    sent = np.vstack([lo + 0.01, np.asarray(r.sent)])
    assert inside(r, lim) and np.all(np.abs(np.diff(sent, axis=0)) <= 0.05 + 1e-12)
    s0.stop()


def test_a_backwards_clock_moves_nothing(robot=None):
    t = [1_000_000_000]
    r = fake_arm(q=0.1)
    s0 = System0(r, limits(r), clock_ns=lambda: t[0])
    s0.start()
    t[0] -= 500_000_000
    st = s0.command(np.full(6, 1.0))
    assert np.allclose(st.applied, 0.1) and st.clamped == ("step", "speed")
    s0.stop()


# ---------------------------------------------------------------- items 4 to 10


def test_sync_leader_has_step_and_speed_limits():
    """probe f: one call moved the leader 6 rad."""
    r = fake_arm()
    lead = slots.create("teleop", "fake")
    lead.connect()
    s0 = System0(r, limits(r), teleop=lead)
    s0.start()
    s0.leader_torque(True)
    before = np.asarray(lead.read().values)
    for _ in range(5):
        time.sleep(0.01)
        prev = np.asarray(s0.sync_leader([3.0, 1.5, 1.5, 1.5, 1.5, 1.0]))
        assert np.all(np.abs(prev - before) <= 0.05 + 0.02)  # one step, plus the fake leader's own drift
        before = np.asarray(lead.read().values)
    s0.stop()


def test_scene_reset_goes_through_system_0_and_never_on_a_real_arm():
    r = fake_arm(q=0.3)
    s0 = System0(r, limits(r))
    with pytest.raises(NotStarted):
        s0.scene_reset()
    s0.start()
    s0.scene_reset({"ball": 1})
    assert np.allclose(r.q, 0.0) and r.torque_on
    time.sleep(0.01)
    st = s0.command(np.full(6, 0.3))
    assert np.all(np.abs(st.applied) <= 0.05 + 1e-12)  # step reference is the reset pose
    s0.stop()

    class BenchArm(FakeArm):
        """Real."""

    b = fake_arm(BenchArm)
    real = System0(b, limits(b), station_id=new_id("sta"), workspace_id=new_id("ws"))
    with pytest.raises(Exception, match="not reset by teleport"):
        real.scene_reset()


@pytest.mark.parametrize("which", ["fk", "force"])
def test_a_failing_fk_or_force_read_holds(which):
    """probe a4: the fk error escaped and left System 0 armed."""
    r = fake_arm()
    calls = [0]

    passes = 2 if which == "fk" else 1  # start reads fk at the gate and again after torque on; force at the gate

    def boom(*a):
        calls[0] += 1
        if calls[0] > passes:  # start's reads pass, the command's fails
            raise ZeroDivisionError("sensor gone")
        return 1.0

    if which == "fk":
        s0 = System0(r, limits(r, workspace=((-1, -1, -1), (1, 1, 1))), fk=lambda q: (boom(), 0.0, 0.0))
    else:
        s0 = System0(r, limits(r, max_force=10.0), force=boom)
    s0.start()
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    assert s0.latched and not s0.armed and r.sent == []


def test_an_event_listener_failing_during_start_holds():
    """probe b1: on_event raising left System 0 armed with the watchdog running."""
    r = fake_arm()

    def boom(e):
        if e["type"] == "motion_started":
            raise RuntimeError("logger down")

    s0 = System0(r, limits(r, watchdog_s=0.2), on_event=boom)
    with pytest.raises(RuntimeError, match="logger down"):
        with s0.running():
            pass
    assert s0.latched and not s0.armed
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    time.sleep(0.3)
    assert len(s0.holds) <= 1 and r.sent == []


def test_a_listener_failing_never_stops_the_latch_from_setting():
    r = fake_arm()

    def boom(e):
        raise RuntimeError("logger down")

    s0 = System0(r, limits(r), on_event=boom, station_id=new_id("sta"))
    s0.latch.set("stop")
    assert s0.latched and s0.latch.listener_errors


def test_torque_off_refuses_a_stale_pose():
    """item 10: the pose has to be read now, not remembered."""
    lag = [0.0]
    r = fake_arm(clock=lambda: time.monotonic() - lag[0])
    s0 = System0(r, limits(r, safe_pose=(0.0,) * 6))
    lag[0] = 1.0
    with pytest.raises(NotAtSafePose, match="old"):
        s0.torque_off()
    assert r.torque_on
    lag[0] = 0.0
    s0.torque_off()
    assert not r.torque_on


def test_two_system_0s_at_one_station_share_one_token_and_one_latch():
    """probe c1: each had its own ledger, so one token started both."""
    from rplat.schema import StartToken

    sta, ws = new_id("sta"), new_id("ws")
    now = time.time_ns()
    tok = StartToken(
        workspace_id=ws,
        station_id=sta,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=now - 1,
        expires_at_ns=now + 30_000_000_000,
    )

    class BenchArm(FakeArm):
        """Real."""

    a = fake_arm(BenchArm)
    b = fake_arm(BenchArm, role="follower")
    s_a = System0(a, limits(a), station_id=sta, workspace_id=ws)
    s_b = System0(b, limits(b), station_id=sta, workspace_id=ws)
    s_a.start(tok)
    with pytest.raises(GateRefused, match="already used"):
        s_b.start(tok)
    assert s_a.latch is s_b.latch
    s_a.stop()
