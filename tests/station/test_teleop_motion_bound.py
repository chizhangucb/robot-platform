"""S2 (CHI-991): every teleop target that reaches System 0 is bounded by the arm's own max speed over the real time
since the last accepted target, never by a step count. A bursty, stalled or late read never makes a bigger jump.

Unit tests drive ``TeleopDriver`` on a hand-set clock; the loop tests run a hostile leader on sim6 and sim7 through
the control loop and System 0 and read what the arm got."""

import math

import numpy as np
import pytest
from collect_kit import teleop_rig
from loop_kit import ROLE

from rplat.adapters.teleop._path import JOINTS
from rplat.data.session import SessionReader
from rplat.safety import reset_stations
from rplat.schema import ActionPart, ActionSpec, InitialCondition
from rplat.slots import PolicyInput, TeleopReading
from rplat.station.collect import TeleopDriver, TeleopRefused, motion_bound
from rplat.station.executor import PolicyError

RATE = 50.0
SPEED = 3.0  # sim6's stated max velocity, rad/s
STEP = 0.1  # the station default max step, rad


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


# ---------------------------------------------------------------- the driver on a hand-set clock


class Clock:
    def __init__(self):
        self.ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def advance(self, s):
        self.ns += round(s * 1e9)


class Leader:
    """Gives whatever ``values`` holds, engaged, with a fresh time each read."""

    def __init__(self, names=JOINTS):
        self.names = tuple(names)
        self.values = [0.0] * len(self.names)
        self.engaged = True
        self.t = 0

    def action_spec(self):
        return ActionSpec(
            parts=[
                ActionPart(arm=ROLE, space="joint_position", reference="absolute", units="rad", components=self.names)
            ]
        )

    def read(self):
        self.t += 1
        return TeleopReading(time_ns=self.t, values=tuple(self.values), engaged=self.engaged)


def make(clock, dev, spc=2):
    return TeleopDriver(
        dev,
        arm=ROLE,
        joints=JOINTS,
        horizon=spc + 2,
        dt=1 / RATE,
        clock_ns=clock,
        max_step=dict.fromkeys(JOINTS, STEP),
        max_speed=dict.fromkeys(JOINTS, SPEED),
        steps_per_call=spc,
    )


def call(drv, pose=(0.0,) * 6):
    return drv.infer(PolicyInput(observations={f"{ROLE}/joint_states": np.asarray(pose, dtype=float)}))


def started(spc=2):
    """A driver whose take has begun at the zero pose with one accepted reading there."""
    clock, dev = Clock(), Leader()
    drv = make(clock, dev, spc)
    call(drv)
    return clock, dev, drv


def test_at_50hz_a_read_is_held_to_what_the_speed_limit_allows_not_the_step_count():
    # two ticks per call at 50 Hz: the speed limit allows 3 rad/s x 0.04 s = 0.12 rad; the old bound was 0.2
    clock, dev, drv = started()
    assert np.allclose(drv.budget, 0.12)
    clock.advance(0.04)
    dev.values[0] = 0.15
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "jump" and "max speed" in str(e.value)


def test_a_read_inside_the_speed_limit_is_followed():
    clock, dev, drv = started()
    clock.advance(0.04)
    dev.values[0] = 0.119
    ch = call(drv)
    assert math.isclose(ch.data[0], 0.119)


def test_a_bursty_read_soon_after_the_last_gets_a_smaller_bound():
    clock, dev, drv = started()
    clock.advance(0.005)  # 5 ms after the last accepted target: 3 rad/s allows 0.015 rad
    dev.values[0] = 0.05
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "jump"


def test_a_burst_of_reads_cannot_walk_further_than_the_speed_limit_over_the_time_they_took():
    clock, dev, drv = started()
    pos = 0.0
    for _ in range(10):  # ten reads 4 ms apart, each moving exactly what 4 ms allows: 0.012 rad each
        clock.advance(0.004)
        pos += 0.012
        dev.values[0] = pos
        call(drv)
    clock.advance(0.004)
    dev.values[0] = pos + 0.013  # one hair more than 4 ms allows
    with pytest.raises(TeleopRefused):
        call(drv)


def test_a_stalled_then_sudden_read_gets_no_more_than_one_call():
    clock, dev, drv = started()
    clock.advance(0.4)  # a source silent for 0.4 s (under the 0.5 s stall limit): speed alone would allow 1.2 rad
    dev.values[0] = 0.15
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "jump"


def test_a_late_read_inside_one_calls_budget_is_followed():
    clock, dev, drv = started()
    clock.advance(0.4)
    dev.values[0] = 0.12
    call(drv)


def test_a_huge_jump_is_refused():
    clock, dev, drv = started()
    clock.advance(0.04)
    dev.values[3] = 1.5
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "jump" and "wrist_flex" in str(e.value)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_a_non_finite_read_is_refused(bad):
    clock, dev, drv = started()
    clock.advance(0.04)
    dev.values[1] = bad
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "not_finite"


def test_a_clock_that_stands_still_allows_no_motion():
    clock, dev, drv = started()
    dev.values[0] = 1e-6
    with pytest.raises(TeleopRefused):
        call(drv)
    dev.values[0] = 0.0
    call(drv)  # standing still is always allowed


def test_the_first_reading_of_a_take_is_held_to_one_calls_worth_from_the_follower():
    clock, dev = Clock(), Leader()
    drv = make(clock, dev)
    dev.values[0] = 0.15  # inside the old 0.2, past one call at max speed
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "off_pose"
    drv.reset()
    dev.values[0] = 0.11
    call(drv)


def test_a_slower_station_speed_limit_tightens_the_bound():
    clock, dev = Clock(), Leader()
    drv = TeleopDriver(
        dev,
        arm=ROLE,
        joints=JOINTS,
        horizon=4,
        dt=1 / RATE,
        clock_ns=clock,
        max_step=dict.fromkeys(JOINTS, STEP),
        max_speed={**dict.fromkeys(JOINTS, SPEED), "gripper": 0.5},
        steps_per_call=2,
    )
    call(drv)
    clock.advance(0.04)
    dev.values[5] = 0.03  # 0.5 rad/s x 0.04 s = 0.02
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert "gripper" in str(e.value)


@pytest.mark.parametrize(
    "max_speed",
    [
        None,
        {},
        dict.fromkeys(JOINTS, float("nan")),
        dict.fromkeys(JOINTS, 0.0),
        dict.fromkeys(JOINTS, -1.0),
        dict.fromkeys(JOINTS, True),
    ],
)
def test_a_driver_without_a_speed_limit_for_every_joint_is_refused(max_speed):
    with pytest.raises(ValueError, match="max_speed"):
        TeleopDriver(
            Leader(),
            arm=ROLE,
            joints=JOINTS,
            horizon=4,
            dt=0.02,
            clock_ns=Clock(),
            max_step=dict.fromkeys(JOINTS, STEP),
            max_speed=max_speed,
            steps_per_call=2,
        )


@pytest.mark.parametrize("dt", [0, -0.02, float("nan"), float("inf"), True])
def test_a_driver_without_a_finite_period_is_refused(dt):
    with pytest.raises(ValueError, match="dt"):
        TeleopDriver(
            Leader(),
            arm=ROLE,
            joints=JOINTS,
            horizon=4,
            dt=dt,
            clock_ns=Clock(),
            max_step=dict.fromkeys(JOINTS, STEP),
            max_speed=dict.fromkeys(JOINTS, SPEED),
            steps_per_call=2,
        )


@pytest.mark.parametrize("elapsed", [float("nan"), -1.0, float("inf")])
def test_a_gap_that_is_not_a_time_counts_as_none(elapsed):
    b = motion_bound(np.full(6, SPEED), np.full(6, STEP), 2, 0.04, elapsed)
    assert np.all(b == 0.0)


# ---------------------------------------------------------------- a hostile leader through the loop and System 0


class Hostile:
    """A leader arm driven by a script, on whatever arm it is given (``names``, ``home``). The take starts at the
    follower's pose; the ``k``-th read of a take moves the first joint by ``script(k)`` from there."""

    def __init__(self, names, script):
        self.names, self.script = tuple(names), script
        self.k = 0
        self.base = None
        self.t = 0
        self.log: list[tuple[int, float]] = []  # (read in take, pan offset)

    def action_spec(self):
        return ActionSpec(
            parts=[
                ActionPart(arm=ROLE, space="joint_position", reference="absolute", units="rad", components=self.names)
            ]
        )

    def connect(self):
        pass

    def disconnect(self):
        pass

    def begin(self, pose):
        self.base, self.k = [float(x) for x in pose], 0

    def read(self):
        self.k += 1
        self.t += 1
        v = list(self.base)
        d = self.script(self.k)
        v[0] += d
        self.log.append((self.k, d))
        return TeleopReading(time_ns=self.t, values=tuple(v), engaged=True)


def smooth(k):  # 0.5 sin(5 t): peak speed 2.5 rad/s, under sim6's 3 rad/s, one read every 0.04 s
    return 0.5 * math.sin(5 * k * 0.04)


def burst(k):  # 1 rad/s, but every fourth read delivers three reads at once (0.14 rad: under 0.2, over 0.12)
    return 0.04 * k + (0.1 if k >= 8 else 0.0)


def stall_then_jump(k):  # moves, freezes for ten reads, then 0.15 rad at once
    return 0.0 if k < 12 else 0.15


def huge(k):
    return 0.0 if k < 6 else 1.5


def nan(k):
    return 0.0 if k < 6 else float("nan")


def run(tmp_path, model, script, episode_s=1.0):
    from rplat import slots

    names = slots.create("robot", model, role=ROLE, control_hz=RATE).joint_names
    dev = Hostile(names, script)
    r = teleop_rig(tmp_path, dev, model=model, episode_s=episode_s)
    accepted: list[tuple[int, np.ndarray]] = []  # (station ns, target) of each chunk the driver gave
    inner = r.driver.infer

    def spy(inp):
        ch = inner(inp)
        accepted.append((r.loop._now(), np.asarray(ch.data[: len(names)], dtype=float)))
        return ch

    r.driver.infer = spy
    home = list(r.robot.home_pose)
    err = None
    try:
        r.loop.run_episode(InitialCondition(seed=0, arm_start={ROLE: home}))
    except PolicyError as e:
        err = e
    r.loop.close()
    r.writer.close()
    return r, dev, accepted, err


def follower_speeds(r):
    """Per-tick joint speed of what System 0 applied, rad/s, from the recorded applied actions and their times."""
    fs = [f for f in SessionReader(r.path).frames() if f.applied is not None and f.applied_time_ns is not None]
    out = []
    for a, b in zip(fs, fs[1:]):
        dt = (b.applied_time_ns - a.applied_time_ns) / 1e9
        if dt > 0:
            out.append(np.abs(np.asarray(b.applied) - np.asarray(a.applied)) / dt)
    return np.asarray(out)


def check_targets(r, accepted):
    """Every target the driver gave moved no further from the one before than max speed over the real gap
    (capped at one call), and System 0 wrote every arm command."""
    speed = np.asarray(r.s0.limits.max_speed)
    for (t0, a), (t1, b) in zip(accepted[1:], accepted[2:]):  # [0] is the warm-up take
        gap = min((t1 - t0) / 1e9, r.driver.call_s)
        assert np.all(np.abs(b - a) <= speed * gap + 1e-9), (t0, t1, b - a)
    assert len(r.robot.sent) == r.s0.arm_writes  # nothing reached the arm except through System 0


@pytest.mark.parametrize("model", ["sim6", "sim7"])
def test_a_leader_inside_the_speed_limit_runs_the_whole_episode_and_the_follower_never_exceeds_it(tmp_path, model):
    r, dev, accepted, err = run(tmp_path, model, smooth)
    assert err is None
    assert [e["data"]["reason"] for e in SessionReader(r.path).events() if e["type"] == "episode_end"] == ["finished"]
    check_targets(r, accepted)
    sp = follower_speeds(r)
    assert len(sp) > 40 and sp.max(axis=0).max() <= SPEED + 1e-6


@pytest.mark.parametrize("model", ["sim6", "sim7"])
@pytest.mark.parametrize(
    "script,why", [(burst, "jump"), (stall_then_jump, "jump"), (huge, "jump"), (nan, "not_finite")]
)
def test_a_hostile_leader_is_refused_held_and_never_followed(tmp_path, model, script, why):
    r, dev, accepted, err = run(tmp_path, model, script)
    assert err is not None and f"({why})" in str(err), err
    assert r.s0.latched  # held: the episode ended on the refusal
    ends = [e["data"]["reason"] for e in SessionReader(r.path).events() if e["type"] == "episode_end"]
    assert ends == ["aborted"]
    check_targets(r, accepted)
    good = max(abs(t[0] - r.robot.home_pose[0]) for _, t in accepted)
    sent = np.asarray([np.asarray(a, dtype=float) for a in r.robot.sent])
    assert np.all(np.abs(sent[:, 0] - r.robot.home_pose[0]) <= good + 1e-9)  # nothing past the last good target
    sp = follower_speeds(r)
    assert sp.size == 0 or sp.max() <= SPEED + 1e-6


# ---------------------------------------------------------------- Grok self-check findings


def test_a_station_clock_that_goes_back_is_refused_and_never_reopens_a_calls_budget():
    clock, dev, drv = started()
    clock.ns -= 40_000_000  # the clock steps back 40 ms
    with pytest.raises(TeleopRefused) as e:
        call(drv)  # even a reading that stands still: no time can be counted from a clock that went back
    assert e.value.reason == "time_not_increasing"
    clock.ns += 40_000_000  # back where it was: no time has passed since the last accepted target
    dev.values[0] = 0.12
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "jump"


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), "0.05", b"0", None, 1j, [0.0]])
def test_a_joint_value_that_is_not_a_real_number_is_refused(bad):
    clock, dev, drv = started()
    clock.advance(0.04)
    dev.values[5] = bad
    with pytest.raises(TeleopRefused) as e:
        call(drv)
    assert e.value.reason == "not_finite"


@pytest.mark.parametrize("bad", [True, "0.05", None])
def test_the_takeover_leader_reading_refuses_a_value_that_is_not_a_real_number(bad):
    from rplat.rescue.takeover import Takeover

    dev = Leader()
    dev.values[5] = bad
    t = Takeover.__new__(Takeover)  # only what ``_read`` uses
    t.device, t._idx, t._last, t._last_tick_ns, t._last_time_ns = dev, np.arange(6), None, None, None
    with pytest.raises(TeleopRefused) as e:
        t._read(1, check_jump=False)
    assert e.value.reason == "not_finite"
