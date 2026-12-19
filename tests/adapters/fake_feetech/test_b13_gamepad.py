"""The gamepad's enable button is a required deadman: nothing moves unless it is held, and a pad that stops
reporting counts as released."""

import math

import pytest

from rplat.adapters.teleop.gamepad import FAKE_LIMITS, FakeGamepad, GamepadTeleop, PadState, ScriptedPad


class Clock:
    def __init__(self):
        self.ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def tick(self, s):
        self.ns += int(s * 1e9)


@pytest.fixture
def pad():
    c = Clock()
    p = ScriptedPad(c)
    g = FakeGamepad(p, clock_ns=c, speed=1.0)
    g.connect()
    g.begin([0.0] * 6)
    return c, p, g


def drive(c, g, s=0.1, n=5):
    r = None
    for _ in range(n):
        c.tick(s)
        r = g.read()
    return r


def test_sticks_move_nothing_while_the_enable_button_is_not_held(pad):
    c, p, g = pad
    p.axes["left_x"] = 1.0
    r = drive(c, g)
    assert r.engaged is False and r.values == (0.0,) * 6


def test_holding_the_enable_button_moves_and_releasing_it_stops(pad):
    c, p, g = pad
    p.axes["left_x"] = 1.0
    p.buttons["rb"] = True
    r = drive(c, g)
    assert r.engaged is True and math.isclose(r.values[0], 0.5, abs_tol=1e-6)
    p.buttons["rb"] = False
    assert drive(c, g).values[0] == r.values[0]


def test_enabling_again_never_catches_up_the_time_it_was_off(pad):
    c, p, g = pad
    p.axes["left_x"] = 1.0
    drive(c, g, s=1.0, n=3)  # three seconds released
    p.buttons["rb"] = True
    assert math.isclose(drive(c, g, n=1).values[0], 0.1, abs_tol=1e-6)


def test_a_pad_that_stopped_reporting_counts_as_released(pad):
    c, p, g = pad
    p.axes["left_x"] = 1.0
    p.buttons["rb"] = True
    p.frozen_at = c.ns
    r = drive(c, g, s=0.2, n=3)
    assert r.engaged is False and r.values[0] == 0.0


def test_stick_drift_inside_the_deadzone_moves_nothing(pad):
    c, p, g = pad
    p.axes["left_x"] = 0.05
    p.buttons["rb"] = True
    assert drive(c, g).values == (0.0,) * 6


@pytest.mark.parametrize(
    "change,word",
    [
        (lambda p: p.buttons.clear(), "no button 'rb'"),
        (lambda p: p.buttons.update(rb=1), "not True or False"),
        (lambda p: p.axes.update(left_x=float("nan")), "not a finite number"),
        (lambda p: p.axes.pop("right_y"), "no axis 'right_y'"),
    ],
)
def test_a_pad_state_that_is_missing_or_not_finite_is_refused(pad, change, word):
    c, p, g = pad
    change(p)
    with pytest.raises(ValueError, match=word):
        g.read()


@pytest.mark.parametrize(
    "kw,word",
    [
        ({"enable_button": ""}, "needs an enable button"),
        ({"enable_button": "left_x"}, "both the enable button and a stick"),
        ({"axes": {"left_x": ("shoulder_pan", 1)}}, "exactly once"),
        ({"speed": float("inf")}, "speed"),
    ],
)
def test_a_gamepad_without_a_working_deadman_cannot_be_built(kw, word):
    with pytest.raises(ValueError, match=word):
        FakeGamepad(**kw)


def test_the_real_pad_is_named_by_guid_never_by_index():
    with pytest.raises(ValueError, match="GUID"):
        GamepadTeleop()
    g = GamepadTeleop("030000005e0400008e02000014010000", limits=FAKE_LIMITS)
    with pytest.raises(RuntimeError, match="pygame"):
        g.connect()  # nothing installed here: refused by name, nothing opened


# ---- B13 round 1: the target stays inside the joint limits, and a pad that cannot say it is live is judged by
# whether its state changes


NARROW = {**FAKE_LIMITS, "shoulder_pan": (-0.2, 0.2)}


def test_the_target_stops_at_the_joint_limit():
    c = Clock()
    p = ScriptedPad(c)
    g = FakeGamepad(p, clock_ns=c, speed=1.0, limits=NARROW)
    g.connect()
    g.begin([0.0] * 6)
    p.buttons["rb"] = True
    p.axes["left_x"] = 1.0
    assert drive(c, g, n=10).values[0] == 0.2  # 1 s at 1 rad/s, stopped at the limit
    p.axes["left_x"] = -1.0
    assert drive(c, g, n=10).values[0] == -0.2


def test_a_take_that_begins_outside_the_joint_limits_is_refused():
    g = FakeGamepad(limits=NARROW)
    g.connect()
    with pytest.raises(ValueError, match=r"outside the joint limits at \['shoulder_pan'\]"):
        g.begin([0.3, 0, 0, 0, 0, 0.1])


@pytest.mark.parametrize(
    "limits,word",
    [
        (None, "needs the arm's joint limits"),
        ({"shoulder_pan": (-1, 1)}, "the arm has"),
        ({**FAKE_LIMITS, "elbow_flex": (1.0, -1.0)}, "lo below hi"),
        ({**FAKE_LIMITS, "elbow_flex": (float("nan"), 1.0)}, "two finite numbers"),
        ({**FAKE_LIMITS, "elbow_flex": (False, 1.0)}, "two finite numbers"),
    ],
)
def test_a_real_gamepad_without_good_joint_limits_cannot_be_built(limits, word):
    with pytest.raises(ValueError, match=word):
        GamepadTeleop("030000005e0400008e02000014010000", limits=limits)


class QuietSource:
    """A source that cannot report freshness (as SDL): every state carries the time it was read."""

    def __init__(self, clock):
        self.clock, self.x = clock, 1.0

    def __call__(self):
        return PadState(
            self.clock(),
            {"left_x": self.x, "left_y": 0.0, "right_x": 0.0, "right_y": 0.0, "dpad_x": 0.0, "dpad_y": 0.0},
            {"rb": True},
        )


def quiet_pad():
    c = Clock()
    src = QuietSource(c)
    g = GamepadTeleop(source=src, clock_ns=c, speed=1.0, max_age_s=0.1, limits=FAKE_LIMITS)
    g.connect()
    g.begin([0.0] * 6)
    return c, src, g


def test_a_pad_that_cannot_report_freshness_is_released_once_its_state_stops_changing():
    c, src, g = quiet_pad()
    assert drive(c, g, s=0.05, n=3).engaged is True  # first seen, then 0.1 s unchanged: inside the timeout
    r = drive(c, g, s=0.05, n=1)
    assert r.engaged is False and math.isclose(r.values[0], 0.15, abs_tol=1e-6)
    assert drive(c, g, s=0.5, n=4).values[0] == r.values[0]  # stays released while nothing changes
    src.x = 0.9  # any change: live again
    assert drive(c, g, s=0.05, n=1).engaged is True


def test_a_pad_that_reports_freshness_keeps_a_steady_hold():
    c = Clock()
    p = ScriptedPad(c)
    g = FakeGamepad(p, clock_ns=c, speed=0.1)
    g.connect()
    g.begin([0.0] * 6)
    p.buttons["rb"] = True
    p.axes["left_x"] = 1.0
    r = drive(c, g, s=0.05, n=40)  # 2 s of the same state: ScriptedPad stamps when it reported
    assert r.engaged is True and math.isclose(r.values[0], 0.2, abs_tol=1e-6)


def test_the_real_sdl_pad_that_stopped_reporting_counts_as_released(monkeypatch):
    """The Opus probe: SDL kept the last state (button held, stick pushed) of a pad that went quiet, and the arm
    kept moving at full speed."""
    import sys
    import types

    js = types.SimpleNamespace(
        get_guid=lambda: "GUID-1",
        init=lambda: None,
        quit=lambda: None,
        get_axis=lambda n: 1.0 if n == 0 else 0.0,
        get_hat=lambda n: (0, 0),
        get_button=lambda n: 1 if n == 5 else 0,
    )
    monkeypatch.setitem(
        sys.modules,
        "pygame",
        types.SimpleNamespace(
            joystick=types.SimpleNamespace(init=lambda: None, get_count=lambda: 1, Joystick=lambda i: js),
            event=types.SimpleNamespace(pump=lambda: None),
        ),
    )
    c = Clock()
    g = GamepadTeleop("GUID-1", clock_ns=c, speed=0.5, max_age_s=0.1, limits=FAKE_LIMITS)
    g.connect()
    g.begin([0.0] * 6)
    r = drive(c, g, s=0.01, n=100)
    assert r.engaged is False and r.values[0] <= 0.5 * 0.11


def test_a_reading_before_a_take_begins_is_never_engaged_and_the_target_never_jumps():
    """Grok self-check: the target started at zeros, outside narrow limits, and the clamp jumped it to a limit."""
    c = Clock()
    p = ScriptedPad(c)
    g = FakeGamepad(p, clock_ns=c, speed=1.0, limits=NARROW)
    g.connect()
    p.buttons["rb"] = True
    p.axes["left_x"] = 1.0
    first = drive(c, g, n=10)
    assert not first.engaged and all(lo <= v <= hi for v, (lo, hi) in zip(first.values, NARROW.values()))
    assert drive(c, g, n=10).values == first.values  # 2 s of full stick and nothing moved
    pose = [0.1, 0, 0, 0, 0, 0.1]
    g.begin(pose)
    r = g.read()
    assert r.engaged and r.values == pytest.approx(pose)  # starts where the arm is, no jump
