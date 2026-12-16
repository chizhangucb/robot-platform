"""The gamepad's enable button is a required deadman: nothing moves unless it is held, and a pad that stops
reporting counts as released."""
import math

import pytest

from rplat.adapters.teleop.gamepad import FakeGamepad, GamepadTeleop, ScriptedPad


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


@pytest.mark.parametrize("change,word", [
    (lambda p: p.buttons.clear(), "no button 'rb'"),
    (lambda p: p.buttons.update(rb=1), "not True or False"),
    (lambda p: p.axes.update(left_x=float("nan")), "not a finite number"),
    (lambda p: p.axes.pop("right_y"), "no axis 'right_y'"),
])
def test_a_pad_state_that_is_missing_or_not_finite_is_refused(pad, change, word):
    c, p, g = pad
    change(p)
    with pytest.raises(ValueError, match=word):
        g.read()


@pytest.mark.parametrize("kw,word", [
    ({"enable_button": ""}, "needs an enable button"),
    ({"enable_button": "left_x"}, "both the enable button and a stick"),
    ({"axes": {"left_x": ("shoulder_pan", 1)}}, "exactly once"),
    ({"speed": float("inf")}, "speed"),
])
def test_a_gamepad_without_a_working_deadman_cannot_be_built(kw, word):
    with pytest.raises(ValueError, match=word):
        FakeGamepad(**kw)


def test_the_real_pad_is_named_by_guid_never_by_index():
    with pytest.raises(ValueError, match="GUID"):
        GamepadTeleop()
    g = GamepadTeleop("030000005e0400008e02000014010000")
    with pytest.raises(RuntimeError, match="pygame"):
        g.connect()  # nothing installed here: refused by name, nothing opened
