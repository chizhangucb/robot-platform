"""``rplat.station.blend``: a blend from a held pose to an incoming target, capped per tick, refused on bad input."""

import math

import numpy as np
import pytest

from rplat.station.blend import Blend, step_cap, toward

CAP = np.full(3, 0.03)


def test_step_cap_is_the_smaller_of_step_and_speed_per_period_times_the_margin():
    c = step_cap([0.1, 0.01, 0.1], [3.0, 3.0, 1.0], 0.02, 0.5)
    assert np.allclose(c, [0.03, 0.005, 0.01])


@pytest.mark.parametrize(
    "args",
    [
        ([0.1], [3.0, 3.0], 0.02, 0.5),
        ([0.1], [3.0], 0.0, 0.5),
        ([0.1], [3.0], 0.02, 0.0),
        ([0.1], [3.0], 0.02, 1.5),
        ([0.1], [3.0], 0.02, True),
        ([0.0], [3.0], 0.02, 0.5),
        ([math.nan], [3.0], 0.02, 0.5),
        ([0.1], [3.0], math.inf, 0.5),
    ],
)
def test_step_cap_refuses_what_is_not_a_limit(args):
    with pytest.raises(ValueError):
        step_cap(*args)


def test_toward_reaches_a_near_target_and_steps_toward_a_far_one():
    t, held = toward([0, 0, 0], [0.01, -0.02, 0.0], CAP)
    assert not held and np.allclose(t, [0.01, -0.02, 0.0])
    t, held = toward([0, 0, 0], [1.0, -0.02, -1.0], CAP)
    assert held and np.allclose(t, [0.03, -0.02, -0.03])


def test_toward_keeps_the_target_inside_the_joint_limits():
    t, held = toward([0.99, 0, 0], [2.0, 0, 0], CAP, lo=[-1, -1, -1], hi=[1, 1, 1])
    assert not held and np.allclose(t, [1.0, 0, 0])


@pytest.mark.parametrize(
    "prev,desired",
    [
        ([0, 0, 0], [0, math.nan, 0]),
        ([0, 0], [0, 0, 0]),
        ([0, 0, math.inf], [0, 0, 0]),
        ([0, 0, 0], ["a", 0, 0]),
        ([[0, 0, 0]], [0, 0, 0]),
    ],
)
def test_toward_refuses_bad_vectors(prev, desired):
    with pytest.raises(ValueError):
        toward(prev, desired, CAP)


def test_a_blend_runs_its_time_and_is_done_only_on_the_target_itself():
    b = Blend([0, 0, 0], 0, 0.5, CAP)
    prev = np.zeros(3)
    target = np.array([0.1, 0.0, -0.1])
    seen = []
    for k in range(1, 40):
        t = k * 20_000_000
        prev = b.next(t, target, prev)
        seen.append((k, b.done, prev.copy()))
        if b.done:
            break
    k, done, last = seen[-1]
    assert done and np.allclose(last, target)
    assert k * 0.02 >= 0.5  # never before its 0.5 s
    steps = np.abs(np.diff(np.array([np.zeros(3)] + [s[2] for s in seen]), axis=0))
    assert (steps <= CAP + 1e-12).all()


def test_a_blend_follows_a_moving_target_and_says_when_it_cannot_reach_it():
    b = Blend([0, 0, 0], 0, 0.5, CAP)
    prev = np.zeros(3)
    for k in range(1, 100):
        prev = b.next(k * 20_000_000, [5.0 + k, 0, 0], prev)  # runs away faster than the cap
    assert not b.done
    assert not b.overdue(int(0.5e9 + 0.2e9), 0.5)
    assert b.overdue(int(1.1e9), 0.5)


def test_a_blend_weight_is_linear_in_time():
    b = Blend([0, 0, 0], 1_000, 0.5, CAP)
    assert b.weight(1_000) == 0.0 and b.weight(1_000 + 250_000_000) == pytest.approx(0.5)
    assert b.weight(1_000 + 10**9) == 1.0 and b.weight(0) == 0.0


@pytest.mark.parametrize(
    "kw",
    [
        {"blend_s": 0.0},
        {"blend_s": math.nan},
        {"blend_s": True},
        {"t0_ns": 1.5},
        {"cap": np.zeros(3)},
        {"cap": np.full(2, 0.1)},
        {"start": [0, math.nan, 0]},
    ],
)
def test_a_blend_refuses_bad_settings(kw):
    args = {"start": [0, 0, 0], "t0_ns": 0, "blend_s": 0.5, "cap": CAP, **kw}
    with pytest.raises(ValueError):
        Blend(**args)


def test_a_blend_refuses_a_bad_incoming_target():
    b = Blend([0, 0, 0], 0, 0.5, CAP)
    with pytest.raises(ValueError):
        b.next(10, [0, math.nan, 0], np.zeros(3))
    with pytest.raises(ValueError):
        b.overdue(10, 0.0)


def test_tick_cap_is_smaller_for_an_early_tick_and_never_above_the_cap():
    from rplat.station.blend import tick_cap

    cap = np.array([0.03, 0.03, 0.01])
    assert np.allclose(tick_cap(cap, [3.0, 3.0, 3.0], 0.005, 0.5), [0.0075, 0.0075, 0.0075])
    assert np.allclose(tick_cap(cap, [3.0, 3.0, 3.0], 0.5, 0.5), cap)  # a late tick moves no more than the cap
    assert np.allclose(tick_cap(cap, [3.0, 3.0, 3.0], 0.0, 0.5), 0.0)  # no time between ticks: no motion
    for bad in (
        (cap, [3.0] * 3, -0.01, 0.5),
        (cap, [3.0] * 3, math.nan, 0.5),
        (cap, [3.0] * 2, 0.02, 0.5),
        (cap, [3.0] * 3, True, 0.5),
        (cap, [3.0] * 3, 0.02, 0.0),
    ):
        with pytest.raises(ValueError):
            tick_cap(*bad)


def test_toward_with_a_zero_cap_holds_and_a_negative_cap_is_refused():
    t, held = toward([0, 0, 0], [0.1, 0, 0], np.zeros(3))
    assert held and np.allclose(t, 0)
    with pytest.raises(ValueError):
        toward([0, 0, 0], [0.1, 0, 0], np.array([0.1, -0.1, 0.1]))


def test_a_blend_takes_a_smaller_cap_for_one_tick_never_a_larger_one():
    b = Blend([0, 0, 0], 0, 0.5, CAP)
    t = b.next(10**9, [1.0, 0, 0], np.zeros(3), cap=np.full(3, 0.01))
    assert np.allclose(t, [0.01, 0, 0])
    t = b.next(10**9, [1.0, 0, 0], np.zeros(3), cap=np.full(3, 1.0))
    assert np.allclose(t, [0.03, 0, 0])
