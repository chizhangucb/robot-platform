"""The ground-truth judge reads what the physics did, and says unknown without evidence."""

import pytest
from sim6_loop import make_station, run_scripted

from rplat import slots
from rplat.safety import reset_stations
from rplat.slots import Evidence


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


def judge():
    return slots.create("judge", "sim_truth")


def test_an_untouched_scene_is_a_failure():
    _, robot, _, _ = make_station()
    v = judge().judge(Evidence("ep_0000000000000001", "ball_into_tray", robot.truth()))
    assert v.outcome == "failure" and v.confidence == 1.0 and "not in the tray" in v.reason


def test_the_scripted_baseline_on_the_nominal_ball_succeeds():
    clock, robot, s0, policy = make_station()
    run_scripted(robot, s0, policy, clock, 500, {"seed": 1})
    v = judge().judge(Evidence("ep_0000000000000002", "ball_into_tray", robot.truth()))
    assert v.outcome == "success" and robot.task_success() is True


def test_the_baseline_misses_some_seeds_and_the_judge_says_so():
    outcomes = []
    for seed in range(12):
        clock, robot, s0, policy = make_station()
        run_scripted(robot, s0, policy, clock, 500, {"seed": seed})
        outcomes.append(judge().judge(Evidence("ep_0000000000000003", "ball_into_tray", robot.truth())).outcome)
        reset_stations()
    assert set(outcomes) == {"success", "failure"}


def test_no_facts_is_unknown_and_disagreeing_facts_are_unknown():
    j = judge()
    assert j.judge(Evidence("ep_0000000000000004", "ball_into_tray")).outcome == "unknown"
    both = {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": [0.141, 0.162, 0.0], "in_tray": False}
    assert j.judge(Evidence("ep_0000000000000005", "ball_into_tray", both)).outcome == "unknown"
    assert j.judge(Evidence("ep_0000000000000006", "ball_into_tray", {"in_tray": True})).outcome == "success"
    assert (
        j.judge(Evidence("ep_0000000000000007", "ball_into_tray", {"ball_pos": "x", "tray_pos": [0, 0]})).outcome
        == "unknown"
    )


# ---------------------------------------------------------------- review round 1: rolling over a wall, falls, rest

import numpy as np  # noqa: E402

from rplat.adapters.robot.sim6 import HOME, REST_SPEED, SETTLE_S, ball_in_tray  # noqa: E402


def _idle(ball, ticks):
    """A sim with the ball placed, the arm idle at home, stepped through System 0. Yields (tick, robot) per tick."""
    clock, robot, s0, _ = make_station()
    with s0.running():
        s0.scene_reset({"objects": {"ball": ball}})
        for i in range(ticks):
            clock.tick(0.02)
            s0.command(np.array(HOME))
            yield i + 1, robot


def test_success_needs_the_ball_at_rest_inside_the_tray_for_the_settle_time():
    period = round(SETTLE_S / 0.02)
    seen = {}
    for tick, robot in _idle([0.141, 0.162, 0.0245], period + 5):
        seen[tick] = robot.task_success()
        assert robot.observe().extra["in_tray"] == seen[tick] == robot.truth()["in_tray"]
    assert not any(seen[t] for t in range(1, period)) and all(seen[t] for t in range(period + 1, period + 6))


def test_a_ball_on_a_wall_top_is_not_a_success():
    # the +x wall of the tray: centre line 0.066 from the tray centre, top 14 mm, so a resting ball sits at z 0.034
    tick_success = [robot.task_success() for _, robot in _idle([0.141 + 0.066, 0.162, 0.0341], 40)]
    assert not any(tick_success)
    assert not ball_in_tray((0.141 + 0.066, 0.162, 0.034), (0.141, 0.162, 0.0))
    assert not ball_in_tray((0.141 + 0.062, 0.162, 0.024), (0.141, 0.162, 0.0))  # on the inner face: not inside


def test_a_ball_below_the_table_under_the_tray_is_a_failure_and_says_it_fell():
    last = None
    for _, robot in _idle([0.141, 0.162, -0.58], 30):
        last = robot
        assert not robot.task_success()
    assert last.truth()["ball_pos"][2] < -0.5
    v = judge().judge(Evidence("ep_0000000000000011", "ball_into_tray", last.truth()))
    assert v.outcome == "failure" and "fell off the table" in v.reason
    assert not ball_in_tray((0.141, 0.162, -0.58), (0.141, 0.162, 0.0))


def test_judge_never_calls_success_on_a_moving_ball_or_before_settling():
    j = judge()
    base = {"ball_pos": [0.141, 0.162, 0.024], "tray_pos": [0.141, 0.162, 0.0]}
    for extra in (
        {"settled_s": 0.0, "ball_speed": 0.2},
        {"settled_s": SETTLE_S / 2, "ball_speed": 0.0},
        {"ball_speed": 0.2},
    ):
        assert j.judge(Evidence("ep_0000000000000012", "ball_into_tray", {**base, **extra})).outcome == "failure"
    assert j.judge(Evidence("ep_0000000000000013", "ball_into_tray", {**base, "ball_speed": 0.0})).outcome == "unknown"
    assert j.judge(Evidence("ep_0000000000000014", "ball_into_tray", base)).outcome == "unknown"


@pytest.mark.parametrize("seed", [1, 2])
def test_during_a_baseline_run_success_is_only_ever_a_ball_at_rest_on_the_tray_floor(seed):
    """The ball rolls over the wall on its way in (0.16 m/s on the wall top); none of that counts."""
    clock, robot, s0, policy = make_station()
    verdicts, rolling = [], []

    def tick(i):
        t = robot.truth()
        verdicts.append(
            (robot.task_success(), judge().judge(Evidence("ep_0000000000000015", "ball_into_tray", t)).outcome)
        )
        rolling.append(t["ball_speed"] > 0.1 and t["ball_pos"][2] > 0.03)
        if robot.task_success():
            assert t["ball_speed"] < REST_SPEED and abs(t["ball_pos"][2] - 0.024) < 0.005

    run_scripted(robot, s0, policy, clock, 500, {"seed": seed}, on_tick=tick)
    assert any(rolling), "the run should include the ball rolling over the wall"
    assert all(ok == (out == "success") for ok, out in verdicts)
    assert not any(ok for (ok, _), r in zip(verdicts, rolling) if r)
    assert verdicts[-1][0] is True


def test_judge_needs_both_rest_signals_when_both_are_given():
    j = judge()
    base = {"ball_pos": [0.141, 0.162, 0.024], "tray_pos": [0.141, 0.162, 0.0]}

    def outcome(**extra):
        return j.judge(Evidence("ep_0000000000000016", "ball_into_tray", {**base, **extra})).outcome

    assert outcome(ball_speed=0.0, settled_s=SETTLE_S) == "success"
    assert outcome(settled_s=SETTLE_S, ball_speed=1.0) == "failure"  # settled but moving at 1 m/s
    assert outcome(settled_s=SETTLE_S, ball_speed=REST_SPEED) == "failure"  # at the limit is not under it
    assert outcome(ball_speed=0.0, settled_s=SETTLE_S / 2) == "failure"
    assert outcome(ball_speed=0.0) == "unknown"  # still for an instant: not settled
    assert outcome(settled_s=SETTLE_S) == "success"  # the simulator counts it only while the speed is under the limit
    assert outcome(settled_s=float("nan")) == "unknown"
    assert outcome() == "unknown"
