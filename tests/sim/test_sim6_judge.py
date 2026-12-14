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
    run_scripted(robot, s0, policy, clock, 500, {"seed": 0})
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
    assert j.judge(Evidence("ep_0000000000000007", "ball_into_tray", {"ball_pos": "x", "tray_pos": [0, 0]})).outcome == "unknown"
