"""The blind scripted baseline's success rate over seeded balls: about half, so a gain is measurable in a demo."""

from sim6_loop import make_station, run_scripted

from rplat.adapters.robot.sim6 import BALL_JITTER
from rplat.safety import reset_stations

SEEDS = 200


def test_blind_baseline_lands_near_half_over_100_plus_seeds():
    ok = 0
    for seed in range(SEEDS):
        clock, robot, s0, policy = make_station()
        run_scripted(robot, s0, policy, clock, 500, {"seed": seed})
        ok += robot.task_success()
        reset_stations()
    rate = ok / SEEDS
    print(f"\nbaseline: {ok} of {SEEDS} seeds succeed ({rate:.1%}), ball jitter +-{BALL_JITTER} m")
    assert 0.45 <= rate <= 0.65
