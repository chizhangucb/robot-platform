"""The flat renderer's views follow the camera pose: a moving arm changes every picture (A04 follow-up).

The integrity gate treats identical camera frames while the arm is commanded to move as a frozen camera, so a sim6
session drawn by the flat renderer must not hold any camera still while the arm moves. A still arm gives identical
frames, which is expected and not a fault.
"""

import numpy as np
import pytest
from cells import renderer
from sim6_loop import make_station, run_scripted

from rplat.adapters.robot.sim6 import HOME
from rplat.safety import reset_stations

CAMERAS = ("overhead", "front", "wrist")
TICKS = 150  # 3 s of the scripted motion
SETTLE = 400  # ticks for a held arm to stop moving
SAME_LIMIT = 10  # the gate's idea of frozen


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


def longest_same_run(ticks: int, command_home: bool) -> dict[str, int]:
    clock, robot, s0, policy = make_station()
    draw = renderer("flat")
    last: dict[str, np.ndarray] = {}
    run = dict.fromkeys(CAMERAS, 0)
    worst = dict.fromkeys(CAMERAS, 0)

    def on_tick(i):
        for cam in CAMERAS:
            img = draw.render(robot, cam, 160, 120)
            run[cam] = run[cam] + 1 if cam in last and np.array_equal(last[cam], img) else 1
            worst[cam] = max(worst[cam], run[cam])
            last[cam] = img

    if command_home:
        with s0.running():
            s0.scene_reset({"seed": 1})
            for i in range(SETTLE + ticks):
                clock.tick(1 / 50)
                s0.command(np.asarray(HOME))
                if i >= SETTLE:  # let the arm come to rest at HOME first
                    on_tick(i)
    else:
        run_scripted(robot, s0, policy, clock, ticks, {"seed": 1}, on_tick=on_tick)
    return worst


def test_no_camera_holds_still_while_the_arm_is_commanded_to_move():
    worst = longest_same_run(TICKS, command_home=False)
    assert all(n < SAME_LIMIT for n in worst.values()), worst


def test_a_still_arm_gives_identical_frames():
    worst = longest_same_run(30, command_home=True)
    assert all(n == 30 for n in worst.values()), worst


def test_the_wrist_view_changes_when_the_hand_turns_with_only_sky_in_view():
    from rplat.adapters.robot.sim6 import Sim6Arm

    pics = []
    for q in (HOME, (0.0, 0.0, 1.4, 0.3, 0.8, 0.0), (0.4, 0.0, 1.4, 0.5, 0.0, 0.0)):
        r = Sim6Arm(initial_condition={"arm_start": {"follower": q}})
        r.connect()
        pics.append(renderer("flat").render(r, "wrist", 160, 120))
    assert not np.array_equal(pics[0], pics[1]) and not np.array_equal(pics[0], pics[2])
