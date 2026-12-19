"""Lesson: torque-off only at a verified safe pose."""

import time

import numpy as np
import pytest

from rplat.safety import NotAtSafePose

SAFE = (0.0, -1.0, 1.0, 0.0, 0.0, 0.0)


def test_torque_stays_on_away_from_the_safe_pose(system0, robot):
    s0 = system0(safe_pose=SAFE)
    with pytest.raises(NotAtSafePose):
        s0.torque_off()
    assert robot.torque_on


def test_torque_goes_off_at_the_safe_pose(system0, robot):
    s0 = system0(safe_pose=SAFE, max_step=0.5)
    s0.start()
    for _ in range(200):  # speed limited: about 0.03 rad per 10 ms tick
        if np.allclose(s0.command(np.asarray(SAFE)).applied, SAFE):
            break
        time.sleep(0.01)
    s0.stop()
    s0.torque_off()
    assert not robot.torque_on
