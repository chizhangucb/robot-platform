"""Lesson: abnormal exit means hold with torque on and send nothing."""

import time

import numpy as np
import pytest


def test_an_exception_in_the_loop_holds(system0, robot):
    s0 = system0()
    with pytest.raises(KeyError):
        with s0.running():
            s0.command(np.zeros(6))
            raise KeyError("policy server dropped")
    sent = len(robot.sent)
    time.sleep(0.05)
    assert s0.latched and robot.torque_on and len(robot.sent) == sent
    assert s0.holds[-1]["torque"] == "on"


def test_a_hung_loop_holds_within_the_watchdog_time(system0, robot):
    s0 = system0(watchdog_s=0.05)
    s0.start()
    s0.command(np.zeros(6))
    sent = len(robot.sent)
    time.sleep(0.2)
    assert s0.latched and robot.torque_on and len(robot.sent) == sent
    assert 0.05 <= s0.holds[-1]["silence_s"] < 0.15
