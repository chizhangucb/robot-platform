"""Lesson: the watchdog is mandatory (Aftershock removed it)."""

import dataclasses

import pytest

from rplat.safety import SafetyLimits


def test_limits_without_a_watchdog_cannot_be_built(robot):
    with pytest.raises(TypeError):
        SafetyLimits.from_equipment(robot.equipment())
    with pytest.raises(ValueError, match="watchdog is mandatory"):
        SafetyLimits.from_equipment(robot.equipment(), watchdog_s=None)


def test_a_watchdog_cannot_be_switched_off_by_making_it_huge_or_zero(system0):
    limits = system0().limits
    for bad in (0, 3600.0, float("inf")):
        with pytest.raises(ValueError, match="watchdog is mandatory"):
            dataclasses.replace(limits, watchdog_s=bad)
