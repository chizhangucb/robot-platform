"""A04 perf: simulated seconds per wall second on sim6.

Fails below 5 times real time with rendering off, and below real time with three cameras on (all three cameras
rendered at the 30 Hz camera rate while the arm runs at 50 Hz through System 0). Run with -s to see the numbers.
"""

import time

import numpy as np
import pytest
from sim6_loop import HZ, make_station, run_scripted

from rplat import slots
from rplat.safety import reset_stations

PHYSICS_FLOOR = 5.0
CAMERAS_FLOOR = 1.0
SIM_SECONDS = 20.0  # 1000 ticks at 50 Hz


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


def measure(cameras: str | None) -> float:
    clock, robot, s0, policy = make_station()
    sensors = None
    if cameras:
        sensors = slots.create("sensors", "sim", robot=robot, renderer=cameras, size=(120, 160), clock=clock.seconds)
        sensors.open()
    ticks = int(SIM_SECONDS * HZ)
    next_cam = [0.0]

    def on_tick(i):
        if sensors is not None and clock.seconds() >= next_cam[0]:
            sensors.read()
            next_cam[0] += 1 / 30

    t = time.perf_counter()
    run_scripted(robot, s0, policy, clock, ticks, {"seed": 1}, on_tick=on_tick)
    return SIM_SECONDS / (time.perf_counter() - t)


def test_rendering_off_is_at_least_5_times_real_time():
    x = measure(None)
    print(f"\nperf: rendering off, through System 0 at {HZ:.0f} Hz: {x:.0f}x real time (floor {PHYSICS_FLOOR}x)")
    assert x >= PHYSICS_FLOOR


@pytest.mark.parametrize("renderer", ["flat", "mujoco"])
def test_three_cameras_on_is_at_least_real_time(renderer):
    ok, why = slots.get("renderer", renderer).available()
    if not ok:
        pytest.skip(f"renderer:{renderer} skipped: {why}")
    x = measure(renderer)
    print(f"\nperf: three cameras on ({renderer}, 160x120 at 30 Hz): {x:.1f}x real time (floor {CAMERAS_FLOOR}x)")
    assert x >= CAMERAS_FLOOR


def test_raw_physics_without_system_0_for_reference():
    robot = slots.create("robot", "sim6")
    steps = int(SIM_SECONDS / robot.model.opt.timestep)
    import mujoco

    t = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(robot.model, robot.data)
    x = SIM_SECONDS / (time.perf_counter() - t)
    print(f"\nperf: raw MuJoCo stepping of the cell: {x:.0f}x real time")
    assert np.isfinite(x)
