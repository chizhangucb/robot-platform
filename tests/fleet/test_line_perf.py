"""Perf (C03): signal to motion start on the fake PLC. From the line raising cycle_start (the simulated line's own
monotonic time) to System 0's motion start (its ``motion_started`` event), every cycle under 100 ms. The station
polls the line every 1 ms, warms its policy up and passes the changeover gate in that window."""

import pytest

from rplat import slots
from rplat.fleet.line import run_line_session
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring

LIMIT_MS = 100.0
CYCLES = 5


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def test_signal_to_motion_start_on_the_fake_plc(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    r = run_line_session(
        p,
        SimWiring(control_hz=50.0),
        slots.create("line_io", "fake"),
        cycles=CYCLES,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        wait_s=20.0,
        allow_fakes=True,
        simulate=True,
        episode_s=0.3,
    )
    ms = r.signal_to_motion_ms()
    print(f"signal to motion start, {CYCLES} cycles: " + ", ".join(f"{x:.2f}" for x in ms) + " ms")
    assert r.cycles == CYCLES and len(ms) == CYCLES and r.ended is None
    assert all(0 < x < LIMIT_MS for x in ms), ms
