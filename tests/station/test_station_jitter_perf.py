"""Perf: the control loop at 50 Hz on sim6 (three cameras, policy calls on their worker thread), real time. Every
tick's lateness is recomputed from the recorded control steps; p99 must be under 5 ms."""

import pytest
from timing_calibration import check_lateness  # tests/ is on sys.path

from rplat.data.session import SessionReader
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import run_sim_session

LIMIT_MS = 5.0
pytestmark = pytest.mark.loop_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def test_loop_jitter_at_50_hz_on_sim6(tmp_path):
    r = run_sim_session(
        Platform.ephemeral(tmp_path / "home"),
        SimWiring(control_hz=50.0),
        episodes=2,
        episode_s=3.0,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        policy_name="scripted",
    )
    j = r.jitter
    lat = j["lateness_ms"]
    print(
        f"\nperf loop jitter, sim6 50 Hz, 3 cameras: {j['ticks']} ticks, lateness p50 {lat['p50']:.3f} ms "
        f"p99 {lat['p99']:.3f} ms max {lat['max']:.3f} ms, skipped {sum(s['skipped'] for s in j['segments'])}"
    )
    assert j["rate_hz"] == 50.0 and j["ticks"] >= 2 * 150, j
    # the stored numbers are the ones recomputed from the file
    stored = [e["data"]["lateness_ms"] for e in SessionReader(r.path).events() if e["type"] == "control_loop"]
    assert stored == [s["lateness_ms"] for s in j["segments"]], (stored, j["segments"])
    check_lateness("loop, sim6 50 Hz", lat["p99"], LIMIT_MS, j)
