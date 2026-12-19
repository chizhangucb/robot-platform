"""Perf: A06's jitter budget re-measured with a teleop device in the loop (scripted expert, policy-style calls on the
worker thread every 2 ticks), sim6 at 50 Hz with three cameras, real time. Every tick's lateness is recomputed from
the recorded control steps; p99 must stay under A06's 5 ms."""

import pytest
from timing_calibration import check_lateness  # tests/ is on sys.path

from rplat.data.session import SessionReader
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.collect import collect_sim_session
from rplat.station.discovery import SimWiring

LIMIT_MS = 5.0
pytestmark = pytest.mark.loop_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


@pytest.mark.parametrize("teleop", ["scripted_expert", "sim_leader"])
def test_loop_jitter_at_50_hz_on_sim6_with_teleop_in_the_loop(tmp_path, teleop):
    r = collect_sim_session(
        Platform.ephemeral(tmp_path / "home"),
        SimWiring(control_hz=50.0),
        teleop=teleop,
        episodes=2,
        episode_s=3.0,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
    )
    j = r.jitter
    lat = j["lateness_ms"]
    print(
        f"\nperf loop jitter with teleop {teleop}, sim6 50 Hz, 3 cameras: {j['ticks']} ticks, lateness "
        f"p50 {lat['p50']:.3f} ms p99 {lat['p99']:.3f} ms max {lat['max']:.3f} ms, "
        f"skipped {sum(s['skipped'] for s in j['segments'])}"
    )
    assert r.stopped is None and j["rate_hz"] == 50.0 and j["ticks"] >= 2 * 150, j
    stored = [e["data"]["lateness_ms"] for e in SessionReader(r.path).events() if e["type"] == "control_loop"]
    assert stored == [s["lateness_ms"] for s in j["segments"]]
    check_lateness(f"loop with teleop {teleop}, sim6 50 Hz", lat["p99"], LIMIT_MS, j)
