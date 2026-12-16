"""Perf: a takeover adds no loop lateness beyond A06's budget. sim6 at 50 Hz, three cameras, real time, the policy
on its worker thread, the sim leader driven through System 0. Lateness per tick is recomputed from the recorded
control steps; p99 over the whole episode and over the takeover ticks alone must be under 5 ms."""
import os

import numpy as np
import pytest
from timing_calibration import check_lateness  # tests/ is on sys.path

from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS
from rplat.data.session import SessionReader, control_topic
from rplat.platform import Platform
from rplat.rescue.takeover import ScriptedOperator, TakeoverSettings, run_takeover_session
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring

LIMIT_MS = 5.0
pytestmark = pytest.mark.loop_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)


def test_takeover_ticks_stay_inside_the_loop_budget(tmp_path):
    r = run_takeover_session(Platform.ephemeral(tmp_path / "home"), SimWiring(control_hz=50.0),
                             workspace_id=snap.LOCAL_WORKSPACE_ID, operator=ScriptedOperator(1.0, 1.0),
                             settings=TakeoverSettings(leader_drive=True),
                             leader_waypoints=[(*SCRIPTED_WAYPOINTS[0][:5], 0.02)], episode_s=6.0, allow_fakes=True)
    s = r.session
    assert s.stopped is None and [e.end_reason for e in s.episodes] == ["finished"], s.stopped
    rd = SessionReader(s.path)
    (seg,) = [e["data"] for e in rd.events() if e["type"] == "control_loop"]
    late = {"all": [], "takeover": []}
    rows = []
    for m in rd.messages([control_topic("follower")]):
        lat = (m.log_time_ns - (seg["t0_ns"] + (m.data["step"] - seg["first_step"]) * seg["period_ns"])) / 1e6
        if seg["first_step"] <= m.data["step"] < seg["first_step"] + seg["ticks"] + seg["skipped"]:
            late["all"].append(lat)
            rows.append((round(lat, 3), m.data["step"], m.data["takeover_phase"], list(m.data["flags"])))
            if m.data["takeover_phase"] != "autonomous":
                late["takeover"].append(lat)
    moves = [(e["data"]["to"], e["log_time_ns"]) for e in rd.events() if e["type"] == "takeover_transition"]
    p99 = {k: float(np.percentile(v, 99)) for k, v in late.items()}
    print(f"\nperf takeover, sim6 50 Hz, 3 cameras, load {os.getloadavg()[0]:.2f}: {len(late['all'])} ticks, "
          f"{len(late['takeover'])} in the takeover; lateness p99 all {p99['all']:.3f} ms, takeover "
          f"{p99['takeover']:.3f} ms, max takeover {max(late['takeover']):.3f} ms; stored {s.jitter['lateness_ms']}")
    print("latest ticks (ms late, step, phase, flags):", sorted(rows, reverse=True)[:6])
    print("transitions (to, step):", [(to, round((t - seg["t0_ns"]) / seg["period_ns"]) + seg["first_step"])
                                      for to, t in moves])
    assert len(late["takeover"]) > 100
    check_lateness("takeover, all ticks", p99["all"], LIMIT_MS, p99)
    check_lateness("takeover, takeover ticks", p99["takeover"], LIMIT_MS, p99)
