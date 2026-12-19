"""Perf: ten simulated stations side by side take at most three times one station's time (C01).

The budget is for a machine that can run ten stations at once: with fewer than ten CPUs the stations queue for
cores and the ratio measures the machine, not the code, so the test skips naming that.
"""

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pytest

from rplat.config import Config
from rplat.fleet import compare as fc
from rplat.fleet.template import create_fleet, save_template, station_dir, template_from_wiring, wiring_for
from rplat.platform import Platform
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring

LIMIT = 3.0
TRIALS = 5
WS = snap.LOCAL_WORKSPACE_ID


def test_ten_stations_side_by_side_within_three_times_one(tmp_path):
    cpus = os.cpu_count() or 1
    if cpus < 10:
        pytest.skip(f"perf fleet skipped: {cpus} CPUs, ten stations side by side need ten")
    home = tmp_path / "home"
    home.mkdir()
    p = Platform(Config(home=home, allow_fakes=True))
    t = save_template(p.meta, template_from_wiring(WS, "t", SimWiring(), allow_fakes=True))[0]
    stations = create_fleet(p, workspace_id=WS, template=t, n=11, sites=["s1"], allow_fakes=True).stations
    alone, ten = stations[0], stations[1:]
    task, ck = fc.scripted_checkpoint(p, WS, wiring_for(t, alone.name), True)
    kw = {
        "episodes": TRIALS,
        "workspace_id": WS,
        "seed": 0,
        "episode_s": 12.0,
        "sim_time": True,
        "threaded": False,
        "allow_fakes": True,
        "policy_name": "scripted",
        "sim_latency_s": 0.0,
    }
    kw["station_dir"] = station_dir(p, WS, alone.id)
    t0 = time.monotonic()
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        result, error, _ = pool.submit(fc._run_one, p.config, wiring_for(t, alone.name), kw).result()
    one = time.monotonic() - t0
    assert error is None and len(result["episodes"]) == TRIALS
    plan = fc.fleet_plan(workspace_id=WS, task=task, template=t, stations=ten, checkpoint_id=ck.id, trials=TRIALS)
    t0 = time.monotonic()
    runs = fc.run_fleet(
        p,
        plan,
        workspace_id=WS,
        wirings={s.id: wiring_for(t, s.name) for s in ten},
        episode_s=12.0,
        allow_fakes=True,
        policy_name="scripted",
        workers=10,
    )
    all_ten = time.monotonic() - t0
    load = os.getloadavg()[0]
    print(
        f"\nperf fleet: one station {one:.1f}s, ten side by side {all_ten:.1f}s, ratio {all_ten / one:.2f} "
        f"(limit {LIMIT}), load {load:.2f}"
    )
    assert all(r.error is None and not r.result["stopped"] for r in runs)
    assert all_ten <= LIMIT * one
