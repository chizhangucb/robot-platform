"""Perf: the monitors' cost per control tick. All three monitors (stuck, failing, drift alarm) fed through the
writer tap, as the control loop feeds them, on a moving six-joint arm with System 0 flags now and then. Measured per
tick by the tap itself (``MonitorTap.costs_ns``). Fails when the p99 is above 1 ms. Load average printed beside it."""

import os

import numpy as np
import pytest

from rplat.rescue.monitors import MonitorTap, default_monitors

LIMIT_US = 1000.0
TICKS = 20_000


class Null:
    def __getattr__(self, name):
        return lambda *a, **kw: 0


@pytest.mark.stop_budget_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)
def test_monitor_cost_per_tick_is_under_a_millisecond():
    alerts = []
    tap = MonitorTap(Null(), default_monitors(done=lambda: False), "follower", alerts.append, keep_costs=TICKS)
    tap.begin_episode("ep_0000000000000001", source="sim")
    rng = np.random.default_rng(0)
    t, period = 1_000_000_000, 20_000_000
    q = np.zeros(6)
    for k in range(TICKS):
        cmd = q + 0.01 * np.sin(k / 50 + np.arange(6))
        tap.action_commanded("follower", t, cmd.tolist())
        tap.action_applied("follower", t, cmd.tolist())
        tap.control_step(
            "follower",
            t,
            k,
            control_source="policy",
            takeover_phase="autonomous",
            flags=("clamped",) if k % 97 == 0 else (),
        )
        q = cmd + rng.normal(0, 0.0005, 6)
        tap.joint_states("follower", t + 1, q.tolist())
        t += period
    us = np.asarray(tap.costs_ns, dtype=float) / 1e3
    p50, p99, mx = np.percentile(us, 50), np.percentile(us, 99), us.max()
    print(
        f"\nperf monitors per tick, 3 monitors, 6 joints, {TICKS} ticks, load {os.getloadavg()[0]:.2f}: "
        f"p50 {p50:.1f} us, p99 {p99:.1f} us, max {mx:.1f} us; alerts {[a.monitor for a in alerts]}"
    )
    assert len(us) == TICKS
    assert p99 < LIMIT_US, (p50, p99, mx)
