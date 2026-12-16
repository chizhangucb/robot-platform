"""Live and perf proof for System 0 on the fake robot (F08). Moves nothing real.

    uv run python -m rplat.safety.proof live    # 100 Hz, out-of-range targets, then the loop hangs
    uv run python -m rplat.safety.proof perf    # added time per command over 100,000 calls

Exit code 0 when every pass line holds.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from typing import Any

import numpy as np

from rplat import slots, stop_signals
from rplat.safety.limits import SafetyLimits
from rplat.safety.system0 import StopLatched, System0

PERF_BUDGET_US = 50.0


def fake_station(watchdog_s: float, max_step: float = 0.05) -> tuple[Any, System0]:
    robot = slots.create("robot", "fake")
    robot.connect()
    limits = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=watchdog_s, max_step=max_step)
    return robot, System0(robot, limits)


def live(hz: float = 100.0, ticks: int = 300, watchdog_s: float = 0.25, seed: int = 0) -> dict[str, Any]:
    """Drive the fake robot at ``hz`` with targets up to one joint range past each limit, then hang."""
    robot, s0 = fake_station(watchdog_s)
    lim = s0.limits
    lo, hi = np.asarray(lim.lo), np.asarray(lim.hi)
    span = hi - lo
    rng = np.random.default_rng(seed)
    start_pose = np.asarray(robot.observe().joints, dtype=float)
    steps = []
    period = 1.0 / hz
    with stop_signals.armed(s0, what="the System 0 proof"):  # the control loop's stop scope, as every arming has
        t_next = time.monotonic()
        for _ in range(ticks):
            steps.append(s0.command(rng.uniform(lo - span, hi + span)))
            t_next += period
            time.sleep(max(0.0, t_next - time.monotonic()))
        sent_at_hang = len(robot.sent)
        time.sleep(4 * watchdog_s)  # the loop hangs: no command, no stop, no exception
        try:
            s0.command(lo)
            refused_after = False
        except StopLatched:
            refused_after = True

    sent = np.asarray(robot.sent)
    applied = np.asarray([s.applied for s in steps])
    t = np.asarray([s.t_ns for s in steps], dtype=float) / 1e9
    prev = np.vstack([start_pose, sent[:-1]])
    delta = np.abs(sent - prev)
    dt = np.diff(t, prepend=np.nan)
    speed_ok = np.all(delta[1:] <= np.asarray(lim.max_speed) * dt[1:, None] + 1e-9)
    out_of_range = int(np.sum(np.any([(s.commanded < lo) | (s.commanded > hi) for s in steps], axis=1)))
    hold = s0.holds[0] if s0.holds else None
    res = {
        "commands": len(steps),
        "out_of_range_targets": out_of_range,
        "sent_equals_applied": sent.shape == applied.shape and bool(np.array_equal(sent, applied)),
        "inside_joint_limits": bool(np.all((sent >= lo) & (sent <= hi))),
        "inside_step_limit": bool(np.all(delta <= np.asarray(lim.max_step) + 1e-12)),
        "inside_speed_limit": bool(speed_ok),
        "median_rate_hz": round(float(1.0 / np.nanmedian(dt)), 1) if len(steps) > 1 else 0.0,
        "watchdog_s": watchdog_s,
        "hold_reason": hold["reason"] if hold else None,
        "hold_after_s": hold["silence_s"] if hold else None,
        "sent_after_hold": len(robot.sent) - sent_at_hang,
        "latch_set": s0.latched,
        "refused_after_hold": refused_after,
    }
    res["pass"] = bool(
        res["out_of_range_targets"] > 0 and res["sent_equals_applied"] and res["inside_joint_limits"]
        and res["inside_step_limit"] and res["inside_speed_limit"] and hold is not None
        and hold["reason"].startswith("watchdog") and watchdog_s <= hold["silence_s"] <= watchdog_s + period
        and res["sent_after_hold"] == 0 and res["latch_set"] and refused_after)
    return res


def perf(n: int = 100_000, seed: int = 0) -> dict[str, Any]:
    """Median time per write: straight to the fake robot, then through System 0. The difference is added time."""
    robot, s0 = fake_station(watchdog_s=2.0)
    lo, hi = np.asarray(s0.limits.lo), np.asarray(s0.limits.hi)
    span = hi - lo
    targets = np.random.default_rng(seed).uniform(lo - 0.5 * span, hi + 0.5 * span, size=(n, len(lo)))
    clipped = np.clip(targets, lo, hi)
    pc = time.perf_counter_ns
    direct = []
    for q in clipped:
        t0 = pc()
        robot.act(q)
        direct.append(pc() - t0)
    robot.sent.clear()
    through = []
    with stop_signals.armed(s0, what="the System 0 proof"):
        for q in targets:
            t0 = pc()
            s0.command(q)
            through.append(pc() - t0)
    robot.sent.clear()
    d_us = statistics.median(direct) / 1000
    s_us = statistics.median(through) / 1000
    res = {"calls": n, "direct_median_us": round(d_us, 2), "system0_median_us": round(s_us, 2),
           "added_median_us": round(s_us - d_us, 2), "system0_p99_us": round(np.percentile(through, 99) / 1000, 2),
           "budget_us": PERF_BUDGET_US}
    res["pass"] = res["added_median_us"] < PERF_BUDGET_US
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rplat.safety.proof")
    ap.add_argument("which", choices=("live", "perf"))
    ap.add_argument("--n", type=int, default=100_000, help="perf: calls")
    ap.add_argument("--watchdog", type=float, default=0.25, help="live: watchdog seconds")
    a = ap.parse_args(argv)
    res = live(watchdog_s=a.watchdog) if a.which == "live" else perf(a.n)
    for k, v in res.items():
        print(f"{k}: {v}")
    print("PASS" if res["pass"] else "FAIL")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
