"""Perf (B13): one bus read and write cycle of the SO-101 adapter on the fake bus. A timing module: CI runs it alone.

A cycle is what one control step costs the adapter: read the six joints (one sync read), write six goals (one sync
write) and read them back (one sync read). On the fake bus this is the adapter's own cost (packets, parsing,
checks), with no wire or USB time. Fails above 2 ms median. Real numbers wait for the bench (runbook).
"""

import os
import statistics
import time

from rplat.adapters.robot.so101 import SO101FakeBus

BUDGET_MS = 2.0
CYCLES, WARMUP = 2000, 200


def measure(n: int = CYCLES) -> list[float]:
    r = SO101FakeBus()
    r.connect()
    arm = r._arm
    goals = [arm.goal_ticks([0.01 * (k % 10), 0.0, 0.0, 0.0, 0.0, 0.2]) for k in range(10)]
    out = []
    for k in range(n + WARMUP):
        t0 = time.perf_counter_ns()
        arm.read()
        arm.write_goal(goals[k % 10])
        dt = time.perf_counter_ns() - t0
        if k >= WARMUP:
            out.append(dt / 1e6)
    return out


def summary(ms: list[float]) -> dict[str, float]:
    s = sorted(ms)
    return {
        "p50_ms": round(statistics.median(s), 4),
        "p99_ms": round(s[int(0.99 * (len(s) - 1))], 4),
        "max_ms": round(s[-1], 4),
        "load_1m": round(os.getloadavg()[0], 2),
    }


def test_a_bus_cycle_on_the_fake_stays_under_budget():
    got = summary(measure())
    print(f"\nB13 bus cycle on the fake bus: {got}")
    assert got["p50_ms"] < BUDGET_MS, got


if __name__ == "__main__":
    print(summary(measure()))
