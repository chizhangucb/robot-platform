"""Perf (B01): the remote policy's round trip on localhost adds at most 10 ms over the same policy in process.

Over TCP to 127.0.0.1, the transport a policy server on this host uses (the rest of the suite uses a unix socket:
TCP is blocked in tests except here). Overhead is the remote median minus the in-process median over the same
inputs; the load average is printed next to it. A timing test: CI runs it alone.
"""

import os
import statistics
import sys
import time

import pytest

from rplat import slots
from rplat.adapters.policy.fake_remote import FakeRemoteServer
from rplat.adapters.policy.http import connect, round_trips
from rplat.improve.latency import sample_inputs

BUDGET_MS = 10.0
CALLS, WARMUP = 300, 30


def timed(policy, inputs) -> list[float]:
    out = []
    for inp in inputs:
        t0 = time.perf_counter()
        policy.infer(inp)
        out.append((time.perf_counter() - t0) * 1000)
    return out


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
@pytest.mark.parametrize("served", ["fake_futures", "bc_mlp"])
def test_the_round_trip_on_localhost_adds_at_most_10_ms(served):
    local = slots.create("policy", served)
    with FakeRemoteServer(slots.create("policy", served), address="127.0.0.1:0") as server:
        assert server.url.startswith("http://127.0.0.1:")
        remote = connect(server.url, timeout_s=1.0)
        try:
            inputs = sample_inputs(local, CALLS + WARMUP, seed=0)
            timed(local, inputs[:WARMUP]), timed(remote, inputs[:WARMUP])
            here, there = timed(local, inputs[WARMUP:]), timed(remote, inputs[WARMUP:])
            probe = round_trips(remote, calls=100, warmup=10, seed=1)
        finally:
            remote.close()
    overhead = statistics.median(there) - statistics.median(here)
    p99 = sorted(there)[int(0.99 * len(there)) - 1]
    print(
        f"\n{served}: in process median {statistics.median(here):.3f} ms; over localhost median "
        f"{statistics.median(there):.3f} ms, p99 {p99:.3f} ms; overhead {overhead:.3f} ms (budget {BUDGET_MS} ms); "
        f"host probe p99 {probe['p99_ms']:.3f} ms; load average {os.getloadavg()[0]:.2f}",
        file=sys.stderr,
    )
    assert overhead <= BUDGET_MS, f"remote round trip adds {overhead:.3f} ms over in process (budget {BUDGET_MS} ms)"
