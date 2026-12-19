"""Perf and timing of the openpi and GR00T clients (B03). A timing module: CI runs it alone.

- Client overhead per call on localhost (TCP to 127.0.0.1, the transport a server on this host uses): the remote
  median minus the same policy's median in process, over the same inputs. Fails above 5 ms. The load average is
  printed next to it.
- Nothing a server sends delays a stop: a 4 MB reply is refused within milliseconds of being sent, and the worst
  reply a client parses (at its byte bound, the most objects the length caps allow) decodes well under 5 ms.
- A reply that trickles in is cut off at the call's deadline, not waited out byte by byte.
"""

import contextlib
import os
import shutil
import socket
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

import msgpack
import pytest
from fake_servers.gr00t_server import FakeGr00tServer
from fake_servers.openpi_server import FakeOpenpiServer, packb

from rplat import slots
from rplat.adapters.policy import gr00t, openpi
from rplat.adapters.policy.gr00t import Gr00tPolicy
from rplat.adapters.policy.http import RemoteTimeout, ReplyTooLarge, round_trips
from rplat.adapters.policy.openpi import OpenpiPolicy
from rplat.improve.latency import sample_inputs

BUDGET_MS = 5.0
CALLS, WARMUP = 300, 30
GR00T_ACTION_KEYS = [["arm", 5], ["gripper", 1]]


def keys_for(wire, spec):
    if wire == "openpi":
        return {p.key: "prompt" if p.kind == "language" else f"observation/{p.key}" for p in spec}
    mod = {"language": "language", "image": "video"}
    return {p.key: f"{mod.get(p.kind, 'state')}.{p.key.replace('/', '_')}" for p in spec}


def policy(name):
    p = slots.create("policy", name)
    p.load(None)
    return p


@contextlib.contextmanager
def remote(wire, name, address):
    p = policy(name)
    keys = keys_for(wire, p.observation_spec())
    s = {
        "observation_spec": p.observation_spec(),
        "action_spec": p.action_spec(),
        "horizon": p.horizon,
        "dt": getattr(p, "dt", None) or 0.05,
        "keys": keys,
        "timeout_s": 1.0,
    }
    if wire == "openpi":
        server = FakeOpenpiServer(p, keys, address=address)
    else:
        server = FakeGr00tServer(p, keys, GR00T_ACTION_KEYS, address=address)
        s["action_keys"] = GR00T_ACTION_KEYS
    with server:
        client = (OpenpiPolicy if wire == "openpi" else Gr00tPolicy).connect(server.url, **s)
        try:
            yield server, client
        finally:
            client.close()


def timed(p, inputs) -> list[float]:
    out = []
    for inp in inputs:
        t0 = time.perf_counter()
        p.infer(inp)
        out.append((time.perf_counter() - t0) * 1000)
    return out


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
@pytest.mark.parametrize("wire", ["openpi", "gr00t"])
@pytest.mark.parametrize("served", ["fake_futures", "bc_mlp"])
def test_the_client_adds_at_most_5_ms_per_call_on_localhost(wire, served):
    local = policy(served)
    with remote(wire, served, "127.0.0.1:0") as (server, client):
        assert server.url.startswith(("ws://127.0.0.1:", "tcp://127.0.0.1:"))
        inputs = sample_inputs(local, CALLS + WARMUP, seed=0)
        timed(local, inputs[:WARMUP]), timed(client, inputs[:WARMUP])
        here, there = timed(local, inputs[WARMUP:]), timed(client, inputs[WARMUP:])
        probe = round_trips(client, calls=100, warmup=10, seed=1)
    overhead = statistics.median(there) - statistics.median(here)
    p99 = sorted(there)[int(0.99 * len(there)) - 1]
    print(
        f"\n{wire} {served}: in process median {statistics.median(here):.3f} ms; over localhost median "
        f"{statistics.median(there):.3f} ms, p99 {p99:.3f} ms; overhead {overhead:.3f} ms (budget {BUDGET_MS} ms); "
        f"host probe p99 {probe['p99_ms']:.3f} ms; load average {os.getloadavg()[0]:.2f}",
        file=sys.stderr,
    )
    assert overhead <= BUDGET_MS, f"the {wire} client adds {overhead:.3f} ms per call (budget {BUDGET_MS} ms)"


@pytest.mark.parametrize("wire", ["openpi", "gr00t"])
def test_a_4_mb_reply_is_refused_within_milliseconds_of_being_sent(wire):
    address = "unix" if wire == "openpi" else "ipc"
    times = []
    with remote(wire, "bc_mlp", address) as (server, client):
        inp = sample_inputs(client, 1, seed=0)[0]
        for _ in range(7):
            server.fault = "huge"
            with pytest.raises(ReplyTooLarge):
                client.infer(inp)
            times.append((time.monotonic() - server.fault_sent) * 1000)
            client.reset()
    times.sort()
    print(
        f"\n{wire}: 4 MB reply refused {times[3]:.2f} ms (median of 7) after the server sent it, max "
        f"{times[-1]:.2f} ms; load average {os.getloadavg()[0]:.2f}",
        file=sys.stderr,
    )
    assert times[3] < 10.0


def worst_reply(limit: int, max_len: int) -> bytes:
    """A msgpack reply of at most ``limit`` bytes holding as many objects as the length caps allow: lists of
    ``max_len`` small ints, grouped ``max_len`` to a list, as many groups as fit."""
    row = [0] * max_len
    group = [row] * max_len
    groups, body = [], b""
    while len(groups) < max_len:
        cand = msgpack.packb({"actions": groups + [group]})
        if len(cand) > limit:
            break
        groups.append(group)
        body = cand
    rows = []
    while len(rows) < max_len:  # top up with single rows
        cand = msgpack.packb({"actions": groups + [rows + [row]]})
        if len(cand) > limit:
            break
        rows.append(row)
        body = cand
    return body


@pytest.mark.parametrize("wire", ["openpi", "gr00t"])
def test_the_worst_reply_a_client_parses_decodes_well_inside_a_stop(wire):
    mod = openpi if wire == "openpi" else gr00t
    limit = 128 * 1024
    body = worst_reply(limit, mod.REPLY_MAX_LEN)
    assert mod.unpack(body, max_len=mod.REPLY_MAX_LEN, what="x")["actions"]  # parsed whole, not refused early
    times = []
    for _ in range(15):
        t0 = time.perf_counter()
        mod.unpack(body, max_len=mod.REPLY_MAX_LEN, what="x")
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    print(
        f"\n{wire}: parse of {len(body)} bytes ({body.count(0)} objects): median {times[7]:.3f} ms, max {times[-1]:.3f} ms; load average "
        f"{os.getloadavg()[0]:.2f}",
        file=sys.stderr,
    )
    assert times[7] < 5.0


def test_a_reply_that_trickles_in_is_cut_off_at_the_deadline():
    """A server that sends one byte of its reply every 20 ms, each within any per-read timeout: the call still ends
    at its deadline."""
    d = Path(tempfile.mkdtemp(prefix="rpt-"))
    path = str(d / "t.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(2)
    stop = threading.Event()
    p = policy("bc_mlp")

    def serve():
        import base64
        import hashlib

        with contextlib.suppress(OSError):
            conn, _ = srv.accept()
            with conn:
                buf = b""
                while b"\r\n\r\n" not in buf:
                    buf += conn.recv(4096)
                key = [
                    ln.split(b":", 1)[1].strip()
                    for ln in buf.split(b"\r\n")
                    if ln.lower().startswith(b"sec-websocket-key")
                ][0]
                accept = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
                conn.sendall(
                    b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                    b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n"
                )
                md = packb({"rplat/identity": "settings:" + "0" * 64})
                conn.sendall(bytes([0x82, len(md)]) + md)
                conn.recv(65536)
                reply = bytes([0x82, 126]) + (3000).to_bytes(2, "big") + b"\0" * 3000
                for b in reply:
                    if stop.wait(0.02):
                        return
                    conn.send(bytes([b]))

    threading.Thread(target=serve, daemon=True).start()
    try:
        c = OpenpiPolicy.connect(
            f"unix://{path}",
            observation_spec=p.observation_spec(),
            action_spec=p.action_spec(),
            horizon=p.horizon,
            dt=p.dt,
            keys=keys_for("openpi", p.observation_spec()),
            timeout_s=0.3,
        )
        try:
            t0 = time.monotonic()
            with pytest.raises(RemoteTimeout):
                c.infer(sample_inputs(c, 1, seed=0)[0])
            took = time.monotonic() - t0
        finally:
            c.close()
        print(
            f"\ntrickling reply cut off after {took * 1000:.1f} ms (timeout 300 ms); load average "
            f"{os.getloadavg()[0]:.2f}",
            file=sys.stderr,
        )
        assert 0.25 <= took < 0.45
    finally:
        stop.set()
        srv.close()
        shutil.rmtree(d, ignore_errors=True)
