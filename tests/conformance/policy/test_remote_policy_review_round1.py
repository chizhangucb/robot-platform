"""B01 review round 1: what a remote server sends is bounded, bound to the call and to the session's artifact, and
a Ctrl-C while the policy server starts leaves nothing running.

- F1. Every reply is size-bounded before any parse; anything bigger is refused unread (info, reset, infer, errors;
  a stated length, a chunked body, a body that runs to the close, a flood of headers).
- F2. Identity is checked per reply, not per setup: every infer reply echoes the call's id and states the served
  artifact identity, and every new connection re-reads /v1/info before its next call.
- F3. The fake policy server is closed on every exit path of setup, Ctrl-C included.

All over a unix socket (the suite blocks TCP) except where marked.
"""

import contextlib
import dataclasses
import json
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path

import pytest
from policy_inputs import zeros_for
from test_remote_reply_shape import connect_at_cap, worst_replies

from rplat import slots
from rplat.adapters.policy import fake_remote, http
from rplat.adapters.policy.fake_remote import FakeRemoteServer
from rplat.adapters.policy.http import HttpPolicy, RemotePolicyError, RemoteTimeout, ServerRefused, connect

SIX = [0.0, -0.4, 0.6, 0.2, 0.0, 0.0]


def scripted(shift: float = 0.0, **kw):
    first = list(SIX)
    first[0] += shift
    p = slots.create("policy", "scripted", waypoints=[first, [x + 0.3 for x in first]], speed=0.5, **kw)
    p.load(None)
    return p


@pytest.fixture
def short_dir():
    d = Path(tempfile.mkdtemp(prefix="rpl-"))  # unix socket paths are short: not under pytest's tmp_path
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- a raw server that answers as told


class RawServer:
    """A unix socket HTTP server: each request is answered by ``answer(method, path, body)``, which returns the reply
    bytes and whether to stall after sending them (keep the connection open, send nothing more)."""

    def __init__(self, d: Path, answer):
        self.path = str(d / "raw.sock")
        self.url = f"unix://{self.path}"
        self.answer = answer
        self.requests: list[tuple[str, str]] = []
        self.stop = threading.Event()
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.path)
        self.srv.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        with conn:
            buf = b""
            while not self.stop.is_set():
                while b"\r\n\r\n" not in buf:
                    part = conn.recv(65536)
                    if not part:
                        return
                    buf += part
                head, _, buf = buf.partition(b"\r\n\r\n")
                lines = head.decode().split("\r\n")
                method, path, _ = lines[0].split(" ")
                n = next(
                    (int(v) for k, _, v in (x.partition(": ") for x in lines[1:]) if k.lower() == "content-length"), 0
                )
                while len(buf) < n:
                    buf += conn.recv(65536)
                body, buf = buf[:n], buf[n:]
                self.requests.append((method, path))
                out, stall = self.answer(method, path, body)
                try:
                    conn.sendall(out)
                except OSError:
                    return
                if stall:
                    self.stop.wait()
                    return

    def close(self):
        self.stop.set()
        self.srv.close()


def reply(status: int, body: bytes, headers: bytes = b"") -> bytes:
    return (
        f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n".encode()
        + headers
        + b"\r\n"
        + body
    )


def info_bytes(policy) -> bytes:
    return json.dumps(http.info_for(policy, server_version="raw/1", artifact_sha256=None)).encode()


HUGE = 4_000_000
OVER = {
    # a length far over any bound, then nothing: a client that reads it waits out its timeout
    "stated_length": b"HTTP/1.1 200 X\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % HUGE,
    # no length: the body runs to the close; 300 KB arrive, then nothing
    "until_close": b"HTTP/1.1 200 X\r\nContent-Type: application/json\r\n\r\n" + b"0," * 150_000,
    # chunked: one chunk that states 300 KB, all of it sent, then nothing
    "chunked": b"HTTP/1.1 200 X\r\nTransfer-Encoding: chunked\r\n\r\n%x\r\n" % 300_000 + b"0" * 300_000,
    # headers that never end: 20 KB of one header, then nothing
    "header_flood": b"HTTP/1.1 200 X\r\nX-Pad: " + b"x" * 20_000 + b"\r\n",
}


def _raw_with(short_dir, site: str, over: bytes):
    """A raw server that answers honestly except at ``site``, where it sends ``over`` and stalls."""
    policy = scripted()
    infos = [0]

    def answer(method, path, body):
        if path == "/v1/info":
            infos[0] += 1
            if site == "info":
                return over, True
            return reply(200, info_bytes(policy)), False
        if path == "/v1/reset":
            return (over, True) if site == "reset" else (reply(200, b'{"ok":true}'), False)
        status = {"infer": 200, "error": 500, "refused_input": 422}[site]
        return over.replace(b"200 X", f"{status} X".encode(), 1), True

    return RawServer(short_dir, answer), policy


def _assert_refused_unread(action, timeout_s):
    t0 = time.monotonic()
    with pytest.raises(RemotePolicyError) as e:
        action()
    took = time.monotonic() - t0
    assert not isinstance(e.value, RemoteTimeout), f"the client read on until its timeout: {e.value}"
    assert "larger than its bound" in str(e.value)
    assert took < timeout_s / 2, took


@pytest.mark.parametrize("site", ["info", "reset", "infer", "error", "refused_input"])
def test_a_reply_over_its_bound_is_refused_unread_at_every_remote_read(short_dir, site):
    server, policy = _raw_with(short_dir, site, OVER["stated_length"])
    try:
        if site == "info":
            _assert_refused_unread(lambda: connect(server.url, timeout_s=2.0), 2.0)
            return
        c = connect(server.url, timeout_s=2.0)
        try:
            if site == "reset":
                _assert_refused_unread(c.reset, 2.0)
            else:
                _assert_refused_unread(lambda: c.infer(zeros_for(c.observation_spec())), 2.0)
        finally:
            c.close()
    finally:
        server.close()


@pytest.mark.parametrize("how", ["until_close", "chunked", "header_flood"])
def test_a_reply_with_no_stated_length_is_cut_at_its_bound(short_dir, how):
    server, _ = _raw_with(short_dir, "infer", OVER[how])
    try:
        c = connect(server.url, timeout_s=2.0)
        try:
            _assert_refused_unread(lambda: c.infer(zeros_for(c.observation_spec())), 2.0)
        finally:
            c.close()
    finally:
        server.close()


def test_the_infer_bound_comes_from_the_expected_chunk_and_fits_the_cap(short_dir):
    with FakeRemoteServer(scripted(horizon=10), address="unix") as server:
        c = connect(server.url)
        names, horizon = c.action_spec().names, 10
        bound = c.infer_reply_limit
        assert bound == http.reply_limit(names, horizon, futures=False) <= http.MAX_REPLY_BYTES
        assert horizon * len(names) * http.NUMBER_BYTES < bound < horizon * len(names) * http.NUMBER_BYTES + 2048
        c.close()
    with FakeRemoteServer(slots.create("policy", "fake_futures"), address="unix") as server:
        c = connect(server.url)
        assert c.infer_reply_limit == http.reply_limit(c.action_spec().names, 4, futures=True)
        c.close()


def test_a_server_whose_chunks_could_not_fit_the_cap_is_refused(monkeypatch):
    real = http.info_for
    monkeypatch.setattr(fake_remote, "info_for", lambda *a, **k: {**real(*a, **k), "horizon": 100_000})
    with FakeRemoteServer(scripted(), address="unix") as server:
        with pytest.raises(ServerRefused, match="cap"):
            connect(server.url)


@pytest.mark.timing
@pytest.mark.stop_budget_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)
def test_the_largest_reply_a_client_accepts_parses_well_inside_a_stop():
    """The worst a server can send and still be parsed: replies at the cap, for the session whose chunks are the
    largest the cap allows, filled with the cheapest JSON of each kind (``worst_replies``). The decode holds the GIL
    in C calls a stop waits on; the slowest median must stay far below the 10 ms a stop may wait, on CI too. It does
    no work that grows with what a reply holds, only with its size (CHI-1121)."""
    import os

    c = connect_at_cap()
    try:
        medians = {}
        for kind, body in worst_replies(c).items():
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                try:
                    c.decode_infer_reply(body, "x")
                except RemotePolicyError:
                    pass
                times.append(time.perf_counter() - t0)
            times.sort()
            medians[kind] = times[7] * 1e3
            print(
                f"parse of {len(body)} bytes ({kind}): median {times[7] * 1e3:.2f} ms, max {times[-1] * 1e3:.2f} ms, "
                f"load {os.getloadavg()}"
            )
        assert max(medians.values()) < 5.0, medians
    finally:
        c.close()


# ---------------------------------------------------------------- F2: every reply is the session's artifact's


@pytest.fixture
def served_scripted():
    with FakeRemoteServer(scripted(), address="unix") as server:
        yield server


def _moved(inp, by):
    return dataclasses.replace(
        inp, observations={k: v + by for k, v in inp.observations.items()}, time_ns=inp.time_ns + 1
    )


def test_a_reply_that_answers_another_call_is_refused(served_scripted, monkeypatch):
    c = connect(served_scripted.url)
    inp = zeros_for(c.observation_spec())
    c.infer(inp)
    real, kept = fake_remote._Handler._send, []

    def replay(self, status, body):  # the server answers every infer with the first reply it sent from here on
        if self.path == "/v1/infer" and status == 200:
            if not kept:
                kept.append(body)
            body = kept[0]
        return real(self, status, body)

    monkeypatch.setattr(fake_remote._Handler, "_send", replay)
    c.infer(_moved(inp, 0.05))  # the first one is kept and answers its own call
    with pytest.raises(RemotePolicyError, match="call"):
        c.infer(_moved(inp, 0.1))
    c.close()


def test_a_server_that_swaps_what_it_serves_is_refused_on_the_next_reply(served_scripted):
    c = connect(served_scripted.url)
    inp = zeros_for(c.observation_spec())
    c.infer(inp)
    other = scripted(shift=0.2)  # same specs, other waypoints: a different scripted checkpoint
    served_scripted.policy = other
    for _ in range(3):
        with pytest.raises(RemotePolicyError, match="identity"):
            c.infer(_moved(inp, 0.01))
    c.close()


@pytest.fixture
def info_reads(monkeypatch):
    real, n = fake_remote._Handler.do_GET, [0]

    def do_get(self):
        if self.path == "/v1/info":
            n[0] += 1
        return real(self)

    monkeypatch.setattr(fake_remote._Handler, "do_GET", do_get)
    return n


def test_every_new_connection_rereads_info_before_its_next_call(served_scripted, info_reads):
    c = connect(served_scripted.url)
    inp = zeros_for(c.observation_spec())
    c.infer(inp)
    before = info_reads[0]
    c.infer(inp)
    assert info_reads[0] == before  # the same connection: no re-read
    served_scripted.drop_next = True
    with pytest.raises(RemotePolicyError):
        c.infer(inp)
    c.infer(inp)
    assert info_reads[0] == before + 1  # the new connection read info before the infer
    c.close()


def test_a_reconnect_to_a_server_serving_another_artifact_sends_no_call(served_scripted, info_reads):
    c = connect(served_scripted.url)
    inp = zeros_for(c.observation_spec())
    c.infer(inp)
    served_scripted.drop_next = True
    with pytest.raises(RemotePolicyError):
        c.infer(inp)
    served_scripted.policy = scripted(shift=0.2)  # restarted with another artifact
    calls = served_scripted.calls
    with pytest.raises(RemotePolicyError, match="identity"):
        c.infer(inp)
    assert served_scripted.calls == calls  # refused on the info, before any infer reached the server
    c.close()


def test_a_server_that_closes_the_connection_after_info_is_refused(served_scripted, monkeypatch):
    real = fake_remote._Handler._send

    def close_after_info(self, status, body):
        if self.path == "/v1/info":
            self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return None
        return real(self, status, body)

    monkeypatch.setattr(fake_remote._Handler, "_send", close_after_info)
    with pytest.raises((ServerRefused, RemotePolicyError), match="closed the connection"):
        connect(served_scripted.url)


def test_the_identity_is_never_none_and_names_what_is_served():
    a, b = scripted(), scripted(shift=0.2)
    ia, ib = http.served_identity(a, None), http.served_identity(b, None)
    assert ia.startswith("settings:") and ib.startswith("settings:") and ia != ib
    assert http.served_identity(scripted(), None) == ia  # the same settings, the same identity
    assert http.served_identity(a, "c" * 64) == "artifact:" + "c" * 64
    assert http.served_identity(slots.create("policy", "fake_futures"), None).startswith("settings:")
    for bad in ("short", "C" * 64, 7):
        with pytest.raises(ValueError):
            http.served_identity(a, bad)


@pytest.mark.parametrize(
    "change",
    [
        {"identity": None},
        {"identity": "settings:short"},
        {"identity": "artifact:" + "a" * 64},
        {"horizon": 0},
        {"horizon": True},
        {"horizon": None},
    ],
)
def test_info_without_a_checked_identity_or_horizon_is_refused(served_scripted, monkeypatch, change):
    real = http.info_for
    monkeypatch.setattr(fake_remote, "info_for", lambda *a, **k: {**real(*a, **k), **change})
    with pytest.raises(ServerRefused):
        connect(served_scripted.url)


def test_a_pinned_identity_or_horizon_that_differs_is_refused(served_scripted):
    with pytest.raises(ServerRefused, match="identity"):
        connect(served_scripted.url, identity=http.served_identity(scripted(shift=0.2), None))
    with pytest.raises(ServerRefused, match="horizon"):
        connect(served_scripted.url, horizon=11)
    ok = connect(served_scripted.url, identity=http.served_identity(scripted(), None), horizon=10)
    assert ok.identity == http.served_identity(served_scripted.policy, None)
    ok.close()


# ---------------------------------------------------------------- F2 at the station: the arm moves only on its artifact


def _session(tmp_path, wiring, **kw):
    from rplat.platform import Platform
    from rplat.safety import reset_stations
    from rplat.station import snapshot as snap
    from rplat.station.loop import run_sim_session

    reset_stations()
    p = Platform.ephemeral(tmp_path / "home")
    try:
        r = run_sim_session(
            p,
            wiring,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=True,
            episodes=1,
            episode_s=0.6,
            sim_time=True,
            threaded=False,
            policy_name="scripted",
            **kw,
        )
    finally:
        reset_stations()
    return p, r


def test_a_server_serving_other_scripted_waypoints_is_refused_before_any_call(tmp_path):
    """Codex's probe: the same specs, no artifact file on either side, other waypoints. Refused at setup."""
    from rplat.schema import Event
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import scripted_policy

    good = scripted_policy("follower", 30.0)
    bad = slots.create(
        "policy",
        "scripted",
        arm="follower",
        waypoints=[[w + 0.5 if i == 0 else w for i, w in enumerate(good.waypoints[0])]],
        speed=good.speed,
        horizon=good.horizon,
        dt=good.dt,
    )
    bad.load(None)
    with FakeRemoteServer(bad, address="unix") as server:
        wiring = SimWiring(control_hz=30.0, policy={"adapter": "http", "url": server.url})
        from rplat.platform import Platform
        from rplat.station import snapshot as snap
        from rplat.station.loop import run_sim_session

        p = Platform.ephemeral(tmp_path / "home")
        with pytest.raises(ServerRefused, match="identity"):
            run_sim_session(
                p,
                wiring,
                workspace_id=snap.LOCAL_WORKSPACE_ID,
                allow_fakes=True,
                episodes=1,
                episode_s=0.4,
                sim_time=True,
                threaded=False,
                policy_name="scripted",
            )
        assert server.calls == 0
        assert not p.meta.find(Event, type="policy_selected")


def test_a_server_that_swaps_its_artifact_mid_run_never_drives_the_arm(tmp_path, monkeypatch):
    """The live lane's probe, in process: the server serves the session's checkpoint through setup, then another.
    Not one chunk of the other reaches the arm or the recording; the run holds as for any remote error."""
    from rplat.adapters.robot.sim6 import HOME
    from rplat.data.session import SessionReader, applied_topic
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import scripted_policy

    good = scripted_policy("follower", 30.0)
    swap_at = http.PROBE_CALLS + http.PROBE_WARMUP + 5
    other = slots.create(
        "policy",
        "scripted",
        arm="follower",
        waypoints=[[HOME[0] + 0.6, *HOME[1:]]],
        speed=5.0,
        horizon=good.horizon,
        dt=good.dt,
    )
    other.load(None)
    real_post, n = fake_remote._Handler.do_POST, [0]

    def do_post(self):
        if self.path == "/v1/infer":
            n[0] += 1
            if n[0] == swap_at:
                self.server.owner.policy = other
        return real_post(self)

    monkeypatch.setattr(fake_remote._Handler, "do_POST", do_post)
    accepted_after = []
    real_infer = HttpPolicy.infer

    def infer(self, inp):
        chunk = real_infer(self, inp)
        if n[0] >= swap_at:
            accepted_after.append(chunk)
        return chunk

    monkeypatch.setattr(HttpPolicy, "infer", infer)
    with FakeRemoteServer(good, address="unix") as server:
        wiring = SimWiring(control_hz=30.0, policy={"adapter": "http", "url": server.url})
        p, r = _session(tmp_path, wiring)
    assert n[0] >= swap_at, "the swap never happened"
    assert accepted_after == []
    rd = SessionReader(r.path)
    applied = [m.data["position"] for m in rd.messages([applied_topic("follower")])]
    assert applied and max(float(a[0]) for a in applied) < HOME[0] + 0.3
    assert r.stopped is not None and "WrongReply" in r.stopped and "identity" in r.stopped  # as any remote error


# ---------------------------------------------------------------- F3: Ctrl-C while the policy server starts


class _SocketlessServer:
    """Stands in for the TCP server (the suite blocks TCP); serve_forever runs until shutdown."""

    def __init__(self, *a, **k):
        self.server_address = ("127.0.0.1", 1234)
        self._stop = threading.Event()

    def serve_forever(self, **k):
        self._stop.wait()

    def shutdown(self):
        self._stop.set()

    def server_close(self):
        pass


def _interrupting_start(before: bool):
    real = threading.Thread.start

    def start(self):
        if self.name == "fake-policy-server":
            if before:
                raise KeyboardInterrupt("Ctrl-C before the server thread starts")
            real(self)
            raise KeyboardInterrupt("Ctrl-C after the server thread starts")
        return real(self)

    return start


@pytest.mark.parametrize("before", [False, True], ids=["after_thread_start", "before_thread_start"])
def test_ctrl_c_while_the_hosted_server_starts_leaves_nothing_running(monkeypatch, before):
    from rplat.station.loop import checkpoint_for, scripted_policy

    made = []
    real_init = FakeRemoteServer.__init__

    def track(self, *a, **k):
        real_init(self, *a, **k)
        made.append(self)

    monkeypatch.setattr(fake_remote, "_TCP", _SocketlessServer)
    monkeypatch.setattr(FakeRemoteServer, "__init__", track)
    monkeypatch.setattr(threading.Thread, "start", _interrupting_start(before))
    p = scripted_policy("follower", 30)
    ck = checkpoint_for(p, "scripted", 5, task_id="task_0000000000000000", workspace_id="ws_0000000000000000")
    with pytest.raises(KeyboardInterrupt):
        HttpPolicy.host(p, checkpoint=ck, config={"serve": "fake_remote"}, rate_hz=30, allow_fakes=True)
    monkeypatch.undo()
    assert len(made) == 1
    server = made[0]
    try:
        assert not server.running
        assert server._thread is None or not server._thread.is_alive()
    finally:
        if server._thread is not None and server._thread.is_alive():
            with contextlib.suppress(Exception):
                server.close()


@pytest.mark.parametrize("before", [False, True], ids=["after_thread_start", "before_thread_start"])
def test_ctrl_c_inside_start_closes_what_start_opened(monkeypatch, before):
    server = FakeRemoteServer(scripted(), address="unix")
    monkeypatch.setattr(threading.Thread, "start", _interrupting_start(before))
    with pytest.raises(KeyboardInterrupt):
        server.start()
    monkeypatch.undo()
    try:
        assert not server.running
        assert server._thread is None or not server._thread.is_alive()
        assert server._dir is None or not Path(server._dir).exists()
    finally:
        if server._thread is not None and server._thread.is_alive():
            with contextlib.suppress(Exception):
                server.close()


def test_closing_a_server_that_never_started_returns_at_once():
    server = FakeRemoteServer(scripted(), address="unix")
    t0 = time.monotonic()
    server.close()
    assert time.monotonic() - t0 < 1.0 and not server.running
