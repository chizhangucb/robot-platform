"""Remote: what a policy across a wire must do on top of the policy conformance test (B01).

Round trip exact (every field of every chunk, predicted frames' bytes included), reset reaching the server, a late
reply refused within its timeout, the server checked before use (protocol, pinned version and artifact, capabilities),
and every malformed, failed or dropped reply refused by name, never turned into an answer.

These are the http adapter's own tests: ``remote`` stays a flag-only capability of the policy slot (ADR 0010; a slot
section for it needs a slots version bump, which B01 does not make). All over a unix socket: the suite blocks TCP.
"""

import dataclasses
import json
import time

import numpy as np
import pytest
from policy_inputs import zeros_for

from rplat import slots
from rplat.adapters.policy import http
from rplat.adapters.policy.fake_remote import FakeRemoteServer
from rplat.adapters.policy.fake import FakeFuturesPolicy
from rplat.adapters.policy.http import HttpPolicy, RemotePolicyError, RemoteTimeout, ServerRefused, connect


@pytest.fixture
def served():
    with FakeRemoteServer(slots.create("policy", "fake_futures"), address="unix") as server:
        yield server


@pytest.fixture
def client(served):
    c = connect(served.url, timeout_s=0.5)
    yield c
    c.close()


def inputs(spec, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base = zeros_for(spec, "go back" if i % 2 else "go forward")
        obs = {
            k: (
                rng.normal(size=v.shape).astype(v.dtype)
                if v.dtype.kind == "f"
                else rng.integers(0, 255, size=v.shape, dtype=v.dtype)
            )
            for k, v in base.observations.items()
        }
        out.append(dataclasses.replace(base, observations=obs, time_ns=1000 + i))
    return out


# ---------------------------------------------------------------- round trip


def test_round_trip_is_exact_in_every_field(client):
    local = slots.create("policy", "fake_futures")
    for inp in inputs(client.observation_spec(), 25):
        got, want = client.infer(inp), local.infer(inp)
        assert got == want  # names, horizon, dt, data, predicted states and every predicted frame
        assert got.predicted_frames[0].data == FakeFuturesPolicy.FRAME
        assert got.model_dump_json() == want.model_dump_json()


def test_the_specs_and_artifact_are_the_servers(served, client):
    policy = served.policy
    assert client.action_spec() == policy.action_spec() and client.observation_spec() == policy.observation_spec()
    assert client.artifact_sha256 is None and client.server_version == "fake_remote/1"
    assert client.identity == http.served_identity(policy, None) and client.horizon == policy.horizon


def test_reset_reaches_the_server_and_clears_its_state():
    scripted = slots.create("policy", "scripted", waypoints=[[0.0] * 6, [0.4] * 6], speed=0.5)
    with FakeRemoteServer(scripted, address="unix") as server:
        c = connect(server.url)
        inp = zeros_for(c.observation_spec())
        first = c.infer(inp)
        for _ in range(5):
            moved = c.infer(dataclasses.replace(inp, observations={k: v + 0.2 for k, v in inp.observations.items()}))
        assert moved != first and scripted.progress > 0
        before = server.resets
        c.reset()
        assert server.resets == before + 1 and scripted.progress == 0
        assert c.infer(inp) == first
        c.close()


# ---------------------------------------------------------------- late, failed, dropped, malformed


def test_a_late_reply_is_refused_within_its_timeout_and_the_next_call_works(served):
    c = connect(served.url, timeout_s=0.1)
    inp = zeros_for(c.observation_spec())
    served.delay_s = 0.5
    t0 = time.monotonic()
    with pytest.raises(RemoteTimeout, match="within 0.1 s"):
        c.infer(inp)
    assert time.monotonic() - t0 < 0.4
    served.delay_s = 0.0
    time.sleep(0.5)  # the server finishes the late reply on the dropped connection
    assert c.infer(inp) == slots.create("policy", "fake_futures").infer(inp)
    c.close()


def test_a_dropped_connection_is_an_error_then_the_client_reconnects(served, client):
    inp = zeros_for(client.observation_spec())
    served.drop_next = True
    with pytest.raises(RemotePolicyError):
        client.infer(inp)
    assert client.infer(inp) is not None


def _answer_as(served, monkeypatch, chunk_json: dict | None, raw: bytes | None = None):
    """The next infer reply carries ``chunk_json`` in a well-formed envelope (this call's id, the loaded identity),
    or is ``raw`` as is."""
    from rplat.adapters.policy import fake_remote

    real = fake_remote._Handler._send

    def send(self, status, body):
        if self.path == "/v1/infer" and status == 200:
            if raw is not None:
                body = raw
            else:
                env = json.loads(body)
                body = json.dumps({**env, "chunk": chunk_json}).encode()
            monkeypatch.setattr(fake_remote._Handler, "_send", real)
        return real(self, status, body)

    monkeypatch.setattr(fake_remote._Handler, "_send", send)


@pytest.mark.parametrize(
    "status,body,match",
    [
        (200, b"not json at all", "not an action chunk"),
        (
            200,
            b'{"names": ["follower/shoulder_pan"], "horizon": 4, "dt": 0.1, "data": [0,0,0,0]}',
            "not an action chunk",
        ),
        (500, b'{"error": "boom"}', "infer replied 500"),
        (503, b"", "infer replied 503"),
    ],
)
def test_a_reply_that_is_not_a_valid_chunk_is_refused(served, client, status, body, match):
    served.fail_next = (status, body)
    with pytest.raises(RemotePolicyError, match=match):
        client.infer(zeros_for(client.observation_spec()))


@pytest.mark.parametrize(
    "change,match",
    [
        ({"names": ["follower/shoulder_pan"], "data": [0.0] * 4}, "columns"),
        ({"horizon": 2}, "rows"),
    ],
)
def test_a_chunk_that_is_not_the_stated_shape_is_refused(served, client, monkeypatch, change, match):
    inp = zeros_for(client.observation_spec())
    good = json.loads(client.infer(inp).model_dump_json())
    bad = {**good, **change}
    if "horizon" in change:
        w = len(good["names"])
        bad["data"] = good["data"][: change["horizon"] * w]
        bad["predicted_states"] = None
    _answer_as(served, monkeypatch, bad)
    with pytest.raises(RemotePolicyError, match=match):
        client.infer(inp)


def test_a_chunk_with_nan_or_infinity_never_comes_through(served, client, monkeypatch):
    inp = zeros_for(client.observation_spec())
    good = json.loads(client.infer(inp).model_dump_json())
    for bad in (None, "NaN", "Infinity", 1e400):
        body = dict(good, data=[bad] + good["data"][1:])
        _answer_as(served, monkeypatch, body)
        with pytest.raises(RemotePolicyError):
            client.infer(inp)


def test_an_input_the_server_refuses_is_a_value_error_as_in_process(served, client):
    served.fail_next = (422, b'{"error": "ValueError: observation cam_top is missing"}')
    with pytest.raises(ValueError, match="refused the input"):
        client.infer(zeros_for(client.observation_spec()))


def test_a_bad_input_is_refused_before_anything_is_sent(served, client):
    inp = zeros_for(client.observation_spec())
    calls = served.calls
    for key in inp.observations:
        less = {k: v for k, v in inp.observations.items() if k != key}
        with pytest.raises(ValueError):
            client.infer(dataclasses.replace(inp, observations=less))
    assert served.calls == calls


def test_the_server_refuses_a_malformed_request_itself(served):
    w = http._Wire(served.url, 1.0, lambda status, data, closes: None)
    for body in (
        b"{}",
        b'{"call_id": "c", "instruction": "", "time_ns": 1, "observations": {"a": {"dtype": '
        b'"object", "shape": [1], "data": ""}}}',
        b'{"call_id": "c", "instruction": "", "time_ns": -1, "observations": {}}',
        b'{"call_id": "c", "instruction": "", "time_ns": 1, "observations": {"a": '
        b'{"dtype": "float32", "shape": [2], "data": "AAAA"}}}',
        b'{"instruction": "", "time_ns": 1, "observations": {}}',  # no call id
        b'{"call_id": "", "instruction": "", "time_ns": 1, "observations": {}}',
        b'{"call_id": "' + b"c" * 65 + b'", "instruction": "", "time_ns": 1, "observations": {}}',
    ):
        status, data = w.request("POST", "/v1/infer", body, limit=http.ERROR_LIMIT)
        assert status == 422, data
    w.close()


def test_futures_the_server_does_not_declare_are_refused():
    class Undeclared(FakeFuturesPolicy):
        CAPABILITIES = frozenset({"chunks", "language", "history"})

    with FakeRemoteServer(Undeclared(), address="unix") as server:
        c = connect(server.url)
        assert not c.has("predicted_futures")
        with pytest.raises(RemotePolicyError, match="did not declare"):
            c.infer(zeros_for(c.observation_spec()))
        c.close()


# ---------------------------------------------------------------- the server is checked before use


def test_a_pinned_server_version_or_artifact_that_differs_is_refused(served):
    with pytest.raises(ServerRefused, match="'other/2' is pinned"):
        connect(served.url, server_version="other/2")
    with pytest.raises(ServerRefused, match="is pinned"):
        connect(served.url, artifact_sha256="a" * 64)
    assert connect(served.url, server_version="fake_remote/1").server_version == "fake_remote/1"


@pytest.mark.parametrize("protocol", ["rplat-policy-http/1", "rplat-policy-http/3"])
def test_another_protocol_is_refused(served, monkeypatch, protocol):
    real = http.info_for
    monkeypatch.setattr(
        "rplat.adapters.policy.fake_remote.info_for", lambda *a, **k: {**real(*a, **k), "protocol": protocol}
    )
    with pytest.raises(ServerRefused, match=protocol):
        connect(served.url)


@pytest.mark.parametrize(
    "change",
    [
        {"server_version": ""},
        {"artifact_sha256": "short"},
        {"artifact_sha256": "A" * 64},
        {"capabilities": ["chunks", "save"]},
        {"action_spec": {"parts": []}},
        {"observation_spec": []},
    ],
)
def test_info_that_does_not_check_is_refused(served, monkeypatch, change):
    real = http.info_for
    monkeypatch.setattr("rplat.adapters.policy.fake_remote.info_for", lambda *a, **k: {**real(*a, **k), **change})
    with pytest.raises(ServerRefused):
        connect(served.url)


def test_the_registered_client_refuses_a_server_that_serves_more_than_it_states(served):
    c = slots.create("policy", "http", url=served.url)
    assert c.manifest().capabilities == {"chunks", "remote"}
    with pytest.raises(ServerRefused, match="use http.connect"):
        c.load(None)
    with pytest.raises(RuntimeError, match="not loaded"):
        c.infer(zeros_for(slots.create("policy", "fake_futures").observation_spec()))
    c.close()


def test_load_takes_no_artifact_and_bad_settings_are_refused(served, client):
    with pytest.raises(ValueError, match="no artifact"):
        client.load("/some/file")
    for url in ("", "ftp://x:1", "http://h", "http://h:1/path", "unix://rel/sock", "unix:relative"):
        with pytest.raises(ValueError):
            HttpPolicy(url)
    for t in (0, -1, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError):
            HttpPolicy(served.url, timeout_s=t)


def test_nothing_listening_is_an_error_not_a_hang(tmp_path):
    c = HttpPolicy(f"unix://{tmp_path}/nobody.sock", timeout_s=0.2)
    with pytest.raises(RemotePolicyError):
        c.load(None)


def test_one_client_class_per_capability_set():
    a, b = http.client_class(["chunks", "history"]), http.client_class(["history", "chunks"])
    assert a is b and a.CAPABILITIES == {"chunks", "history", "remote"} and issubclass(a, HttpPolicy)
    assert http.client_class(["chunks"]) is HttpPolicy
    with pytest.raises(ServerRefused):
        http.client_class(["chunks", "save"])


def test_a_server_whose_policy_fails_to_reset_says_so():
    class Stuck(FakeFuturesPolicy):
        def reset(self):
            raise RuntimeError("weights gone")

    with FakeRemoteServer(Stuck(), address="unix") as server:
        c = connect(server.url)
        with pytest.raises(RemotePolicyError, match="reset replied 500.*weights gone"):
            c.reset()
        c.close()


def test_a_request_with_a_bad_length_is_refused_by_the_server(served):
    conn = http._UnixConnection(served.url.removeprefix("unix://"), 1.0)
    conn.putrequest("POST", "/v1/infer")
    conn.putheader("Content-Length", "lots")
    conn.endheaders()
    r = conn.getresponse()
    assert r.status == 400 and b"Content-Length" in r.read()
    conn.close()


# ---------------------------------------------------------------- a server that answers slowly, a little at a time


def _slow_server(sock_dir, head: bytes, body: bytes, gap_s: float, slow_head: bool):
    """A unix socket server that answers one request with ``head`` then ``body``, one byte per ``gap_s`` (the head
    too when ``slow_head``): each byte comes well within the client's timeout, the whole reply does not."""
    import socket
    import threading

    path = str(sock_dir / "slow.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)
    stop = threading.Event()

    def serve():
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        with conn:
            buf = b""
            while b"\r\n\r\n" not in buf:
                part = conn.recv(4096)
                if not part:
                    return
                buf += part
            try:
                if not slow_head:
                    conn.sendall(head)
                for b in (head if slow_head else b"") + body:
                    if stop.wait(gap_s):
                        return
                    conn.sendall(bytes([b]))
            except OSError:
                return

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return f"unix://{path}", srv, stop


@pytest.fixture
def short_dir():
    import shutil
    import tempfile
    from pathlib import Path

    d = Path(tempfile.mkdtemp(prefix="rpl-"))  # unix socket paths are short: not under pytest's tmp_path
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize("slow_head", [False, True], ids=["slow_body", "slow_head"])
def test_a_reply_that_trickles_in_is_refused_by_its_timeout(short_dir, slow_head):
    body = b'{"ok":true,"pad":"' + b"x" * 40 + b'"}'
    head = f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    url, srv, stop = _slow_server(short_dir, head, body, gap_s=0.05, slow_head=slow_head)
    c = http._Wire(url, 0.3, lambda status, data, closes: None)
    c._checked = True  # this server answers one request: go straight to it
    t0 = time.monotonic()
    try:
        with pytest.raises(RemoteTimeout):
            c.request("POST", "/v1/reset", b"{}", limit=http.RESET_LIMIT)
        assert time.monotonic() - t0 < 0.6  # bounded by timeout_s, not by how long the server keeps trickling
    finally:
        stop.set()
        c.close()
        srv.close()


@pytest.mark.parametrize("body", [b'{"ok":false}', b"<html>fine</html>", b"", b"[]"])
def test_a_reset_is_done_only_when_the_server_says_ok(served, client, monkeypatch, body):
    real = served._srv.RequestHandlerClass._send

    def send(self, status, data):
        if self.path == "/v1/reset":
            data = body
        return real(self, status, data)

    monkeypatch.setattr(served._srv.RequestHandlerClass, "_send", send)
    with pytest.raises(RemotePolicyError, match="reset"):
        client.reset()
