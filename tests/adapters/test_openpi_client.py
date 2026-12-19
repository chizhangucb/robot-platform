"""The openpi client (B03) against the fake openpi server and raw sockets: what crosses openpi's wire is checked, bound
to its call and to the served model, bounded before any parse, and every bad answer refused by name, never turned
into a chunk. All over unix sockets (the suite blocks TCP)."""

import contextlib
import shutil
import socket
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest
from fake_servers.openpi_server import FakeOpenpiServer, packb

from rplat import slots
from rplat.adapters.policy import openpi
from rplat.adapters.policy._vendor import PROFILE, VendorPolicy
from rplat.adapters.policy.http import (
    INFO_LIMIT,
    RemotePolicyError,
    RemoteTimeout,
    ReplyTooLarge,
    ServerRefused,
    WrongReply,
)
from rplat.adapters.policy.openpi import OpenpiPolicy
from rplat.slots import PolicyInput

KEYS = {"follower/joint_states": "observation/state"}


def scripted():
    p = slots.create("policy", "scripted", waypoints=[[0.0] * 6, [0.3] * 6], speed=0.5)
    p.load(None)
    return p


def settings(p, keys=KEYS, **kw):
    return {
        "observation_spec": p.observation_spec(),
        "action_spec": p.action_spec(),
        "horizon": p.horizon,
        "dt": p.dt,
        "keys": keys,
        "timeout_s": 0.5,
        **kw,
    }


def state(x=0.0):
    return PolicyInput(observations={"follower/joint_states": np.full(6, x, dtype=np.float32)}, time_ns=1)


@pytest.fixture
def served():
    with FakeOpenpiServer(scripted(), KEYS) as server:
        yield server


@pytest.fixture
def client(served):
    c = OpenpiPolicy.connect(served.url, **settings(served.policy))
    yield c
    c.close()


@pytest.fixture
def short_dir():
    d = Path(tempfile.mkdtemp(prefix="rpo-"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- what a good server gives


def test_a_chunk_is_the_policys_with_the_checkpoints_timing(served, client):
    local = scripted()
    want = local.infer(state())
    got = client.infer(state())
    assert got == want  # float64 actions: every value exact
    assert got.dt == served.policy.dt and got.horizon == 10 and list(got.names) == local.action_spec().names
    assert client.identity == served.identity and client.server_version == "fake_openpi/1"
    assert client.loaded["handshake_sha256"]


def test_reset_is_a_new_connection_the_server_starts_fresh_on(served, client):
    a = client.infer(state())
    client.infer(state(0.2))
    before = served.connections
    client.reset()
    assert served.connections == before + 1
    assert client.infer(state()) == a


def test_the_registered_class_refuses_specs_that_need_more_and_connect_picks_the_class(served):
    p = slots.create("policy", "fake_futures")
    keys = {"follower/joint_states": "s", "cam_top": "i", "instruction": "prompt"}
    with pytest.raises(ValueError, match="use OpenpiPolicy.connect"):
        OpenpiPolicy(
            "unix:///x",
            observation_spec=p.observation_spec(),
            action_spec=p.action_spec(),
            horizon=4,
            dt=0.05,
            keys=keys,
        )
    with FakeOpenpiServer(p, keys) as server:
        c = OpenpiPolicy.connect(
            server.url,
            observation_spec=p.observation_spec(),
            action_spec=p.action_spec(),
            horizon=4,
            dt=0.05,
            keys=keys,
        )
        try:
            assert c.has("language") and c.has("history") and c.has("remote") and not c.has("predicted_futures")
            assert isinstance(c, OpenpiPolicy) and type(c) is not OpenpiPolicy
        finally:
            c.close()


# ---------------------------------------------------------------- profile, pins and reconnects


def test_a_server_as_shipped_without_the_profile_is_refused_by_name():
    with FakeOpenpiServer(scripted(), KEYS, profile=False) as server:
        with pytest.raises(ServerRefused, match="rplat/identity.*NEEDS"):
            OpenpiPolicy.connect(server.url, **settings(server.policy))
        assert server.calls == 0


@pytest.mark.parametrize(
    "pin, match", [({"identity": "artifact:" + "a" * 64}, "identity"), ({"server_version": "fake_openpi/2"}, "version")]
)
def test_a_pinned_identity_or_version_that_differs_is_refused(served, pin, match):
    with pytest.raises(ServerRefused, match=match):
        OpenpiPolicy.connect(served.url, **settings(served.policy, **pin))
    assert served.calls == 0


@pytest.mark.parametrize(
    "metadata, match",
    [
        ({"rplat/identity": "artifact:short"}, "rplat/identity"),
        ({"rplat/identity": None}, "rplat/identity"),
        ([1, 2], "not a map"),
    ],
)
def test_metadata_that_does_not_check_is_refused(served, metadata, match):
    served.metadata = metadata
    with pytest.raises((ServerRefused, RemotePolicyError), match=match):
        OpenpiPolicy.connect(served.url, **settings(served.policy))


def test_a_new_connection_serving_another_policy_sends_no_call(served, client):
    client.infer(state())
    served.metadata = {"rplat/identity": "artifact:" + "b" * 64, "rplat/server_version": "fake_openpi/1"}
    calls = served.calls
    with pytest.raises(WrongReply, match="new connection"):
        client.reset()
    with pytest.raises(WrongReply):
        client.infer(state())
    assert served.calls == calls


def test_a_new_connection_whose_metadata_changed_in_any_way_sends_no_call(served, client):
    served.metadata = {"rplat/identity": served.identity, "rplat/server_version": "fake_openpi/1", "extra": 1}
    with pytest.raises(WrongReply, match="handshake_sha256"):
        client.reset()


# ---------------------------------------------------------------- hostile replies


@pytest.mark.parametrize(
    "fault, error, match",
    [
        ("huge", ReplyTooLarge, "bound"),
        ("wrong_shape", RemotePolicyError, "shape"),
        ("replay", WrongReply, "answers call"),
        ("stall", RemoteTimeout, "within"),
        ("drop", RemotePolicyError, "closed"),
        ("text_error", RemotePolicyError, "(?s)server failed.*RuntimeError: fake"),
        ("nan", RemotePolicyError, "NaN"),
        ("other_identity", WrongReply, "identity"),
        ("no_echo", WrongReply, "answers call 'None'"),
    ],
)
def test_a_bad_reply_is_refused_by_name_and_the_next_call_reconnects(served, client, fault, error, match):
    client.infer(state())
    served.fault, served.stall_s = fault, 1.0
    with pytest.raises(error, match=match):
        client.infer(state(0.1))
    assert served.fault_sent is not None
    assert client.infer(state()) == scripted().infer(state())  # a new connection, a fresh handler


def test_two_replies_to_one_request_are_never_both_taken(served, client):
    served.fault = "extra_frame"
    good = scripted()
    taken = []
    with pytest.raises(WrongReply):
        for x in (0.0, 0.1, 0.2):
            taken.append(client.infer(state(x)))
            good.infer(state(x))
    assert len(taken) <= 1  # the duplicate is refused at once or as the next call's (wrong) answer


def test_an_input_that_does_not_fit_the_spec_is_refused_before_anything_is_sent(served, client):
    calls = served.calls
    with pytest.raises(ValueError):
        client.infer(PolicyInput(observations={"follower/joint_states": np.zeros(5, np.float32)}))
    with pytest.raises(ValueError, match="dtype"):
        client.infer(PolicyInput(observations={"follower/joint_states": np.zeros(6, np.complex64)}))
    assert served.calls == calls


# ---------------------------------------------------------------- the codec


def _array_map(data=b"\0" * 8, dtype="<f4", shape=(2,)):
    return {b"__ndarray__": True, b"data": data, b"dtype": dtype, b"shape": list(shape)}


@pytest.mark.parametrize(
    "bad, match",
    [
        (_array_map(dtype="|O"), "dtype"),
        (_array_map(dtype=">f4"), "dtype"),
        (_array_map(dtype="<c8"), "dtype"),
        (_array_map(data=b"\0" * 7), "bytes"),
        (_array_map(shape=(-1,)), "shape"),
        (_array_map(shape=[1] * 9), "shape"),
        ({**_array_map(), b"extra": 1}, "malformed"),
    ],
)
def test_only_checked_arrays_are_decoded(bad, match):
    import msgpack

    with pytest.raises(ValueError, match=match):
        openpi.unpack(msgpack.packb({"actions": bad}), max_len=64, what="x")


def test_ext_types_and_long_containers_are_refused():
    import msgpack

    with pytest.raises(ValueError):
        openpi.unpack(msgpack.packb(msgpack.ExtType(5, b"x")), max_len=64, what="x")
    with pytest.raises(ValueError):
        openpi.unpack(msgpack.packb(list(range(65))), max_len=64, what="x")
    assert openpi.unpack(packb({"a": np.arange(3.0)}), max_len=64, what="x")["a"].tolist() == [0.0, 1.0, 2.0]


# ---------------------------------------------------------------- raw servers: bounded handshake and metadata


class RawWs:
    """A unix socket that answers the websocket upgrade with ``head`` and then sends ``after``."""

    def __init__(self, d: Path, head: bytes, after: bytes = b""):
        self.path = str(d / "raw.sock")
        self.url = f"unix://{self.path}"
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.path)
        self.srv.listen(4)
        self.head, self.after = head, after
        self.stop = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        with contextlib.suppress(OSError):
            conn, _ = self.srv.accept()
            with conn:
                buf = b""
                while b"\r\n\r\n" not in buf:
                    buf += conn.recv(4096)
                key = [
                    ln.split(b":", 1)[1].strip()
                    for ln in buf.split(b"\r\n")
                    if ln.lower().startswith(b"sec-websocket-key")
                ][0]
                import base64
                import hashlib

                accept = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
                conn.sendall(self.head.replace(b"{accept}", accept))
                with contextlib.suppress(OSError):
                    conn.sendall(self.after)
                self.stop.wait(2)

    def close(self):
        self.stop.set()
        self.srv.close()


OK_HEAD = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n"


def frame(payload: bytes, opcode: int = 2) -> bytes:
    n = len(payload)
    if n < 126:
        head = bytes([0x80 | opcode, n])
    elif n < 65536:
        head = bytes([0x80 | opcode, 126]) + n.to_bytes(2, "big")
    else:
        head = bytes([0x80 | opcode, 127]) + n.to_bytes(8, "big")
    return head + payload


def _connect(url):
    p = scripted()
    return OpenpiPolicy.connect(url, **settings(p))


@pytest.mark.parametrize(
    "head, after, error, match",
    [
        (
            OK_HEAD + b"".join(b"X-Pad-%d: %s\r\n" % (i, b"a" * 200) for i in range(100)) + b"\r\n",
            b"",
            ReplyTooLarge,
            "handshake",
        ),
        (OK_HEAD + b"\r\n", frame(b"\0" * (INFO_LIMIT + 10)), ReplyTooLarge, "bound"),
        (OK_HEAD + b"\r\n", frame(b"oops", 1), RemotePolicyError, "text"),
        (OK_HEAD + b"\r\n", frame(b"\xc1"), RemotePolicyError, "not openpi msgpack"),
        (b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", b"", ServerRefused, "handshake failed"),
        (OK_HEAD + b"Sec-WebSocket-Extensions: permessage-deflate\r\n\r\n", b"", ServerRefused, "handshake failed"),
    ],
)
def test_the_handshake_and_metadata_are_read_under_their_bounds(short_dir, head, after, error, match):
    raw = RawWs(short_dir, head, after)
    try:
        with pytest.raises(error, match=match):
            _connect(raw.url)
    finally:
        raw.close()


def test_a_frame_that_states_more_than_its_bound_is_refused_from_its_header(short_dir):
    """A 4 MB frame header with 16 bytes of payload behind it: refused at the header, nothing more is waited for."""
    big = bytes([0x82, 127]) + (4 * 1024 * 1024).to_bytes(8, "big") + b"\0" * 16
    raw = RawWs(short_dir, OK_HEAD + b"\r\n", big)
    try:
        with pytest.raises(ReplyTooLarge):
            _connect(raw.url)
    finally:
        raw.close()


# ---------------------------------------------------------------- settings and Ctrl-C


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"keys": {}}, "names no server key"),
        ({"keys": {**KEYS, "other": "x"}}, "not in the spec"),
        ({"keys": {"follower/joint_states": "rplat/call_id"}}, "rplat/ namespace"),
        ({"keys": {"follower/joint_states": " s"}}, "as text"),
        ({"horizon": 0}, "horizon"),
        ({"dt": 0.0}, "dt"),
        ({"dt": float("inf")}, "dt"),
        ({"timeout_s": -1}, "timeout_s"),
        ({"identity": "settings:xyz"}, "identity"),
        ({"server_version": ""}, "text"),
        ({"horizon": 3000}, "cap"),
    ],
)
def test_bad_settings_are_refused_by_name(kw, match):
    with pytest.raises(ValueError, match=match):
        OpenpiPolicy("unix:///tmp/x.sock", **{**settings(scripted()), **kw})


@pytest.mark.parametrize("url", ["", "http://h:1", "ws://h", "ws://h:1/path", "wss://h:1", "unix://rel/path", 3])
def test_a_url_that_is_not_ws_or_unix_is_refused(url):
    with pytest.raises(ValueError, match="url"):
        openpi.parse_url(url)


def test_nothing_listening_is_an_error_not_a_hang(short_dir):
    with pytest.raises(RemotePolicyError, match="cannot connect"):
        _connect(f"unix://{short_dir}/none.sock")


def test_ctrl_c_during_the_handshake_closes_the_socket(served, monkeypatch):
    opened, me = [], threading.get_ident()
    real = socket.socket

    class Tracked(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if threading.get_ident() == me:  # the client's, not the server's accepted ones
                opened.append(self)

    monkeypatch.setattr(openpi.socket, "socket", Tracked)

    def interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(openpi._Ws, "read_message", interrupt)
    with pytest.raises(KeyboardInterrupt):
        OpenpiPolicy.connect(served.url, **settings(served.policy))
    assert opened and all(s.fileno() == -1 for s in opened)


def test_the_hosted_client_is_closed_when_setup_is_interrupted(served, monkeypatch):
    from rplat.station.loop import checkpoint_for, scripted_policy

    p = scripted_policy("follower", 30)
    ck = checkpoint_for(p, "scripted", 5, task_id="task_0000000000000000", workspace_id="ws_0000000000000000")
    closed = []
    real_close = VendorPolicy.close
    monkeypatch.setattr(VendorPolicy, "close", lambda self: (closed.append(self), real_close(self)))
    monkeypatch.setattr(VendorPolicy, "reset", lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
    with FakeOpenpiServer(p, KEYS) as server:
        with pytest.raises(KeyboardInterrupt):
            OpenpiPolicy.host(p, checkpoint=ck, config={"url": server.url, "keys": KEYS}, rate_hz=30, allow_fakes=False)
    assert len(closed) == 1 and closed[0]._ws is None


def with_execution(ck, **update):
    from rplat.schema import Checkpoint

    d = ck.model_dump()
    d["execution"] = {**d["execution"], **update}
    return Checkpoint.model_validate(d)


def test_hosting_pins_the_checkpoint_and_records_where_it_ran(served):
    from rplat.station.loop import checkpoint_for, scripted_policy

    p = scripted_policy("follower", 30)
    ck = checkpoint_for(p, "scripted", 5, task_id="task_0000000000000000", workspace_id="ws_0000000000000000")
    other = scripted()  # other waypoints: another identity
    with FakeOpenpiServer(other, KEYS) as server:
        with pytest.raises(ServerRefused, match="identity"):
            OpenpiPolicy.host(p, checkpoint=ck, config={"url": server.url, "keys": KEYS}, rate_hz=30, allow_fakes=False)
        assert server.calls == 0
    with FakeOpenpiServer(p, KEYS) as server:
        hosted = OpenpiPolicy.host(
            p,
            checkpoint=ck,
            config={"url": server.url, "keys": KEYS, "server_version": "fake_openpi/1"},
            rate_hz=30,
            allow_fakes=False,
        )
        try:
            f = hosted.facts
            assert (f["adapter"], f["wire"], f["profile"], f["url"]) == ("openpi", "openpi", PROFILE, server.url)
            assert f["identity"] == server.identity and f["server_version"] == "fake_openpi/1"
        finally:
            hosted.close()
        with pytest.raises(ServerRefused, match="server version"):
            ck2 = with_execution(ck, server_version="v9")
            OpenpiPolicy.host(
                p,
                checkpoint=ck2,
                config={"url": server.url, "keys": KEYS, "server_version": "fake_openpi/1"},
                rate_hz=30,
                allow_fakes=False,
            )
        ck3 = with_execution(ck, key_map={"follower/joint_states": "observation/other"})
        with pytest.raises(ServerRefused, match="key_map"):
            OpenpiPolicy.host(
                p, checkpoint=ck3, config={"url": server.url, "keys": KEYS}, rate_hz=30, allow_fakes=False
            )


# ---------------------------------------------------------------- a scripted raw server (self-check findings)

IDENT = "settings:" + "ab" * 32


def _read_frame(conn) -> bytes:
    data = b""
    while len(data) < 2:
        data += conn.recv(65536)
    n, i = data[1] & 0x7F, 2
    if n >= 126:
        i = 4 if n == 126 else 10
        while len(data) < i:
            data += conn.recv(65536)
        n = int.from_bytes(data[2:i], "big")
    while len(data) < i + 4 + n:
        data += conn.recv(65536)
    mask = data[i : i + 4]
    return bytes(b ^ mask[j % 4] for j, b in enumerate(data[i + 4 : i + 4 + n]))


def _scripted_server(d, script):
    """A unix socket websocket server that runs ``script(conn)`` after the upgrade."""
    import base64
    import hashlib

    path = str(d / "s.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)

    def serve():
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
                conn.sendall(OK_HEAD.replace(b"{accept}", accept) + b"\r\n")
                script(conn)

    threading.Thread(target=serve, daemon=True).start()
    return srv, f"unix://{path}"


def _reply(call_id, ident, value, rows=10, cols=6):
    return frame(
        openpi.pack({"actions": np.full((rows, cols), value), "rplat/call_id": call_id, "rplat/identity": ident})
    )


def test_a_reply_sent_ahead_for_the_next_call_is_never_taken_as_its_answer(short_dir):
    """The server answers call 1, then, before call 2 is sent, a frame carrying the id call 2 would get if ids
    counted up. Call 2 must not return it."""
    import time

    def script(conn):
        conn.sendall(frame(openpi.pack({"rplat/identity": IDENT})))
        cid = openpi.unpack(_read_frame(conn), max_len=64, what="r")["rplat/call_id"]
        head, _, tail = cid.rpartition("-")
        guess = f"{head}-{int(tail) + 1}" if tail.isdigit() else f"{head}-2"
        conn.sendall(_reply(cid, IDENT, 0.0))
        time.sleep(0.1)
        conn.sendall(_reply(guess, IDENT, 0.77))
        time.sleep(0.5)

    srv, url = _scripted_server(short_dir, script)
    c = _connect(url)
    try:
        assert c.infer(state()).data[0] == 0.0
        import time as _t

        _t.sleep(0.2)
        with pytest.raises(WrongReply):
            c.infer(state(0.2))
    finally:
        c.close()
        srv.close()


def test_call_ids_cannot_be_predicted_from_earlier_ones(served, client):
    import rplat.adapters.policy._vendor as vendor

    ids = []
    real = OpenpiPolicy._call
    try:
        OpenpiPolicy._call = lambda self, inp, call_id, deadline: (
            ids.append(call_id),
            real(self, inp, call_id, deadline),
        )[1]
        for _ in range(3):
            client.infer(state())
    finally:
        OpenpiPolicy._call = real
    tails = [i.rpartition("-")[2] for i in ids]
    assert len(set(ids)) == 3 and not all(t.isdigit() for t in tails), ids
    assert all(len(i) <= vendor.MAX_CALL_ID for i in ids)


@pytest.mark.parametrize("ident", [IDENT + "\n", " " + IDENT, IDENT.upper()])
def test_an_identity_with_anything_around_it_is_refused(short_dir, ident):
    def script(conn):
        conn.sendall(frame(openpi.pack({"rplat/identity": ident})))
        import time

        time.sleep(0.3)

    srv, url = _scripted_server(short_dir, script)
    try:
        with pytest.raises(ServerRefused, match="rplat/identity"):
            _connect(url)
    finally:
        srv.close()
    with pytest.raises(ValueError, match="identity"):
        OpenpiPolicy("unix:///tmp/x.sock", **{**settings(scripted()), "identity": ident})


def test_b01s_identity_and_sha_checks_take_no_trailing_newline():
    from rplat.adapters.policy import http

    assert not http._IDENTITY.match(IDENT + "\n") and not http._SHA.match("ab" * 32 + "\n")
    with pytest.raises(ValueError, match="identity"):
        http.HttpPolicy(url="http://127.0.0.1:1", identity=IDENT + "\n")


@pytest.mark.parametrize("version", [" ", "\n", "v1\n", " v1", "v\x001"])
def test_a_blank_or_padded_server_version_is_refused(short_dir, version):
    def script(conn):
        conn.sendall(frame(openpi.pack({"rplat/identity": IDENT, "rplat/server_version": version})))
        import time

        time.sleep(0.3)

    srv, url = _scripted_server(short_dir, script)
    try:
        with pytest.raises(ServerRefused, match="server_version"):
            _connect(url)
    finally:
        srv.close()
    with pytest.raises(ValueError, match="server_version"):
        OpenpiPolicy("unix:///tmp/x.sock", **{**settings(scripted()), "server_version": version})


@pytest.mark.parametrize("instruction", [float("nan"), None, b"go", 3])
def test_an_instruction_that_is_not_text_is_refused_before_anything_is_sent(instruction):
    p = slots.create("policy", "fake_futures")
    keys = {"follower/joint_states": "s", "cam_top": "i", "instruction": "prompt"}
    with FakeOpenpiServer(p, keys) as server:
        c = OpenpiPolicy.connect(
            server.url,
            observation_spec=p.observation_spec(),
            action_spec=p.action_spec(),
            horizon=4,
            dt=0.05,
            keys=keys,
        )
        try:
            obs = {"follower/joint_states": np.zeros((2, 6), np.float32), "cam_top": np.zeros((48, 64, 3), np.uint8)}
            with pytest.raises(ValueError, match="instruction"):
                c.infer(PolicyInput(observations=obs, instruction=instruction))
            assert server.calls == 0
        finally:
            c.close()
