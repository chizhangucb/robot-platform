"""openpi client: the station's policy on an openpi policy server (Physical Intelligence: pi0, pi0-FAST, pi0.5), over
openpi's own wire, no openpi package.

Wire (F04, ``docs/research/02-openpi-gr00t-serving.md``, openpi @ 215abfb): a websocket, binary frames, msgpack
with openpi's ndarray extension (``{b"__ndarray__": True, b"data", b"dtype", b"shape"}``, bytes keys). On connect
the server sends one metadata frame (a map); then each request frame (the observation map) gets one reply frame (a
map whose ``actions`` is ``(action horizon, action dim)``, plus ``server_timing`` and sometimes ``state``). A text
frame is the server's traceback, after which it closes. No reset message, no call id, no identity.

rplat profile 1 on top (``_vendor.py``, ``docs/NEEDS.md``): the metadata states ``rplat/identity`` (and may state
``rplat/server_version``); each request carries ``rplat/call_id`` beside the observations; each reply echoes it and
states ``rplat/identity``. Reset is a new connection: openpi runs a fresh handler per connection, and the profile
asks a server to keep no policy state across connections. The new connection's metadata is checked like any.

Request. ``keys`` names the openpi key of every observation part: an array part is sent as its array (the dtype it
has, from B01's ``DTYPES``), a language part as the instruction text (openpi's ``prompt``).

Bounded reads. The transport is websockets' sans-I/O protocol driven on a socket this client owns, with no reader
thread: each read is one ``recv`` of at most the bytes its budget has left plus one (which refuses), with the time
left before the call's deadline, so a reply that trickles in is cut off at the deadline. Budgets, fixed before each
read: the HTTP upgrade reply ``http.HEAD_LIMIT``, the metadata frame ``http.INFO_LIMIT``, an action reply
``reply_limit`` (the expected actions as float64 plus ``REPLY_EXTRA``), each plus ``FRAMING``. The frame parser also
refuses a frame whose header states more than the largest budget before reading its payload. msgpack is decoded with
caps on every length (``max_*_len``), no ext types, and only openpi's array maps decoded, through dtypes from
``_vendor.wire_dtypes`` and exact byte counts.

URL: ``ws://host:port`` (TCP) or ``unix:///absolute/path`` (a websocket over a unix socket; the test suite blocks
TCP).
"""
from __future__ import annotations

import contextlib
import hashlib
import socket
from collections import deque
from typing import Any
from urllib.parse import urlsplit

from rplat.adapters.policy._vendor import (
    CALL_ID_KEY,
    IDENTITY_KEY,
    VERSION_KEY,
    VendorPolicy,
    array_from,
    left_s,
    wire_dtypes,
)
from rplat.adapters.policy.http import (
    HEAD_LIMIT,
    INFO_LIMIT,
    MAX_REPLY_BYTES,
    RemotePolicyError,
    RemoteTimeout,
    ReplyTooLarge,
    ServerRefused,
    WrongReply,
)
from rplat.slots import PolicyInput, register

REPLY_EXTRA = 4096  # an action reply around its numbers: call id, identity, server_timing, a small state, headers
VALUE_BYTES = 8  # one action value, at most float64
FRAMING = 1024  # frame headers and the server's pings, on top of a message's budget
RECV_CHUNK = 64 * 1024
METADATA_MAX_LEN = 1024  # entries of any one map or list in the metadata frame
REPLY_MAX_LEN = 64  # entries of any one map or list in an action reply


def reply_limit(horizon: int, width: int) -> int:
    """The byte limit of an action reply: ``horizon`` x ``width`` float64 values and ``REPLY_EXTRA``."""
    return REPLY_EXTRA + horizon * width * VALUE_BYTES


def parse_url(url: Any) -> tuple[str, Any]:
    """``("tcp", (host, port))`` or ``("unix", path)``. Anything else is refused by name."""
    if not isinstance(url, str) or not url:
        raise ValueError(f"url must be ws://host:port or unix:///path, got {url!r}")
    u = urlsplit(url)
    if u.scheme == "ws":
        if not u.hostname or u.port is None or u.path not in ("", "/") or u.query or u.username:
            raise ValueError(f"url {url!r}: give ws://host:port, nothing more")
        return "tcp", (u.hostname, u.port)
    if u.scheme == "unix":
        if u.netloc or not u.path.startswith("/"):
            raise ValueError(f"url {url!r}: give unix:///absolute/path/to/socket")
        return "unix", u.path
    raise ValueError(f"url {url!r}: the scheme must be ws or unix (wss is not supported: tunnel it)")


# ---------------------------------------------------------------- openpi msgpack


def pack_array(a: Any) -> dict[bytes, Any]:
    """An array as openpi's ndarray map. A dtype outside ``wire_dtypes`` is refused, never cast."""
    import numpy as np

    arr = np.ascontiguousarray(a)
    if arr.dtype.str not in wire_dtypes():
        raise ValueError(f"an observation of dtype {arr.dtype.str} cannot be sent; allowed: {sorted(wire_dtypes())}")
    return {b"__ndarray__": True, b"data": arr.tobytes(), b"dtype": arr.dtype.str, b"shape": list(arr.shape)}


def pack(obj: Any) -> bytes:
    import msgpack
    import numpy as np

    def default(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return pack_array(o)
        raise TypeError(f"{type(o).__name__} cannot be sent")

    return msgpack.packb(obj, default=default, use_bin_type=True)


def _hook(d: dict) -> Any:
    if b"__ndarray__" in d:
        if set(d) != {b"__ndarray__", b"data", b"dtype", b"shape"} or d[b"__ndarray__"] is not True:
            raise ValueError("a malformed ndarray map")
        return array_from(d[b"data"], d[b"dtype"], d[b"shape"], "an array")
    if b"__npgeneric__" in d:
        if set(d) != {b"__npgeneric__", b"data", b"dtype"} or d[b"__npgeneric__"] is not True:
            raise ValueError("a malformed numpy scalar map")
        if d[b"dtype"] not in wire_dtypes() or isinstance(d[b"data"], (bytes, str, list, dict)):
            raise ValueError(f"a numpy scalar of dtype {str(d[b'dtype'])[:40]!r}")
        return d[b"data"]
    return d


def unpack(data: bytes, *, max_len: int, what: str) -> Any:
    """``data`` decoded as openpi msgpack, every length capped, no ext types. Malformed is a ``ValueError``."""
    import msgpack

    try:
        return msgpack.unpackb(data, raw=False, strict_map_key=False, object_hook=_hook, use_list=True,
                               max_str_len=len(data), max_bin_len=len(data), max_array_len=max_len,
                               max_map_len=max_len, max_ext_len=0)
    except Exception as e:  # noqa: BLE001 - msgpack raises several kinds; every one means not a valid frame
        raise ValueError(f"{what} is not openpi msgpack: {type(e).__name__}: {' '.join(str(e).split())[:200]}") \
            from None


# ---------------------------------------------------------------- the websocket


class _Ws:
    """One websocket connection: websockets' sans-I/O client protocol on a socket this object owns. Every read is
    bounded by bytes and by the deadline it is given; nothing is read between calls."""

    def __init__(self, target: tuple[str, Any], deadline: float, max_size: int, where: str, timeout_s: float):
        from websockets.client import ClientProtocol
        from websockets.protocol import State
        from websockets.uri import parse_uri

        self.where, self.timeout_s = where, timeout_s
        self.sock: socket.socket | None = None
        self.events: deque[Any] = deque()
        kind, addr = target
        try:
            left = left_s(deadline, where, "connect", timeout_s)
            try:
                if kind == "unix":
                    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self.sock.settimeout(left)
                    self.sock.connect(addr)
                    uri = "ws://localhost/"
                else:
                    host, port = addr
                    self.sock = socket.create_connection((host, port), timeout=left)
                    self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    uri = f"ws://{'[' + host + ']' if ':' in host else host}:{port}/"
            except TimeoutError as e:
                raise RemoteTimeout(f"{where}: no connection within {timeout_s:g} s") from e
            except OSError as e:
                raise RemotePolicyError(f"{where}: cannot connect: {type(e).__name__}: {e}") from e
            self.proto = ClientProtocol(parse_uri(uri), max_size=max_size)
            self.proto.send_request(self.proto.connect())
            self._flush(deadline)
            fed = 0
            while self.proto.state is State.CONNECTING:
                if self.proto.handshake_exc is not None:
                    break
                fed += self._feed(deadline, HEAD_LIMIT, HEAD_LIMIT - fed, "the websocket handshake")
            if self.proto.handshake_exc is not None:
                e = self.proto.handshake_exc
                raise ServerRefused(f"{where}: the websocket handshake failed: {type(e).__name__}: "
                                    f"{' '.join(str(e).split())[:200]}")
        except BaseException:
            self.close()
            raise

    def _flush(self, deadline: float) -> None:
        for data in self.proto.data_to_send():
            if not data:  # the protocol's end of stream: the connection is being dropped anyway
                continue
            self.sock.settimeout(left_s(deadline, self.where, "a send", self.timeout_s))
            try:
                self.sock.sendall(data)
            except TimeoutError as e:
                raise RemoteTimeout(f"{self.where}: a send did not finish within {self.timeout_s:g} s") from e
            except OSError as e:
                raise RemotePolicyError(f"{self.where}: send failed: {type(e).__name__}: {e}") from e

    def _feed(self, deadline: float, bound: int, budget_left: int, what: str) -> int:
        """One ``recv`` of at most ``budget_left`` + 1 bytes, fed to the protocol. More than ``budget_left`` is a
        ``ReplyTooLarge``: the extra byte is never parsed."""
        from websockets.frames import Frame

        if budget_left < 0:
            raise ReplyTooLarge(f"{self.where}: {what} is larger than its bound ({bound} bytes): refused unread")
        self.sock.settimeout(left_s(deadline, self.where, what, self.timeout_s))
        try:
            data = self.sock.recv(min(RECV_CHUNK, budget_left + 1))
        except TimeoutError as e:
            raise RemoteTimeout(f"{self.where}: {what} did not finish within {self.timeout_s:g} s") from e
        except OSError as e:
            raise RemotePolicyError(f"{self.where}: {what} failed: {type(e).__name__}: {e}") from e
        if not data:
            raise RemotePolicyError(f"{self.where}: it closed the connection during {what}")
        if len(data) > budget_left:
            raise ReplyTooLarge(f"{self.where}: {what} is larger than its bound ({bound} bytes): refused unread")
        self.proto.receive_data(data)
        self.events.extend(e for e in self.proto.events_received() if isinstance(e, Frame))
        self._flush(deadline)
        return len(data)

    def send(self, data: bytes, deadline: float) -> None:
        self.proto.send_binary(data)
        self._flush(deadline)

    def _take(self, what: str) -> tuple[str, bytes] | None:
        from websockets.frames import Opcode

        while self.events:
            f = self.events.popleft()
            if f.opcode in (Opcode.PING, Opcode.PONG):
                continue  # the protocol answered a ping already
            if f.opcode is Opcode.CLOSE:
                rcvd = self.proto.close_rcvd
                raise RemotePolicyError(f"{self.where}: it closed the connection during {what}"
                                        + (f" ({rcvd.code} {rcvd.reason[:200]})" if rcvd is not None else ""))
            if f.opcode in (Opcode.TEXT, Opcode.BINARY) and f.fin:
                if any(e.opcode in (Opcode.TEXT, Opcode.BINARY, Opcode.CONT) for e in self.events):
                    raise WrongReply(f"{self.where}: it sent more than one message for {what}")
                return ("text" if f.opcode is Opcode.TEXT else "binary"), bytes(f.data)
            raise RemotePolicyError(f"{self.where}: {what} came in fragments (openpi sends one frame per message)")
        return None

    def read_message(self, deadline: float, bound: int, what: str) -> tuple[str, bytes]:
        """The next message (``("binary" | "text", payload)``) within ``bound`` bytes (plus ``FRAMING``) and the
        deadline."""
        from websockets.exceptions import PayloadTooBig
        from websockets.protocol import State

        fed = 0
        while True:
            got = self._take(what)
            if got is not None:
                return got
            exc = self.proto.parser_exc
            if isinstance(exc, PayloadTooBig):
                raise ReplyTooLarge(f"{self.where}: {what} states a frame over its bound: refused unread")
            if exc is not None:
                raise RemotePolicyError(f"{self.where}: {what} is not a valid frame: {type(exc).__name__}: "
                                        f"{' '.join(str(exc).split())[:200]}")
            if self.proto.state is not State.OPEN:
                raise RemotePolicyError(f"{self.where}: the connection is {self.proto.state.name.lower()} during {what}")
            fed += self._feed(deadline, bound, bound + FRAMING - fed, what)

    def close(self) -> None:
        if self.sock is not None:
            with contextlib.suppress(OSError):
                self.sock.close()
            self.sock = None


# ---------------------------------------------------------------- the client


@register("policy", "openpi")
class OpenpiPolicy(VendorPolicy):
    """A policy on an openpi server (websocket, msgpack) that speaks rplat profile 1. Needs the server."""

    CAPABILITIES = frozenset({"chunks", "remote"})
    REQUIRES = ("service:an openpi policy server speaking rplat profile 1 (docs/NEEDS.md)",)
    BLOCKS = "running a station's policy on an openpi server (pi0, pi0-FAST, pi0.5)"
    WIRE = "openpi"

    def __init__(self, url: str = "", **settings: Any):
        super().__init__(url, **settings)
        self._limit = reply_limit(self._horizon, len(self._names))
        if self._limit > MAX_REPLY_BYTES:
            raise ValueError(f"chunks of {self._horizon} rows of {len(self._names)} need replies of {self._limit} "
                             f"bytes, over the cap of {MAX_REPLY_BYTES}")
        self._ws: _Ws | None = None

    @classmethod
    def _parse_url(cls, url: Any) -> Any:
        return parse_url(url)

    @property
    def reply_limit(self) -> int:
        return self._limit

    def _open(self, deadline: float) -> dict[str, Any]:
        self._ws = _Ws(self.target, deadline, max(INFO_LIMIT, self._limit), self._where(), self.timeout_s)
        kind, data = self._ws.read_message(deadline, INFO_LIMIT, "the metadata frame")
        if kind != "binary":
            raise RemotePolicyError(f"{self._where()}: its first frame is text, not metadata: {data[:300]!r}")
        try:
            md = unpack(data, max_len=METADATA_MAX_LEN, what="the metadata frame")
        except ValueError as e:
            raise RemotePolicyError(f"{self._where()}: {e}") from None
        if not isinstance(md, dict):
            raise RemotePolicyError(f"{self._where()}: the metadata frame is {type(md).__name__}, not a map")
        return {"identity": md.get(IDENTITY_KEY), "server_version": md.get(VERSION_KEY),
                "handshake_sha256": hashlib.sha256(data).hexdigest()}

    def _call(self, inp: PolicyInput, call_id: str, deadline: float) -> tuple[Any, Any, Any]:
        import numpy as np

        obs: dict[str, Any] = {}
        for p in self._obs:
            obs[self.keys[p.key]] = inp.instruction if p.kind == "language" else np.asarray(inp.observations[p.key])
        obs[CALL_ID_KEY] = call_id
        self._ws.send(pack(obs), deadline)
        kind, data = self._ws.read_message(deadline, self._limit, "the reply")
        if kind == "text":
            raise RemotePolicyError(f"{self._where()}: the server failed: "
                                    f"{data.decode('utf-8', 'replace')[-500:]}")
        try:
            reply = unpack(data, max_len=REPLY_MAX_LEN, what="the reply")
        except ValueError as e:
            raise RemotePolicyError(f"{self._where()}: {e}") from None
        if not isinstance(reply, dict):
            raise RemotePolicyError(f"{self._where()}: the reply is {type(reply).__name__}, not a map")
        return reply.get(CALL_ID_KEY), reply.get(IDENTITY_KEY), reply.get("actions")

    def _reset_remote(self, deadline: float) -> None:
        """openpi has no reset message: drop the connection and open a new one (a fresh handler on the server),
        whose metadata must be what the session loaded. Done when that handshake passes."""
        self._drop_session()
        self._ensure(deadline)

    def _drop(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            ws.close()
