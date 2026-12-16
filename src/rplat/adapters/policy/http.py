"""A generic remote policy: the station's client for a policy server that speaks rplat's policy protocol over HTTP.

The model runs somewhere else (a GPU box, another process); the station sends each ``PolicyInput`` and gets an
``ActionChunk`` back. Everything after that (the chunk executor, System 0, recording) is the same as for a policy in
this process. A fake server that serves any ``Policy`` object lives in ``fake_remote.py``.

Protocol ``rplat-policy-http/2`` (JSON bodies, HTTP/1.1 keep-alive, one connection per client):

- ``GET /v1/info``: ``{"protocol", "server_version", "adapter", "capabilities", "observation_spec", "action_spec",
  "horizon", "artifact_sha256", "identity"}``. Specs are the ``rplat.schema`` models as JSON; capabilities are the
  served policy's, from ``chunks``, ``language``, ``history`` and ``predicted_futures``. ``identity`` (never null)
  names what is served: ``artifact:<sha256 of the artifact bytes>``, or for a policy with no artifact file
  ``settings:<sha256 of its adapter, capabilities, specs, horizon and own settings>`` (``served_identity``).
- ``POST /v1/reset``: clears the served policy's state (every episode start and handback).
- ``POST /v1/infer``: ``{"call_id", "instruction", "time_ns", "observations": {key: {"dtype", "shape", "data":
  base64}}}`` -> ``{"call_id", "identity", "chunk"}``: the request's call id echoed, the identity of what produced
  the chunk, and the ``ActionChunk`` as JSON (predicted frames base64). An input the policy refuses is ``422`` with
  ``{"error": ...}``; the client raises ``ValueError`` for it, as an in-process policy does.

Version 2 (B01 review round 1) adds ``horizon`` and ``identity`` to info, ``call_id`` to the infer request, and the
reply envelope; a version 1 server is refused by its protocol.

Fail closed. ``load`` reads ``/v1/info`` and refuses a server that speaks another protocol, reports another server
version, artifact, identity or horizon than the one pinned, or serves capabilities other than the client's class
states. A reply that is late (``timeout_s``), malformed, or a chunk whose names are not the action spec's raises
``RemotePolicyError``; nothing is guessed or retried into a different answer.

Bounded replies. Every reply is read under a byte budget fixed before the read: status line and headers
``HEAD_LIMIT``, then a body limit per call (info ``INFO_LIMIT``, reset ``RESET_LIMIT``, any non-200 body
``ERROR_LIMIT``, infer the expected chunk: ``reply_limit`` of the action spec's names and the stated horizon). A
stated length over the limit is refused unread, a body without one is cut one byte past it (``ReplyTooLarge``); no
byte past a budget is parsed. ``MAX_REPLY_BYTES`` caps the infer limit, and no step of an infer reply's decode
does work that grows with what the reply holds, only with its size (``decode_infer_reply``, CHI-1121), so the worst
reply under the cap holds the interpreter for a millisecond or two, never long enough to delay a stop.

Every reply is the session's. The identity read at load (or pinned by the caller) is the only one accepted: an infer
reply that echoes another call's id or states another identity raises ``WrongReply`` (a ``RemotePolicyError``, so
the station holds as for any remote error). Every new connection (after a drop, a timeout, or a server's
``Connection: close``) re-reads ``/v1/info`` and re-runs the load checks before its next call, inside the same
``timeout_s``; info that differs from what was loaded refuses the call before it is sent. A server that closes the
connection right after ``/v1/info`` is refused: that check could not cover the next call.

Capabilities. ``Adapter.has`` reads the class, so one client class cannot honestly speak for every server: the
registered ``http`` class states ``chunks`` and ``remote`` only, and refuses a server that serves more. ``connect``
reads the server first and returns a client whose class states exactly the server's capabilities plus ``remote``,
so a remote policy with language, history or predicted futures runs those through the same conformance sections and
the station records its futures like any other's.

Running a station's policy remotely (``host``, B01). A station config's ``policy: {adapter: http, ...}`` puts the
station's policy behind a server: ``url`` names a running server, or ``serve: fake_remote`` starts the fake server in
this process with the station's own verified policy (sim and tests only, needs ``allow_fakes``). Either way the
client must report the checkpoint's action spec, observation spec, horizon, artifact sha256 and identity (the
station's own verified policy's), and its measured round trip must fit in half the control period (the same budget as ``rplat.improve.latency``), or the run is refused.

Transport: ``http://host:port`` (TCP) or ``unix:///absolute/path`` (HTTP over a unix socket; the test suite blocks
TCP). Standard library only.
"""
from __future__ import annotations

import base64
import contextlib
import functools
import hashlib
import http.client
import json
import math
import re
import secrets
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from rplat.slots import Policy, PolicyInput, check_input, register

PROTOCOL = "rplat-policy-http/2"
#: capabilities a server may serve; ``remote`` is the client's own, ``save`` never crosses the wire
SERVED_CAPABILITIES = frozenset({"chunks", "language", "history", "predicted_futures"})
#: dtypes an observation may carry over the wire (anything else is refused, never cast)
DTYPES = frozenset({"uint8", "uint16", "int32", "int64", "float32", "float64", "bool"})
DEFAULT_TIMEOUT_S = 1.0
PROBE_CALLS = 200  # round trips timed before a station runs a remote policy
PROBE_WARMUP = 20
BUDGET_FRACTION = 0.5  # the round trip's p99 must fit in half the control period (as rplat.improve.latency)
HOST_KEYS = frozenset({"url", "serve", "timeout_s", "server_version"})

# Reply budgets, in bytes, fixed before each read (see "Bounded replies" in the module doc).
HEAD_LIMIT = 16 * 1024  # status line and headers of any reply
INFO_LIMIT = 64 * 1024  # GET /v1/info
RESET_LIMIT = 1024  # POST /v1/reset: {"ok": true}
ERROR_LIMIT = 4 * 1024  # the body of any reply that is not 200 (errors, a refused input)
ENVELOPE_BYTES = 1024  # an infer reply around its numbers: call id, identity, keys, horizon, dt
NUMBER_BYTES = 26  # one JSON number with its separator: "-1.2345678901234567e-308, "
FUTURES_LIMIT = 64 * 1024  # predicted states and frames, only when the server serves predicted_futures
CHUNK_FRAMING = 1024  # chunk size lines and trailers of a chunked body, on top of its limit
MAX_REPLY_BYTES = 128 * 1024  # no infer limit is larger: a server whose chunks could not fit is refused at load
MAX_CALL_ID = 64
_SHA = re.compile(r"^[0-9a-f]{64}\Z")  # \Z: "$" also matches before a final newline
_IDENTITY = re.compile(r"^(artifact|settings):[0-9a-f]{64}\Z")
# The keys an infer reply may hold, at each level (``rplat.schema`` ActionChunk, PredictedStates, PredictedFrame).
_REPLY_KEYS = frozenset({"call_id", "identity", "chunk"})
_ROWS_KEYS = frozenset({"names", "horizon", "dt", "data"})
_CHUNK_KEYS = _ROWS_KEYS | {"predicted_states", "predicted_frames"}
_FRAME_KEYS = frozenset({"role", "offset", "dt", "format", "data"})
_FRAME_NEEDS = _FRAME_KEYS - {"dt"}
_NUMBER = frozenset({int, float})  # a JSON number as parsed; never bool or text
MAX_LISTED_ERRORS = 5  # a schema error lists its first few problems; past that, only their count
# On a reconnect, specs of more than this many times the loaded specs' JSON values (plus the slack) are refused
# before the schema reads them; the same specs written another way stay well inside it.
SPEC_GROWTH, SPEC_SLACK = 4, 64


class RemotePolicyError(RuntimeError):
    """The server could not be reached, was late, or replied with something that is not a valid answer."""


class RemoteTimeout(RemotePolicyError, TimeoutError):
    """No complete reply within ``timeout_s``."""


class ReplyTooLarge(RemotePolicyError):
    """A reply (its head or its body) is larger than its budget: refused without reading or parsing the rest."""


class WrongReply(RemotePolicyError):
    """A reply that is not this call's answer from what the session loaded: another call's id, another identity,
    or a reconnected server whose info differs."""


class ServerRefused(ValueError):
    """The server is not the one this client may use: protocol, version, artifact, specs or capabilities differ."""


def validation_line(e: Any, limit: int = 300) -> str:
    """A pydantic ``ValidationError`` as one short line that never shows the input. ``str(e)`` renders every error
    with a repr of its input: for an infer reply near the cap that is the whole chunk, built in one C call that holds
    the interpreter lock a stop waits on (1.2 ms of a 3 ms parse on the builder's Mac, 50 ms for a reply of 43,000
    bad values), then cut to a few hundred characters (CHI-1121). Listing the errors costs per error, so only a few
    are listed, and only when there are few."""
    n = e.error_count()
    if n > MAX_LISTED_ERRORS:
        return f"{n} validation errors for {e.title}"[:limit]
    parts = [f"{'.'.join(str(x) for x in err['loc']) or e.title}: {err['msg']}"
             for err in e.errors(include_url=False, include_input=False, include_context=False)]
    return f"{n} validation error{'s' if n > 1 else ''} for {e.title}: {'; '.join(parts)}"[:limit]


def _error_line(e: Exception) -> str:
    """``validation_line`` for a ``ValidationError``, else the error's own text, cut short."""
    if hasattr(e, "error_count"):
        return validation_line(e)
    return " ".join(str(e).split())[:300]


def _shape(x: Any) -> str:
    """What a server sent, for a message: its JSON type and size, never its value. A repr of a server's values costs
    time under the GIL that grows with the value, not only with the reply's size (a short list of 4,299 digit
    numbers took 5 ms), and would echo whatever the server chose to send (CHI-1121 round 1)."""
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "a bool"
    if isinstance(x, int):
        return f"a whole number of {x.bit_length()} bits"
    if isinstance(x, float):
        return "a number"
    if isinstance(x, str):
        return f"text of {len(x)} characters"
    if isinstance(x, list):
        return f"a list of {len(x)} items"
    if isinstance(x, dict):
        return f"an object of {len(x)} keys"
    return f"a {type(x).__name__}"


def _text(x: Any, n: int) -> str:
    """A field a server states as text (a version, a sha, an identity), cut to ``n`` characters for a message; any
    other value only by ``_shape``."""
    return repr(x[:n]) if isinstance(x, str) else _shape(x)


def _nodes(x: Any, stop: int) -> int:
    """How many JSON values ``x`` holds, counted in Python (which hands the GIL over) and no further than past
    ``stop``."""
    n, todo = 0, [x]
    while todo and n <= stop:
        v = todo.pop()
        n += 1
        if isinstance(v, dict):
            todo.extend(v.values())
        elif isinstance(v, (list, tuple)):
            todo.extend(v)
    return n


def _check_numbers(values: Any, n: int, what: str) -> None:
    """``values`` is a list of exactly ``n`` JSON numbers. The length first: a reply of any length costs no more
    than one of the right length."""
    if not isinstance(values, list) or len(values) != n:
        got = f"{len(values)} values" if isinstance(values, list) else _shape(values)
        raise RemotePolicyError(f"{what} holds {got}, its rows and names need {n}")
    if not all(type(x) in _NUMBER for x in values):
        raise RemotePolicyError(f"{what} holds a value that is not a number")


# ---------------------------------------------------------------- wire format (shared with fake_remote)


def encode_array(a: Any) -> dict[str, Any]:
    import numpy as np

    arr = np.ascontiguousarray(a)
    if arr.dtype.name not in DTYPES:
        raise ValueError(f"an observation of dtype {arr.dtype.name} cannot be sent; allowed: {sorted(DTYPES)}")
    return {"dtype": arr.dtype.name, "shape": list(arr.shape), "data": base64.b64encode(arr.tobytes()).decode()}


def decode_array(d: Any, key: str) -> Any:
    import numpy as np

    if not isinstance(d, Mapping) or set(d) != {"dtype", "shape", "data"}:
        raise ValueError(f"observation {key!r} must be {{dtype, shape, data}}")
    dtype, shape, data = d["dtype"], d["shape"], d["data"]
    if dtype not in DTYPES:
        raise ValueError(f"observation {key!r} has dtype {dtype!r}; allowed: {sorted(DTYPES)}")
    if not isinstance(shape, list) or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in shape):
        raise ValueError(f"observation {key!r} has shape {shape!r}, not a list of whole numbers >= 0")
    if not isinstance(data, str):
        raise ValueError(f"observation {key!r} data must be base64 text")
    raw = base64.b64decode(data.encode(), validate=True)
    want = math.prod(shape) * np.dtype(dtype).itemsize
    if len(raw) != want:
        raise ValueError(f"observation {key!r} has {len(raw)} bytes, {dtype} {shape} needs {want}")
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def _check_call_id(call_id: Any) -> str:
    if not isinstance(call_id, str) or not 0 < len(call_id) <= MAX_CALL_ID:
        raise ValueError(f"call_id must be text of 1 to {MAX_CALL_ID} characters, got {str(call_id)[:80]!r}")
    return call_id


def encode_input(inp: PolicyInput, call_id: str) -> bytes:
    body = {"call_id": _check_call_id(call_id), "instruction": inp.instruction, "time_ns": int(inp.time_ns),
            "observations": {str(k): encode_array(v) for k, v in inp.observations.items()}}
    return json.dumps(body, separators=(",", ":")).encode()


def decode_request(raw: bytes) -> tuple[str, PolicyInput]:
    """A server's view of an infer request: ``(call_id, input)``. Anything malformed is a ``ValueError``."""
    d = json.loads(raw)
    if not isinstance(d, dict) or set(d) != {"call_id", "instruction", "time_ns", "observations"}:
        raise ValueError("an infer request is {call_id, instruction, time_ns, observations}")
    call_id = _check_call_id(d["call_id"])
    if not isinstance(d["instruction"], str):
        raise ValueError("instruction must be text")
    t = d["time_ns"]
    if isinstance(t, bool) or not isinstance(t, int) or t < 0:
        raise ValueError(f"time_ns must be a whole number >= 0, got {t!r}")
    obs = d["observations"]
    if not isinstance(obs, dict):
        raise ValueError("observations must be a mapping of key -> array")
    return call_id, PolicyInput(observations={k: decode_array(v, k) for k, v in obs.items()},
                                instruction=d["instruction"], time_ns=t)


def encode_reply(chunk: Any, *, call_id: str, identity: str) -> bytes:
    """An infer reply: the request's call id, the identity of what produced ``chunk``, and the chunk."""
    return (b'{"call_id":' + json.dumps(_check_call_id(call_id)).encode() + b',"identity":'
            + json.dumps(identity).encode() + b',"chunk":' + chunk.model_dump_json().encode() + b"}")


def served_capabilities(policy: Any) -> list[str]:
    """What a server says it serves: the policy's own capabilities that can cross the wire."""
    return sorted(frozenset(type(policy).CAPABILITIES) & SERVED_CAPABILITIES)


def served_horizon(policy: Any) -> int:
    """The rows per chunk a policy states (its ``horizon``). A policy that states none cannot be served."""
    h = getattr(policy, "horizon", None)
    if isinstance(h, bool) or not isinstance(h, int) or h < 1:
        raise ValueError(f"a served policy states its horizon (rows per chunk) as a whole number >= 1, got {h!r}")
    return h


def served_identity(policy: Any, artifact_sha256: str | None) -> str:
    """What a server serves, never ``None``: ``artifact:<sha256>`` of the artifact bytes it loaded, or for a policy
    with no artifact file ``settings:<sha256>`` of its adapter, capabilities, specs, horizon and its own
    ``identity_settings()`` (a scripted policy's waypoints, speed and tolerance), so two configurations that drive
    the arm differently never share one."""
    if artifact_sha256 is not None:
        if not isinstance(artifact_sha256, str) or not _SHA.match(artifact_sha256):
            raise ValueError(f"artifact_sha256 must be a 64 hex sha256, got {str(artifact_sha256)[:80]!r}")
        return f"artifact:{artifact_sha256}"
    own = getattr(policy, "identity_settings", None)
    body = {"adapter": getattr(type(policy), "ADAPTER_NAME", "") or type(policy).__name__,
            "capabilities": served_capabilities(policy),
            "observation_spec": [p.model_dump(mode="json") for p in policy.observation_spec()],
            "action_spec": policy.action_spec().model_dump(mode="json"), "horizon": served_horizon(policy),
            "settings": own() if callable(own) else None}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return f"settings:{hashlib.sha256(raw).hexdigest()}"


def info_for(policy: Any, *, server_version: str, artifact_sha256: str | None) -> dict[str, Any]:
    return {"protocol": PROTOCOL, "server_version": server_version,
            "adapter": getattr(type(policy), "ADAPTER_NAME", "") or type(policy).__name__,
            "capabilities": served_capabilities(policy),
            "observation_spec": [p.model_dump(mode="json") for p in policy.observation_spec()],
            "action_spec": policy.action_spec().model_dump(mode="json"), "horizon": served_horizon(policy),
            "artifact_sha256": artifact_sha256, "identity": served_identity(policy, artifact_sha256)}


def reply_limit(names: Sequence[str], horizon: int, *, futures: bool) -> int:
    """The byte limit of an infer reply: the envelope, the names, horizon x len(names) numbers, and the futures
    allowance when the server serves predicted futures."""
    return (ENVELOPE_BYTES + len(json.dumps(list(names))) + horizon * len(names) * NUMBER_BYTES
            + (FUTURES_LIMIT if futures else 0))


# ---------------------------------------------------------------- transport


class _Overrun(Exception):
    """Internal: a read went past its budget."""


class _Budget:
    """The response's reader, letting at most ``left`` more bytes through. A read is cut one byte past the budget,
    and that byte raises: what lies beyond is never handed on, so never parsed."""

    def __init__(self, raw: Any, left: int):
        self._raw, self.left = raw, left

    def allow(self, n: int) -> None:
        self.left = n

    def _cap(self, n: int | None) -> int:
        return self.left + 1 if n is None or n < 0 else min(n, self.left + 1)

    def _took(self, k: int) -> None:
        self.left -= k
        if self.left < 0:
            raise _Overrun

    def read(self, n: int | None = -1) -> bytes:
        data = self._raw.read(self._cap(n))
        self._took(len(data))
        return data

    def read1(self, n: int = -1) -> bytes:
        data = self._raw.read1(self._cap(n))
        self._took(len(data))
        return data

    def readline(self, limit: int = -1) -> bytes:
        data = self._raw.readline(self._cap(limit))
        self._took(len(data))
        return data

    def readinto(self, b: Any) -> int:
        k = self._raw.readinto(memoryview(b)[:self._cap(len(b))])
        self._took(k)
        return k

    def close(self) -> None:
        self._raw.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


class _BoundedResponse(http.client.HTTPResponse):
    """A response whose status line and headers may take ``HEAD_LIMIT`` bytes; the body's budget is set once the
    status is known (``_Wire._exchange``)."""

    def __init__(self, sock: Any, *args: Any, **kwargs: Any):
        super().__init__(sock, *args, **kwargs)
        self.fp = _Budget(self.fp, HEAD_LIMIT)


class _UnixConnection(http.client.HTTPConnection):
    response_class = _BoundedResponse

    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        try:
            s.connect(self._path)
        except BaseException:
            s.close()
            raise
        self.sock = s


class _TCPConnection(http.client.HTTPConnection):
    response_class = _BoundedResponse

    def connect(self) -> None:
        super().connect()
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # a request is never held for a delayed ack


def parse_url(url: Any) -> tuple[str, Any]:
    """``("tcp", (host, port))`` or ``("unix", path)``. Anything else is refused by name."""
    if not isinstance(url, str) or not url:
        raise ValueError(f"url must be http://host:port or unix:///path, got {url!r}")
    u = urlsplit(url)
    if u.scheme == "http":
        if not u.hostname or u.port is None or u.path not in ("", "/") or u.query or u.username:
            raise ValueError(f"url {url!r}: give http://host:port, nothing more")
        return "tcp", (u.hostname, u.port)
    if u.scheme == "unix":
        if u.netloc or not u.path.startswith("/"):
            raise ValueError(f"url {url!r}: give unix:///absolute/path/to/socket")
        return "unix", u.path
    raise ValueError(f"url {url!r}: the scheme must be http or unix")


#: ``check_info(status, body, closes)``: checks a /v1/info reply read on a new connection, raising to refuse it
InfoCheck = Callable[[int, bytes, bool], None]


class _Wire:
    """One keep-alive connection, used by one request at a time. Any failure drops it; the next request reconnects,
    and every connection's first request is ``GET /v1/info``, passed to ``check_info`` before anything else is sent
    on it."""

    def __init__(self, url: str, timeout_s: float, check_info: InfoCheck):
        self.kind, self.where = parse_url(url)
        self.timeout_s = timeout_s
        self.check_info = check_info
        self._conn: http.client.HTTPConnection | None = None
        self._checked = False  # the current connection's /v1/info was read and passed check_info
        self._lock = threading.Lock()

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.kind == "unix":
                self._conn = _UnixConnection(self.where, self.timeout_s)
            else:
                self._conn = _TCPConnection(*self.where, timeout=self.timeout_s)
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._drop()

    def _drop(self) -> None:
        self._checked = False
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None

    def check_now(self) -> None:
        """Read ``/v1/info`` now (on the current connection, or a new one) and pass it to ``check_info``."""
        with self._lock:
            deadline = time.monotonic() + self.timeout_s
            self._checked = False
            self._ensure_checked(deadline)

    def request(self, method: str, path: str, body: bytes | None = None, *, limit: int) -> tuple[int, bytes]:
        """``(status, body)`` within ``timeout_s`` from the first byte sent to the last byte read, a new
        connection's info check included. A 200 reply's body may be ``limit`` bytes, any other ``ERROR_LIMIT``."""
        with self._lock:
            deadline = time.monotonic() + self.timeout_s
            self._ensure_checked(deadline)
            status, data, _ = self._exchange(method, path, body, limit, deadline)
            return status, data

    def _ensure_checked(self, deadline: float) -> None:
        if self._checked:
            return
        status, data, closes = self._exchange("GET", "/v1/info", None, INFO_LIMIT, deadline)
        try:
            self.check_info(status, data, closes)
        except BaseException:
            self._drop()
            raise
        if closes or self._conn is None:  # check_info refuses this; never mark a connection that is gone
            self._drop()
            raise RemotePolicyError(f"policy server {self.kind}:{self.where}: it closed the connection after "
                                    "/v1/info, so that check cannot cover the next call")
        self._checked = True

    def _exchange(self, method: str, path: str, body: bytes | None, limit: int,
                  deadline: float) -> tuple[int, bytes, bool]:
        """One request and its reply on the current connection, by ``deadline``. Each socket wait has the time left,
        and a watchdog shuts the socket at the deadline: a reply that trickles in, each byte within the timeout, is
        still cut off (never waited out). Every byte is read under its budget (``_BoundedResponse``)."""
        left = deadline - time.monotonic()
        where = f"policy server {self.kind}:{self.where}"
        if left <= 0:
            self._drop()
            raise RemoteTimeout(f"{where}: no time left for {path} within {self.timeout_s:g} s")
        expired = threading.Event()
        c = self._connection()
        c.timeout = left
        if c.sock is not None:
            c.sock.settimeout(left)

        def cut() -> None:
            expired.set()
            sock = getattr(c, "sock", None)
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

        watchdog = threading.Timer(left, cut)
        watchdog.daemon = True
        watchdog.start()
        bound, part = HEAD_LIMIT, "head"
        try:
            c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
            r = c.getresponse()
            bound, part = (limit if r.status == 200 else ERROR_LIMIT), "body"
            if r.length is not None and r.length > bound:
                raise _Overrun
            r.fp.allow(bound + (CHUNK_FRAMING if r.chunked else 0))
            data = r.read()
            if len(data) > bound:
                raise _Overrun
            status, closes = r.status, bool(r.will_close)
        except _Overrun:
            self._drop()
            raise ReplyTooLarge(f"{where}: the reply to {path} is larger than its bound ({part} over {bound} bytes): "
                                "refused unread") from None
        except (TimeoutError, socket.timeout) as e:
            self._drop()
            raise RemoteTimeout(f"{where}: no reply to {path} within {self.timeout_s:g} s") from e
        except (OSError, http.client.HTTPException) as e:
            self._drop()
            if expired.is_set():
                raise RemoteTimeout(f"{where}: the reply to {path} did not finish within {self.timeout_s:g} s") from e
            raise RemotePolicyError(f"{where}: {path} failed: {type(e).__name__}: {e}") from e
        finally:
            watchdog.cancel()
        if expired.is_set() or time.monotonic() > deadline:  # the socket may be shut: never reuse it
            self._drop()
            raise RemoteTimeout(f"{where}: the reply to {path} took longer than {self.timeout_s:g} s")
        if closes:
            self._drop()
        return status, data, closes


def _json(status: int, data: bytes, what: str) -> Any:
    try:
        return json.loads(data)
    except (ValueError, UnicodeError) as e:
        raise RemotePolicyError(f"{what}: the server replied {status} with a body that is not JSON") from e


@functools.cache
def _reply_model() -> type:
    from pydantic import BaseModel, ConfigDict

    from rplat.schema import ActionChunk

    class InferReply(BaseModel):
        model_config = ConfigDict(extra="forbid")
        call_id: str
        identity: str
        chunk: ActionChunk

    return InferReply


# ---------------------------------------------------------------- the client


@register("policy", "http")
class HttpPolicy(Policy):
    """A policy on a server that speaks rplat-policy-http/2 (a GPU box, another process). Needs the server."""

    CAPABILITIES = frozenset({"chunks", "remote"})
    REQUIRES = ("service:a policy server speaking rplat-policy-http/2",)
    BLOCKS = "running a station's policy on a policy server"

    def __init__(self, url: str = "", timeout_s: float = DEFAULT_TIMEOUT_S, server_version: str | None = None,
                 artifact_sha256: str | None = None, identity: str | None = None, horizon: int | None = None):
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not (
                math.isfinite(timeout_s) and timeout_s > 0):
            raise ValueError(f"timeout_s must be a finite number of seconds > 0, got {timeout_s!r}")
        if identity is not None and not (isinstance(identity, str) and _IDENTITY.match(identity)):
            raise ValueError(f"identity must be artifact:<sha256> or settings:<sha256>, got {identity!r}")
        if horizon is not None and (isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1):
            raise ValueError(f"horizon must be a whole number >= 1, got {horizon!r}")
        parse_url(url)
        self.url = url
        self.timeout_s = float(timeout_s)
        self.expect_version = server_version
        self.expect_artifact = artifact_sha256
        self.expect_identity = identity
        self.expect_horizon = horizon
        self._wire = _Wire(url, self.timeout_s, self._check_info)
        self._info: dict[str, Any] | None = None
        self._obs: tuple[Any, ...] = ()
        self._act: Any = None
        self._names: tuple[str, ...] = ()
        self._limit = 0
        self._nonce = secrets.token_hex(8)
        self._seq = 0
        self.calls = 0

    # ------------------------------------------------------------ what the server says

    @property
    def info(self) -> dict[str, Any]:
        if self._info is None:
            raise RuntimeError(f"policy:http {self.url}: not loaded (call load first)")
        return self._info

    @property
    def server_version(self) -> str:
        return self.info["server_version"]

    @property
    def artifact_sha256(self) -> str | None:
        """The artifact the server reports it serves (``None`` for a policy with none, such as a scripted one)."""
        return None if self._info is None else self._info["artifact_sha256"]

    @property
    def identity(self) -> str:
        """What the server serves (``served_identity``), as loaded: every reply must state exactly this."""
        return self.info["identity"]

    @property
    def horizon(self) -> int:
        return self.info["horizon"]

    @property
    def infer_reply_limit(self) -> int:
        """The most bytes an infer reply may take (``reply_limit`` of the loaded spec and horizon)."""
        self.info  # noqa: B018 - refuses before load
        return self._limit

    def observation_spec(self):
        self.info  # noqa: B018 - refuses before load
        return self._obs

    def action_spec(self):
        self.info  # noqa: B018
        return self._act

    def load(self, artifact_path: str | None) -> None:
        """Read the server's info and check it (protocol, pinned version, artifact, identity and horizon,
        capabilities, specs). The weights live on the server: an artifact path here is refused."""
        if artifact_path is not None:
            raise ValueError("a remote policy's weights live on its server; load takes no artifact here")
        self._wire.check_now()  # loaded once: a second load must find exactly what the first one did

    def _info_problems(self, info: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
        """What is wrong with ``info`` against this client's pins, and the checked facts."""
        from pydantic import ValidationError

        from rplat.schema import ActionSpec, ObservationPart

        problems: list[str] = []
        if info.get("protocol") != PROTOCOL:
            problems.append(f"it speaks {_text(info.get('protocol'), 80)}, this client {PROTOCOL!r}")
        version = info.get("server_version")
        if not isinstance(version, str) or not version:
            problems.append("it states no server_version")
        elif self.expect_version is not None and version != self.expect_version:
            problems.append(f"it is version {version!r}, {self.expect_version!r} is pinned")
        sha = info.get("artifact_sha256")
        if sha is not None and not (isinstance(sha, str) and _SHA.match(sha)):
            problems.append(f"its artifact_sha256 {_text(sha, 80)} is not a sha256")
        elif self.expect_artifact is not None and sha != self.expect_artifact:
            problems.append(f"it serves artifact {str(sha)[:12]}, {self.expect_artifact[:12]} is pinned")
        ident = info.get("identity")
        if not (isinstance(ident, str) and _IDENTITY.match(ident)):
            problems.append(f"its identity {_text(ident, 80)} is not artifact:<sha256> or settings:<sha256>")
        elif (sha is None) != ident.startswith("settings:") or (sha is not None and ident != f"artifact:{sha}"):
            problems.append(f"its identity {ident[:21]} does not match its artifact_sha256 {str(sha)[:12]}")
        elif self.expect_identity is not None and ident != self.expect_identity:
            problems.append(f"it serves identity {ident[:21]}, {self.expect_identity[:21]} is pinned")
        caps = info.get("capabilities")
        if not isinstance(caps, list) or not all(isinstance(c, str) and c in SERVED_CAPABILITIES for c in caps):
            problems.append(f"its capabilities ({_shape(caps)}) are not a list from {sorted(SERVED_CAPABILITIES)}")
            caps = []
        elif frozenset(caps) | {"remote"} != type(self).CAPABILITIES:
            problems.append(f"it serves capabilities {sorted(caps)}, this client states "
                            f"{sorted(type(self).CAPABILITIES - {'remote'})} (use http.connect, which reads them)")
        horizon = info.get("horizon")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            problems.append(f"its horizon ({_shape(horizon)}) is not a whole number >= 1")
            horizon = None
        elif self.expect_horizon is not None and horizon != self.expect_horizon:
            problems.append(f"its horizon is {horizon}, {self.expect_horizon} is pinned")
        try:
            obs = tuple(ObservationPart.model_validate(p) for p in info.get("observation_spec") or ())
            act = ActionSpec.model_validate(info.get("action_spec"))
        except (ValidationError, TypeError) as e:
            problems.append(f"its specs do not validate: {_error_line(e)}")
            obs, act = (), None
        if act is not None and not obs:
            problems.append("it states no observation spec")
        limit = 0
        if act is not None and horizon is not None:
            limit = reply_limit(act.names, horizon, futures="predicted_futures" in caps)
            if limit > MAX_REPLY_BYTES:
                problems.append(f"its chunks ({horizon} rows of {len(act.names)}) need replies of {limit} bytes, over "
                                f"the cap of {MAX_REPLY_BYTES}")
        facts = {**info, "capabilities": sorted(caps), "horizon": horizon}
        return problems, {"info": facts, "observation_spec": obs, "action_spec": act, "limit": limit}

    def _check_info(self, status: int, data: bytes, closes: bool) -> None:
        """``_Wire``'s check of every connection's /v1/info. At load it checks the pins and keeps the info; on every
        later connection the info must also equal what was loaded, or no call is sent (``WrongReply``)."""
        loaded = self._info is not None
        refuse = WrongReply if loaded else ServerRefused
        if closes:
            raise refuse(f"policy server {self.url}: it closed the connection after /v1/info, so that check cannot "
                         "cover the next call (protocol 2 needs keep-alive)")
        info = _json(status, data, "info")
        if status != 200 or not isinstance(info, dict):
            raise refuse(f"policy server {self.url}: info replied {status}: {_shape(info)}")
        specs = (info.get("observation_spec"), info.get("action_spec"))
        bound = SPEC_GROWTH * self._spec_nodes + SPEC_SLACK if loaded else 0
        if loaded and _nodes(specs, bound) > bound:
            # Before the schema reads them: a reconnect can come mid-episode, and the schema validates in one C call
            # whose work grows with every part. The same specs written another way (a null left out, a default
            # written out) stay within a few times the loaded ones' size and are validated and compared below.
            raise WrongReply(f"policy server {self.url}: on a new connection it serves another policy (specs differ; "
                             f"identity {_text(info.get('identity'), 21)}, the session loaded "
                             f"{str(self._info['identity'])[:21]}): no call sent")
        problems, got = self._info_problems(info)
        if problems:
            raise refuse(f"policy server {self.url}: " + "; ".join(problems))
        if loaded:
            was, now = self._info, got["info"]
            changed = [k for k in ("identity", "server_version", "artifact_sha256", "capabilities", "horizon")
                       if was[k] != now[k]]
            if got["observation_spec"] != self._obs or got["action_spec"] != self._act:
                changed.append("specs")
            if changed:
                raise WrongReply(f"policy server {self.url}: on a new connection it serves another policy "
                                 f"({', '.join(changed)} differ; identity {str(now['identity'])[:21]}, the session "
                                 f"loaded {str(was['identity'])[:21]}): no call sent")
            return
        self._info = got["info"]
        self._spec_nodes = _nodes(specs, INFO_LIMIT)
        self._obs, self._act, self._limit = got["observation_spec"], got["action_spec"], got["limit"]
        self._names = tuple(self._act.names)

    def reset(self) -> None:
        """Done only when the server says so: 200 with ``{"ok": true}``. Anything else is an error, never a reset."""
        self.info  # noqa: B018 - refuses before load
        status, data = self._wire.request("POST", "/v1/reset", b"{}", limit=RESET_LIMIT)
        if status != 200:
            raise RemotePolicyError(f"policy server {self.url}: reset replied {status}: {data[:200]!r}")
        try:
            body = json.loads(data)
        except (ValueError, UnicodeError):
            body = None
        if not (isinstance(body, dict) and body.get("ok") is True):
            raise RemotePolicyError(f"policy server {self.url}: reset replied 200 without ok: true: {data[:200]!r}")

    def infer(self, inp: PolicyInput):
        check_input(self.observation_spec(), inp)  # refused here, as in process, before anything is sent
        self._seq += 1
        call_id = f"{self._nonce}-{self._seq}"
        status, data = self._wire.request("POST", "/v1/infer", encode_input(inp, call_id), limit=self._limit)
        self.calls += 1
        if status == 422:
            body = _json(status, data, "infer")
            raise ValueError(f"policy server {self.url} refused the input: {body.get('error') if isinstance(body, dict) else body}")
        if status != 200:
            raise RemotePolicyError(f"policy server {self.url}: infer replied {status}: {data[:200]!r}")
        return self.decode_infer_reply(data, call_id)

    def decode_infer_reply(self, data: bytes, call_id: str):
        """The chunk in an infer reply to ``call_id``, checked: this call's id, the loaded identity, the action
        spec's names, the loaded horizon, finite values, no undeclared futures. ``data`` is already bounded.

        A stop waits for the interpreter lock, and a C call holds it from start to end (``rplat.stop_signals``). So
        no C call here does work that grows with what a reply holds, only with its size (CHI-1121): one JSON parse,
        then checks in Python, which hands the lock over, that stop at the first fault: the keys, this call's id and
        identity, the futures, the names, the horizon and exactly ``horizon x names`` values, all numbers. Only a
        reply that passes them goes to the schema, which then finds a few problems at most, reported without the
        reply's input (``validation_line``)."""
        import pydantic_core
        from pydantic import ValidationError

        where = f"policy server {self.url}"
        bad = f"{where}: the reply is not an action chunk"
        try:
            raw = pydantic_core.from_json(data, allow_inf_nan=False)
        except ValueError as e:
            raise RemotePolicyError(f"{bad}: {' '.join(str(e).split())[:200]}") from None
        if not isinstance(raw, dict) or raw.keys() != _REPLY_KEYS:
            raise RemotePolicyError(f"{bad}: it is {_shape(raw)}, not an object of the keys {sorted(_REPLY_KEYS)}")
        echo, ident, body = raw["call_id"], raw["identity"], raw["chunk"]
        if not isinstance(echo, str) or not isinstance(ident, str):
            raise RemotePolicyError(f"{bad}: its call_id and identity must be text")
        if echo != call_id:
            raise WrongReply(f"{where}: the reply answers another call (its call_id is {_shape(echo)}), not this "
                             f"call {call_id!r}")
        if ident != self.identity:
            raise WrongReply(f"{where}: the reply comes from another identity ({_shape(ident)}) than the one the "
                             f"session loaded, {self.identity[:21]!r}")
        self._check_chunk_shape(body, bad)
        try:
            chunk = _reply_model().model_validate_json(data).chunk
        except ValidationError as e:
            raise RemotePolicyError(f"{bad}: {validation_line(e)}") from None
        if tuple(chunk.names) != self._names or chunk.horizon != self.horizon:  # checked above; kept as a backstop
            raise RemotePolicyError(f"{where}: the chunk is not {self.horizon} rows of the action spec's names")
        if not all(math.isfinite(x) for x in chunk.data):
            raise RemotePolicyError(f"policy server {self.url}: the chunk holds NaN or infinity")
        if not self.has("predicted_futures") and (chunk.predicted_states is not None or chunk.predicted_frames):
            raise RemotePolicyError(f"policy server {self.url}: the chunk carries predicted futures the server did not "
                                    "declare")
        return chunk

    def _check_chunk_shape(self, body: Any, bad: str) -> None:
        """The parsed chunk has this session's shape, checked in Python and stopping at the first fault (see
        ``decode_infer_reply``): every list the schema would walk has the expected length, every value is of its
        JSON type. Lengths are compared before any item is looked at."""
        where = f"policy server {self.url}"
        if not isinstance(body, dict) or not (_ROWS_KEYS <= body.keys() <= _CHUNK_KEYS):
            raise RemotePolicyError(f"{bad}: the chunk is {_shape(body)}, not an object of the keys "
                                    f"{sorted(_ROWS_KEYS)} and optional predicted futures")
        states, frames = body.get("predicted_states"), body.get("predicted_frames")
        if not self.has("predicted_futures") and (states is not None or frames):
            raise RemotePolicyError(f"{where}: the chunk carries predicted futures the server did not declare")
        names, horizon = body["names"], body["horizon"]
        if names != list(self._names):
            raise RemotePolicyError(f"{where}: the chunk's columns ({_shape(names)}) are not the action spec's "
                                    f"{list(self._names)}")
        if type(horizon) is not int or horizon != self.horizon:
            raise RemotePolicyError(f"{where}: the chunk's rows ({_shape(horizon)}) are not the {self.horizon} the "
                                    "server stated")
        if type(body["dt"]) not in _NUMBER:  # the schema would read true as 1.0 and "0.02" as 0.02
            raise RemotePolicyError(f"{where}: the chunk's dt ({_shape(body['dt'])}) is not a number")
        _check_numbers(body["data"], self.horizon * len(self._names), f"{where}: the chunk")
        if states is not None:
            if not isinstance(states, dict) or states.keys() != _ROWS_KEYS:
                raise RemotePolicyError(f"{bad}: its predicted states are {_shape(states)}, not an object of the "
                                        f"keys {sorted(_ROWS_KEYS)}")
            s_names, s_horizon = states["names"], states["horizon"]
            if not (isinstance(s_names, list) and all(type(s) is str and s for s in s_names)):
                raise RemotePolicyError(f"{bad}: its predicted states' names are not all text")
            if type(s_horizon) is not int or s_horizon < 1:
                raise RemotePolicyError(f"{bad}: its predicted states' horizon ({_shape(s_horizon)}) is not a "
                                        "whole number >= 1")
            if type(states["dt"]) not in _NUMBER:
                raise RemotePolicyError(f"{where}: the predicted states' dt ({_shape(states['dt'])}) is not a number")
            _check_numbers(states["data"], s_horizon * len(s_names), f"{where}: the predicted states")
        if frames is not None:
            if not isinstance(frames, list):
                raise RemotePolicyError(f"{bad}: its predicted frames are {_shape(frames)}, not a list")
            for f in frames:
                if not (isinstance(f, dict) and _FRAME_NEEDS <= f.keys() <= _FRAME_KEYS
                        and all(type(f[k]) is str and f[k] for k in ("role", "format", "data"))
                        and type(f["offset"]) is int and f["offset"] >= 0
                        and (f.get("dt") is None or (type(f["dt"]) in _NUMBER and f["dt"] > 0))):
                    raise RemotePolicyError(f"{bad}: a predicted frame ({_shape(f)}) is not role, offset >= 0, "
                                            "format, data and an optional dt > 0")

    def close(self) -> None:
        self._wire.close()

    # ------------------------------------------------------------ conformance and the station's host

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["HttpPolicy"]:
        """The fake server (``fake_remote``) on a unix socket, serving the fake futures policy (language, history,
        predicted futures), and a client for it from ``connect``."""
        from rplat import slots
        from rplat.adapters.policy.fake_remote import FakeRemoteServer

        with FakeRemoteServer(slots.create("policy", "fake_futures"), address="unix") as server:
            client = connect(server.url)
            try:
                yield client
            finally:
                client.close()

    @classmethod
    def check_host_config(cls, d: Mapping[str, Any]) -> dict[str, Any]:
        """A station's ``policy:`` settings for this adapter (without ``adapter``), checked. Exactly one of ``url``
        and ``serve: fake_remote``; ``timeout_s`` a number of seconds > 0; ``server_version`` text to pin."""
        unknown = sorted(set(d) - HOST_KEYS)
        if unknown:
            raise ValueError(f"unknown keys {unknown}; known: {sorted(HOST_KEYS)}")
        if ("url" in d) == ("serve" in d):
            raise ValueError("give exactly one of url (a running policy server) and serve: fake_remote")
        out: dict[str, Any] = {}
        if "url" in d:
            parse_url(d["url"])
            out["url"] = d["url"]
        elif d["serve"] != "fake_remote":
            raise ValueError(f"serve must be fake_remote (the only server this process can start), got {d['serve']!r}")
        else:
            out["serve"] = "fake_remote"
        t = d.get("timeout_s", DEFAULT_TIMEOUT_S)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not (math.isfinite(t) and t > 0):
            raise ValueError(f"timeout_s must be a finite number of seconds > 0, got {t!r}")
        out["timeout_s"] = float(t)
        if "server_version" in d:
            if not isinstance(d["server_version"], str) or not d["server_version"]:
                raise ValueError(f"server_version must be text, got {d['server_version']!r}")
            out["server_version"] = d["server_version"]
        return out

    @classmethod
    def host(cls, policy: Any, *, checkpoint: Any, config: Mapping[str, Any], rate_hz: float,
             allow_fakes: bool) -> "Hosted":
        """Run ``policy`` (the station's verified policy for ``checkpoint``) behind a server and return the client the
        station uses instead. The client is pinned to the checkpoint's artifact (or, with no artifact file, the
        identity of the station's own policy) and horizon, so every reply must come from exactly that. Refused
        (``ServerRefused``) when the server does not serve this checkpoint or its round trip does not fit in half the
        control period. Whatever fails (Ctrl-C included) closes the client and any server started here. Close the
        result when the run ends."""
        from rplat.adapters.policy.fake_remote import FakeRemoteServer

        cfg = cls.check_host_config(config)
        ex = checkpoint.execution
        want_sha = ex.extra.get("artifact_sha256")
        own_sha = getattr(policy, "artifact_sha256", None)
        if own_sha != want_sha:
            raise ServerRefused(f"the station's policy holds artifact {str(own_sha)[:12]}, checkpoint {checkpoint.id} "
                                f"states {str(want_sha)[:12]}: nothing to serve")
        identity = served_identity(policy, want_sha)
        server = client = None
        try:
            if cfg.get("serve") == "fake_remote":
                if allow_fakes is not True:
                    raise ServerRefused("serve: fake_remote starts a fake policy server (sim and tests only); set "
                                        "allow_fakes to use it")
                server = FakeRemoteServer(policy, artifact_sha256=own_sha)
                server.start()
                url = server.url
            else:
                url = cfg["url"]
            try:
                client = connect(url, timeout_s=cfg["timeout_s"], server_version=cfg.get("server_version"),
                                 artifact_sha256=want_sha, identity=identity, horizon=ex.horizon)
            except ServerRefused as e:
                raise ServerRefused(f"checkpoint {checkpoint.id} is not served: {e}") from None
            problems = []
            if want_sha is None and client.artifact_sha256 is not None:
                problems.append(f"it serves artifact {client.artifact_sha256[:12]}, the checkpoint has none")
            if client.action_spec().sha256() != ex.action_spec_sha256:
                problems.append("its action spec is not the checkpoint's")
            if tuple(client.observation_spec()) != tuple(ex.observation_spec):
                problems.append("its observation spec is not the checkpoint's")
            if problems:
                raise ServerRefused(f"policy server {url} does not serve checkpoint {checkpoint.id}: "
                                    + "; ".join(problems))
            probe = round_trips(client, PROBE_CALLS, warmup=PROBE_WARMUP)
            budget_ms = BUDGET_FRACTION * 1000.0 / float(rate_hz)
            if probe["p99_ms"] > budget_ms:
                raise ServerRefused(f"policy server {url}: round trip p99 {probe['p99_ms']:.2f} ms over {probe['calls']} "
                                    f"calls does not fit in half the control period ({budget_ms:.2f} ms at "
                                    f"{rate_hz:g} Hz)")
            client.reset()
        except BaseException:
            try:
                if client is not None:
                    client.close()
            finally:
                if server is not None:
                    server.close()
            raise
        return Hosted(client, server, {"adapter": "http", "url": url, "served_by": cfg.get("serve", "url"),
                                       "server_version": client.server_version,
                                       "artifact_sha256": client.artifact_sha256, "identity": client.identity,
                                       "timeout_s": cfg["timeout_s"],
                                       **{k: probe[k] for k in ("calls", "p50_ms", "p99_ms")}})


@dataclass
class Hosted:
    """A station's policy behind a server: the client to run, the server this process started (if any), and what
    the run records about it."""

    policy: HttpPolicy
    server: Any
    facts: dict[str, Any] = field(default_factory=dict)

    def close(self) -> None:
        try:
            self.policy.close()
        finally:
            if self.server is not None:
                self.server.close()


_BOUND: dict[frozenset[str], type] = {}
_BOUND_LOCK = threading.Lock()


def client_class(capabilities: Sequence[str]) -> type:
    """The client class that states ``capabilities`` (from ``SERVED_CAPABILITIES``) plus ``remote``. One class per
    set, made once: ``has`` reads the class, so each client says exactly what its server serves."""
    if not all(isinstance(c, str) for c in capabilities):
        raise ServerRefused("capabilities must be a list of text")
    caps = frozenset(capabilities)
    if not caps <= SERVED_CAPABILITIES:
        raise ServerRefused(f"capabilities {sorted(caps - SERVED_CAPABILITIES)} cannot be served over the wire")
    full = caps | {"remote"}
    if full == HttpPolicy.CAPABILITIES:
        return HttpPolicy
    with _BOUND_LOCK:
        if full not in _BOUND:
            _BOUND[full] = type(f"HttpPolicy[{','.join(sorted(caps))}]", (HttpPolicy,),
                                {"CAPABILITIES": full, "__doc__": HttpPolicy.__doc__, "__module__": __name__})
        return _BOUND[full]


def connect(url: str, *, timeout_s: float = DEFAULT_TIMEOUT_S, server_version: str | None = None,
            artifact_sha256: str | None = None, identity: str | None = None, horizon: int | None = None) -> HttpPolicy:
    """A loaded client for the server at ``url`` whose class states the server's capabilities (see the module doc).
    Every check of ``load`` runs; the server's capabilities are read once and must not change in between. With no
    ``identity`` pinned, the identity read at load is the one every later reply must state."""
    seen: list[tuple[int, bytes]] = []

    def peek(status: int, data: bytes, closes: bool) -> None:
        if closes:
            raise ServerRefused(f"policy server {url}: it closed the connection after /v1/info, so that check cannot "
                                "cover the next call (protocol 2 needs keep-alive)")
        seen.append((status, data))

    wire = _Wire(url, timeout_s, peek)
    try:
        wire.check_now()
    finally:
        wire.close()
    status, data = seen[0]
    info = _json(status, data, "info")
    caps = info.get("capabilities") if isinstance(info, dict) else None
    if status != 200 or not isinstance(caps, list):
        raise ServerRefused(f"policy server {url}: info replied {status} without a capabilities list")
    client = client_class(caps)(url, timeout_s=timeout_s, server_version=server_version,
                                artifact_sha256=artifact_sha256, identity=identity, horizon=horizon)
    try:
        client.load(None)
    except BaseException:
        client.close()
        raise
    return client


def round_trips(policy: Any, calls: int, *, warmup: int = 0, seed: int = 0) -> dict[str, Any]:
    """Time ``calls`` inference calls (after ``warmup`` untimed ones) on sample inputs of the policy's own spec; the
    policy is reset before and after. ``{calls, p50_ms, p99_ms, max_ms}``."""
    import numpy as np

    from rplat.improve.latency import sample_inputs

    inputs = sample_inputs(policy, warmup + calls, seed)
    policy.reset()
    for inp in inputs[:warmup]:
        policy.infer(inp)
    times = np.empty(calls)
    for i, inp in enumerate(inputs[warmup:]):
        a = time.perf_counter_ns()
        policy.infer(inp)
        times[i] = (time.perf_counter_ns() - a) / 1e6
    policy.reset()
    return {"calls": calls, "p50_ms": float(np.percentile(times, 50)), "p99_ms": float(np.percentile(times, 99)),
            "max_ms": float(times.max())}
