"""GR00T client: the station's policy on an Isaac-GR00T policy server (NVIDIA, N1.6, N1.7 and main), over GR00T's own
wire, no gr00t package (it pulls torch).

Wire (F04, ``docs/research/02-openpi-gr00t-serving.md``, Isaac-GR00T @ 83485ee): ZeroMQ REQ/REP, msgpack. A request
is ``{"endpoint", "data"}``; endpoints ``ping``, ``kill``, ``get_action``, ``reset``, ``get_modality_config``.
``get_action`` takes ``{"observation": {"video": {key: uint8 (B, T, H, W, 3)}, "state": {key: float32 (B, T, D)},
"language": {key: [[text]]}}, "options": map or None}`` and replies ``[action, info]``, the action a map of key to
float32 ``(B, T, D)``. A failure replies ``{"error": text}``. Arrays: the release tags send
``{"__ndarray_class__": True, "as_npy": <np.save bytes>}``, main sends the msgpack_numpy form (``nd``, ``type``,
``kind``, ``shape``, ``data``); both servers read ``as_npy``. This client sends ``as_npy`` and reads both, with
dtypes from ``_vendor.wire_dtypes`` and exact byte counts (``np.save`` headers read with ``allow_pickle`` off and a
header size cap).

rplat profile 1 on top (``_vendor.py``, ``docs/NEEDS.md``): an ``rplat_info`` endpoint replies ``{"identity",
"server_version"}``; ``get_action`` options carry ``rplat/call_id``; the reply's info echoes it and states
``rplat/identity``. A server without ``rplat_info`` is refused by name.

Keys. ``keys`` names each observation part's modality key: ``video.<key>`` for an image part (shape ``(H, W, 3)``,
uint8), ``state.<key>`` for any other array part (shape ``(D,)``, sent as float32, the dtype GR00T reads; a value
float32 cannot hold is refused), ``language.<key>`` for a language part. ``action_keys`` lists the action modality
keys in column order with their widths (``[[key, width], ...]``); they cover the action spec exactly. A part with
history ``h`` is sent as ``(1, h, ...)``, otherwise ``(1, 1, ...)``. Every handshake reads ``get_modality_config``
and checks it: the action keys in this order with ``horizon`` delta indices, each observation key present with as
many delta indices as its part's history, each language key with one.

Bounded reads and one request at a time. The REQ socket correlates replies with requests (``REQ_CORRELATE``),
queues only to a finished connection (``IMMEDIATE``) and never reconnects underneath a session
(``RECONNECT_IVL`` -1): a restarted server is found by a new socket, whose handshake is checked again. A reply is
received whole by libzmq (``MAXMSGSIZE`` ``HARD_CAP``: a peer sending more is dropped) and its length is checked
against the request's budget before any byte of it is parsed: ``http.INFO_LIMIT`` for the handshake endpoints and
reset, ``reply_limit`` for ``get_action``. Every wait is a poll with the time left before the call's deadline;
after any failure the socket is closed and the next call opens a new one (a REQ socket that missed a reply cannot
send again).

URL: ``tcp://host:port`` or ``ipc:///absolute/path`` (the test suite blocks TCP).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from rplat.adapters.policy._vendor import (
    CALL_ID_KEY,
    IDENTITY_KEY,
    VendorPolicy,
    array_from,
    check_keys,
    left_s,
    wire_dtypes,
)
from rplat.adapters.policy.http import (
    INFO_LIMIT,
    MAX_REPLY_BYTES,
    RemotePolicyError,
    RemoteTimeout,
    ReplyTooLarge,
    ServerRefused,
    WrongReply,
)
from rplat.slots import PolicyInput, register

REPLY_EXTRA = 4096  # a get_action reply around its numbers: the list, keys, info with call id and identity
ARRAY_EXTRA = 256  # one action array's own header (np.save or msgpack_numpy)
VALUE_BYTES = 8  # one action value, at most float64
HARD_CAP = 64 * 1024 * 1024  # MAXMSGSIZE: libzmq drops a peer that sends a bigger message
NPY_HEADER_MAX = 1024  # bytes of an np.save header
HANDSHAKE_MAX_LEN = 1024  # entries of any one map or list in a handshake reply
REPLY_MAX_LEN = 64  # entries of any one map or list in a get_action reply
MODALITIES = ("video", "state", "language")
MODALITY_MARKERS = ("__ModalityConfig__", "__ModalityConfig_class__")


def parse_url(url: Any) -> str:
    """The ZeroMQ endpoint for ``url``: ``tcp://host:port`` or ``ipc:///absolute/path``. Anything else is refused."""
    if not isinstance(url, str) or not url:
        raise ValueError(f"url must be tcp://host:port or ipc:///path, got {url!r}")
    u = urlsplit(url)
    if u.scheme == "tcp":
        try:
            port = u.port
        except ValueError:
            port = None
        if not u.hostname or port is None or u.path not in ("", "/") or u.query or u.username or u.hostname == "*":
            raise ValueError(f"url {url!r}: give tcp://host:port, nothing more")
        return f"tcp://{u.netloc}"
    if u.scheme == "ipc":
        if u.netloc or not u.path.startswith("/") or u.query:
            raise ValueError(f"url {url!r}: give ipc:///absolute/path/to/socket")
        return f"ipc://{u.path}"
    raise ValueError(f"url {url!r}: the scheme must be tcp or ipc")


def action_key_pairs(action_keys: Any) -> tuple[tuple[str, int], ...]:
    """``[[key, width], ...]`` checked as such: text keys, each once, widths whole numbers >= 1."""
    if not isinstance(action_keys, Sequence) or isinstance(action_keys, (str, bytes)) or not action_keys:
        raise ValueError("action_keys must list [key, width] pairs, the action modality keys in column order")
    out = []
    for item in action_keys:
        if (not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2
                or not isinstance(item[0], str) or not item[0] or isinstance(item[1], bool)
                or not isinstance(item[1], int) or item[1] < 1):
            raise ValueError(f"action_keys item {item!r} is not [key, width >= 1]")
        out.append((item[0], item[1]))
    if len({k for k, _ in out}) != len(out):
        raise ValueError(f"action_keys names a key twice: {[k for k, _ in out]}")
    return tuple(out)


def check_action_keys(action_spec: Any, action_keys: Any) -> tuple[tuple[str, int], ...]:
    """``action_key_pairs`` whose widths cover the action spec's columns exactly."""
    out = action_key_pairs(action_keys)
    if sum(w for _, w in out) != action_spec.dim:
        raise ValueError(f"action_keys widths sum to {sum(w for _, w in out)}, the action spec has {action_spec.dim} "
                         "columns")
    return out


def reply_limit(horizon: int, action_keys: Sequence[tuple[str, int]]) -> int:
    """The byte limit of a get_action reply: each action array of ``horizon`` x width float64 values with its
    header, and ``REPLY_EXTRA``."""
    return REPLY_EXTRA + sum(ARRAY_EXTRA + horizon * w * VALUE_BYTES for _, w in action_keys)


# ---------------------------------------------------------------- GR00T msgpack


def to_npy(a: Any) -> dict[str, Any]:
    """An array as GR00T's ``as_npy`` map (read by the release tags and main). Dtypes outside ``wire_dtypes`` are
    refused, never cast."""
    import numpy as np

    arr = np.ascontiguousarray(a)
    if arr.dtype.str not in wire_dtypes():
        raise ValueError(f"an observation of dtype {arr.dtype.str} cannot be sent; allowed: {sorted(wire_dtypes())}")
    buf = io.BytesIO()
    np.lib.format.write_array(buf, arr, allow_pickle=False)
    return {"__ndarray_class__": True, "as_npy": buf.getvalue()}


def from_npy(payload: Any) -> Any:
    """``np.save`` bytes as an array: version 1 or 2 header under ``NPY_HEADER_MAX``, no pickle, a dtype from
    ``wire_dtypes``, exactly the bytes its shape needs."""
    import numpy as np

    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError("as_npy is not bytes")
    buf = io.BytesIO(payload)
    version = np.lib.format.read_magic(buf)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(buf, max_header_size=NPY_HEADER_MAX)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(buf, max_header_size=NPY_HEADER_MAX)
    else:
        raise ValueError(f"np.save version {version} is not 1.0 or 2.0")
    a = array_from(payload[buf.tell():], dtype.str, list(shape), "an as_npy array")
    return a.reshape(shape[::-1]).T if fortran else a


def _get(d: dict, key: str) -> Any:
    return d[key] if key in d else d.get(key.encode())


def _has(d: dict, key: str) -> bool:
    return key in d or key.encode() in d


def _hook(d: dict) -> Any:
    if _has(d, "__ndarray_class__"):
        if len(d) != 2 or _get(d, "__ndarray_class__") is not True or not _has(d, "as_npy"):
            raise ValueError("a malformed as_npy map")
        return from_npy(_get(d, "as_npy"))
    if b"nd" in d:  # msgpack_numpy (GR00T main): bytes keys only
        if not set(d) <= {b"nd", b"type", b"kind", b"shape", b"data"} or d.get(b"kind", b"") not in (b"", ""):
            raise ValueError("a malformed or object msgpack_numpy map")
        if d[b"nd"] is True:
            return array_from(d.get(b"data"), d.get(b"type"), d.get(b"shape"), "an array")
        if d[b"nd"] is False and b"shape" not in d:
            return array_from(d.get(b"data"), d.get(b"type"), [], "a numpy scalar").item()
        raise ValueError("a malformed msgpack_numpy map")
    for marker in MODALITY_MARKERS:
        if _has(d, marker):
            body = _get(d, "as_json")
            if isinstance(body, (bytes, str)):
                body = json.loads(body)
            if not isinstance(body, dict):
                raise ValueError("a ModalityConfig without its as_json map")
            return body
    return d


def pack(obj: Any) -> bytes:
    import msgpack
    import numpy as np

    def default(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return to_npy(o)
        raise TypeError(f"{type(o).__name__} cannot be sent")

    return msgpack.packb(obj, default=default, use_bin_type=True)


def unpack(data: bytes, *, max_len: int, what: str) -> Any:
    """``data`` decoded as GR00T msgpack, every length capped, no ext types. Malformed is a ``ValueError``."""
    import msgpack

    try:
        return msgpack.unpackb(data, raw=False, strict_map_key=False, object_hook=_hook, use_list=True,
                               max_str_len=len(data), max_bin_len=len(data), max_array_len=max_len,
                               max_map_len=max_len, max_ext_len=0)
    except Exception as e:  # noqa: BLE001 - msgpack and the hook raise several kinds; each means not valid
        raise ValueError(f"{what} is not GR00T msgpack: {type(e).__name__}: {' '.join(str(e).split())[:200]}") \
            from None


# ---------------------------------------------------------------- the client


@register("policy", "gr00t")
class Gr00tPolicy(VendorPolicy):
    """A policy on an Isaac-GR00T server (ZeroMQ, msgpack) that speaks rplat profile 1. Needs the server."""

    CAPABILITIES = frozenset({"chunks", "remote"})
    REQUIRES = ("service:an Isaac-GR00T policy server (N1.6 or later) speaking rplat profile 1 (docs/NEEDS.md)",)
    BLOCKS = "running a station's policy on an Isaac-GR00T server"
    WIRE = "gr00t"
    EXTRA_HOST_KEYS = frozenset({"action_keys"})

    def __init__(self, url: str = "", *, action_keys: Any = None, **settings: Any):
        super().__init__(url, **settings)
        self.action_keys = check_action_keys(self._act, action_keys)
        self._limit = reply_limit(self._horizon, self.action_keys)
        if self._limit > MAX_REPLY_BYTES:
            raise ValueError(f"chunks of {self._horizon} rows of {len(self._names)} need replies of {self._limit} "
                             f"bytes, over the cap of {MAX_REPLY_BYTES}")
        self._ctx: Any = None
        self._sock: Any = None

    @classmethod
    def _parse_url(cls, url: Any) -> Any:
        return parse_url(url)

    @classmethod
    def _check_extra_host(cls, d: Mapping[str, Any]) -> dict[str, Any]:
        if "action_keys" not in d:
            raise ValueError("action_keys is required: [[key, width], ...], the action modality keys in column order")
        return {"action_keys": [list(k) for k in action_key_pairs(d["action_keys"])]}

    def _check_keys(self, obs: Sequence[Any], keys: Any) -> dict[str, str]:
        out = check_keys(obs, keys)
        for p in obs:
            mod, _, name = out[p.key].partition(".")
            want = "language" if p.kind == "language" else "video" if p.kind == "image" else "state"
            if mod != want or not name:
                raise ValueError(f"keys[{p.key!r}] = {out[p.key]!r}: a {p.kind} part maps to {want}.<key>")
            if want == "video" and (len(p.shape) != 3 or p.shape[2] != 3):
                raise ValueError(f"observation {p.key!r} has shape {p.shape}; GR00T video is (H, W, 3)")
            if want == "state" and len(p.shape) != 1:
                raise ValueError(f"observation {p.key!r} has shape {p.shape}; GR00T state is (D,)")
        return out

    @property
    def reply_limit(self) -> int:
        return self._limit

    # ------------------------------------------------------------ transport

    def _request(self, msg: Any, limit: int, deadline: float, what: str, max_len: int) -> Any:
        """One request and its reply on the open socket: the reply's length is checked against ``limit`` before
        any of it is parsed."""
        import zmq

        where, s = self._where(), self._sock
        data = pack(msg)
        try:
            if not s.poll(math.ceil(left_s(deadline, where, what, self.timeout_s) * 1000), zmq.POLLOUT):
                raise RemoteTimeout(f"{where}: no server took {what} within {self.timeout_s:g} s")
            s.send(data, zmq.NOBLOCK)
            if not s.poll(math.ceil(left_s(deadline, where, what, self.timeout_s) * 1000), zmq.POLLIN):
                raise RemoteTimeout(f"{where}: no reply to {what} within {self.timeout_s:g} s")
            frame = s.recv(zmq.NOBLOCK, copy=False)
        except zmq.ZMQError as e:
            raise RemotePolicyError(f"{where}: {what} failed: {type(e).__name__}: {e}") from e
        if frame.more:
            raise RemotePolicyError(f"{where}: the reply to {what} has more than one part (GR00T replies with one)")
        if len(frame) > limit:
            raise ReplyTooLarge(f"{where}: the reply to {what} is {len(frame)} bytes, over its bound ({limit}): "
                                "refused before any parse")
        try:
            return unpack(frame.bytes, max_len=max_len, what=f"the reply to {what}")
        except ValueError as e:
            raise RemotePolicyError(f"{where}: {e}") from None

    def _open(self, deadline: float) -> dict[str, Any]:
        import zmq

        if self._ctx is None:
            self._ctx = zmq.Context()
        s = self._ctx.socket(zmq.REQ)
        self._sock = s
        for opt, v in ((zmq.LINGER, 0), (zmq.REQ_CORRELATE, 1), (zmq.IMMEDIATE, 1), (zmq.RECONNECT_IVL, -1),
                       (zmq.MAXMSGSIZE, HARD_CAP)):
            s.setsockopt(opt, v)
        s.connect(self.target)
        refuse = WrongReply if self._loaded is not None else ServerRefused
        where = self._where()
        info = self._request({"endpoint": "rplat_info"}, INFO_LIMIT, deadline, "rplat_info", HANDSHAKE_MAX_LEN)
        if isinstance(info, dict) and "error" in info:
            raise refuse(f"{where}: it has no rplat_info endpoint, so it does not speak rplat profile 1 and its "
                         f"replies cannot be tied to what it serves (see docs/NEEDS.md): {str(info['error'])[:200]}")
        if not isinstance(info, dict):
            raise refuse(f"{where}: rplat_info replied {type(info).__name__}, not a map")
        mc = self._request({"endpoint": "get_modality_config"}, INFO_LIMIT, deadline, "get_modality_config",
                           HANDSHAKE_MAX_LEN)
        modality = self._modality(mc, refuse)
        stated = {"rplat_info": info, "modality": modality}
        try:
            text = json.dumps(stated, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as e:
            raise refuse(f"{where}: rplat_info holds a value that is not plain data: {e}") from None
        return {"identity": info.get("identity"), "server_version": info.get("server_version"),
                "modality": modality, "handshake_sha256": hashlib.sha256(text.encode()).hexdigest()}

    def _modality(self, mc: Any, refuse: type) -> dict[str, Any]:
        """The server's modality config, checked against the keys, action keys, horizon and histories; returned
        normalized, so a reconnect must find exactly the same."""
        where = self._where()
        if isinstance(mc, dict) and "error" in mc:
            raise refuse(f"{where}: get_modality_config failed: {str(mc['error'])[:200]}")
        if not isinstance(mc, dict):
            raise refuse(f"{where}: get_modality_config replied {type(mc).__name__}, not a map")
        norm: dict[str, Any] = {}
        for mod in ("action", *MODALITIES):
            e = mc.get(mod)
            if e is None:
                continue
            keys, idx = (e.get("modality_keys"), e.get("delta_indices")) if isinstance(e, dict) else (None, None)
            if (not isinstance(keys, list) or not all(isinstance(k, str) for k in keys) or not isinstance(idx, list)
                    or any(isinstance(i, bool) or not isinstance(i, int) for i in idx)):
                raise refuse(f"{where}: its {mod} modality config has no modality_keys and delta_indices lists")
            norm[mod] = {"modality_keys": keys, "delta_indices": idx}
        want = [k for k, _ in self.action_keys]
        act = norm.get("action")
        if act is None or act["modality_keys"] != want:
            raise refuse(f"{where}: its action keys are {None if act is None else act['modality_keys']}, the config "
                         f"lists {want}")
        if len(act["delta_indices"]) != self._horizon:
            raise refuse(f"{where}: its action horizon is {len(act['delta_indices'])} steps, the checkpoint's is "
                         f"{self._horizon}")
        for p in self._obs:
            mod, _, name = self.keys[p.key].partition(".")
            e = norm.get(mod)
            if e is None or name not in e["modality_keys"]:
                raise refuse(f"{where}: it reads no {mod} key {name!r} (observation {p.key!r})")
            steps = 1 if mod == "language" else p.history
            if len(e["delta_indices"]) != steps:
                raise refuse(f"{where}: its {mod} takes {len(e['delta_indices'])} steps, observation {p.key!r} has "
                             f"{steps}")
        return norm

    def _observation(self, inp: PolicyInput) -> dict[str, Any]:
        import numpy as np

        obs: dict[str, dict[str, Any]] = {m: {} for m in MODALITIES}
        for p in self._obs:
            mod, _, name = self.keys[p.key].partition(".")
            if mod == "language":
                obs[mod][name] = [[inp.instruction]]
                continue
            a = np.asarray(inp.observations[p.key])
            if mod == "video" and a.dtype != np.uint8:
                raise ValueError(f"observation {p.key!r} is {a.dtype}; GR00T video is uint8")
            if mod == "state":
                with np.errstate(over="ignore", invalid="ignore"):
                    a = a.astype(np.float32)
                if not np.all(np.isfinite(a)):
                    raise ValueError(f"observation {p.key!r} holds values float32 cannot hold")
            obs[mod][name] = (a if p.history > 1 else a[None])[None]
        return {m: v for m, v in obs.items() if v}

    def _call(self, inp: PolicyInput, call_id: str, deadline: float) -> tuple[Any, Any, Any]:
        msg = {"endpoint": "get_action",
               "data": {"observation": self._observation(inp), "options": {CALL_ID_KEY: call_id}}}
        reply = self._request(msg, self._limit, deadline, "get_action", REPLY_MAX_LEN)
        where = self._where()
        if isinstance(reply, dict) and "error" in reply:
            raise RemotePolicyError(f"{where}: the server failed: {str(reply['error'])[:500]}")
        if not (isinstance(reply, list) and len(reply) == 2 and all(isinstance(x, dict) for x in reply)):
            raise RemotePolicyError(f"{where}: the reply is not [action, info]")
        action, info = reply
        echo, ident = info.get(CALL_ID_KEY), info.get(IDENTITY_KEY)
        self._check_bound(echo, ident, call_id)  # before anything else in the reply is looked at
        return echo, ident, self._rows(action)

    def _rows(self, action: dict) -> Any:
        """The action map as ``(horizon, width)`` rows: exactly the configured keys, each ``(1, horizon, w)``
        floats, joined in the configured order."""
        import numpy as np

        where = self._where()
        want = [k for k, _ in self.action_keys]
        if set(action) != set(want):
            raise RemotePolicyError(f"{where}: the action keys are {sorted(map(str, action))[:16]}, the config lists "
                                    f"{want}")
        parts = []
        for k, w in self.action_keys:
            a = action[k]
            if not isinstance(a, np.ndarray) or a.dtype.kind != "f":
                raise RemotePolicyError(f"{where}: action {k!r} is not an array of floats")
            if a.shape != (1, self._horizon, w):
                raise RemotePolicyError(f"{where}: action {k!r} has shape {a.shape}, the config needs "
                                        f"{(1, self._horizon, w)}")
            parts.append(a[0].astype(np.float64))
        return np.concatenate(parts, axis=1)

    def _reset_remote(self, deadline: float) -> None:
        """GR00T's ``reset`` endpoint. Done only when the server replies with a map and no error."""
        self._ensure(deadline)
        reply = self._request({"endpoint": "reset", "data": {"options": None}}, INFO_LIMIT, deadline, "reset",
                              HANDSHAKE_MAX_LEN)
        if not isinstance(reply, dict) or "error" in reply:
            raise RemotePolicyError(f"{self._where()}: reset replied {str(reply)[:200]}, not a map without error")

    def _drop(self) -> None:
        s, self._sock = self._sock, None
        if s is not None:
            s.close(linger=0)

    def _shutdown(self) -> None:
        ctx, self._ctx = self._ctx, None
        if ctx is not None:
            ctx.term()
