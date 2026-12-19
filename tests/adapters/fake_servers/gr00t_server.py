"""A fake Isaac-GR00T policy server: serves any rplat ``Policy`` over GR00T's wire (ZeroMQ REP, msgpack, endpoints
``ping``, ``kill``, ``get_action``, ``reset``, ``get_modality_config``, ``{"error": text}`` on failure), speaking rplat
profile 1 (an ``rplat_info`` endpoint, the call id echoed in the reply's info). In this process
(``FakeGr00tServer``) or as its own (``python gr00t_server.py --socket PATH``).

Its codec is written from GR00T's ``server_client.py`` (F04), not taken from the client: it reads ``as_npy`` arrays
with ``np.load(allow_pickle=False)`` and writes arrays as main does (msgpack_numpy ``nd`` maps, ``encoding="nd"``) or
as the release tags do (``encoding="as_npy"``), and ``ModalityConfig`` as ``{"__ModalityConfig__": True,
"as_json": ...}``. The modality config is built from the served policy's specs and the same ``keys`` and
``action_keys`` a client is given. Actions go out as float32 ``(1, T, D)``, as GR00T's do.

Faults for tests (``fault``, applied to get_action call number ``fault_at`` or the next one, then cleared):
``huge`` (a 4 MB reply), ``wrong_shape``, ``replay`` (the previous reply again), ``stall`` (the reply held for
``stall_s``), ``error`` (``{"error": ...}``), ``nan``, ``other_identity``, ``no_echo``, ``multipart`` (the reply in
two parts). ``fault_sent`` is the monotonic time the faulty reply went out (for ``stall``, when it started holding).
``profile=False`` serves GR00T as shipped: no ``rplat_info``, no echo.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

import msgpack
import numpy as np
import zmq

from rplat.adapters.policy.http import served_identity
from rplat.slots import PolicyInput

SERVER_VERSION = "fake_gr00t/1"
OTHER_IDENTITY = "artifact:" + "e" * 64
HUGE_ROWS = 87_382  # x 6 float64 columns: just over 4 MB


def _decode(obj: Any) -> Any:
    if isinstance(obj, dict) and obj.get("__ndarray_class__"):
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj


class FakeGr00tServer:
    """Serves ``policy`` on ``address``: ``"ipc"`` (a socket in a new private directory), ``"ipc:///path"`` or
    ``"127.0.0.1:0"``."""

    FAKE = True

    def __init__(
        self,
        policy: Any,
        keys: Mapping[str, str],
        action_keys: Sequence[Sequence[Any]],
        *,
        address: str = "ipc",
        artifact_sha256: str | None = None,
        server_version: str | None = SERVER_VERSION,
        profile: bool = True,
        encoding: str = "nd",
    ):
        self.policy = policy
        self.keys = dict(keys)
        self.action_keys = [(str(k), int(w)) for k, w in action_keys]
        self.address = address
        self.identity = served_identity(policy, artifact_sha256)
        self.server_version = server_version
        self.profile = profile
        self.encoding = encoding
        self.modality_override: dict | None = None
        self.info_extra: dict = {}  # more entries in the rplat_info reply
        self.fault: str | None = None
        self.fault_at: int | None = None
        self.fault_sent: float | None = None
        self.stall_s = 5.0
        self.calls = 0
        self.resets = 0
        self.requests: list[str] = []
        self.closing = threading.Event()
        self._last_reply: bytes | None = None
        self._ctx: Any = None
        self._sock: Any = None
        self._thread: threading.Thread | None = None
        self._dir: str | None = None
        self.url = ""

    # ------------------------------------------------------------ codec

    def _array(self, a: np.ndarray) -> dict:
        a = np.ascontiguousarray(a)
        if self.encoding == "as_npy":
            buf = io.BytesIO()
            np.save(buf, a, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        return {b"nd": True, b"type": a.dtype.str, b"kind": b"", b"shape": list(a.shape), b"data": a.tobytes()}

    def pack(self, obj: Any) -> bytes:
        def default(o: Any) -> Any:
            if isinstance(o, np.ndarray):
                return self._array(o)
            raise TypeError(type(o).__name__)

        return msgpack.packb(obj, default=default)

    # ------------------------------------------------------------ what it serves

    def modality_config(self) -> dict:
        if self.modality_override is not None:
            return self.modality_override
        mods: dict[str, dict[str, Any]] = {}
        for p in self.policy.observation_spec():
            mod, _, name = self.keys[p.key].partition(".")
            steps = 1 if mod == "language" else p.history
            e = mods.setdefault(mod, {"modality_keys": [], "delta_indices": list(range(1 - steps, 1))})
            e["modality_keys"].append(name)
        mods["action"] = {
            "modality_keys": [k for k, _ in self.action_keys],
            "delta_indices": list(range(self.policy.horizon)),
        }
        return {
            m: {"__ModalityConfig__": True, "as_json": dict(e, sin_cos_embedding_keys=None)} for m, e in mods.items()
        }

    def _input(self, observation: dict) -> PolicyInput:
        back = {v: k for k, v in self.keys.items()}
        hist = {p.key: p.history for p in self.policy.observation_spec()}
        obs, instruction = {}, ""
        for mod, entries in observation.items():
            for name, v in entries.items():
                ours = back[f"{mod}.{name}"]
                if mod == "language":
                    instruction = v[0][0]
                else:
                    a = np.asarray(v)[0]
                    obs[ours] = a if hist[ours] > 1 else a[0]
        return PolicyInput(observations=obs, instruction=instruction, time_ns=0)

    def _get_action(self, data: dict, fault: str | None) -> Any:
        chunk = self.policy.infer(self._input(data["observation"]))
        rows = np.asarray(chunk.data, dtype=np.float32).reshape(chunk.horizon, len(chunk.names))
        action, col = {}, 0
        for k, w in self.action_keys:
            action[k] = rows[None, :, col : col + w].copy()
            col += w
        first = self.action_keys[0][0]
        if fault == "huge":
            action[first] = np.zeros((1, HUGE_ROWS, 6), dtype=np.float64)
        elif fault == "wrong_shape":
            action[first] = np.concatenate([action[first], action[first][:, :, :1]], axis=2)
        elif fault == "nan":
            action[first][0, 0, 0] = np.nan
        info: dict[str, Any] = {}
        if self.profile:
            options = data.get("options") or {}
            if fault != "no_echo":
                info["rplat/call_id"] = options.get("rplat/call_id")
            info["rplat/identity"] = OTHER_IDENTITY if fault == "other_identity" else self.identity
        return [action, info]

    def _handle(self, raw: bytes) -> tuple[Any, str | None]:
        req = msgpack.unpackb(raw, object_hook=_decode, raw=False)
        endpoint = req.get("endpoint", "get_action")
        self.requests.append(endpoint)
        if endpoint == "ping":
            return {"status": "ok", "message": "Server is running"}, None
        if endpoint == "rplat_info" and self.profile:
            info = {"identity": self.identity}
            if self.server_version is not None:
                info["server_version"] = self.server_version
            return {**info, **self.info_extra}, None
        if endpoint == "get_modality_config":
            return self.modality_config(), None
        if endpoint == "reset":
            self.policy.reset()
            self.resets += 1
            return {}, None
        if endpoint == "get_action":
            self.calls += 1
            fault = None
            if self.fault is not None and self.fault_at in (None, self.calls):
                fault, self.fault, self.fault_at = self.fault, None, None
            if fault == "error":
                return {"error": "fake failure"}, fault
            return self._get_action(req.get("data") or {}, fault), fault
        return {"error": f"Unknown endpoint: {endpoint}"}, None

    def _serve(self) -> None:
        s = self._sock
        while not self.closing.is_set():
            try:
                if not s.poll(50):
                    continue
                raw = s.recv()
            except zmq.ZMQError:
                return
            try:
                result, fault = self._handle(raw)
                body = self.pack(result)
            except Exception as e:  # noqa: BLE001 - as GR00T: the error as a reply
                result, fault, body = None, None, self.pack({"error": str(e)})
            if fault == "replay" and self._last_reply is not None:
                body = self._last_reply
            elif isinstance(result, list):
                self._last_reply = body
            if fault is not None:
                self.fault_sent = time.monotonic()
            if fault == "stall":
                self.closing.wait(self.stall_s)
            try:
                if fault == "multipart":
                    s.send_multipart([body, b""])
                else:
                    s.send(body)
            except zmq.ZMQError:
                return

    def start(self) -> "FakeGr00tServer":
        try:
            self._ctx = zmq.Context()
            self._sock = self._ctx.socket(zmq.REP)
            self._sock.setsockopt(zmq.LINGER, 0)
            if self.address.startswith("ipc://"):  # a given path (a restart on the same address)
                self._sock.bind(self.address)
                self.url = self.address
            elif self.address == "ipc":
                self._dir = tempfile.mkdtemp(prefix="rpg-")
                os.chmod(self._dir, 0o700)
                path = os.path.join(self._dir, "gr00t.sock")
                self._sock.bind(f"ipc://{path}")
                self.url = f"ipc://{path}"
            else:
                host, _, port = self.address.rpartition(":")
                if host != "127.0.0.1":
                    raise ValueError(f"the fake server listens on this machine only, not {self.address!r}")
                if port == "0":
                    p = self._sock.bind_to_random_port(f"tcp://{host}")
                else:
                    self._sock.bind(f"tcp://{host}:{port}")
                    p = int(port)
                self.url = f"tcp://{host}:{p}"
            self._thread = threading.Thread(target=self._serve, name="fake-gr00t-server", daemon=True)
            self._thread.start()
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        self.closing.set()
        thread, self._thread = self._thread, None
        try:
            if thread is not None and thread.ident is not None:
                thread.join(timeout=5)
        finally:
            sock, self._sock = self._sock, None
            if sock is not None:
                sock.close(linger=0)
            ctx, self._ctx = self._ctx, None
            if ctx is not None:
                ctx.term()
            if self._dir is not None:
                shutil.rmtree(self._dir, ignore_errors=True)
                self._dir = None

    def __enter__(self) -> "FakeGr00tServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    from openpi_server import served_policy

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True, help="ipc socket path to bind")
    ap.add_argument("--policy", default="sim6-scripted")
    ap.add_argument("--keys", action="append", default=[], help="ours=modality.key, once per observation")
    ap.add_argument("--action-keys", action="append", default=[], help="key:width, in column order")
    ap.add_argument("--encoding", default="nd", choices=["nd", "as_npy"])
    ap.add_argument("--fault", default=None)
    ap.add_argument("--fault-at", type=int, default=None)
    a = ap.parse_args(argv)
    keys = dict(k.split("=", 1) for k in a.keys)
    action_keys = [(k, int(w)) for k, w in (x.split(":", 1) for x in a.action_keys)]
    server = FakeGr00tServer(served_policy(a.policy), keys, action_keys, encoding=a.encoding)
    server._ctx = zmq.Context()
    server._sock = server._ctx.socket(zmq.REP)
    server._sock.setsockopt(zmq.LINGER, 0)
    server._sock.bind(f"ipc://{a.socket}")
    server.url = f"ipc://{a.socket}"
    server.fault, server.fault_at = a.fault, a.fault_at
    signal.signal(signal.SIGTERM, lambda *_: server.closing.set())
    print(
        f"fake gr00t server {server.url} identity {server.identity} encoding {a.encoding} fault {a.fault} at "
        f"{a.fault_at}",
        flush=True,
    )
    server._thread = threading.Thread(target=server._serve, daemon=True)
    server._thread.start()
    with contextlib.suppress(KeyboardInterrupt):
        while not server.closing.wait(0.2):
            pass
    server.close()
    with contextlib.suppress(OSError):
        os.unlink(a.socket)
    print(
        f"fake gr00t server done: {server.calls} get_action calls, {server.resets} resets, fault sent at "
        f"{server.fault_sent}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
