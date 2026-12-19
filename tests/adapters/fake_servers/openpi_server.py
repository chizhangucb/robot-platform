"""A fake openpi policy server: serves any rplat ``Policy`` over openpi's wire (a websocket, msgpack with openpi's
ndarray maps, a metadata frame on connect, one reply frame per request, a traceback text frame on failure), speaking
rplat profile 1. In this process (``FakeOpenpiServer``) or as its own (``python openpi_server.py --socket PATH``).

Its codec is written from openpi's ``msgpack_numpy`` and ``websocket_policy_server`` (F04), not taken from the
client, so a codec bug in the client is not mirrored here. Like openpi it runs a fresh handler per connection; the
profile asks a server to keep no policy state across connections, so each connection resets the served policy.

Faults for tests (``fault``, set before a call; it applies to action request number ``fault_at``, or the next one,
and is cleared after): ``huge`` (a 4 MB reply), ``wrong_shape`` (one more action column), ``replay`` (the previous
reply again), ``stall`` (no reply until ``stall_s`` passes or the server closes), ``drop`` (close without a reply),
``text_error`` (a traceback text frame, then close, as openpi does), ``nan``, ``other_identity`` (the reply states
another identity), ``no_echo`` (no call id), ``extra_frame`` (the reply twice). ``fault_sent`` is the monotonic time
the faulty reply went out. ``profile=False`` serves openpi as shipped: metadata ``{}``, no echo.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Mapping
from typing import Any

import msgpack
import numpy as np

from rplat.adapters.policy.http import served_identity
from rplat.slots import PolicyInput

SERVER_VERSION = "fake_openpi/1"
OTHER_IDENTITY = "artifact:" + "e" * 64
HUGE_ROWS = 87_382  # x 6 float64 columns: just over 4 MB


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_pack_array)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_unpack_array)


class FakeOpenpiServer:
    """Serves ``policy`` on ``address``: ``"unix"`` (a socket in a new private directory) or ``"127.0.0.1:0"``.
    ``keys`` maps the policy's observation keys to openpi keys, as the client's do."""

    FAKE = True

    def __init__(
        self,
        policy: Any,
        keys: Mapping[str, str],
        *,
        address: str = "unix",
        artifact_sha256: str | None = None,
        server_version: str | None = SERVER_VERSION,
        profile: bool = True,
        actions_dtype: str = "float64",
    ):
        self.policy = policy
        self.keys = dict(keys)
        self.address = address
        self.identity = served_identity(policy, artifact_sha256)
        self.server_version = server_version
        self.profile = profile
        self.actions_dtype = actions_dtype
        self.metadata: dict | None = None  # sent instead of the profile's, when set
        self.fault: str | None = None
        self.fault_at: int | None = None
        self.fault_sent: float | None = None
        self.stall_s = 5.0
        self.calls = 0
        self.connections = 0
        self.lock = threading.Lock()
        self.closing = threading.Event()
        self._last_reply: bytes | None = None
        self._srv: Any = None
        self._thread: threading.Thread | None = None
        self._dir: str | None = None
        self.url = ""

    # ------------------------------------------------------------ serving

    def _metadata(self) -> dict:
        if self.metadata is not None:
            return self.metadata
        if not self.profile:
            return {}
        md = {"rplat/identity": self.identity}
        if self.server_version is not None:
            md["rplat/server_version"] = self.server_version
        return md

    def _input(self, obs: dict) -> tuple[Any, PolicyInput]:
        call_id = obs.pop("rplat/call_id", None)
        back = {v: k for k, v in self.keys.items()}
        language = {p.key for p in self.policy.observation_spec() if p.kind == "language"}
        observations, instruction = {}, ""
        for k, v in obs.items():
            ours = back.get(k)
            if ours is None:
                raise KeyError(f"unknown observation key {k!r}")
            if ours in language:
                instruction = v
            else:
                observations[ours] = v
        return call_id, PolicyInput(observations=observations, instruction=instruction, time_ns=0)

    def _reply(self, chunk: Any, call_id: Any, fault: str | None) -> dict:
        rows = np.asarray(chunk.data, dtype=self.actions_dtype).reshape(chunk.horizon, len(chunk.names))
        if fault == "huge":
            rows = np.zeros((HUGE_ROWS, rows.shape[1]), dtype=np.float64)
        elif fault == "wrong_shape":
            rows = np.concatenate([rows, rows[:, :1]], axis=1)
        elif fault == "nan":
            rows = rows.copy()
            rows[0, 0] = np.nan
        reply: dict[str, Any] = {"actions": rows, "server_timing": {"infer_ms": 0.1}}
        if self.profile:
            if fault != "no_echo":
                reply["rplat/call_id"] = call_id
            reply["rplat/identity"] = OTHER_IDENTITY if fault == "other_identity" else self.identity
        return reply

    def _handler(self, ws: Any) -> None:
        with self.lock:
            self.connections += 1
            self.policy.reset()  # a fresh handler per connection: no policy state carried across connections
        ws.send(packb(self._metadata()))
        while not self.closing.is_set():
            try:
                raw = ws.recv()
            except Exception:  # noqa: BLE001 - the client went away
                return
            with self.lock:
                self.calls += 1
                fault = None
                if self.fault is not None and self.fault_at in (None, self.calls):
                    fault, self.fault, self.fault_at = self.fault, None, None
                try:
                    call_id, inp = self._input(unpackb(raw))
                    chunk = self.policy.infer(inp)
                    body = packb(self._reply(chunk, call_id, fault))
                except Exception:  # noqa: BLE001 - as openpi: the traceback as text, then close
                    ws.send(traceback.format_exc())
                    ws.close(code=1011, reason="Internal server error. Traceback included in previous frame.")
                    return
                if fault == "replay" and self._last_reply is not None:
                    body = self._last_reply
                self._last_reply = body
            if fault == "stall":
                self.fault_sent = time.monotonic()
                self.closing.wait(self.stall_s)
                return
            if fault == "drop":
                self.fault_sent = time.monotonic()
                ws.socket.close()
                return
            if fault == "text_error":
                self.fault_sent = time.monotonic()
                ws.send("Traceback (most recent call last):\n  fake failure\nRuntimeError: fake")
                ws.close(code=1011, reason="Internal server error. Traceback included in previous frame.")
                return
            if fault is not None:
                self.fault_sent = time.monotonic()
            try:
                ws.send(body)
                if fault == "extra_frame":
                    ws.send(body)
            except Exception:  # noqa: BLE001 - the client refused it and went away (a huge reply)
                return

    def start(self) -> "FakeOpenpiServer":
        """Listen and serve. Whatever fails or interrupts this closes what it opened first."""
        from websockets.sync.server import serve, unix_serve

        try:
            if self.address == "unix":
                self._dir = tempfile.mkdtemp(prefix="rpo-")  # short: unix socket paths have a length limit
                os.chmod(self._dir, 0o700)
                path = os.path.join(self._dir, "openpi.sock")
                self._srv = unix_serve(self._handler, path, compression=None, max_size=None)
                self.url = f"unix://{path}"
            else:
                host, _, port = self.address.rpartition(":")
                if host not in ("127.0.0.1", "::1"):
                    raise ValueError(f"the fake server listens on this machine only, not {self.address!r}")
                self._srv = serve(self._handler, host, int(port), compression=None, max_size=None)
                self.url = f"ws://{host}:{self._srv.socket.getsockname()[1]}"
            self._thread = threading.Thread(target=self._srv.serve_forever, name="fake-openpi-server", daemon=True)
            self._thread.start()
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        self.closing.set()
        srv, self._srv = self._srv, None
        thread, self._thread = self._thread, None
        try:
            if srv is not None:
                srv.shutdown()
            if thread is not None and thread.ident is not None:
                thread.join(timeout=5)
        finally:
            if self._dir is not None:
                shutil.rmtree(self._dir, ignore_errors=True)
                self._dir = None

    def __enter__(self) -> "FakeOpenpiServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------- run as its own process (live proof)


def served_policy(name: str) -> Any:
    """``sim6-scripted``: the station's scripted sim6 baseline at 30 Hz (the policy ``rplat run --policy scripted``
    builds, so the identities agree); any other name: that policy adapter with its defaults."""
    if name == "sim6-scripted":
        from rplat.station.loop import scripted_policy

        return scripted_policy("follower", 30.0)
    from rplat import slots

    p = slots.create("policy", name)
    p.load(None)
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True, help="unix socket path to listen on")
    ap.add_argument("--policy", default="sim6-scripted")
    ap.add_argument("--keys", action="append", default=[], help="ours=openpi, once per observation")
    ap.add_argument("--fault", default=None)
    ap.add_argument("--fault-at", type=int, default=None)
    a = ap.parse_args(argv)
    keys = dict(k.split("=", 1) for k in a.keys)
    server = FakeOpenpiServer(served_policy(a.policy), keys, address="unix")
    from websockets.sync.server import unix_serve

    server._srv = unix_serve(server._handler, a.socket, compression=None, max_size=None)
    server.url = f"unix://{a.socket}"
    server.fault, server.fault_at = a.fault, a.fault_at
    signal.signal(signal.SIGTERM, lambda *_: server.closing.set())
    print(f"fake openpi server {server.url} identity {server.identity} fault {a.fault} at {a.fault_at}", flush=True)
    t = threading.Thread(target=server._srv.serve_forever, daemon=True)
    t.start()
    with contextlib.suppress(KeyboardInterrupt):
        while not server.closing.wait(0.2):
            pass
    server._srv.shutdown()
    with contextlib.suppress(OSError):
        os.unlink(a.socket)
    print(
        f"fake openpi server done: {server.calls} calls, {server.connections} connections, fault sent at "
        f"{server.fault_sent}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
