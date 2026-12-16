"""A fake policy server: serves any ``Policy`` object over rplat-policy-http/2 (``http.py``), in this process.

It stands in for a real policy server (a GPU box) in tests and on simulated stations: the station's own verified
policy behind a real socket, so the remote client, its checks and its timing run for real. Not an adapter (it
registers nothing); ``FAKE = True`` says what it is, and a station config that starts it needs ``allow_fakes``.

    with FakeRemoteServer(policy) as server:            # localhost TCP, a free port
        client = rplat.adapters.policy.http.connect(server.url)
    FakeRemoteServer(policy, address="unix")             # HTTP over a unix socket in a fresh private directory

One request at a time reaches the policy (a lock), as one control loop calls it. Faults for tests, each applying to
the next infer only unless said otherwise: ``delay_s`` (every reply, until changed), ``fail_next`` (a status and body
to answer instead), ``drop_next`` (close the connection without a reply). ``server_version`` and
``artifact_sha256`` are what ``/v1/info`` reports; every infer reply states the identity of the policy that produced
it (``served_identity`` of ``policy``, worked out once per policy object and artifact, so a test that swaps
``policy`` swaps it too).
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import socketserver
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler
from typing import Any

from rplat.adapters.policy.http import decode_request, encode_reply, info_for, served_identity

SERVER_VERSION = "fake_remote/1"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: one connection per client
    server: Any

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - quiet: tests and the demo own stderr
        pass

    def address_string(self) -> str:
        return str(self.client_address or "unix")

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._send(status, json.dumps({"error": message}).encode())

    def _body(self) -> bytes | None:
        """The request body, or ``None`` (a 400 sent, the connection closed) when its length does not check."""
        raw = self.headers.get("Content-Length") or "0"
        n = int(raw) if raw.isdigit() else -1
        if n < 0:
            self.close_connection = True
            self._error(400, f"Content-Length {raw!r} is not a byte count")
            return None
        return self.rfile.read(n) if n > 0 else b""

    def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
        owner = self.server.owner
        if self.path != "/v1/info":
            return self._error(404, f"no route GET {self.path}")
        with owner.lock:
            body = json.dumps(info_for(owner.policy, server_version=owner.server_version,
                                       artifact_sha256=owner.artifact_sha256)).encode()
        self._send(200, body)

    def do_POST(self) -> None:  # noqa: N802
        owner = self.server.owner
        raw = self._body()
        if raw is None:
            return None
        if self.path == "/v1/reset":
            with owner.lock:
                try:
                    owner.policy.reset()
                except Exception as e:  # noqa: BLE001 - the client hears about any failure as a 500
                    return self._error(500, f"{type(e).__name__}: {e}")
                owner.resets += 1
            return self._send(200, b'{"ok":true}')
        if self.path != "/v1/infer":
            return self._error(404, f"no route POST {self.path}")
        with owner.lock:
            if owner.drop_next:
                owner.drop_next = False
                self.close_connection = True
                with contextlib.suppress(OSError):
                    self.connection.shutdown(socket.SHUT_RDWR)
                return None
            if owner.delay_s:
                time.sleep(owner.delay_s)
            if owner.fail_next is not None:
                status, body = owner.fail_next
                owner.fail_next = None
                return self._send(status, body)
            try:
                call_id, inp = decode_request(raw)
                chunk = owner.policy.infer(inp)
            except ValueError as e:  # the policy refused the input, as it would in process
                return self._error(422, f"{type(e).__name__}: {e}")
            except Exception as e:  # noqa: BLE001 - the client hears about any failure as a 500
                return self._error(500, f"{type(e).__name__}: {e}")
            owner.calls += 1
            body = encode_reply(chunk, call_id=call_id, identity=owner.identity())
        self._send(200, body)


class _TCPHandler(_Handler):
    disable_nagle_algorithm = True  # small replies go out at once, never held for a delayed ack


class _TCP(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False


class _Unix(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    block_on_close = False


class FakeRemoteServer:
    """Serves ``policy`` on ``address``: ``"host:port"`` (TCP; port 0 picks a free one) or ``"unix"`` (a socket in a
    new private directory, removed on close). Tests and sim only."""

    FAKE = True

    def __init__(self, policy: Any, *, address: str = "127.0.0.1:0", server_version: str = SERVER_VERSION,
                 artifact_sha256: str | None = None):
        self.policy = policy
        self.address = address
        self.server_version = server_version
        self.artifact_sha256 = artifact_sha256
        self.lock = threading.Lock()
        self.delay_s = 0.0
        self.fail_next: tuple[int, bytes] | None = None
        self.drop_next = False
        self.calls = 0
        self.resets = 0
        self._srv: socketserver.BaseServer | None = None
        self._thread: threading.Thread | None = None
        self._gate = threading.Lock()  # the serve thread commits to serving, or close() stops it first: never both
        self._serving = False
        self._closing = False
        self._dir: str | None = None
        self._identity: tuple[Any, Any, str] | None = None
        self.url = ""

    def start(self) -> "FakeRemoteServer":
        """Listen and serve. Whatever fails or interrupts this (Ctrl-C included) closes what it opened first."""
        if self._srv is not None:
            return self
        try:
            if self.address == "unix":
                self._dir = tempfile.mkdtemp(prefix="rpl-")  # short: a unix socket path has a length limit
                os.chmod(self._dir, 0o700)
                path = os.path.join(self._dir, "policy.sock")
                self._srv = _Unix(path, _Handler)
                self.url = f"unix://{path}"
            else:
                host, _, port = self.address.rpartition(":")
                if host not in ("127.0.0.1", "localhost", "::1"):
                    raise ValueError(f"the fake policy server listens on this machine only, not {self.address!r}")
                self._srv = _TCP((host, int(port)), _TCPHandler)
                self.url = f"http://{host}:{self._srv.server_address[1]}"
            self._srv.owner = self  # type: ignore[attr-defined]
            self._serving = self._closing = False
            self._thread = threading.Thread(target=self._serve, args=(self._srv,), name="fake-policy-server",
                                            daemon=True)
            self._thread.start()
        except BaseException:
            self.close()
            raise
        return self

    def _serve(self, srv: Any) -> None:
        with self._gate:
            if self._closing:  # closed before this thread ran: never serve
                return
            self._serving = True
        srv.serve_forever(poll_interval=0.05)

    def close(self) -> None:
        """Stop serving and remove the socket. Safe on a server that is half started or never started, and never
        blocks on one: shutdown (which waits for the serve loop) runs only when the serve thread committed to it."""
        with self._gate:
            self._closing = True
            serving = self._serving
        srv, self._srv = self._srv, None
        thread, self._thread = self._thread, None
        try:
            if srv is not None:
                if serving:
                    srv.shutdown()
                srv.server_close()
            if thread is not None and thread.ident is not None:
                thread.join(timeout=5)
        finally:
            if self._dir is not None:
                shutil.rmtree(self._dir, ignore_errors=True)
                self._dir = None

    def identity(self) -> str:
        """``served_identity`` of the policy served now (hashed once per policy object and artifact)."""
        key = (id(self.policy), self.artifact_sha256)
        if self._identity is None or self._identity[0] != key or self._identity[1] is not self.policy:
            self._identity = (key, self.policy, served_identity(self.policy, self.artifact_sha256))
        return self._identity[2]

    @property
    def running(self) -> bool:
        return self._srv is not None

    def __enter__(self) -> "FakeRemoteServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()
