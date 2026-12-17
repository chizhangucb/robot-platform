"""Serving the cell tools over stdio or HTTP so that a stop signal stops the server (ADR 0021).

A run (``run_task_v1``, ``run_skill_v1``) goes on a worker thread; the main thread runs the server's event loop. A
stop signal (Ctrl-C, SIGTERM, SIGHUP) works in three steps, each on its own thread:

1. The stop thread latches every armed System 0 at once (``rplat.stop_signals``). The run records the stop event
   itself and ends, sealed with its ``episode_end`` (``rplat.station.loop``), and its call is answered and logged.
2. The main thread runs our handler at its next bytecode: it never sits in one wait longer than ``TICK_S`` (the
   stdin reader below, uvicorn's own tick), so this comes within about that. The handler's effect is
   ``StopRequest``: it notes the signal, nothing more.
3. The server refuses every call from then on (logged) and ends once what it took is answered: stdio reads no
   further line and ends its input once each request read is answered; HTTP waits until no request is being
   answered (an event stream aside), then shuts uvicorn down gracefully. A second signal forces it.

Our handlers stay in charge for the whole serve: uvicorn is run without its own signal handlers (it would swap in
its own for SIGINT and SIGTERM inside our scope, so the stop's follow-ups waited for its shutdown), and stdio is read
here, not on a worker thread blocked in ``readline`` that no stop can end.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import time
from collections.abc import Iterator
from typing import Any

#: the longest the main thread waits in one call while serving: a stop signal's handler runs within about this
TICK_S = 0.05
#: how long uvicorn waits for open connections (a client's event stream) after a stop before it cancels them
HTTP_GRACE_S = 5.0
#: the signals that stop a serve (SIGQUIT keeps its default: a core dump for debugging)
SERVE_STOP_SIGNALS = tuple(getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n))


class StopRequest:
    """A stop signal's effect on a serve, run by our stop handler after the latch: the first signal asks the server
    to stop (answer what is running, take nothing new), a second forces it. Only flags: it runs in a signal
    handler."""

    def __init__(self) -> None:
        self.signum: int | None = None
        self.force = False

    def __call__(self, signum: int, frame: Any) -> None:
        if self.signum is None:
            self.signum = int(signum)
        else:
            self.force = True

    @property
    def name(self) -> str | None:
        return None if self.signum is None else signal.Signals(self.signum).name

    @contextlib.contextmanager
    def installed(self) -> Iterator[StopRequest]:
        """This as the handler of every serve stop signal, the previous ones put back after. Open it outside
        ``stop_signals.watching()``: the scope then keeps it as each signal's effect, after the latch. An ignored
        signal (``nohup``) stays ignored. Main thread only."""
        old: dict[int, Any] = {}
        try:
            for s in SERVE_STOP_SIGNALS:
                prev = signal.getsignal(s)
                if prev == signal.SIG_IGN or prev is None:
                    continue
                old[s] = prev
                signal.signal(s, self)
            yield self
        finally:
            for s, prev in reversed(list(old.items())):
                signal.signal(s, prev)


#: after a stop, how long the stdio server waits for the calls it took to be answered before it ends anyway
STOP_ANSWER_S = 30.0


class _Pending:
    """The ids of requests read from the wire and not yet answered: after a stop, input ends only once each one
    is (the MCP session cancels what is still running when its input ends)."""

    def __init__(self) -> None:
        self.ids: set[Any] = set()

    def read(self, line: bytes) -> None:
        import json

        try:
            msg = json.loads(line)
        except ValueError:
            return
        for m in msg if isinstance(msg, list) else [msg]:
            if isinstance(m, dict) and "method" in m and m.get("id") is not None:
                self.ids.add(_hashable(m["id"]))

    def answered(self, message: Any) -> None:
        m = getattr(message, "root", message)
        if getattr(m, "method", None) is None and getattr(m, "id", None) is not None:
            self.ids.discard(_hashable(m.id))


def _hashable(x: Any) -> Any:
    return x if isinstance(x, (str, int)) else repr(x)


class _Answers:
    """The session's write stream, noting each answer as it is handed to the stdout writer."""

    def __init__(self, inner: Any, pending: _Pending):
        self._inner, self._pending = inner, pending

    async def send(self, item: Any) -> None:
        await self._inner.send(item)
        self._pending.answered(getattr(item, "message", item))

    async def __aenter__(self) -> _Answers:
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        return await self._inner.__aexit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class StdinLines:
    """The wire's lines from a private copy of fd 0 (fd 0 itself points at the null device meanwhile, so nothing
    else reads the wire). Read on the event loop, never on a worker thread: each wait for input lasts at most
    ``TICK_S``, so the main thread runs Python (our signal handler) that often, and once a stop has come the input
    ends for the session (``StopAsyncIteration``) while the calls it already took are answered."""

    def __init__(self, stop: StopRequest, fd: int = 0):
        self.stop, self._fd = stop, fd
        self.pending = _Pending()
        self._private: int | None = None
        self._buf = b""
        self._eof = False
        self._stopped_at: float | None = None

    def __enter__(self) -> StdinLines:
        self._private = fcntl.fcntl(self._fd, fcntl.F_DUPFD_CLOEXEC, 3)
        null = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(null, self._fd)
        finally:
            os.close(null)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._private is not None:
            try:
                os.dup2(self._private, self._fd)
            finally:
                os.close(self._private)
                self._private = None

    def __aiter__(self) -> StdinLines:
        return self

    async def __anext__(self) -> str:
        import anyio

        assert self._private is not None, "StdinLines is read inside its with block"
        while True:
            if self.stop.signum is not None:  # a stop: no further call is read; input ends once the taken are answered
                if self._stopped_at is None:
                    self._stopped_at = time.monotonic()
                if self.pending.ids and not self.stop.force and time.monotonic() - self._stopped_at < STOP_ANSWER_S:
                    await anyio.sleep(TICK_S)
                    continue
                raise StopAsyncIteration
            i = self._buf.find(b"\n")
            if i >= 0:
                line, self._buf = self._buf[:i + 1], self._buf[i + 1:]
                self.pending.read(line)
                return line.decode("utf-8", "replace")
            if self._eof:
                if self._buf:
                    line, self._buf = self._buf, b""
                    self.pending.read(line)
                    return line.decode("utf-8", "replace")
                raise StopAsyncIteration
            ready = False
            with anyio.move_on_after(TICK_S):
                await anyio.wait_readable(self._private)
                ready = True
            if ready:
                chunk = os.read(self._private, 65536)
                self._eof = not chunk
                self._buf += chunk


async def serve_stdio(srv: Any, stop: StopRequest) -> None:
    """Serve ``srv`` (an ``MCPServer``) over stdin and stdout until the input ends or a stop signal comes; what is
    running when the stop comes is answered first."""
    import anyio
    from mcp.server.stdio import stdio_server

    low = getattr(srv, "_lowlevel_server", None)
    if low is None:  # the MCP library changed: refuse rather than serve with no way to stop
        raise RuntimeError("this MCP library has no low-level server to serve stdio on: cannot serve with a stop path")
    if stop.signum is not None:
        return
    with StdinLines(stop) as lines:
        async with stdio_server(stdin=lines) as (read_stream, write_stream):  # type: ignore[arg-type]
            async with anyio.create_task_group() as tg:
                async def forced() -> None:
                    while not stop.force:
                        await anyio.sleep(TICK_S)
                    tg.cancel_scope.cancel()

                tg.start_soon(forced)
                await low.run(read_stream, _Answers(write_stream, lines.pending), low.create_initialization_options())
                tg.cancel_scope.cancel()


class _Requests:
    """ASGI wrapper counting the requests being answered, an event stream (GET) aside: a tool call's POST ends
    only once its answer has gone out, so a stop waits for none to be left before uvicorn closes."""

    def __init__(self, app: Any):
        self.app, self.open = app, 0

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") == "GET":
            await self.app(scope, receive, send)
            return
        self.open += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.open -= 1


def _quiet_server(config: Any) -> Any:
    import uvicorn

    class Server(uvicorn.Server):
        """uvicorn with no signal handlers of its own: ours stay in charge (``StopRequest`` asks it to stop)."""

        @contextlib.contextmanager
        def capture_signals(self) -> Iterator[None]:
            yield

    return Server(config)


async def serve_http(srv: Any, stop: StopRequest, *, host: str, port: int) -> None:
    """Serve ``srv`` over streamable HTTP on ``host:port`` until a stop signal comes, then shut down gracefully:
    no new connection, what is running answered, open streams closed after ``HTTP_GRACE_S``."""
    import anyio
    import uvicorn

    if stop.signum is not None:
        return
    app = _Requests(srv.streamable_http_app(host=host))
    config = uvicorn.Config(app, host=host, port=port, lifespan="on", log_level=srv.settings.log_level.lower(),
                            timeout_graceful_shutdown=HTTP_GRACE_S)
    server = _quiet_server(config)
    async with anyio.create_task_group() as tg:
        async def watch() -> None:
            while stop.signum is None:
                await anyio.sleep(TICK_S)
            t0 = time.monotonic()  # calls from here are refused (``CellToolServer.closing``); taken ones answered
            while app.open and not stop.force and time.monotonic() - t0 < STOP_ANSWER_S:
                await anyio.sleep(TICK_S)
            server.should_exit = True
            while not stop.force:
                await anyio.sleep(TICK_S)
            server.force_exit = True

        tg.start_soon(watch)
        try:
            await server.serve()
        finally:
            tg.cancel_scope.cancel()
