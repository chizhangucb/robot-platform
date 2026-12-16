"""The station agent (B07): the control loop runs here, on the station, and a sync worker sends what it records to the
shared server beside it (ADR 0003).

``rplat agent run`` runs a session exactly as ``rplat run`` does (``rplat.station.loop.run_sim_session``, unchanged)
while a worker process syncs. The loop never touches the network or the outbox: everything it makes goes to the
station's own stores first, and the worker reads those and sends what the server lacks (``rplat.store.sync``). The
worker is its own process, so nothing it does (hashing, the database driver, a server that hangs) can hold the
interpreter lock the loop needs.

The worker, one per station (it holds the outbox lock for its life):

1. starts, takes the lock, says ``ready`` on its stdout and closes it; the agent starts the session only after
   that, and refuses (nothing moves) if the worker cannot start;
2. scans and pushes every ``interval_s`` while the session runs; a server that cannot be reached leaves everything
   pending, and the next pass connects again;
3. when its stdin closes (the agent's session is over, or the agent died) drains for up to ``wait_s``, then exits:
   0 everything is on the server, 3 something is still buffered (run ``rplat agent sync`` later), 4 the server
   refused something (``rplat agent status`` says what and why), 2 it could not start.

A stop signal ends it between store calls (``stop_signals.whole``); whatever it had not marked sent is sent again by
the next sync, and the server takes an equal copy as a no-op.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rplat import stop_signals

EXIT_SYNCED, EXIT_CONFIG, EXIT_BUFFERED, EXIT_REFUSED = 0, 2, 3, 4
READY = "ready"
READY_TIMEOUT_S = 60.0  # how long the agent waits for its worker to start (imports, opening the stores)
STOP_GRACE_S = 10.0  # after a stop: how long the worker gets to end on its own before it is killed
#: the worker's CPU niceness: lowest priority, so on a station with few cores its hashing and copying wait for the
#: control loop, never the other way round (on Linux the I/O priority follows it under CFQ and BFQ)
WORKER_NICE = 19


def worker_log(home: str | Path) -> Path:
    return Path(home) / "agent" / "worker.log"


@dataclass
class Worker:
    """A running sync worker this process started. Only its own pid is ever signalled."""

    proc: subprocess.Popen
    log: Path
    started_ns: int

    def finish(self, timeout_s: float) -> int:
        """The session is over: close the worker's stdin (it drains, then exits) and wait for it. Past
        ``timeout_s`` it is stopped (SIGTERM, then SIGKILL). Returns its exit status."""
        with contextlib.suppress(OSError):
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        try:
            return self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return self.stop()

    def stop(self) -> int:
        """End the worker now: SIGTERM (it stops between store calls), SIGKILL after ``STOP_GRACE_S``."""
        if self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                self.proc.terminate()
            try:
                return self.proc.wait(timeout=STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    self.proc.kill()
        return self.proc.wait()

    def tail(self, n: int = 20) -> str:
        try:
            return "\n".join(self.log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except OSError:
            return ""


class WorkerFailed(RuntimeError):
    """The sync worker did not start; nothing was run."""


def start_worker(home: str | Path, server: str | Path, *, interval_s: float, wait_s: float,
                 ready_timeout_s: float = READY_TIMEOUT_S) -> Worker:
    """Start the sync worker for the station at ``home`` and wait until it holds the outbox lock. ``WorkerFailed``
    (with its log) if it exits or does not say ready in time; it is stopped first."""
    log = worker_log(home)
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", __name__, "--server", str(Path(server).resolve()),
           "--home", str(Path(home).resolve()), "--interval-s", repr(float(interval_s)),
           "--wait-s", repr(float(wait_s))]
    with open(log, "ab") as out:
        out.write(f"--- worker started {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n".encode())
        out.flush()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=out)
    w = Worker(proc, log, time.time_ns())
    line = b""
    end = time.monotonic() + ready_timeout_s
    assert proc.stdout is not None
    try:
        while time.monotonic() < end:
            r, _, _ = select.select([proc.stdout], [], [], max(0.0, min(0.5, end - time.monotonic())))
            if r:
                line = proc.stdout.readline()
                break
            if proc.poll() is not None:
                break
    finally:
        proc.stdout.close()
    if line.strip() != READY.encode():
        code = w.stop()
        raise WorkerFailed(f"the sync worker did not start (exit {code}); nothing was run. Its log ({log}):\n"
                           f"{w.tail()}")
    return w


def _stdin_closed(timeout_s: float) -> bool:
    """Wait up to ``timeout_s`` for this process's stdin to close (the agent's session is over, or it died)."""
    try:
        r, _, _ = select.select([sys.stdin.buffer], [], [], max(0.0, timeout_s))
    except (OSError, ValueError):
        return True
    if not r:
        return False
    return os.read(sys.stdin.fileno(), 4096) == b""


def follow(syncer: Any, *, interval_s: float, wait_s: float, finished: Callable[[float], bool],
           say: Callable[[str], None] = lambda m: None) -> Any:
    """Scan and push every ``interval_s`` until ``finished(timeout)`` says the run is over, then drain for up to
    ``wait_s``. Returns the drain's report. ``say`` gets a line for each pass that sent or refused something, and
    one line each time the server goes away or comes back (not one per pass while it stays away)."""
    last: dict[str, str | None] = {"stopped": None}

    def tell(p: Any) -> None:
        if p is None:
            return
        if p.stopped != last["stopped"] and not (p.stopped or "").startswith("out of time"):
            say(f"pass stopped: {p.stopped}" if p.stopped else "server reachable again")
            last["stopped"] = p.stopped
        if p.records or p.blobs or p.refused:
            say(f"sent {p.records} records and {p.blobs} files ({p.bytes} bytes), refused {p.refused}")

    while not finished(0.0):
        syncer.scan()
        tell(syncer.push())
        if finished(interval_s):
            break
    say("session over: draining what is left")
    return syncer.drain(wait_s, interval_s=interval_s, on_pass=tell)


def _now() -> str:
    return time.strftime("%H:%M:%S")


def _say(msg: str) -> None:
    sys.stderr.write(msg.rstrip("\n") + "\n")
    sys.stderr.flush()


def worker_main(argv: list[str] | None = None) -> int:
    """The worker process (see the module text). Reports go to stderr (the worker log)."""
    ap = argparse.ArgumentParser(prog="rplat-sync-worker")
    ap.add_argument("--server", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--interval-s", type=float, required=True)
    ap.add_argument("--wait-s", type=float, required=True)
    a = ap.parse_args(argv)
    with contextlib.suppress(OSError):  # raising its own niceness is always allowed; a failure leaves it as is
        os.nice(WORKER_NICE - os.nice(0))
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform
    from rplat.station.buffer import BufferBusy, Outbox, outbox_path
    from rplat.store.sync import ServerSpec, Syncer, SyncRefused

    with stop_signals.as_interrupt(), stop_signals.watching():
        try:
            station = Platform(Config.load())
            if os.path.realpath(station.home) != os.path.realpath(a.home):
                _say(f"refused: this process's station home is {station.home}, the agent's is {a.home}; the worker "
                     "runs with the agent's working directory and environment")
                return EXIT_CONFIG
            spec = ServerSpec.load(a.server)
            if (why := spec.problem_with(station)) is not None:
                raise SyncRefused(f"not a sync target: {why}")
            outbox = Outbox(outbox_path(station.home))
            with outbox.lock():
                syncer = Syncer.for_spec(station, outbox, spec)
                sys.stdout.write(READY + "\n")
                sys.stdout.flush()
                sys.stdout.close()
                _say(f"syncing to {spec.label} every {a.interval_s:g} s")
                rep = follow(syncer, interval_s=a.interval_s, wait_s=a.wait_s, finished=_stdin_closed,
                             say=lambda m: _say(f"{_now()} {m}"))
            _say(json.dumps(rep.to_dict(), sort_keys=True))
            return rep.exit_code
        except (ConfigError, SyncRefused, BufferBusy) as e:
            _say(f"refused: {e}")
            return EXIT_CONFIG
        except KeyboardInterrupt as e:
            _say(f"stopped: {type(e).__name__}; what was not marked sent goes with the next sync")
            return stop_signals.exit_code(e)


def sync_summary(outbox: Any, server_id: str, since_ns: int | None = None) -> dict[str, Any]:
    """Where the outbox stands for one server, and what the sync runs since ``since_ns`` sent and how fast."""
    from rplat.station.buffer import PENDING, REFUSED

    runs = [r for r in outbox.runs(server_id, last=10_000) if since_ns is None or r["started_ns"] >= since_ns]
    secs = sum(r["seconds"] for r in runs)
    nbytes = sum(r["bytes"] for r in runs)
    recs = sum(r["records"] for r in runs)
    return {"server": server_id, "counts": outbox.counts(server_id), "unconfirmed": outbox.unconfirmed(server_id),
            "pending": [{"item": r.item.key, "why": r.why} for r in outbox.rows(server_id, PENDING)[:20]],
            "refused": [{"item": r.item.key, "why": r.why} for r in outbox.rows(server_id, REFUSED)[:20]],
            "sent": {"passes": len(runs), "records": recs, "blobs": sum(r["blobs"] for r in runs), "bytes": nbytes,
                     "sending_s": round(secs, 3), "bytes_per_s": round(nbytes / secs, 1) if secs > 0 else None,
                     "records_per_s": round(recs / secs, 1) if secs > 0 else None}}


if __name__ == "__main__":
    sys.exit(worker_main())
