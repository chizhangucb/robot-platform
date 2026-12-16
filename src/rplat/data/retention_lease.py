"""Leases: how retention tells a live ``apply`` from one that is gone, without guessing from a process id.

Every ``retention apply`` holds a lease for its whole run, named by a run id (``run-<hex>``). Each
``raw_session_deleting`` marker it writes names the lease (``data.lease``: run, host, file). Recovery acts on a
marker only when its lease is *provably* gone. A marker whose lease is live, this process's own included, is never
touched.

Two parts, both held by every apply:

- **File lease** (this host): an exclusive ``flock`` on ``<home>/retention/leases/<run>.lease``, taken before the
  first marker is written and held until the run ends. The OS drops it when the process exits or dies, so on the
  host that wrote the marker the test is exact: a lock another open can take means the run is over. ``flock`` (not
  POSIX ``fcntl`` record locks) conflicts between two opens in one process too.
- **Row lease** (any host, any meta store): an ``Event`` of type ``retention_lease`` in each workspace the run
  writes markers in, ``data``: run, host, pid, ``expires_at_ns``, ``state`` (held, released, taken). The live run
  renews it by compare-and-set every ``TTL_S / 4`` seconds and right before every blob delete. A renewal that finds
  the row changed means another run took it over: the live run stops before deleting (``LeaseLost``). Another run
  may take a row over only when it is released, or its expiry plus ``GRACE_S`` (clock skew) has passed, and only by
  compare-and-set, in the store's own transaction.

Proof that a marker's lease is gone, in order: the run is this process's own (never gone); the marker was written
on this host and its lease file exists (gone if and only if its lock can be taken now, and it is then held while the
marker is acted on); else its lease row (gone if released or expired, and then taken over). Anything else (no row,
a row its run still renews, a lease file that cannot be opened) is not proof: the marker stays and the session
stays fenced. A marker that names no lease at all was not written by an apply that holds one (every apply puts its
lease into a marker before storing it), so no live lease owns it: written by hand, or by a build before leases.
"""
from __future__ import annotations

import json
import os
import platform as _platform
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rplat.schema import Event
from rplat.store.integrity import StaleVersion

LEASE_EVENT = "retention_lease"
#: How long a lease row stays held without a renewal.
TTL_S = 120.0
#: Extra time before another host may take an expired row over: covers clock skew between hosts.
GRACE_S = 60.0
#: The lease clock (real time, never a rule's ``now_ns``). Tests replace it.
clock: Callable[[], int] = time.time_ns
_HELD: set[str] = set()  # run ids this process holds now
_HELD_LOCK = threading.Lock()


class LeaseLost(RuntimeError):
    """This run's lease was taken over by another run: it must stop before it deletes anything more."""


def _host() -> str:
    return _platform.node()


def _flock(fd: int) -> bool:
    """Take an exclusive lock on ``fd`` without waiting. False when another open holds it."""
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _names_locked(path: Path, fd: int) -> bool:
    """Whether ``path`` still names the file open (and locked) as ``fd``: an unlink by name is bound to the file
    whose lock is held (F1), never to whatever the name points at by then."""
    try:
        a, b = os.fstat(fd), os.stat(path)
    except OSError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _with_data(ev: Event, **changes: Any) -> Event:
    return Event.model_validate({**ev.model_dump(), "data": {**ev.data, **changes}})


class Lease:
    """The lease of one retention run. Use as a context manager around the whole run."""

    def __init__(self, ds: Any, *, ttl_s: float = TTL_S, renew: bool = True):
        self.ds = ds
        self.run = f"run-{secrets.token_hex(8)}"
        self.host = _host()
        self.ttl_ns = int(ttl_s * 1e9)
        self.file: Path | None = None
        self._fd: int | None = None
        self._rows: dict[str, str] = {}  # workspace id -> its lease row (event id)
        self._lock = threading.Lock()
        self._lost: str | None = None
        self._stop = threading.Event()
        self._renew = renew
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- holding

    def __enter__(self) -> "Lease":
        home = getattr(self.ds, "home", None)
        if home is not None:
            try:
                import fcntl  # noqa: F401 - POSIX only; elsewhere the row lease alone is used
            except ImportError:
                home = None
        if home is not None:
            d = Path(home) / "retention" / "leases"
            d.mkdir(parents=True, exist_ok=True)
            self.file = d / f"{self.run}.lease"
            self._fd = os.open(self.file, os.O_RDWR | os.O_CREAT, 0o644)
            if not _flock(self._fd):  # a fresh run id: nobody else can hold it
                raise RuntimeError(f"lease file {self.file} is locked by another process")
            os.write(self._fd, json.dumps({"run": self.run, "pid": os.getpid(), "host": self.host}).encode())
        with _HELD_LOCK:
            _HELD.add(self.run)
        if self._renew:
            self._thread = threading.Thread(target=self._renew_loop, name=f"lease-{self.run}", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        with self._lock:
            for ws, rid in self._rows.items():
                try:
                    rec, ver = self.ds.meta.get_versioned(Event, rid)
                    if rec.data.get("run") == self.run and rec.data.get("state") == "held":
                        self.ds.meta.put_expecting(_with_data(rec, state="released", expires_at_ns=clock()), ver)
                except Exception:  # noqa: BLE001 - the row expires on its own; the file lock goes below
                    pass
        with _HELD_LOCK:
            _HELD.discard(self.run)
        if self._fd is not None:
            try:
                if self.file is not None and _names_locked(self.file, self._fd):
                    self.file.unlink(missing_ok=True)  # a later reader falls back to the released row
            finally:
                os.close(self._fd)  # drops the flock
                self._fd = None

    def _renew_loop(self) -> None:
        while not self._stop.wait(self.ttl_ns / 4e9):
            try:
                self.check()
            except LeaseLost:
                return
            except Exception:  # noqa: BLE001 - a store hiccup: the next renewal, or check() before a delete, says
                continue

    def for_marker(self, workspace_id: str) -> dict[str, Any]:
        """What a marker in ``workspace_id`` records about this lease. Writes the workspace's lease row first."""
        with self._lock:
            self._raise_if_lost()
            if workspace_id not in self._rows:
                row = Event(workspace_id=workspace_id, type=LEASE_EVENT, severity="info", data={
                    "run": self.run, "host": self.host, "pid": os.getpid(), "state": "held",
                    "expires_at_ns": clock() + self.ttl_ns})
                self.ds.meta.put(row)
                self._rows[workspace_id] = row.id
        return {"run": self.run, "host": self.host, "file": str(self.file) if self.file else None}

    def _raise_if_lost(self) -> None:
        if self._lost is not None:
            raise LeaseLost(self._lost)

    def check(self) -> None:
        """Renew every lease row by compare-and-set. ``LeaseLost`` if another run took one over (or it was
        changed under this run): stop before deleting anything more."""
        with self._lock:
            self._raise_if_lost()
            for ws, rid in self._rows.items():
                rec, ver = self.ds.meta.get_versioned(Event, rid)
                if rec.data.get("run") != self.run or rec.data.get("state") != "held":
                    self._lost = (f"lease of {self.run} in workspace {ws} is {rec.data.get('state')} by "
                                  f"{rec.data.get('taken_by', 'another run')}: stopped before deleting")
                    raise LeaseLost(self._lost)
                try:
                    self.ds.meta.put_expecting(_with_data(rec, expires_at_ns=clock() + self.ttl_ns), ver)
                except StaleVersion:
                    self._lost = f"lease row of {self.run} in workspace {ws} changed under it: stopped before deleting"
                    raise LeaseLost(self._lost) from None


# ---------------------------------------------------------------- proof that another run's lease is gone


@dataclass
class Gone:
    """Proof that a marker's run is over, held while the marker is acted on (``release`` when done)."""

    run: str
    how: str
    fd: int | None = None

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def sweep_files(ds: Any, me: Lease) -> list[str]:
    """CHI-999: remove the lease files of runs that are over. A run that ends normally removes its own; a killed
    one left its file for good. A file is removed only when all of these hold: it is not ``me``'s and no run of this
    process holds it; no ``raw_session_deleting`` marker names its run (there it is the proof that run is over,
    and recovery uses it first); it names its own run (a run writes that only once it holds the lock, so a file
    still being created is never touched); and its lock can be taken now (the run is over). It is unlinked while
    the lock is held, so a later reader finds no file and falls back to the lease row. Returns the paths removed."""
    home = getattr(ds, "home", None)
    if home is None:
        return []
    d = Path(home) / "retention" / "leases"
    if not d.is_dir():
        return []
    named = {(lease_of(e) or {}).get("run") for e in ds.meta.find(Event, type="raw_session_deleting")}
    removed: list[str] = []
    for f in sorted(d.glob("*.lease")):
        run = f.stem
        with _HELD_LOCK:
            live_here = run in _HELD
        if run == me.run or live_here or run in named:
            continue
        try:
            wrote = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # being created, or not a lease file of a run: left alone
        if not isinstance(wrote, dict) or wrote.get("run") != run:
            continue
        try:
            fd = os.open(f, os.O_RDWR)
        except OSError:
            continue
        try:  # unlinked only while the name is still the locked file and it still names its own run (F1)
            if _flock(fd) and _names_locked(f, fd) and _own_run(fd) == run:
                f.unlink(missing_ok=True)
                removed.append(str(f))
        finally:
            os.close(fd)
    return removed


def _own_run(fd: int) -> str | None:
    """The run a lease file names, read through the open (locked) ``fd``."""
    try:
        got = json.loads(os.pread(fd, 1 << 16, 0).decode("utf-8"))
    except (OSError, ValueError):
        return None
    return got.get("run") if isinstance(got, dict) and isinstance(got.get("run"), str) else None


def lease_of(marker: Event) -> dict[str, Any] | None:
    """The lease a marker names, as plain data, or None when it names none (or names one this cannot read)."""
    info = marker.data.get("lease")
    if isinstance(info, Mapping) and isinstance(info.get("run"), str) and info["run"]:
        return dict(info)
    return None


def prove_gone(ds: Any, marker: Event, me: Lease) -> tuple[Gone | None, str]:
    """``(proof, "")`` when ``marker``'s run is provably over, else ``(None, why not)``. See the module doc."""
    info = lease_of(marker)
    if info is None and "lease" in marker.data:
        return None, f"its lease {marker.data['lease']!r} cannot be read: cannot tell whether its run is live"
    if info is None:  # every apply names its lease in a marker before storing it: no live lease owns this one
        return Gone("", "it names no lease: written by hand or by a build before leases, so no live run owns it"), ""
    run = info["run"]
    if run == me.run:
        return None, f"it is this run's own ({run})"
    with _HELD_LOCK:
        if run in _HELD:
            return None, f"its run {run} is live in this process"
    path = info.get("file")
    if info.get("host") == _host() and isinstance(path, str) and path:
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            pass  # released and removed: the row says how it ended
        except OSError as e:
            return None, f"its lease file {path} cannot be opened ({e}): cannot tell whether {run} is live"
        else:
            if _flock(fd):
                return Gone(run, "its lease file was free: the run ended or died on this host", fd), ""
            os.close(fd)
            return None, f"its run {run} holds its lease file: live on this host"
    rows = [e for e in ds.meta.find(Event, type=LEASE_EVENT, workspace_id=marker.workspace_id)
            if e.data.get("run") == run]
    if not rows:
        return None, f"no lease row of {run} in its workspace: cannot prove the run is over"
    rec, ver = ds.meta.get_versioned(Event, rows[0].id)
    state, exp, now = rec.data.get("state"), rec.data.get("expires_at_ns"), clock()
    expired = isinstance(exp, int) and not isinstance(exp, bool) and now > exp + int(GRACE_S * 1e9)
    if state == "taken" and rec.data.get("taken_by") == me.run:
        return Gone(run, f"this run took its lease row over already ({me.run})"), ""
    if state != "released" and not expired:
        left = (exp - now) / 1e9 if isinstance(exp, int) else float("nan")
        return None, f"its run {run} holds its lease row ({state}, {left:.0f} s to expiry plus {GRACE_S:.0f} s grace)"
    try:
        ds.meta.put_expecting(_with_data(rec, state="taken", taken_by=me.run, expires_at_ns=now + me.ttl_ns), ver)
    except StaleVersion:
        return None, f"the lease row of {run} changed while it was read: another run is on it"
    return Gone(run, f"its lease row was {state if state == 'released' else 'expired'} and is now taken by {me.run}"), ""
