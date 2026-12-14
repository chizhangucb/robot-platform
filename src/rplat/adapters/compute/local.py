"""local: jobs as subprocesses on this machine, each with a time cap, its exit status recorded.

Every job runs in its own process group (its own session) with its output in a log file under the adapter's root.
A job is over only when every process in its group is gone:

- A watcher thread per job waits for it. Past ``max_seconds``, on ``cancel``, or when the job's first process exits
  while others it started still run, it stops the whole group: SIGTERM, ``GRACE_S`` seconds, SIGKILL, then it
  checks the group is empty. Only then does it record how the job ended, once: ``exit status N``, ``killed by signal
  N``, ``timed out after S s`` or ``cancelled``. Until then ``status`` says ``running`` and names the stop in
  progress; a group that will not go stays ``running`` (SIGKILL resent each second) and says so.
- The job's first process is a small supervisor (``SUPERVISOR``) that runs the command in the group and holds the
  read end of a pipe whose only write end is in the process that submitted the job. If that process dies by any
  means (SIGTERM, SIGKILL, a crash), the pipe closes and the supervisor stops the group the same way. Jobs still
  running when the process exits normally are stopped by ``atexit`` too.

Limit: a job process that leaves its group on purpose (``setsid``) is not followed. Nothing is charged: local jobs
are free, so the estimate is zero and the cap never refuses one.
"""
from __future__ import annotations

import atexit
import contextlib
import math
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rplat.slots import Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

GRACE_S = 2.0  # after SIGTERM, how long a job's group has before SIGKILL
KILL_WAIT_S = 10.0  # after SIGKILL, how long before the group is reported as not going away
_LIVE: "weakref.WeakSet[LocalCompute]" = weakref.WeakSet()

#: The job's first process: runs the command in this process group and passes its exit status on. It holds the
#: read end of a pipe from the process that submitted the job; end of file there means that process is gone, and the
#: supervisor stops the whole group (SIGTERM, the grace, SIGKILL). It ignores the group's SIGTERM itself (a caught
#: signal, so the command still gets the default) and waits for the command, so a cancel reaches the command.
SUPERVISOR = r"""
import os, signal, subprocess, sys, threading, time
fd, grace = int(sys.argv[1]), float(sys.argv[2])
cmd = sys.argv[4:]
signal.signal(signal.SIGTERM, lambda *a: None)
signal.signal(signal.SIGINT, lambda *a: None)
child = subprocess.Popen(cmd)
owner_gone = threading.Event()
def watch_owner():
    try:
        while os.read(fd, 64):
            pass
    except OSError:
        pass
    owner_gone.set()
    try:
        os.killpg(0, signal.SIGTERM)
    except OSError:
        pass
    end = time.monotonic() + grace
    while child.returncode is None and time.monotonic() < end:
        time.sleep(0.02)
    os.killpg(0, signal.SIGKILL)
t = threading.Thread(target=watch_owner, daemon=True)
t.start()
rc = child.wait()
if owner_gone.is_set():
    t.join()
if rc < 0:
    if -rc in (signal.SIGTERM, signal.SIGINT):
        signal.signal(-rc, signal.SIG_DFL)
    os.kill(os.getpid(), -rc)
    time.sleep(1)
sys.exit(rc if rc >= 0 else 128 - rc)
"""


@dataclass
class _Job:
    spec: JobSpec
    proc: subprocess.Popen
    log: Path
    started: float
    owner_fd: int  # write end of the supervisor's pipe: closed only once the group is gone
    state: str = "running"
    detail: str = ""
    returncode: int | None = None
    stop: threading.Event = field(default_factory=threading.Event)  # a cancel asks the watcher to stop the group
    done: threading.Event = field(default_factory=threading.Event)  # set once the state is final


def _signal_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def _group_gone(proc: subprocess.Popen) -> bool:
    """True once the job's first process is reaped and no process is left in its group."""
    if proc.poll() is None:
        return False
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # a process with that group id exists
        return False
    return False


def _wait_gone(proc: subprocess.Popen, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while True:
        if _group_gone(proc):
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.01)


def _stop_group(proc: subprocess.Popen) -> bool:
    """SIGTERM to the job's whole process group, ``GRACE_S`` for it to go, then SIGKILL. True once the group is
    confirmed empty, False if processes are still in it ``KILL_WAIT_S`` after SIGKILL."""
    _signal_group(proc.pid, signal.SIGTERM)
    if _wait_gone(proc, GRACE_S):
        return True
    _signal_group(proc.pid, signal.SIGKILL)
    return _wait_gone(proc, KILL_WAIT_S)


@register("compute", "local")
class LocalCompute(Compute):
    """Subprocesses on this machine: a time cap per job, exit status recorded, free."""

    CAPABILITIES = frozenset()

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else Path(tempfile.mkdtemp(prefix="rplat-jobs-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        _LIVE.add(self)

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["LocalCompute"]:
        c = cls(root=Path(workdir) / "jobs")
        try:
            yield c
        finally:
            c.stop_all()

    def estimate(self, job: JobSpec) -> CostEstimate:
        return CostEstimate(0.0, "estimate", "runs on this machine: no charge")

    def submit(self, job: JobSpec) -> str:
        if not job.command or not all(isinstance(c, str) and c for c in job.command):
            raise ValueError("a job needs a command of non-empty strings")
        ms = job.max_seconds
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not (math.isfinite(ms) and ms > 0):
            raise ValueError(f"max_seconds must be a finite number > 0, got {ms!r}")
        cap = job.max_cost_usd
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not (math.isfinite(cap) and cap >= 0):
            raise ValueError(f"max_cost_usd must be a finite number >= 0, got {cap!r}")
        est = self.estimate(job)
        if est.usd > cap:
            raise OverBudget(f"job {job.name!r} is estimated at {est.usd} USD, above its cap {cap}")
        if job.gpu:
            raise ValueError(f"job {job.name!r} asks for a GPU ({job.gpu}); local compute has none")
        jid = f"local-{secrets.token_hex(6)}"
        d = self.root / jid
        d.mkdir(parents=True)
        log = d / "job.log"
        env = {**os.environ, **dict(job.env)}
        r, w = os.pipe()  # both ends not inherited; only r is passed, to the supervisor
        try:
            with open(log, "wb") as out:
                proc = subprocess.Popen([sys.executable, "-c", SUPERVISOR, str(r), repr(GRACE_S), "--",
                                         *job.command], cwd=job.workdir or str(d), env=env, stdout=out,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                        pass_fds=(r,))
        except BaseException:
            os.close(w)
            raise
        finally:
            os.close(r)
        j = _Job(job, proc, log, time.monotonic(), w)
        with self._lock:
            self._jobs[jid] = j
        threading.Thread(target=self._watch, args=(jid, j), name=f"rplat-job-{jid}", daemon=True).start()
        return jid

    def _watch(self, jid: str, j: _Job) -> None:
        """Wait for the job to exit, its cap or a cancel; stop whatever is left of its group; record how it ended,
        once, only after the group is gone."""
        deadline = j.started + j.spec.max_seconds
        why = "exited"
        while j.proc.poll() is None:
            if j.stop.is_set():
                why = "cancelled"
                break
            left = deadline - time.monotonic()
            if left <= 0:
                why = "timed out"
                break
            j.stop.wait(min(0.05, left))
        if why == "exited" and j.stop.is_set() and not _group_gone(j.proc):
            why = "cancelled"  # it exited, but a cancel arrived while processes it started still run
        stragglers = why == "exited" and not _group_gone(j.proc)
        if why != "exited" or stragglers:
            with self._lock:
                said = {"cancelled": "cancel requested", "timed out": f"past its {j.spec.max_seconds:g} s cap"}
                j.detail = f"{'left processes running' if stragglers else said[why]}: stopping its process group"
        gone = _group_gone(j.proc) or _stop_group(j.proc)
        while not gone:  # never report an end while a process of the job is alive
            with self._lock:
                j.detail = (f"{why}: process group {j.proc.pid} still has processes after SIGKILL; "
                            "retrying each second")
            _signal_group(j.proc.pid, signal.SIGKILL)
            gone = _wait_gone(j.proc, 1.0)
        rc = j.proc.returncode
        with self._lock:
            j.returncode = rc
            if why == "cancelled":
                j.state, j.detail = "cancelled", f"cancelled: process group stopped, exit status {rc}"
            elif why == "timed out":
                j.state = "failed"
                j.detail = f"timed out after {j.spec.max_seconds:g} s (its cap): process group stopped, exit status {rc}"
            elif stragglers:
                j.state = "failed"
                j.detail = (f"exit status {rc}, but processes it started were still running: process group "
                            "stopped")
            elif rc == 0:
                j.state, j.detail = "succeeded", "exit status 0"
            elif rc is not None and rc < 0:
                j.state, j.detail = "failed", f"killed by signal {-rc}"
            else:
                j.state, j.detail = "failed", f"exit status {rc}"
        with contextlib.suppress(OSError):
            os.close(j.owner_fd)
        j.done.set()

    def _job(self, job_id: str) -> _Job:
        with self._lock:
            j = self._jobs.get(job_id)
        if j is None:
            raise KeyError(f"no job {job_id!r}")
        return j

    def status(self, job_id: str) -> JobStatus:
        j = self._job(job_id)
        with self._lock:
            return JobStatus(job_id, j.state, 0.0, j.detail)

    def wait(self, job_id: str, timeout: float = 60.0, poll: float = 0.05) -> JobStatus:
        j = self._job(job_id)
        if not j.done.wait(timeout):
            raise TimeoutError(f"job {job_id} still {j.state} after {timeout} s")
        return self.status(job_id)

    def cancel(self, job_id: str) -> JobStatus:
        """Stop the job's whole group and return its status once it is over. A job that already ended stays as it
        ended. If the group will not go, the status returned says ``running`` and names why."""
        j = self._job(job_id)
        with self._lock:
            if j.state == "running" and not j.stop.is_set():
                j.detail = "cancel requested: stopping its process group"
        j.stop.set()
        j.done.wait(GRACE_S + KILL_WAIT_S + 5.0)
        return self.status(job_id)

    def active(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(k for k, j in self._jobs.items() if j.state == "running")

    def logs(self, job_id: str) -> str:
        j = self._job(job_id)
        try:
            return j.log.read_text(errors="replace")
        except OSError:
            return ""

    def exit_status(self, job_id: str) -> int | None:
        """The job's exit status (negative: the signal that ended it); None while it runs."""
        j = self._job(job_id)
        with self._lock:
            return j.returncode

    def stop_all(self) -> None:
        for jid in self.active():
            self.cancel(jid)


@atexit.register
def _stop_everything() -> None:
    for c in list(_LIVE):
        with contextlib.suppress(Exception):
            c.stop_all()
