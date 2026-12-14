"""local: jobs as subprocesses on this machine, each with a time cap, its exit status recorded.

Every job runs in its own process group with its output in a log file under the adapter's root. A watcher thread
per job waits for it: past ``max_seconds`` it stops the whole group (SIGTERM, then SIGKILL after a grace) and the
job ends ``failed`` with the timeout named, whether or not anyone is polling. A job's ``detail`` always states how
it ended: ``exit status N``, ``killed by signal N``, ``timed out after S s`` or ``cancelled``. Nothing is charged:
local jobs are free, so the estimate is zero and the cap never refuses one. Jobs still running when the process
exits are stopped.
"""
from __future__ import annotations

import atexit
import contextlib
import math
import os
import secrets
import signal
import subprocess
import tempfile
import threading
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rplat.slots import Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

GRACE_S = 2.0  # after SIGTERM, how long a job has before SIGKILL
_LIVE: "weakref.WeakSet[LocalCompute]" = weakref.WeakSet()


@dataclass
class _Job:
    spec: JobSpec
    proc: subprocess.Popen
    log: Path
    started: float
    state: str = "running"
    detail: str = ""
    returncode: int | None = None
    done: threading.Event = field(default_factory=threading.Event)


def _stop_group(proc: subprocess.Popen) -> None:
    """SIGTERM to the job's whole process group, SIGKILL after the grace, then reap it."""
    for sig, wait in ((signal.SIGTERM, GRACE_S), (signal.SIGKILL, 10.0)):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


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
        with open(log, "wb") as out:
            proc = subprocess.Popen(list(job.command), cwd=job.workdir or str(d), env=env, stdout=out,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        j = _Job(job, proc, log, time.monotonic())
        with self._lock:
            self._jobs[jid] = j
        threading.Thread(target=self._watch, args=(jid, j), name=f"rplat-job-{jid}", daemon=True).start()
        return jid

    def _watch(self, jid: str, j: _Job) -> None:
        """Wait for the job; past its cap, stop its group. Records how it ended, once."""
        try:
            rc = j.proc.wait(timeout=j.spec.max_seconds)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            _stop_group(j.proc)
            rc = j.proc.returncode
        with self._lock:
            if j.state == "running":
                j.returncode = rc
                if timed_out:
                    j.state = "failed"
                    j.detail = f"timed out after {j.spec.max_seconds:g} s (its cap): stopped, exit status {rc}"
                elif rc == 0:
                    j.state, j.detail = "succeeded", "exit status 0"
                elif rc is not None and rc < 0:
                    j.state, j.detail = "failed", f"killed by signal {-rc}"
                else:
                    j.state, j.detail = "failed", f"exit status {rc}"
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
            state = j.state
        if state != "running" and not j.done.is_set():
            j.done.wait(15.0)  # a cancel is reaping it: report it once it is gone
        with self._lock:  # read again: the reaper writes the exit status into the detail
            return JobStatus(job_id, j.state, 0.0, j.detail)

    def wait(self, job_id: str, timeout: float = 60.0, poll: float = 0.05) -> JobStatus:
        j = self._job(job_id)
        if not j.done.wait(timeout):
            raise TimeoutError(f"job {job_id} still {j.state} after {timeout} s")
        return self.status(job_id)

    def cancel(self, job_id: str) -> JobStatus:
        j = self._job(job_id)
        with self._lock:
            mine = j.state == "running"
            if mine:
                j.state, j.detail = "cancelled", "cancelled: stopped"
        if mine:
            _stop_group(j.proc)
            with self._lock:
                j.returncode = j.proc.returncode
                j.detail = f"cancelled: stopped, exit status {j.returncode}"
        j.done.wait(15.0)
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
