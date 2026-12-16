"""local: jobs as subprocesses on this machine, each with a time cap, its exit status recorded.

Every job runs in its own process group (its own session) with its output in a log file under the adapter's root.
Every process of the job also carries the job's token in its environment (``RPLAT_JOB_TOKEN``). The job's processes
are its group, every process that carries its token, and every descendant of either: a process that leaves the group
(``setsid``, a double fork) is still the job's (``_outside_group``). A job is over only when every one is gone:

- A watcher thread per job waits for it. Past ``max_seconds``, on ``cancel``, or when the job's first process exits
  while others it started still run, it stops every process of the job: SIGTERM, ``GRACE_S`` seconds, SIGKILL,
  then it checks none is left. Only then does it record how the job ended, once: ``exit status N``, ``killed by signal
  N``, ``timed out after S s`` or ``cancelled``. Until then ``status`` says ``running`` and names the stop in
  progress; a group that will not go stays ``running`` (SIGKILL resent each second) and says so.
- The job's first process is a small supervisor (``SUPERVISOR``) that runs the command in the group and holds the
  read end of a pipe whose only write end is in the process that submitted the job. If that process dies by any
  means (SIGTERM, SIGKILL, a crash), the pipe closes and the supervisor stops the job the same way. Jobs still
  running when the process exits normally are stopped by ``atexit`` too.
- A process list that cannot be read (``ps`` missing or failing) never reads as "none left": the job stays
  ``running`` and its status names why.
- The list is read before the group is signalled (a process that left the group is found as a descendant only
  while its parent lives), and every process found is remembered by pid and start time: one that ignores SIGTERM
  and loses its parent still gets SIGKILL, and a pid reused by another process is never counted or signalled (each
  is checked right before its signal). Once the group is seen gone its id is never signalled or listed by again (it
  may be another group's by then). The final status names what was stopped: the group, and each process seen
  outside it.

Limit: a process that leaves the job's group, outlives the job process that started it before any list was read,
and does not carry the job's token is not followed. That is one that cleared or replaced its environment, or, on macOS, a system binary
(``/bin``, ``/usr/bin``) whose environment the OS does not show to other processes. Nothing is charged: local jobs
are free, so the estimate is zero and the cap never refuses one.
"""
from __future__ import annotations

import atexit
import contextlib
import inspect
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
#: every process of a job carries ``RPLAT_JOB_TOKEN=<the job's token>`` in its environment
TOKEN_ENV = "RPLAT_JOB_TOKEN"


def _outside_group(token: str, pgid: int | None) -> dict[int, bytes]:
    """The job's live processes outside its process group ``pgid``, each with its start time (so a later check can
    tell the same process from a new one given its pid): every process whose environment carries the job's token
    (``RPLAT_JOB_TOKEN=<token>``, which ``setsid`` and double forks keep), and every descendant of a group member or
    of such a process, that is not in the group. Zombies and the calling process are left out. A descendant is found
    only while its parent lives: read this before the group is signalled. ``pgid`` None (the group is gone, and its
    id may be another group's now): only the token's processes and their descendants.

    Reads ``/proc`` on Linux and ``ps -E`` elsewhere. Raises (``OSError``, ``subprocess.SubprocessError``,
    ``ValueError``) when the process list cannot be read: the caller must never take that as "none". Self-contained
    (imports inside): ``SUPERVISOR`` runs this same source in the job's first process."""
    import os
    import re
    import subprocess
    import sys

    me = os.getpid()
    procs = {}  # pid -> (ppid, pgid, carries the token, start time)
    if sys.platform.startswith("linux"):
        want = ("RPLAT_JOB_TOKEN=" + token).encode()
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/" + name + "/stat", "rb") as f:
                    stat = f.read()
            except OSError:
                continue  # it ended meanwhile
            fields = stat[stat.rfind(b")") + 2:].split()
            if fields[0] in (b"Z", b"X"):
                continue
            try:
                with open("/proc/" + name + "/environ", "rb") as f:
                    has = want in f.read().split(b"\0")
            except OSError:  # ended meanwhile, or another user's
                has = False
            procs[int(name)] = (int(fields[1]), int(fields[2]), has, fields[19])
    else:
        # ``ps`` runs with an environment that holds no token, so it never names itself
        out = subprocess.run(["ps", "-E", "-ww", "-ax", "-o", "pid=,ppid=,pgid=,stat=,lstart=,command="],
                             env={"PATH": "/bin:/usr/bin"}, stdin=subprocess.DEVNULL, capture_output=True,
                             check=True, timeout=30).stdout
        pat = re.compile(rb"(?:^|\s)RPLAT_JOB_TOKEN=" + re.escape(token.encode()) + rb"(?:\s|$)")
        for line in out.splitlines():
            parts = line.split(None, 9)  # pid ppid pgid stat, the start time (5 words), the command
            if len(parts) < 9 or not (parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit()):
                continue  # not a process line (an environment value with a line break)
            if b"Z" in parts[3]:
                continue
            procs[int(parts[0])] = (int(parts[1]), int(parts[2]), len(parts) == 10 and bool(pat.search(parts[9])),
                                    b" ".join(parts[4:9]))
        if not procs:
            raise ValueError("ps listed no process")
    kids = {}
    for pid, (ppid, _, _, _) in procs.items():
        kids.setdefault(ppid, []).append(pid)
    todo = [pid for pid, (_, pg, has, _) in procs.items() if pg == pgid or has]
    seen = set(todo)
    while todo:
        for c in kids.get(todo.pop(), ()):
            if c not in seen:
                seen.add(c)
                todo.append(c)
    return {p: procs[p][3] for p in seen if procs[p][1] != pgid and p != me}


def _still_running(seen: dict[int, bytes]) -> set[int]:
    """Of ``seen`` (pid -> start time, as ``_outside_group`` read them), those still running as the same process:
    alive, not a zombie, same start time. A pid now held by another process is not one of them. Raises when the
    process list cannot be read."""
    if not seen:
        return set()
    now: dict[int, bytes] = {}
    if sys.platform.startswith("linux"):
        for pid in seen:
            try:
                with open(f"/proc/{pid}/stat", "rb") as f:
                    st = f.read()
            except FileNotFoundError:
                continue
            fields = st[st.rfind(b")") + 2:].split()
            if fields[0] not in (b"Z", b"X"):
                now[pid] = fields[19]
    else:
        out = subprocess.run(["ps", "-ww", "-o", "pid=,stat=,lstart=", "-p", ",".join(map(str, sorted(seen)))],
                             env={"PATH": "/bin:/usr/bin"}, stdin=subprocess.DEVNULL, capture_output=True,
                             timeout=30)
        if out.returncode != 0 and (out.returncode != 1 or out.stdout.strip() or out.stderr.strip()):
            raise OSError(f"ps exited {out.returncode}: {out.stderr.decode(errors='replace').strip()}")
        for line in out.stdout.splitlines():
            parts = line.split()
            if len(parts) == 7 and parts[0].isdigit() and b"Z" not in parts[1]:
                now[int(parts[0])] = b" ".join(parts[2:7])
    return {pid for pid, start in seen.items() if now.get(pid) == start}


#: The job's first process: runs the command in this process group and passes its exit status on. It holds the
#: read end of a pipe from the process that submitted the job; end of file there means that process is gone, and the
#: supervisor stops the whole group (SIGTERM, the grace, SIGKILL), and every process of the job outside it: each is
#: listed before the group is signalled, and one seen at SIGTERM gets SIGKILL too while it is the same process. It
#: ignores the group's SIGTERM itself (a caught signal, so the command still gets the default) and waits for the
#: command, so a cancel reaches the command.
SUPERVISOR = inspect.getsource(_outside_group) + inspect.getsource(_still_running) + r"""
import os, signal, subprocess, sys, threading, time
fd, grace, token = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
cmd = sys.argv[5:]
signal.signal(signal.SIGTERM, lambda *a: None)
signal.signal(signal.SIGINT, lambda *a: None)
child = subprocess.Popen(cmd)
owner_gone = threading.Event()
seen = {}
def signal_outside(sig):
    try:
        pids = set(_outside_group(token, os.getpgrp()).items())
    except Exception:
        pids = set()
    seen.update(pids)
    try:
        pids = {p for p, _ in pids} | _still_running(seen)
    except Exception:
        pids = {p for p, _ in pids}
    for p in pids:
        try:
            os.kill(p, sig)
        except OSError:
            pass
def watch_owner():
    try:
        while os.read(fd, 64):
            pass
    except OSError:
        pass
    owner_gone.set()
    signal_outside(signal.SIGTERM)
    try:
        os.killpg(0, signal.SIGTERM)
    except OSError:
        pass
    end = time.monotonic() + grace
    while child.returncode is None and time.monotonic() < end:
        time.sleep(0.02)
    signal_outside(signal.SIGKILL)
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
    token: str  # carried by every process of the job (``TOKEN_ENV``)
    seen: dict[int, bytes] = field(default_factory=dict)  # every process of the job seen outside its group -> start
    blind: str | None = None  # why the process list could not be read when the job was signalled, if it could not
    group_gone: bool = False  # its group was seen gone: its id is never signalled or listed by again (reuse)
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


def _group_alive(j: "_Job") -> bool:
    """Whether the job's group may still be signalled by its id: False for good once it is seen gone, since the id
    can then name an unrelated group."""
    if not j.group_gone and _group_gone(j.proc):
        j.group_gone = True
    return not j.group_gone


def _outside(j: "_Job", tries: int = 3) -> tuple[set[int], str | None]:
    """(the job's processes outside its group, why that list is unknown or None). Unknown is never "none". A read
    that fails is tried again (``tries`` in all) before it counts as unknown. Every process found is remembered
    (``seen``), and one seen before that still runs is counted even when the list no longer shows it (it left the
    group and the process that started it is gone, so it is nobody's descendant now)."""
    for i in range(tries):
        try:
            found = _outside_group(j.token, j.proc.pid if _group_alive(j) else None)
            j.seen.update(found)
            return set(found) | _still_running(j.seen), None
        except Exception as e:  # noqa: BLE001
            why = f"cannot list its processes ({type(e).__name__}: {e})"
            if i < tries - 1:
                time.sleep(0.05)
    return set(), why


def _kill(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, sig)


def _job_gone(j: "_Job") -> bool:
    """True once the job's group is gone and no process of the job is left outside it (``setsid``), as far as the
    process list shows. A process list that cannot be read is not gone."""
    if not _group_gone(j.proc):
        return False
    pids, why = _outside(j)
    return not pids and why is None


def _signal_job(j: "_Job", sig: int) -> None:
    """``sig`` to the job's group while it exists, and to every process of the job outside it. The outside list is
    read first: once the group's processes end, a process that left the group is no longer their descendant and
    would not be found. Once the group is gone its id is never signalled again, and each outside pid is checked to
    be the same process (its start time) right before its signal: a pid or group id reused by another process is
    left alone."""
    outside, why = _outside(j)
    if why is not None and j.blind is None:
        j.blind = why  # signalled without the list: a process that left the group may be missed, and the end says so
    if _group_alive(j):
        _signal_group(j.proc.pid, sig)
    for pid in sorted(outside):
        try:
            same = pid in _still_running({pid: j.seen[pid]})
        except Exception:  # noqa: BLE001  (cannot tell: not signalled; the retry reads the list again)
            same = False
        if same:
            _kill(pid, sig)


def _wait_gone(j: "_Job", seconds: float) -> bool:
    end = time.monotonic() + seconds
    while True:
        if _job_gone(j):
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.01)


def _stop_group(j: "_Job") -> bool:
    """SIGTERM to every process of the job (its group and any that left it), ``GRACE_S`` for them to go, then
    SIGKILL. True once none is left, False if any still is ``KILL_WAIT_S`` after SIGKILL."""
    _signal_job(j, signal.SIGTERM)
    if _wait_gone(j, GRACE_S):
        return True
    _signal_job(j, signal.SIGKILL)
    return _wait_gone(j, KILL_WAIT_S)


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
        token = secrets.token_hex(12)
        env = {**os.environ, **dict(job.env), TOKEN_ENV: token}
        r, w = os.pipe()  # both ends not inherited; only r is passed, to the supervisor
        try:
            with open(log, "wb") as out:
                proc = subprocess.Popen([sys.executable, "-c", SUPERVISOR, str(r), repr(GRACE_S), token, "--",
                                         *job.command], cwd=job.workdir or str(d), env=env, stdout=out,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                        pass_fds=(r,))
        except BaseException:
            os.close(w)
            raise
        finally:
            os.close(r)
        j = _Job(job, proc, log, time.monotonic(), w, token)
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
        if why == "exited" and j.stop.is_set() and not _job_gone(j):
            why = "cancelled"  # it exited, but a cancel arrived while processes it started still run
        stragglers = why == "exited" and not _job_gone(j)
        unknown = _outside(j)[1] if stragglers and _group_gone(j.proc) else None  # left nothing it can see
        if why != "exited" or stragglers:
            with self._lock:
                said = {"cancelled": "cancel requested", "timed out": f"past its {j.spec.max_seconds:g} s cap"}
                what = (unknown or "left processes running") if stragglers else said[why]
                j.detail = f"{what}: stopping its process group"
        gone = _job_gone(j) or _stop_group(j)
        while not gone:  # never report an end while a process of the job is alive, or while that is unknown
            left, unknown = _outside(j)
            with self._lock:
                j.detail = (f"{why}: {unknown or 'processes of the job are still running after SIGKILL'} "
                            f"(process group {j.proc.pid}{f', and {sorted(left)} outside it' if left else ''}); "
                            "retrying each second")
            _signal_job(j, signal.SIGKILL)
            gone = _wait_gone(j, 1.0)
        rc = j.proc.returncode
        # what was stopped, by name: the group, and each process seen outside it (a process nobody could see is
        # not claimed: see the module doc's limit)
        stopped = "process group stopped" + (f", and {sorted(j.seen)} outside it" if j.seen else "")
        if j.blind:
            stopped += (f", but its process list could not be read when it was signalled ({j.blind}): a process that "
                        "left the group may still run")
        with self._lock:
            j.returncode = rc
            if why == "cancelled":
                j.state = "failed" if j.blind else "cancelled"
                j.detail = f"cancelled: {stopped}, exit status {rc}"
            elif why == "timed out":
                j.state = "failed"
                j.detail = f"timed out after {j.spec.max_seconds:g} s (its cap): {stopped}, exit status {rc}"
            elif stragglers and unknown:
                j.state = "failed"
                j.detail = (f"exit status {rc}, but whether processes it started were still running could not be "
                            f"told: {unknown}")
            elif stragglers:
                j.state = "failed"
                j.detail = f"exit status {rc}, but processes it started were still running: {stopped}"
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
        """Stop every process of the job and return its status once it is over. A job that already ended stays as it
        ended. If a process will not go, the status returned says ``running`` and names why."""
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
