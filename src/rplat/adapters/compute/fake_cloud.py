"""fake_cloud: a rented machine on paper. Jobs run as processes on this machine; the provider's books are a file.

What it stands in for, so the B14 job runner can be proven without an account or a bill:

- **Instances.** Each submitted job gets an instance (``i-...``) with its own disk (``<root>/instances/<id>/disk``).
  The job's checkpoint directory is on that disk (``CHECKPOINT_ENV``). The provider's books, ``<root>/provider.json``
  (written under a file lock), list every instance with its state, start, stop and price; any process that opens a
  ``FakeCloud`` on the same root reads the same books, as it would read a real provider's API.
- **Billing.** Per started second, at least one second, ``usd_per_hour`` each. An instance bills from submit until
  it stops. When its job ends the instance stops billing, never later than its cap (``max_cost_usd`` at this
  price); its disk stays until ``terminate``, which deletes it. A lost instance loses its disk at once.
- **Failures on demand** (capability ``fault_injection``): ``fail_next`` (the next job fails before it starts),
  ``drop_next`` (the next job's instance is lost mid-run, after some seconds or some checkpoint files: its disk is
  gone and ``dropped`` says so), ``leak_next`` (the next job's instance keeps billing after its job ends; with
  ``terminate_works=False`` a terminate does nothing either, as a provider that ignores the call; with
  ``ignored_terminates=n`` only the first ``n`` terminates do nothing).
- **The owner.** Job processes are run by ``LocalCompute``, so they die with the process that submitted them. The
  instance does not: if that process dies mid-job, the books still say the instance bills. That is a leftover, and
  B14's sweep finds it.
- An instance stopped from outside (another process calling ``terminate``) while its job runs ends the job: it is
  reported dropped, as a provider that reclaimed the machine.

A job asking for a GPU must name one of ``GPUS``. A ``workdir`` is refused: it names a directory on this machine,
which a rented machine does not have.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import secrets
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rplat.adapters.compute._paid import CHECKPOINT_ENV, Resource, checkpoint_names, copy_checkpoints
from rplat.adapters.compute.local import LocalCompute
from rplat.slots import Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

GPUS = ("fake-gpu",)
DEFAULT_USD_PER_HOUR = 0.5


@dataclass
class _Job:
    spec: JobSpec
    instance: str | None
    inner: str | None  # the LocalCompute job id; None for a job that failed before it started
    cap_s: float
    state: str = "running"
    detail: str = ""
    dropped: bool = False
    cancelled: bool = False
    drop_after_s: float | None = None
    drop_after_checkpoints: int | None = None
    drop_reason: str = ""
    done: threading.Event = field(default_factory=threading.Event)


def _finite_positive(v: object, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{what} must be a number > 0, got {v!r}")
    try:
        f = float(v)
    except ValueError:
        raise ValueError(f"{what} must be a number > 0, got {v!r}") from None
    if not (math.isfinite(f) and f > 0):
        raise ValueError(f"{what} must be a finite number > 0, got {v!r}")
    return f


@register("compute", "fake_cloud")
class FakeCloud(Compute):
    """A rented machine on paper: per-second billing, disks lost with the machine, failures on demand. Tests only."""

    CAPABILITIES = frozenset({"paid", "gpu", "fault_injection"})
    FAKE = True

    def __init__(self, root: str | Path | None = None, usd_per_hour: float | str = DEFAULT_USD_PER_HOUR,
                 poll_s: float = 0.02):
        self.root = Path(root) if root is not None else Path(tempfile.mkdtemp(prefix="rplat-fake-cloud-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.usd_per_hour = _finite_positive(usd_per_hour, "usd_per_hour")
        self.poll_s = _finite_positive(poll_s, "poll_s")
        self._inner = LocalCompute(root=self.root / "proc")
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.RLock()
        self._fail_next: str | None = None
        self._drop_next: tuple[float | None, int | None, str] | None = None
        self._leak_next: tuple[bool, int] | None = None  # None: no leak; else (terminate works, terminates ignored)

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["FakeCloud"]:
        c = cls(root=Path(workdir) / "fake_cloud")
        try:
            yield c
        finally:
            c.shutdown()

    # ------------------------------------------------------------ the provider's books

    @contextlib.contextmanager
    def _books(self) -> Iterator[dict]:
        """The provider's books, read and written back under a file lock (other processes) and a thread lock."""
        with self._lock, open(self.root / "provider.lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            p = self.root / "provider.json"
            try:
                books = json.loads(p.read_text()) if p.exists() else {"instances": {}}
            except (OSError, ValueError) as e:
                raise RuntimeError(f"fake_cloud books at {p} do not read: {e}") from None
            before = json.dumps(books, sort_keys=True)
            yield books
            after = json.dumps(books, sort_keys=True)
            if after != before:
                tmp = p.with_name(f".provider.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(after)
                tmp.replace(p)

    def _cost(self, inst: dict, now: float) -> float:
        end = inst["stopped_at"] if inst["stopped_at"] is not None else now
        secs = max(1, math.ceil(end - inst["started_at"]))
        return round(inst["usd_per_hour"] * secs / 3600.0, 9)

    def _disk(self, iid: str) -> Path:
        return self.root / "instances" / iid / "disk"

    def _stop(self, books: dict, iid: str, *, reason: str, wipe: bool, at: float | None = None) -> None:
        inst = books["instances"][iid]
        if inst["state"] == "running":
            now = time.time() if at is None else at
            if inst.get("clamp", True):
                now = min(now, inst["started_at"] + inst["cap_s"])
            inst["state"], inst["stopped_at"], inst["reason"] = "stopped", now, reason
        if wipe:
            shutil.rmtree(self.root / "instances" / iid, ignore_errors=True)
            inst["disk"] = False

    # ------------------------------------------------------------ the slot

    def estimate(self, job: JobSpec) -> CostEstimate:
        secs = max(1, math.ceil(float(job.max_seconds)))
        return CostEstimate(round(self.usd_per_hour * secs / 3600.0, 9), "estimate",
                            f"{self.usd_per_hour:g} USD per hour, billed per second, for at most {secs} s")

    def submit(self, job: JobSpec) -> str:
        return self.submit_resumable(job, None)

    def submit_resumable(self, job: JobSpec, resume_from: str | Path | None) -> str:
        if not job.command or not all(isinstance(c, str) and c for c in job.command):
            raise ValueError("a job needs a command of non-empty strings")
        ms = job.max_seconds
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not (math.isfinite(ms) and ms > 0):
            raise ValueError(f"max_seconds must be a finite number > 0, got {ms!r}")
        cap = job.max_cost_usd
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not (math.isfinite(cap) and cap >= 0):
            raise ValueError(f"max_cost_usd must be a finite number >= 0, got {cap!r}")
        if job.gpu is not None and job.gpu not in GPUS:
            raise ValueError(f"fake_cloud has no GPU {job.gpu!r}; it offers {list(GPUS)}")
        if job.workdir is not None:
            raise ValueError("fake_cloud runs on a rented machine: a local workdir does not exist there")
        if resume_from is not None and not Path(resume_from).is_dir():
            raise ValueError(f"resume_from {resume_from} is not a directory")
        est = self.estimate(job)
        if est.usd > cap:
            raise OverBudget(f"job {job.name!r} is estimated at {est.usd} USD, above its cap {cap}")
        cap_s = cap / self.usd_per_hour * 3600.0
        jid = f"fc-{secrets.token_hex(6)}"
        with self._lock:
            fail, self._fail_next = self._fail_next, None
            drop, self._drop_next = self._drop_next, None
            leak, self._leak_next = self._leak_next, None
        if fail is not None:  # refused before any instance started: nothing bills
            j = _Job(job, None, None, cap_s, state="failed", detail=f"failed before it started: {fail}")
            j.done.set()
            with self._lock:
                self._jobs[jid] = j
            return jid
        iid = f"i-{secrets.token_hex(6)}"
        ckpt = self._disk(iid) / "checkpoints"
        ckpt.mkdir(parents=True)
        with self._books() as books:
            books["instances"][iid] = {
                "id": iid, "job_id": jid, "state": "running", "started_at": time.time(), "stopped_at": None,
                "usd_per_hour": self.usd_per_hour, "cap_s": cap_s, "owner_pid": os.getpid(), "reason": "",
                "clamp": leak is None, "terminate_works": True if leak is None else leak[0],
                "ignored_terminates": 0 if leak is None else leak[1], "disk": True}
        try:
            if resume_from is not None:
                copy_checkpoints(Path(resume_from), ckpt)
            inner = self._inner.submit(JobSpec(name=job.name, command=job.command, max_cost_usd=0.0,
                                               max_seconds=job.max_seconds, env={**job.env, CHECKPOINT_ENV: str(ckpt)},
                                               workdir=str(self._disk(iid))))
        except BaseException:
            with self._books() as books:
                self._stop(books, iid, reason="failed to start", wipe=True)
            raise
        with self._books() as books:  # the job's process group, so another process can halt it (a sweep)
            books["instances"][iid]["pgid"] = self._inner._job(inner).proc.pid
        j = _Job(job, iid, inner, cap_s)
        if drop is not None:
            j.drop_after_s, j.drop_after_checkpoints, j.drop_reason = drop
        with self._lock:
            self._jobs[jid] = j
        threading.Thread(target=self._watch, args=(jid, j), name=f"rplat-fake-cloud-{jid}", daemon=True).start()
        return jid

    def _watch(self, jid: str, j: _Job) -> None:
        """Follow one job: a drop when it is due, an instance stopped from outside, the end of the job."""
        started = time.monotonic()
        ckpt = self._disk(j.instance) / "checkpoints"
        while True:
            st = self._inner.status(j.inner)
            if st.done:
                break
            due = ((j.drop_after_s is not None and time.monotonic() - started >= j.drop_after_s)
                   or (j.drop_after_checkpoints is not None
                       and len(checkpoint_names(ckpt)) >= j.drop_after_checkpoints))
            with self._books() as books:
                gone = books["instances"][j.instance]["state"] != "running"
                if due and not gone:
                    self._stop(books, j.instance, reason=f"lost: {j.drop_reason}", wipe=False)
            if due or gone:
                self._inner.cancel(j.inner)
                with self._books() as books:
                    self._stop(books, j.instance, reason="lost", wipe=True)
                    why = books["instances"][j.instance]["reason"]
                with self._lock:
                    if j.cancelled:
                        j.state, j.detail = "cancelled", "cancelled: instance stopped"
                    else:
                        j.state, j.dropped = "failed", True
                        j.detail = (f"dropped: instance {j.instance} was lost ({j.drop_reason})" if due else
                                    f"dropped: instance {j.instance} was stopped by the provider ({why})")
                j.done.set()
                return
            time.sleep(self.poll_s)
        with self._books() as books:
            inst = books["instances"][j.instance]
            if inst["clamp"]:  # an ordinary instance stops billing when its job ends; a leaked one keeps going
                self._stop(books, j.instance, reason=f"job ended: {st.detail}", wipe=False)
        with self._lock:
            if j.cancelled:
                j.state, j.detail = "cancelled", f"cancelled: {st.detail}"
            else:
                j.state, j.detail = st.state, st.detail
        j.done.set()

    def _job(self, job_id: str) -> _Job:
        with self._lock:
            j = self._jobs.get(job_id)
        if j is None:
            raise KeyError(f"no job {job_id!r}")
        return j

    def _instance_cost(self, iid: str | None) -> float:
        if iid is None:
            return 0.0
        with self._books() as books:
            inst = books["instances"].get(iid)
            return 0.0 if inst is None else self._cost(inst, time.time())

    def status(self, job_id: str) -> JobStatus:
        j = self._job(job_id)
        with self._lock:
            state, detail = j.state, j.detail
        if state == "running":
            detail = f"running on instance {j.instance}"
        return JobStatus(job_id, state, self._instance_cost(j.instance), detail)

    def wait(self, job_id: str, timeout: float = 60.0, poll: float = 0.05) -> JobStatus:
        j = self._job(job_id)
        if not j.done.wait(timeout):
            raise TimeoutError(f"job {job_id} still {j.state} after {timeout} s")
        return self.status(job_id)

    def cancel(self, job_id: str) -> JobStatus:
        j = self._job(job_id)
        with self._lock:
            running = j.state == "running"
            if running:
                j.cancelled = True
        if running:
            self._inner.cancel(j.inner)
            j.done.wait(30.0)
            with self._books() as books:
                if j.instance in books["instances"] and books["instances"][j.instance]["terminate_works"]:
                    self._stop(books, j.instance, reason="cancelled", wipe=False)
        return self.status(job_id)

    def active(self) -> tuple[str, ...]:
        """Every job not yet ended here, and every job whose instance the books say still bills."""
        with self._lock:
            mine = {k for k, j in self._jobs.items() if j.state == "running"}
        with self._books() as books:
            billing = {i["job_id"] for i in books["instances"].values() if i["state"] == "running"}
        return tuple(sorted(mine | billing))

    def logs(self, job_id: str) -> str:
        j = self._job(job_id)
        text = self._inner.logs(j.inner) if j.inner is not None else ""
        return text + (f"\n{j.detail}" if j.detail and not j.detail.startswith("running") else "")

    def fail_next(self, reason: str) -> None:
        with self._lock:
            self._fail_next = reason

    # ------------------------------------------------------------ more failures on demand

    def drop_next(self, *, after_s: float | None = None, after_checkpoints: int | None = None,
                  reason: str = "injected drop") -> None:
        """Lose the next job's instance mid-run: after ``after_s`` seconds or once ``after_checkpoints`` checkpoint
        files are on its disk, whichever comes first."""
        if after_s is None and after_checkpoints is None:
            raise ValueError("drop_next needs after_s or after_checkpoints")
        if after_s is not None:
            _finite_positive(after_s, "after_s")
        if after_checkpoints is not None and (isinstance(after_checkpoints, bool)
                                              or not isinstance(after_checkpoints, int) or after_checkpoints < 1):
            raise ValueError(f"after_checkpoints must be a whole number >= 1, got {after_checkpoints!r}")
        with self._lock:
            self._drop_next = (after_s, after_checkpoints, reason)

    def leak_next(self, *, terminate_works: bool = True, ignored_terminates: int = 0) -> None:
        """The next job's instance keeps billing after its job ends. ``terminate_works=False``: terminating it does
        nothing either; ``ignored_terminates=n``: the first ``n`` terminates do nothing, later ones work."""
        if isinstance(ignored_terminates, bool) or not isinstance(ignored_terminates, int) or ignored_terminates < 0:
            raise ValueError(f"ignored_terminates must be a whole number >= 0, got {ignored_terminates!r}")
        with self._lock:
            self._leak_next = (bool(terminate_works), ignored_terminates)

    # ------------------------------------------------------------ tracking (rplat.adapters.compute._paid)

    def resources(self) -> tuple[Resource, ...]:
        now = time.time()
        with self._books() as books:
            return tuple(Resource(id=i["id"], job_id=i["job_id"], state=i["state"], usd_per_hour=i["usd_per_hour"],
                                  cost_usd=self._cost(i, now), started_at=i["started_at"], stopped_at=i["stopped_at"],
                                  detail=i["reason"]) for i in sorted(books["instances"].values(),
                                                                       key=lambda i: i["started_at"]))

    def terminate(self, resource_id: str) -> None:
        """Stop the instance and delete its disk. An instance whose provider ignores the call stays as it is."""
        with self._books() as books:
            inst = books["instances"].get(resource_id)
            if inst is None:
                raise KeyError(f"no instance {resource_id!r}")
            if not inst["terminate_works"]:
                return
            if inst.get("ignored_terminates", 0) > 0:
                inst["ignored_terminates"] -= 1
                return
            self._stop(books, resource_id, reason="terminated", wipe=True)

    def halt(self, job_id: str, timeout_s: float) -> bool:
        """Stop the job's processes and keep the instance's disk for a last pull. True once its process group is
        confirmed empty; False if not within ``timeout_s``. A job another process started is found through the
        books (its process group); its processes die with that process anyway, after the same grace."""
        import signal

        end = time.monotonic() + max(0.0, float(timeout_s))
        with self._lock:
            j = self._jobs.get(job_id)
        if j is not None:
            if j.inner is None:
                return True
            with self._lock:
                if j.state == "running":
                    j.cancelled = True
            self._inner._job(j.inner).stop.set()
            return j.done.wait(max(0.0, end - time.monotonic()))
        with self._books() as books:
            hits = [i for i in sorted(books["instances"].values(), key=lambda i: i["started_at"])
                    if i["job_id"] == job_id]
        if not hits:
            raise KeyError(f"no job {job_id!r}")
        pgid = hits[-1].get("pgid")
        if not isinstance(pgid, int) or pgid <= 1:
            return False  # cannot tell what runs
        started, killed = time.monotonic(), False
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)
        while True:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:  # a process with that group id exists
                pass
            if time.monotonic() >= end:
                return False
            if not killed and time.monotonic() - started >= 2.0:  # the same grace LocalCompute gives
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pgid, signal.SIGKILL)
                killed = True
            time.sleep(0.05)

    def dropped(self, job_id: str) -> bool:
        j = self._job(job_id)
        with self._lock:
            return j.dropped

    def pull_checkpoints(self, job_id: str, dest: str | Path) -> list[str]:
        """Copy the job's finished checkpoint files. A job another process started (a sweep after its runner died)
        is found through the books: its instance names the disk."""
        with self._lock:
            j = self._jobs.get(job_id)
        if j is not None:
            iid = j.instance
        else:
            with self._books() as books:
                hits = [i["id"] for i in sorted(books["instances"].values(), key=lambda i: i["started_at"])
                        if i["job_id"] == job_id]
            if not hits:
                raise KeyError(f"no job {job_id!r}")
            iid = hits[-1]
        if iid is None:
            return []
        return copy_checkpoints(self._disk(iid) / "checkpoints", Path(dest))

    def shutdown(self) -> None:
        """Stop every job of this process and terminate every instance in the books that a terminate can stop."""
        with self._lock:
            jobs = [k for k, j in self._jobs.items() if j.state == "running"]
        for k in jobs:
            self.cancel(k)
        for r in self.resources():
            with contextlib.suppress(KeyError):
                self.terminate(r.id)

