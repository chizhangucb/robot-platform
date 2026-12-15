"""skypilot: one SkyPilot cluster per job, on any cloud SkyPilot supports (RunPod and others), torn down inside the cap.

How a job is kept inside its cap:

- ``estimate`` prices the machine named by ``job.gpu`` (``A100:1``, or ``A100`` for one) from SkyPilot's catalog, the
  cheapest priced offering (on the configured ``infra`` cloud, when set), or from the operator's own ``prices`` table.
  The cluster is billed from submit to teardown, so the duration is ``max_seconds`` rounded up to whole
  ``billing_seconds`` (default 60, conservative), plus one more unit for the teardown that follows the time limit
  (the deadline is only seen at the next poll, and ``down`` takes a moment). No price, no offering, or a non-finite price is refused.
- ``submit`` refuses an estimate above the cap (``OverBudget``, nothing started). Otherwise the cluster is launched
  with ``down=True``, ``idle_minutes_to_autostop`` and ``max_hourly_cost`` set to the price used (SkyPilot cannot pick a
  dearer machine), and the job's command runs under ``timeout`` for the time limit minus the idle window, so even
  with nobody polling the cluster ends by itself. A client-side deadline (the time limit counted from submit,
  provisioning included) is enforced in ``status``, ``active`` and ``resources``: past it the adapter calls ``down``.
  Every step that bills checks the time left first: reading the log, the runner's periodic checkpoint pulls and the
  copy before a teardown each get only the time left before that deadline (a pull with none left enforces the
  deadline instead), and the cost counts to the moment ``down`` returned. A cluster whose adapter is never polled can
  run until its idle autostop; the runner's heartbeat is what makes the deadline hold.
- Every cluster is named ``rplat-<random>``. ``resources()`` lists exactly those from ``sky.status``, so a cluster
  this process forgot is still found. A cluster state this adapter does not know is reported as ``running``. A
  cluster not listed yet while its launch is still in progress is in flight (``queued``), never gone.

When a job's state is first seen as ended, the adapter reads its log, copies the checkpoint files to a local cache
(``rsync -d``), checks the copy against the cluster's own listing (``rsync --list-only``: every finished file there,
at its size), and only then takes the cluster down. A copy that cannot be checked keeps the cluster up, said in the
status, and is tried again at each look until the deadline, where the cap comes first: the cluster goes down and the
files lost with it are named (the cluster's last listing less what the copy holds) in the status and by
``pull_checkpoints``, which raises ``CheckpointsUnmirrored`` naming them. The job's id is the cluster name.
``pull_checkpoints`` rsyncs from the live cluster (checked the same way), or serves the cache once it is gone
(refused, naming what is missing, if the cache was never checked whole). A cluster that vanished before its result
was read is reported ``failed`` (success cannot be told from failure), never ``succeeded``.

Checkpoints live in ``/tmp/rplat-checkpoints`` on the cluster (``CHECKPOINT_ENV``), pulled with ``rsync`` over the ssh
host alias SkyPilot sets up for the cluster (``<cluster>:<path>``). ``resume_from`` is uploaded as a ``file_mounts``
entry onto that path before the command runs. External commands (``rsync``, ``sky logs``) go through the
injectable ``run`` callable ``run(argv, timeout=None)`` returning an object with ``returncode``, ``stdout``,
``stderr``. Nothing here handles a credential: SkyPilot and ssh use their own configuration.

``dropped`` is True only when SkyPilot itself reports a cluster state naming a preemption; on-demand clusters expose
none, so a plain loss is never called a drop.

Unverified (written from docs/research/05-skypilot-hf-jobs.md, never run against SkyPilot):

- that the price catalog is reachable as ``sky.list_accelerators(name_filter=, gpus_only=)`` (or under ``sky.catalog``)
  and returns ``{name: [entry]}`` with ``accelerator_count``, ``price`` (USD per hour) and ``cloud`` on each entry;
  if not, ``prices=`` is the way to price a machine and nothing is guessed;
- that every SDK call returns a request id (a string) resolved with ``sky.get``, and what ``launch`` resolves to
  (read as ``(job_id, handle)``, a missing job id means the newest job on the cluster);
- ``sky.Task(run=, envs=)``, ``set_file_mounts``, ``set_resources``, ``sky.Resources(accelerators=, infra=, cpus=,
  max_hourly_cost=)`` and ``sky.queue(cluster)`` rows with ``job_id`` and ``status``;
- ``sky.status`` rows with ``name`` and ``status`` (INIT, UP, STOPPED), and the ``refresh`` argument (only sent when
  ``sky.StatusRefreshMode`` exists);
- that ``max_hourly_cost`` is enforced by the optimizer, that the cluster host has ``timeout``, and that ``sky logs
  <cluster> <job> --no-follow`` prints the job's log;
- that the ssh alias ``<cluster>`` exists on this machine after a launch, and that the cluster's rsync prints a
  ``--list-only`` line as ``mode size date time name`` (checked here with macOS openrsync only);
- RunPod is community maintained: its prices and teardown are unconfirmed.
"""
from __future__ import annotations

import math
import re
import secrets as _secrets
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rplat.adapters.compute._paid import CHECKPOINT_ENV, CheckpointsUnmirrored, Resource, copy_checkpoints
from rplat.adapters.compute.hf_jobs import affordable_units, validate
from rplat.slots import Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

PREFIX = "rplat-"
#: Billing units the estimate keeps past the time limit, for the teardown that follows it.
TEARDOWN_UNITS = 1
CKPT_DIR = "/tmp/rplat-checkpoints"
CPU_KEY = "cpu"
TERMINAL_STATES = ("succeeded", "failed", "cancelled")
JOB_STATES = {"INIT": "queued", "PENDING": "queued", "SETTING_UP": "running", "RUNNING": "running",
              "SUCCEEDED": "succeeded", "FAILED": "failed", "FAILED_SETUP": "failed", "FAILED_DRIVER": "failed",
              "CANCELLED": "cancelled", "CANCELED": "cancelled"}


def _get(obj: Any, *names: str) -> Any:
    for n in names:
        if isinstance(obj, dict):
            if obj.get(n) is not None:
                return obj[n]
        else:
            v = getattr(obj, n, None)
            if v is not None:
                return v
    return None


def _word(v: Any) -> str:
    v = getattr(v, "value", v)
    return str(v).strip().rsplit(".", 1)[-1].upper().replace("-", "_").replace(" ", "_")


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _listed_files(text: str) -> dict[str, int | None]:
    """The finished checkpoint files in an ``rsync --list-only`` listing (``-rw-r--r--  1,234 2026/01/01 00:00:00
    name``): regular files whose names do not start with ``.``, with their sizes (None if the size does not read)."""
    out: dict[str, int | None] = {}
    for line in text.splitlines():
        parts = line.split(None, 4)
        if len(parts) != 5 or not parts[0].startswith("-"):
            continue  # directories, links, anything else: never a finished checkpoint file
        name = parts[4]
        if not name or name.startswith(".") or "/" in name:
            continue
        digits = re.sub(r"[^0-9]", "", parts[1])
        out[name] = int(digits) if digits else None
    return out


def _subprocess_run(argv: Sequence[str], timeout: float | None = None) -> Any:
    return subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout, check=False)


@dataclass
class _Rec:
    name: str
    price_hr: float
    granularity_s: float
    limit_s: float
    submitted_at: float
    deadline: float
    sky_job_id: int | None = None
    cancelled: bool = False
    deadline_down: bool = False
    lost: bool = False
    final: tuple[str, str] | None = None  # (state, detail) once the job's end is known
    alive_at_final: bool = False
    gone_at: float | None = None
    log: str = ""
    log_read: bool = False
    cache: Path | None = None
    problems: str = ""
    copied: bool = False  # the checkpoint copy holds every file the cluster lists
    listed: dict[str, int | None] | None = None  # the cluster's last listing of its finished checkpoint files
    copy_problem: str = ""
    down_error: str = ""
    live: tuple[str, str] = ("running", "")
    launching: bool = False  # inside launch: a cluster not listed yet is in flight, not gone


@register("compute", "skypilot")
class SkyPilot(Compute):
    """SkyPilot: one cluster per job on RunPod or another cloud, priced up front, taken down inside the cap."""

    CAPABILITIES = frozenset({"paid", "gpu"})
    REQUIRES = ("pkg:sky",)
    BLOCKS = "training and evaluation runs on rented cloud GPUs through SkyPilot"

    def __init__(self, sky: Any = None, run: Callable[..., Any] | None = None, *, infra: str | None = None,
                 cpus: str | None = None, prices: Mapping[str, float] | None = None, idle_minutes: int = 2,
                 billing_seconds: float = 60.0, rsync_timeout_s: float = 300.0,
                 clock: Callable[[], float] = time.time):
        if infra is not None and (not isinstance(infra, str) or not infra.strip()):
            raise ValueError(f"infra must be a cloud name like 'runpod', got {infra!r}")
        if isinstance(idle_minutes, bool) or not isinstance(idle_minutes, int) or idle_minutes < 1:
            raise ValueError(f"idle_minutes must be a whole number >= 1, got {idle_minutes!r}")
        for what, v in (("billing_seconds", billing_seconds), ("rsync_timeout_s", rsync_timeout_s)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
                raise ValueError(f"{what} must be a finite number > 0, got {v!r}")
        table: dict[str, float] = {}
        for k, v in dict(prices or {}).items():
            p = _number(v)
            if not isinstance(k, str) or not k.strip() or p is None or p <= 0:
                raise ValueError(f"prices must map machine names to a finite USD per hour > 0, got {k!r}: {v!r}")
            table[k.strip().lower()] = p
        self._sky = sky
        self._run = run or _subprocess_run
        self.infra = infra
        self.cpus = cpus
        self.prices = table
        self.idle_minutes = idle_minutes
        self.billing_seconds = float(billing_seconds)
        self.rsync_timeout_s = float(rsync_timeout_s)
        self._clock = clock
        self._jobs: dict[str, _Rec] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------ the provider

    def _client(self) -> Any:
        if self._sky is None:
            import sky  # the vendor SDK is imported only when a real call needs it

            self._sky = sky
        return self._sky

    def _resolve(self, result: Any) -> Any:
        """SDK calls return a request id (a string); everything else is already the answer."""
        return self._client().get(result) if isinstance(result, str) else result

    def _rows(self, names: list[str] | None = None) -> list[Any]:
        sky = self._client()
        kw: dict[str, Any] = {}
        mode = getattr(sky, "StatusRefreshMode", None)
        if mode is not None and getattr(mode, "FORCE", None) is not None:
            kw["refresh"] = mode.FORCE  # the cached status can be stale once autostop is in play
        if names is not None:
            kw["cluster_names"] = names
        rows = self._resolve(sky.status(**kw)) or []
        return [r for r in rows if isinstance(_get(r, "name"), str) and _get(r, "name").startswith(PREFIX)
                and (names is None or _get(r, "name") in names)]

    def _cluster(self, name: str) -> Any:
        rows = self._rows([name])
        return rows[0] if rows else None

    # ------------------------------------------------------------ price

    def _price(self, gpu: str | None) -> tuple[float, str]:
        """(USD per hour, the machine as named) or ValueError naming what cannot be priced."""
        if gpu is None:
            p = self.prices.get(CPU_KEY)
            if p is None:
                raise ValueError("skypilot has no price for the CPU default: pass prices={'cpu': USD per hour}")
            return p, "the CPU default"
        spec = gpu.strip()
        if spec.lower() in self.prices:
            return self.prices[spec.lower()], spec
        name, _, count_s = spec.partition(":")
        try:
            count = int(count_s) if count_s else 1
        except ValueError:
            raise ValueError(f"machine {spec!r}: the count after ':' must be a whole number") from None
        if not name or count < 1:
            raise ValueError(f"machine {spec!r} is not NAME or NAME:COUNT with a count >= 1")
        sky = self._client()
        fn = getattr(sky, "list_accelerators", None) or getattr(getattr(sky, "catalog", None), "list_accelerators",
                                                                 None)
        if fn is None:
            raise ValueError(f"this SkyPilot has no price catalog to price {spec!r}: pass prices={{'{spec}': USD/h}}")
        found = self._resolve(fn(name_filter=name, gpus_only=True)) or {}
        want_cloud = self.infra.split("/", 1)[0].strip().lower() if self.infra else None
        prices = []
        for key, entries in dict(found).items():
            if str(key).lower() != name.lower():
                continue
            for e in entries or ():
                if _get(e, "accelerator_count") != count:
                    continue
                if want_cloud and str(_get(e, "cloud") or "").strip().lower() != want_cloud:
                    continue
                p = _number(_get(e, "price"))
                if p is not None and p > 0:
                    prices.append(p)
        if not prices:
            where = f" on {self.infra}" if self.infra else ""
            raise ValueError(f"skypilot has no priced offering for machine {spec!r}{where}")
        return min(prices), spec

    def _quote(self, job: JobSpec) -> tuple[float, str, float, int, float]:
        """(USD per hour, machine, USD per billing unit, whole units, estimated USD)."""
        hourly, machine = self._price(job.gpu)
        unit_usd = hourly * self.billing_seconds / 3600.0
        units = max(1, math.ceil(float(job.max_seconds) / self.billing_seconds)) + TEARDOWN_UNITS
        return hourly, machine, unit_usd, units, unit_usd * units

    # ------------------------------------------------------------ the slot

    def estimate(self, job: JobSpec) -> CostEstimate:
        validate(job)
        hourly, machine, _, units, usd = self._quote(job)
        return CostEstimate(usd, "estimate", f"{machine}: {hourly:g} USD per hour, {units} x "
                            f"{self.billing_seconds:g} s for at most {job.max_seconds:g} s, rounded up, and "
                            f"{TEARDOWN_UNITS} for its teardown")

    def submit(self, job: JobSpec) -> str:
        return self.submit_resumable(job, None)

    def submit_resumable(self, job: JobSpec, resume_from: str | Path | None) -> str:
        validate(job)
        if resume_from is not None and not Path(resume_from).is_dir():
            raise ValueError(f"resume_from {resume_from} is not a directory")
        hourly, machine, unit_usd, units, usd = self._quote(job)
        cap = float(job.max_cost_usd)
        if usd > cap:
            raise OverBudget(f"job {job.name!r} is estimated at {usd:g} USD ({machine}, {hourly:g} USD per hour), "
                             f"above its cap {cap:g}")
        n_max = affordable_units(unit_usd, cap, units) - TEARDOWN_UNITS  # the cap keeps a unit for the teardown
        limit_s = min(float(job.max_seconds), max(0, n_max) * self.billing_seconds)
        remote_s = math.floor(limit_s - self.idle_minutes * 60.0)
        if remote_s < 1:
            raise ValueError(f"job {job.name!r}: its time limit {limit_s:g} s leaves nothing after the "
                             f"{self.idle_minutes} min idle window the cluster needs before it stops itself")
        sky = self._client()
        name = f"{PREFIX}{_secrets.token_hex(5)}"
        now = self._clock()
        rec = _Rec(name, hourly, self.billing_seconds, limit_s, now, now + limit_s)
        run_cmd = f"mkdir -p {CKPT_DIR}; exec timeout -k 30 {remote_s} {shlex.join(job.command)}"
        task = sky.Task(run=run_cmd, envs={**dict(job.env), CHECKPOINT_ENV: CKPT_DIR})
        res_kw: dict[str, Any] = {"max_hourly_cost": hourly}
        if job.gpu is not None:
            res_kw["accelerators"] = job.gpu.strip()
        elif self.cpus:
            res_kw["cpus"] = self.cpus
        if self.infra:
            res_kw["infra"] = self.infra
        task.set_resources(sky.Resources(**res_kw))
        stage = Path(tempfile.mkdtemp(prefix="rplat-sky-resume-"))
        try:
            if resume_from is not None and copy_checkpoints(Path(resume_from), stage):
                task.set_file_mounts({CKPT_DIR: str(stage)})
            rec.launching = True
            with self._lock:
                self._jobs[name] = rec  # tracked before the launch: a launch that fails midway still leaves a name
            try:
                out = self._resolve(sky.launch(task, cluster_name=name, down=True,
                                               idle_minutes_to_autostop=self.idle_minutes))
            except BaseException:
                try:
                    self._down(name)
                except Exception:
                    pass  # best effort: resources() still lists the cluster if it exists
                with self._lock:
                    self._jobs.pop(name, None)
                raise
            finally:
                with self._lock:  # under the lock: a status read during the launch judges it as launching
                    rec.launching = False
            if isinstance(out, (tuple, list)) and out and isinstance(out[0], int) and not isinstance(out[0], bool):
                rec.sky_job_id = out[0]
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return name

    # ------------------------------------------------------------ one job

    def _rec(self, job_id: str) -> _Rec:
        with self._lock:
            rec = self._jobs.get(job_id)
        if rec is None:
            raise KeyError(f"no job {job_id!r}")
        return rec

    def _down(self, name: str) -> None:
        if self._cluster(name) is not None:
            self._resolve(self._client().down(name))

    def _job_row(self, rec: _Rec) -> tuple[str, str]:
        """(our state, detail) of the job on its cluster. Anything unreadable or unknown is running."""
        try:
            rows = list(self._resolve(self._client().queue(rec.name)) or [])
        except Exception as e:
            return "running", f"job state unreadable ({type(e).__name__}: {e}); treated as running"
        ids = [(_get(r, "job_id"), r) for r in rows]
        ids = [(i, r) for i, r in ids if isinstance(i, int)]
        if rec.sky_job_id is not None:
            ids = [(i, r) for i, r in ids if i == rec.sky_job_id]
        if not ids:
            return "running", "the cluster reports no job yet; treated as running"
        row = max(ids, key=lambda t: t[0])[1]
        raw = _word(_get(row, "status") or "")
        if raw in JOB_STATES:
            return JOB_STATES[raw], f"job {raw}"
        return "running", f"unknown job state {raw or 'UNKNOWN'}, treated as running"

    def _observe(self, rec: _Rec, now: float) -> None:
        cluster = self._cluster(rec.name)
        if cluster is None and rec.launching:
            rec.live = ("queued", "launching: the cluster is not listed yet")
            return
        if cluster is None:
            rec.gone_at = self._clock()
            if rec.cancelled:
                rec.final = ("cancelled", "cancelled: the cluster is down")
            elif rec.deadline_down:
                rec.final = ("failed", "stopped at its time limit: the cluster is down")
            else:
                rec.final = ("failed", "the cluster is gone and its result was never read, so success cannot be "
                                       "told from failure")
            return
        cstate = _word(_get(cluster, "status") or "")
        if "PREEMPT" in cstate:
            rec.lost = True
            rec.final = ("failed", f"the provider reclaimed the cluster (state {cstate})")
            return
        state, detail = self._job_row(rec)
        if state in TERMINAL_STATES:
            rec.final, rec.alive_at_final = (state, detail), True
        elif now >= rec.deadline:
            rec.deadline_down = True
            rec.final, rec.alive_at_final = ("failed", f"stopped at its time limit ({rec.limit_s:g} s); {detail}"), True
        else:
            rec.live = (state, f"cluster {cstate or 'UNKNOWN'}; {detail}")

    def _left(self, rec: _Rec) -> float:
        """Seconds before the deadline: the last moment ``down`` keeps the bill inside the cap (the estimate's
        teardown unit pays for ``down`` itself). Provisioning counts: the deadline runs from submit."""
        return rec.deadline - self._clock()

    def _snapshot(self, rec: _Rec) -> bool:
        """Keep the log and the finished checkpoint files of a cluster about to go, in the time left before the
        deadline (never past it). True when the copy holds every finished file the cluster lists. Failures are
        recorded, not hidden."""
        if not rec.log_read:
            left = self._left(rec)
            if left >= 1:
                rec.log_read = True
                try:
                    argv = ["sky", "logs", rec.name] + ([str(rec.sky_job_id)] if rec.sky_job_id is not None else []) \
                        + ["--no-follow"]
                    r = self._run(argv, timeout=min(self.rsync_timeout_s, left))
                    rec.log = str(getattr(r, "stdout", "") or "")
                    if getattr(r, "returncode", 1) != 0:
                        rec.problems += f"; log read exited {r.returncode}"
                except Exception as e:
                    rec.problems += f"; log read failed ({type(e).__name__}: {e})"
        try:
            if rec.cache is None:
                rec.cache = Path(tempfile.mkdtemp(prefix="rplat-sky-cache-"))
            self._rsync(rec, rec.cache, self._left(rec))
            rec.copy_problem = ""
            return True
        except Exception as e:
            rec.copy_problem = f"; checkpoints NOT copied ({type(e).__name__}: {e})"
            return False

    def _lost(self, rec: _Rec) -> list[str] | None:
        """The files the cluster last listed that the cache does not hold at their size (None: never listed)."""
        if rec.listed is None:
            return None
        have = rec.cache
        return [n for n, size in sorted(rec.listed.items()) if have is None or not (have / n).is_file()
                or (size is not None and (have / n).stat().st_size != size)]

    def _rsync(self, rec: _Rec, dest: Path, within_s: float | None = None) -> list[str]:
        """Copy the finished checkpoint files of the cluster into ``dest`` and check the copy against the cluster's
        own listing, read first (kept on ``rec``): every finished file it lists must be in ``dest`` at its size.
        Anything less raises (``CheckpointsUnmirrored`` naming what is missing). ``within_s`` bounds the time both
        calls may take."""
        name = rec.name
        dest.mkdir(parents=True, exist_ok=True)
        t_end = None if within_s is None else self._clock() + within_s
        src = f"{name}:{CKPT_DIR}/"

        def call(argv: list[str], what: str) -> Any:
            budget = self.rsync_timeout_s if t_end is None else min(self.rsync_timeout_s, t_end - self._clock())
            if budget < 1:
                raise RuntimeError(f"no time left inside the cap to {what}")
            try:
                r = self._run(argv, timeout=budget)
            except Exception as e:
                raise RuntimeError(f"rsync from {name} ({what}) failed: {type(e).__name__}: {e}") from None
            if getattr(r, "returncode", 1) not in (0, 24):  # 24: a file vanished while copying
                raise RuntimeError(f"rsync from {name} ({what}) exited {r.returncode}: "
                                   f"{str(getattr(r, 'stderr', ''))[:300]}")
            return r

        # -d: the directory's files, without recursing (--no-recursive alone skips a directory source)
        listing = call(["rsync", "-d", "--list-only", "--exclude=.*", src, f"{dest}/"], "list the checkpoints")
        want = _listed_files(str(getattr(listing, "stdout", "") or ""))
        rec.listed = dict(want)
        call(["rsync", "-t", "-d", "--exclude=.*", src, f"{dest}/"], "copy the checkpoints")
        missing = [n for n, size in sorted(want.items())
                   if not (dest / n).is_file() or (size is not None and (dest / n).stat().st_size != size)]
        if missing:
            raise CheckpointsUnmirrored(f"the copy from {name} lacks {missing[:5]} (or holds them at another size), "
                                        "which the cluster lists", names=missing)
        return sorted(want)

    def _take_down(self, rec: _Rec, now: float) -> None:
        """Take the cluster of an ended job down, once its checkpoints are copied. A copy that cannot be checked
        keeps the cluster up (said in the status) and is tried again at each look, until the deadline: there the cap
        wins and the cluster goes down, the missing copy said in the status."""
        if rec.alive_at_final and not rec.copied:
            rec.copied = self._snapshot(rec)
            if not rec.copied and not rec.deadline_down and not rec.cancelled and self._left(rec) > 0:
                return
        try:
            self._down(rec.name)
            if self._cluster(rec.name) is None:
                rec.gone_at = self._clock()  # read after down returned: the bill runs until then
            rec.down_error = ""
        except Exception as e:
            rec.down_error = f"; down failed ({type(e).__name__}: {e}), will retry"

    def _cost(self, rec: _Rec, now: float) -> float:
        elapsed = max(0.0, (rec.gone_at if rec.gone_at is not None else now) - rec.submitted_at)
        return rec.price_hr * math.ceil(elapsed / rec.granularity_s) * rec.granularity_s / 3600.0

    def status(self, job_id: str) -> JobStatus:
        rec = self._rec(job_id)
        with self._lock:
            now = self._clock()
            if rec.final is None:
                self._observe(rec, now)
            if rec.final is not None and rec.gone_at is None:
                self._take_down(rec, now)
            cost = self._cost(rec, now)
            state, detail = rec.final if rec.final is not None else rec.live
            if rec.final is not None and rec.gone_at is None:
                detail += "; the cluster is still up"
            if rec.copy_problem:
                lost = self._lost(rec)
                which = f"lost {lost}" if lost is not None else "which files are lost cannot be told (never listed)"
                detail += rec.copy_problem + (f"; taken down at its deadline without them (the cap comes first): {which}"
                                              if rec.gone_at is not None else
                                              "; the cluster is kept up so they are not lost, until its deadline")
            basis = (f"cost is an upper bound: {rec.price_hr:g} USD per hour from submit to "
                     f"{'teardown' if rec.gone_at is not None else 'now'}, whole {rec.granularity_s:g} s units")
            return JobStatus(job_id, state, cost, f"{detail}{rec.problems}{rec.down_error}; {basis}")

    def cancel(self, job_id: str) -> JobStatus:
        rec = self._rec(job_id)
        with self._lock:
            if rec.final is None:
                self.status(job_id)  # a job that already ended is not a cancelled one
            if rec.final is None:
                rec.cancelled = True
                if self._cluster(rec.name) is not None:
                    rec.copied = self._snapshot(rec)  # a cancel stops it either way; a missing copy is said
                    self._resolve(self._client().down(rec.name))
        return self.status(job_id)

    def _enforce(self) -> None:
        """Look at every job not known to have ended, so a deadline past is acted on."""
        with self._lock:
            open_ = [k for k, r in self._jobs.items() if r.final is None or r.gone_at is None]
        for k in open_:
            self.status(k)

    def active(self) -> tuple[str, ...]:
        self._enforce()
        names = {_get(r, "name") for r in self._rows()}
        with self._lock:
            names |= {k for k, r in self._jobs.items() if r.final is None}
        return tuple(sorted(names))

    def logs(self, job_id: str) -> str:
        rec = self._rec(job_id)
        if rec.log:
            return rec.log
        if self._cluster(rec.name) is None:
            return ""
        left = self._left(rec)  # the cluster bills while the log is read: only the time left before the deadline
        if left < 1:
            return "(the log was not read: no time left inside the cap)"
        argv = ["sky", "logs", rec.name] + ([str(rec.sky_job_id)] if rec.sky_job_id is not None else []) + \
               ["--no-follow"]
        r = self._run(argv, timeout=min(self.rsync_timeout_s, left))
        out = str(getattr(r, "stdout", "") or "")
        return out if getattr(r, "returncode", 1) == 0 else out + f"\n(could not read the log: exit {r.returncode})"

    # ------------------------------------------------------------ tracking (rplat.adapters.compute._paid)

    def resources(self) -> tuple[Resource, ...]:
        self._enforce()
        now = self._clock()
        out: dict[str, Resource] = {}
        for row in self._rows():
            name = _get(row, "name")
            cstate = _word(_get(row, "status") or "")
            with self._lock:
                rec = self._jobs.get(name)
            note = f"cluster {cstate or 'UNKNOWN'}" + ("" if cstate in ("UP", "INIT", "STOPPED") else
                                                        ", unknown state, counted as billing")
            if rec is None:
                out[name] = Resource(id=name, job_id=name, state="running", usd_per_hour=0.0, cost_usd=0.0,
                                     started_at=now, detail=f"{note}; price unknown: not started by this adapter",
                                     cost_known=False)
            else:
                out[name] = Resource(id=name, job_id=name, state="running", usd_per_hour=rec.price_hr,
                                     cost_usd=self._cost(rec, now), started_at=rec.submitted_at,
                                     detail=f"{note}; cost is an upper bound")
        with self._lock:
            gone = [r for r in self._jobs.values() if r.gone_at is not None and r.name not in out]
        for rec in gone:
            out[rec.name] = Resource(id=rec.name, job_id=rec.name, state="stopped", usd_per_hour=rec.price_hr,
                                     cost_usd=self._cost(rec, now), started_at=rec.submitted_at,
                                     stopped_at=rec.gone_at, detail="cluster is down; cost is an upper bound")
        return tuple(sorted(out.values(), key=lambda r: (r.started_at, r.id)))

    def terminate(self, resource_id: str) -> None:
        if not isinstance(resource_id, str) or not resource_id.startswith(PREFIX):
            raise ValueError(f"{resource_id!r} is not a cluster this adapter started (names start with {PREFIX!r})")
        with self._lock:
            rec = self._jobs.get(resource_id)
            if rec is not None and rec.final is None:
                rec.cancelled = True
        self._down(resource_id)

    def dropped(self, job_id: str) -> bool:
        rec = self._rec(job_id)
        self.status(job_id)
        return rec.lost

    def pull_checkpoints(self, job_id: str, dest: str | Path) -> list[str]:
        """While the cluster is up: rsync, within the time left before its deadline (none left: the deadline is
        enforced first, as ``status`` would). Once it is gone: the checked copy, or ``CheckpointsUnmirrored`` naming
        the files lost with it."""
        rec = self._rec(job_id)
        if rec.gone_at is None and self._left(rec) < 1:
            self.status(job_id)  # past the deadline: the cluster goes down (the cap comes first), then the copy
        stage = Path(tempfile.mkdtemp(prefix="rplat-sky-pull-"))
        try:
            if rec.gone_at is None:
                try:
                    self._rsync(rec, stage, self._left(rec))
                    return copy_checkpoints(stage, Path(dest))
                except RuntimeError as e:
                    if rec.cache is None or not rec.copied:
                        if isinstance(e, CheckpointsUnmirrored):
                            raise
                        raise CheckpointsUnmirrored(str(e), names=None) from None
            lost = self._lost(rec)
            if rec.cache is None:
                raise CheckpointsUnmirrored(f"the cluster {rec.name} is gone and no checkpoint copy was saved"
                                            f"{rec.copy_problem}", names=lost, gone=True)
            if not rec.copied:  # a partial copy would read as all there is
                raise CheckpointsUnmirrored(f"the cluster {rec.name} is gone and its checkpoint copy is not known to "
                                            f"be whole{rec.copy_problem}", names=lost, gone=True)
            return copy_checkpoints(rec.cache, Path(dest))
        finally:
            shutil.rmtree(stage, ignore_errors=True)
