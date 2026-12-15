"""hf_jobs: GPU and CPU jobs on Hugging Face Jobs, priced from HF's own table, with a hard timeout on every job.

How a job is kept inside its cap:

- ``estimate`` reads the price of the machine (``flavor``) from ``list_jobs_hardware()``: ``unit_cost_usd`` per
  ``unit_label``. The job's ``max_seconds`` is converted into that unit and rounded UP to whole units. An unknown or
  unavailable machine, an unknown unit label, or a missing or non-finite price is refused with the reason.
- ``submit`` refuses an estimate above the cap (``OverBudget``, nothing started). Otherwise the HF ``timeout`` is
  ``min(max_seconds, the longest run the cap pays for)``, so the provider itself stops the job before its charge
  passes ``max_cost_usd``. A job is never submitted without a timeout.
- Every job carries the label ``rplat=1``. ``resources()`` lists exactly the labelled jobs, from the provider, so a
  job this process forgot is still found. A provider state this adapter does not know is reported as ``running``
  (still tracked, still counted as billing) with the raw state in the detail; it is never read as an end.

Checkpoints (constructor option ``mirror_repo``, a dataset repo ``owner/name``):

- The job's command runs inside a small shell wrapper. It restores ``resume_from`` from the repo into
  ``$RPLAT_CHECKPOINT_DIR`` before the command starts, uploads the finished files of that directory every
  ``mirror_interval_s`` seconds and once more when the command ends. Each job has its own path in the repo
  (``rplat/<random>``, recorded in the job's ``rplat_ckpt`` label). ``pull_checkpoints`` downloads that path.
- The job's machine is gone when the job ends, so the final upload is the last chance. The wrapper tries it
  ``FINAL_TRIES`` times, then checks it: every finished file in the directory uploaded at its current size and time
  and listed in the repo. It logs the result as one ``RPLAT_MIRROR {"lost": [...]}`` line (``null``: the repo could
  not be listed, so nothing is confirmed) and, when anything is not confirmed, exits ``UNMIRRORED_EXIT`` instead of 0:
  the job never reads as succeeded with its final checkpoint lost. Once the job has ended, ``pull_checkpoints``
  serves the repo only if that line says nothing was lost; otherwise it raises ``CheckpointsUnmirrored`` naming the
  lost files (or saying they cannot be named, when the line is missing: the job was stopped at its time limit before
  its final upload, or the log is incomplete).
- The token reaches the job only as the HF job SECRET ``HF_TOKEN`` (encrypted by HF), never in the command line,
  ``env``, a label, a log line or an exception message: every text this adapter returns or raises is scrubbed of it.
- Without ``mirror_repo`` the command runs as given, nothing is mirrored (``mirrors`` is False, so the runner runs
  the job with its mirror off), ``pull_checkpoints`` returns nothing and ``resume_from`` is refused.

``dropped`` is always False: HF Jobs reports no provider-side loss this adapter can identify for certain.

Unverified (written from docs/research/05-skypilot-hf-jobs.md, never run against the real service):

- the exact ``JobInfo`` fields: ``id``, ``labels``, ``flavor``, ``created_at``, ``status.stage`` / ``status.message``,
  and any end time (tried under ``finished_at``, ``completed_at``, ``ended_at``, ``end_time``);
- the stage names beyond COMPLETED, CANCELED, ERROR, DELETED (RUNNING, PENDING and similar are guesses);
- that ``run_job`` accepts ``labels``, ``secrets`` and ``timeout`` as keywords and that ``cancel_job`` and
  ``inspect_job`` take ``job_id=``; that ``list_jobs`` returns every job of the account with its labels;
- the ``availability`` values (``available``, ``low``, ``not_available``) and whether a job can be priced when the
  hardware call needs no token;
- whether the HF timeout counts from the start of the run or includes start-up (the price is charged per started
  unit only while Starting or Running, so the bound computed here may be a little loose, never short);
- that the ``huggingface_hub`` HfApi methods used inside the job wrapper (``upload_file``, ``list_repo_files``,
  ``hf_hub_download``) exist under those names, and that the job image has ``python3`` and ``pip``.
"""
from __future__ import annotations

import json
import math
import os
import secrets as _secrets
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rplat.adapters.compute._paid import (CHECKPOINT_ENV, CheckpointsUnmirrored, Resource, checkpoint_names,
                                          copy_checkpoints)
from rplat.slots import AuthError, Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

LABEL = "rplat"  # every job this adapter starts carries rplat=1
LABEL_CKPT = "rplat_ckpt"  # the job's checkpoint path key in the mirror repo
UNIT_SECONDS = {"second": 1.0, "minute": 60.0, "hour": 3600.0}
OK_AVAILABILITY = ("available", "low")
CKPT_DIR = "/tmp/rplat-checkpoints"  # where the job finds CHECKPOINT_ENV
DEFAULT_IMAGE = "python:3.12"
DEFAULT_CPU_FLAVOR = "cpu-basic"
TERMINAL = {"COMPLETED": "succeeded", "ERROR": "failed", "CANCELED": "cancelled", "CANCELLED": "cancelled",
            "DELETED": "cancelled"}
LIVE = {"RUNNING": "running", "STARTING": "running", "PENDING": "queued", "QUEUED": "queued",
        "SCHEDULING": "queued"}
END_FIELDS = ("finished_at", "completed_at", "ended_at", "end_time")
FINAL_TRIES = 3  # the final upload, tried this many times before the files are called lost
UNMIRRORED_EXIT = 98  # the wrapper's exit status for a command that succeeded but whose final upload is unconfirmed
MARKER = "RPLAT_MIRROR "  # the wrapper's log line with the final upload's result

# The job's own tools, run by python3 inside the job. No single quotes, so each fits in a shell '...' string.
_RESTORE_PY = """
import os, shutil, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
repo = os.environ["RPLAT_MIRROR_REPO"]
base = os.environ["RPLAT_MIRROR_PATH"] + "/"
d = Path(os.environ["RPLAT_CHECKPOINT_DIR"])
d.mkdir(parents=True, exist_ok=True)
n = 0
for f in api.list_repo_files(repo, repo_type="dataset"):
    if not f.startswith(base):
        continue
    name = f[len(base):]
    if "/" in name or name.startswith("."):
        continue
    got = api.hf_hub_download(repo, f, repo_type="dataset", local_dir=tempfile.mkdtemp())
    tmp = d / ("." + name + ".part")
    shutil.copyfile(got, tmp)
    tmp.replace(d / name)
    n += 1
sys.exit(0 if n >= int(os.environ["RPLAT_RESTORE_COUNT"]) else 1)
"""

_PUSH_PY = """
import json, os
from pathlib import Path
from huggingface_hub import HfApi
d = Path(os.environ["RPLAT_CHECKPOINT_DIR"])
state = Path(str(d) + ".pushed.json")
try:
    seen = json.loads(state.read_text())
except Exception:
    seen = {}
api = HfApi()
for p in sorted(d.iterdir()):
    if p.name.startswith(".") or p.is_symlink() or not p.is_file():
        continue
    st = p.stat()
    key = [st.st_size, st.st_mtime_ns]
    if seen.get(p.name) == key:
        continue
    api.upload_file(path_or_fileobj=str(p), path_in_repo=os.environ["RPLAT_MIRROR_PATH"] + "/" + p.name,
                    repo_id=os.environ["RPLAT_MIRROR_REPO"], repo_type="dataset")
    seen[p.name] = key
    state.write_text(json.dumps(seen))
"""

# Checks the final upload: every finished file uploaded at its current size and time (the push's own record) and
# listed in the repo. Logs one MARKER line; exit 0 only when nothing is lost.
_VERIFY_PY = """
import json, os, sys, time
from pathlib import Path
from huggingface_hub import HfApi
d = Path(os.environ["RPLAT_CHECKPOINT_DIR"])
try:
    seen = json.loads(Path(str(d) + ".pushed.json").read_text())
except Exception:
    seen = {}
base = os.environ["RPLAT_MIRROR_PATH"] + "/"
there = None
for i in range(3):
    try:
        listed = HfApi().list_repo_files(os.environ["RPLAT_MIRROR_REPO"], repo_type="dataset")
        there = set(f[len(base):] for f in listed if f.startswith(base))
        break
    except Exception as e:
        print("rplat: the mirror could not be listed: %s" % type(e).__name__, file=sys.stderr)
        time.sleep(2)
lost = []
for p in (sorted(d.iterdir()) if d.is_dir() else []):
    if p.name.startswith(".") or p.is_symlink() or not p.is_file():
        continue
    st = p.stat()
    if seen.get(p.name) != [st.st_size, st.st_mtime_ns] or (there is not None and p.name not in there):
        lost.append(p.name)
print("@MARKER@" + json.dumps({"lost": lost if there is not None else None, "unpushed": lost}), file=sys.stderr)
sys.exit(0 if there is not None and not lost else 1)
""".replace("@MARKER@", MARKER)

WRAPPER = """set -u
mkdir -p "$RPLAT_CHECKPOINT_DIR"
python3 -c "import huggingface_hub" 2>/dev/null || python3 -m pip install -q huggingface_hub || {
  echo "rplat: huggingface_hub is not available in this job" >&2; exit 96; }
if [ "${RPLAT_RESTORE_COUNT:-0}" != "0" ]; then
  python3 -c '@RESTORE@' || { echo "rplat: could not restore the checkpoints" >&2; exit 97; }
fi
(
  trap 'kill "$nap" 2>/dev/null; exit 0' TERM
  while true; do
    sleep "$RPLAT_MIRROR_INTERVAL" & nap=$!
    wait "$nap"
    python3 -c '@PUSH@' || echo "rplat: checkpoint mirror failed" >&2
  done
) &
mirror=$!
"$@"
rc=$?
kill "$mirror" 2>/dev/null
wait "$mirror" 2>/dev/null
n=1
until python3 -c '@PUSH@'; do
  echo "rplat: final checkpoint mirror failed (try $n of @TRIES@)" >&2
  [ "$n" -ge @TRIES@ ] && break
  n=$((n+1)); sleep 2
done
python3 -c '@VERIFY@' || { [ "$rc" = 0 ] && rc=@UNMIRRORED@; }
exit "$rc"
""".replace("@RESTORE@", _RESTORE_PY).replace("@PUSH@", _PUSH_PY).replace("@VERIFY@", _VERIFY_PY).replace(
    "@TRIES@", str(FINAL_TRIES)).replace("@UNMIRRORED@", str(UNMIRRORED_EXIT))


def _get(obj: Any, *names: str) -> Any:
    """The first of ``names`` that ``obj`` has, as an attribute or a mapping key; None when none."""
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
    """An enum or string as a plain upper-case word ("JobStage.RUNNING" and "running" both give RUNNING)."""
    v = getattr(v, "value", v)
    return str(v).strip().rsplit(".", 1)[-1].upper().replace("-", "_").replace(" ", "_")


def _ts(v: Any) -> float | None:
    """A datetime, ISO string or number as unix seconds; None when it is none of those."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, datetime):
        return v.timestamp()
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v.strip().replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _not_found(e: BaseException) -> bool:
    resp = getattr(e, "response", None)
    return (isinstance(e, KeyError) or getattr(resp, "status_code", None) == 404
            or "NotFound" in type(e).__name__)


def validate(job: JobSpec) -> None:
    """Refuse a job spec that is blank, non-finite or ambiguous. Shared rule of the paid adapters."""
    if not isinstance(job.name, str) or not job.name:
        raise ValueError("a job needs a name")
    if not job.command or not all(isinstance(c, str) and c for c in job.command):
        raise ValueError("a job needs a command of non-empty strings")
    ms = job.max_seconds
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not (math.isfinite(ms) and ms > 0):
        raise ValueError(f"max_seconds must be a finite number > 0, got {ms!r}")
    cap = job.max_cost_usd
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not (math.isfinite(cap) and cap >= 0):
        raise ValueError(f"max_cost_usd must be a finite number >= 0, got {cap!r}")
    if job.gpu is not None and (not isinstance(job.gpu, str) or not job.gpu.strip()):
        raise ValueError(f"gpu must be a machine name or None, got {job.gpu!r}")
    if job.workdir is not None:
        raise ValueError("a rented machine does not have this machine's directories: workdir is refused")
    for k, v in dict(job.env).items():
        if not isinstance(k, str) or not k or not isinstance(v, str):
            raise ValueError(f"env must map non-empty names to strings, got {k!r}={v!r}")
        if k.startswith("RPLAT_"):
            raise ValueError(f"env name {k!r} is reserved for the adapter")


def affordable_units(price_per_unit: float, cap: float, want: int) -> int:
    """The most whole units (at most ``want``) whose price, computed as ``price * n``, is within ``cap``."""
    n = min(want, int(cap // price_per_unit) + 1)
    while n > 0 and price_per_unit * n > cap:
        n -= 1
    return n


@dataclass(frozen=True)
class _Quote:
    flavor: str
    price: float  # USD per unit
    label: str
    unit_s: float
    units: int  # whole units the job's max_seconds needs
    usd: float


@dataclass
class _Rec:
    flavor: str
    price: float
    unit_s: float
    timeout_s: int
    submitted_at: float
    ckpt_key: str | None
    terminal: bool = False


@register("compute", "hf_jobs")
class HFJobs(Compute):
    """Hugging Face Jobs: paid GPU and CPU jobs priced from HF's table, stopped by an HF timeout inside the cap."""

    CAPABILITIES = frozenset({"paid", "gpu"})
    REQUIRES = ("pkg:huggingface_hub", "env:HF_TOKEN")
    BLOCKS = "training and evaluation runs on rented Hugging Face machines"

    def __init__(self, api: Any = None, *, mirror_repo: str | None = None, image: str = DEFAULT_IMAGE,
                 cpu_flavor: str = DEFAULT_CPU_FLAVOR, mirror_interval_s: float = 60.0, token: str | None = None,
                 clock: Callable[[], float] = time.time):
        if mirror_repo is not None and (not isinstance(mirror_repo, str) or mirror_repo.count("/") != 1
                                        or not all(mirror_repo.split("/"))):
            raise ValueError(f"mirror_repo must be 'owner/name', got {mirror_repo!r}")
        if not isinstance(image, str) or not image:
            raise ValueError("image must be a non-empty string")
        if not isinstance(cpu_flavor, str) or not cpu_flavor:
            raise ValueError("cpu_flavor must be a non-empty string")
        if (isinstance(mirror_interval_s, bool) or not isinstance(mirror_interval_s, (int, float))
                or not (math.isfinite(mirror_interval_s) and mirror_interval_s >= 1)):
            raise ValueError(f"mirror_interval_s must be a finite number >= 1, got {mirror_interval_s!r}")
        self._api = api
        self.mirror_repo = mirror_repo
        self.image = image
        self.cpu_flavor = cpu_flavor
        self.mirror_interval_s = float(mirror_interval_s)
        self._token_arg = token
        self._clock = clock
        self._jobs: dict[str, _Rec] = {}
        self._lock = threading.RLock()

    @property
    def mirrors(self) -> bool:
        """Whether jobs here mirror their checkpoints (only with a repo to mirror to)."""
        return self.mirror_repo is not None

    # ------------------------------------------------------------ the provider

    def _client(self) -> Any:
        if self._api is None:
            token = self._token()
            from huggingface_hub import HfApi  # the vendor SDK is imported only when a real call needs it

            self._api = HfApi(token=token)
        return self._api

    def _token(self) -> str:
        t = self._token_arg or os.environ.get("HF_TOKEN")
        if not isinstance(t, str) or not t.strip():
            raise AuthError("hf_jobs needs the HF_TOKEN environment variable")
        return t

    def _scrub(self, text: str) -> str:
        for t in (self._token_arg, os.environ.get("HF_TOKEN")):
            if t and len(t) >= 4:
                text = text.replace(t, "***")
        return text

    def _call(self, what: str, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
        """A provider call whose failure is reported without the token, whatever the provider put in its message."""
        try:
            return fn(*a, **kw)
        except Exception as e:
            raise RuntimeError(self._scrub(f"hf_jobs: {what} failed: {type(e).__name__}: {e}")) from None

    # ------------------------------------------------------------ price

    def _hardware(self) -> dict[str, tuple[Any, Any, Any]]:
        rows = self._call("list_jobs_hardware", self._client().list_jobs_hardware)
        out = {}
        for row in rows or ():
            name = _get(row, "name")
            if isinstance(name, str) and name:
                out[name] = (_get(row, "unit_cost_usd"), _get(row, "unit_label"), _get(row, "availability"))
        return out

    @staticmethod
    def _price_of(table: dict[str, tuple[Any, Any, Any]], flavor: str) -> tuple[float, str, float]:
        """(price per unit, unit label, unit seconds) of ``flavor``, or ValueError naming what is wrong."""
        if flavor not in table:
            raise ValueError(f"hf_jobs has no machine {flavor!r}; it offers {sorted(table)}")
        price, label, avail = table[flavor]
        a = _word(avail).lower() if avail is not None else ""
        if a not in OK_AVAILABILITY:
            raise ValueError(f"machine {flavor!r} is not available (availability {a or 'unknown'!r})")
        unit = _word(label).lower() if label is not None else ""
        unit = unit[:-1] if unit.endswith("s") else unit
        if unit not in UNIT_SECONDS:
            raise ValueError(f"machine {flavor!r} is priced per unknown unit {label!r}; known: {sorted(UNIT_SECONDS)}")
        p = _number(price)
        if p is None or p <= 0:
            raise ValueError(f"machine {flavor!r} has no usable price (unit_cost_usd {price!r})")
        return p, unit, UNIT_SECONDS[unit]

    def _quote(self, job: JobSpec) -> _Quote:
        flavor = job.gpu if job.gpu is not None else self.cpu_flavor
        price, unit, unit_s = self._price_of(self._hardware(), flavor)
        units = max(1, math.ceil(float(job.max_seconds) / unit_s))
        return _Quote(flavor, price, unit, unit_s, units, price * units)

    # ------------------------------------------------------------ the slot

    def estimate(self, job: JobSpec) -> CostEstimate:
        validate(job)
        q = self._quote(job)
        return CostEstimate(q.usd, "estimate", f"{q.flavor}: {q.price:g} USD per {q.label}, {q.units} {q.label}(s) "
                            f"for at most {job.max_seconds:g} s, rounded up to whole {q.label}s")

    def submit(self, job: JobSpec) -> str:
        return self.submit_resumable(job, None)

    def submit_resumable(self, job: JobSpec, resume_from: str | Path | None) -> str:
        validate(job)
        src = None
        if resume_from is not None:
            src = Path(resume_from)
            if not src.is_dir():
                raise ValueError(f"resume_from {resume_from} is not a directory")
            if self.mirror_repo is None:
                raise ValueError("resume_from needs the mirror_repo option: there is nowhere to restore it from")
        q = self._quote(job)
        if q.usd > job.max_cost_usd:
            raise OverBudget(f"job {job.name!r} is estimated at {q.usd:g} USD ({q.flavor}, {q.units} {q.label}s), "
                             f"above its cap {job.max_cost_usd:g}")
        n_max = affordable_units(q.price, float(job.max_cost_usd), q.units)
        timeout_s = int(min(math.ceil(float(job.max_seconds)), n_max * q.unit_s))
        if timeout_s < 1:
            raise OverBudget(f"job {job.name!r}: the cap {job.max_cost_usd:g} USD pays for no whole {q.label}")
        env = {**dict(job.env), CHECKPOINT_ENV: CKPT_DIR}
        labels = {LABEL: "1"}
        secrets: dict[str, str] | None = None
        command = list(job.command)
        key = None
        uploaded = False
        if self.mirror_repo is not None:
            token = self._token()
            key = _secrets.token_hex(8)
            path = f"rplat/{key}"
            api = self._client()
            self._call("create_repo", api.create_repo, repo_id=self.mirror_repo, repo_type="dataset", private=True,
                       exist_ok=True)
            names = checkpoint_names(src) if src is not None else []
            for name in names:
                self._call("upload of the resume files", api.upload_file, path_or_fileobj=str(src / name),
                           path_in_repo=f"{path}/{name}", repo_id=self.mirror_repo, repo_type="dataset")
                uploaded = True
            env.update({"RPLAT_MIRROR_REPO": self.mirror_repo, "RPLAT_MIRROR_PATH": path,
                        "RPLAT_MIRROR_INTERVAL": f"{self.mirror_interval_s:g}", "RPLAT_RESTORE_COUNT": str(len(names))})
            labels[LABEL_CKPT] = key
            secrets = {"HF_TOKEN": token}
            command = ["sh", "-c", WRAPPER, "rplat-job", *job.command]
        kw: dict[str, Any] = {"image": self.image, "command": command, "env": env, "flavor": q.flavor,
                              "timeout": timeout_s, "labels": labels}
        if secrets:
            kw["secrets"] = secrets
        try:
            info = self._call("run_job", self._client().run_job, **kw)
        except BaseException:
            if uploaded:
                self._forget_mirror(f"rplat/{key}")
            raise
        jid = _get(info, "id")
        if not isinstance(jid, str) or not jid:
            raise RuntimeError("hf_jobs: run_job returned no job id: the job may be running unseen; "
                               "resources() lists it by its rplat label")
        with self._lock:
            self._jobs[jid] = _Rec(q.flavor, q.price, q.unit_s, timeout_s, self._clock(), key)
        return jid

    def _forget_mirror(self, path: str) -> None:
        try:
            self._client().delete_folder(path_in_repo=path, repo_id=self.mirror_repo, repo_type="dataset")
        except Exception:
            pass  # best effort: the files are small and under a path nothing reads

    # ------------------------------------------------------------ reading the provider

    def _inspect(self, job_id: str) -> Any:
        """The provider's record of one of this adapter's jobs. KeyError for an unknown job or one not labelled."""
        client = self._client()
        try:
            info = client.inspect_job(job_id=job_id)
        except Exception as e:
            if _not_found(e):
                raise KeyError(f"no job {job_id!r}") from None
            raise RuntimeError(self._scrub(f"hf_jobs: inspect_job failed: {type(e).__name__}: {e}")) from None
        if _get(info, "labels") is None or dict(_get(info, "labels")).get(LABEL) != "1":
            raise KeyError(f"job {job_id!r} was not started by rplat")
        return info

    @staticmethod
    def _stage(info: Any) -> tuple[str, str, str]:
        """(our state, raw provider state, provider message)."""
        st = _get(info, "status")
        stage, msg = (st, None) if st is None or isinstance(st, str) else (_get(st, "stage"), _get(st, "message"))
        raw = _word(stage) if stage is not None else ""
        if raw in TERMINAL:
            return TERMINAL[raw], raw, str(msg or "")
        if raw in LIVE:
            return LIVE[raw], raw, str(msg or "")
        return "running", raw or "UNKNOWN", str(msg or "")  # unknown: still tracked, still billing

    def _price_for(self, job_id: str, info: Any, table: dict | None = None
                   ) -> tuple[float | None, float | None, int | None]:
        """(price per unit, unit seconds, timeout) of a job: from this adapter's record, else the provider's table."""
        with self._lock:
            rec = self._jobs.get(job_id)
        if rec is not None:
            return rec.price, rec.unit_s, rec.timeout_s
        try:
            price, _, unit_s = self._price_of(table if table is not None else self._hardware(),
                                              str(_get(info, "flavor")))
        except ValueError:
            return None, None, None
        return price, unit_s, None

    def _cost(self, job_id: str, info: Any, price: float | None, unit_s: float | None,
              timeout_s: int | None) -> tuple[float, str, float, float | None]:
        """(cost upper bound, what it rests on, start, end or None)."""
        now = self._clock()
        with self._lock:
            rec = self._jobs.get(job_id)
        start = _ts(_get(info, "created_at"))
        if start is None and rec is not None:
            start = rec.submitted_at
        end = None
        for holder in (info, _get(info, "status")):
            if holder is None or isinstance(holder, str):
                continue
            for f in END_FIELDS:
                end = _ts(_get(holder, f))
                if end is not None:
                    break
            if end is not None:
                break
        if price is None or unit_s is None or start is None:
            return 0.0, "cost not computed: no start time or price known", now if start is None else start, end
        elapsed = max(0.0, (end if end is not None else now) - start)
        if timeout_s is not None:
            elapsed = min(elapsed, float(timeout_s))
        usd = price * math.ceil(elapsed / unit_s)
        basis = (f"cost is an upper bound: {price:g} USD per {unit_s:g} s from created_at to "
                 f"{'the end time' if end is not None else 'now'}, whole units")
        return usd, basis, start, end

    def status(self, job_id: str) -> JobStatus:
        info = self._inspect(job_id)
        state, raw, msg = self._stage(info)
        price, unit_s, timeout_s = self._price_for(job_id, info)
        usd, basis, _, _ = self._cost(job_id, info, price, unit_s, timeout_s)
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is not None and state in ("succeeded", "failed", "cancelled"):
                rec.terminal = True
        detail = f"{raw}" + (f": {msg}" if msg else "")
        if raw not in TERMINAL and raw not in LIVE:
            detail = f"unknown provider state {raw}, treated as running" + (f": {msg}" if msg else "")
        return JobStatus(job_id, state, usd, self._scrub(f"{detail}; {basis}"))

    def cancel(self, job_id: str) -> JobStatus:
        info = self._inspect(job_id)
        if self._stage(info)[0] not in ("succeeded", "failed", "cancelled"):
            self._call("cancel_job", self._client().cancel_job, job_id=job_id)
        return self.status(job_id)

    def _labelled(self) -> list[Any]:
        jobs = self._call("list_jobs", self._client().list_jobs)
        return [j for j in (jobs or ()) if _get(j, "labels") is not None and dict(_get(j, "labels")).get(LABEL) == "1"]

    def active(self) -> tuple[str, ...]:
        seen: dict[str, bool] = {}
        for j in self._labelled():
            jid = _get(j, "id")
            if isinstance(jid, str) and jid:
                seen[jid] = self._stage(j)[0] not in ("succeeded", "failed", "cancelled")
        with self._lock:
            unseen = [k for k, r in self._jobs.items() if not r.terminal and k not in seen]
        return tuple(sorted({k for k, live in seen.items() if live} | set(unseen)))

    def logs(self, job_id: str) -> str:
        self._inspect(job_id)
        lines = self._call("fetch_job_logs", lambda: list(self._client().fetch_job_logs(job_id=job_id)))
        return self._scrub("\n".join(str(x) for x in lines))

    # ------------------------------------------------------------ tracking (rplat.adapters.compute._paid)

    def resources(self) -> tuple[Resource, ...]:
        jobs = self._labelled()
        table = self._hardware() if jobs else {}
        out = []
        for j in jobs:
            jid = _get(j, "id")
            if not isinstance(jid, str) or not jid:
                continue
            state, raw, msg = self._stage(j)
            done = state in ("succeeded", "failed", "cancelled")
            price, unit_s, timeout_s = self._price_for(jid, j, table)
            usd, basis, start, end = self._cost(jid, j, price, unit_s, timeout_s)
            per_hour = price * 3600.0 / unit_s if price is not None and unit_s else 0.0
            known = raw in TERMINAL or raw in LIVE
            note = (f"{raw}" if known else f"unknown provider state {raw}, counted as billing")
            if price is None:
                note += "; price unknown"
            out.append(Resource(id=jid, job_id=jid, state="stopped" if done else "running", usd_per_hour=per_hour,
                                cost_usd=usd, started_at=max(0.0, start), stopped_at=(end or self._clock()) if done
                                else None, detail=self._scrub(f"{note}; {basis}"),
                                cost_known=not basis.startswith("cost not computed")))
        return tuple(sorted(out, key=lambda r: (r.started_at, r.id)))

    def terminate(self, resource_id: str) -> None:
        info = self._inspect(resource_id)  # refuses a job that rplat did not start
        if self._stage(info)[0] not in ("succeeded", "failed", "cancelled"):
            self._call("cancel_job", self._client().cancel_job, job_id=resource_id)

    def dropped(self, job_id: str) -> bool:
        self._inspect(job_id)
        return False

    def _final_upload(self, job_id: str) -> tuple[list[str] | None, str]:
        """What the wrapper's final upload lost, from its MARKER line in the job's log: ([], "") when nothing,
        (names, why) when it names them, (None, why) when it cannot be told."""
        try:
            text = self.logs(job_id)
        except Exception as e:  # noqa: BLE001 - unreadable is unconfirmed, never confirmed
            return None, self._scrub(f"its log could not be read ({type(e).__name__}: {e})")
        for line in reversed(text.splitlines()):
            if MARKER not in line:
                continue
            try:
                lost = json.loads(line.split(MARKER, 1)[1]).get("lost")
            except (ValueError, AttributeError):
                return None, "its final upload record does not read"
            if lost == []:
                return [], ""
            if isinstance(lost, list) and all(isinstance(x, str) for x in lost):
                return lost, f"its final upload did not reach the repo after {FINAL_TRIES} tries"
            return None, "its final upload could not be confirmed (the repo could not be listed from the job)"
        return None, ("its log has no record of its final upload (the job was stopped at its time limit before it, "
                      "or the log is incomplete)")

    def pull_checkpoints(self, job_id: str, dest: str | Path) -> list[str]:
        """While the job runs: what it has uploaded so far. Once it ended (its machine is gone): the same, only if its
        final upload is confirmed in its log; otherwise ``CheckpointsUnmirrored`` naming what was lost."""
        info = self._inspect(job_id)
        with self._lock:
            rec = self._jobs.get(job_id)
        key = rec.ckpt_key if rec is not None else dict(_get(info, "labels")).get(LABEL_CKPT)
        if not key or self.mirror_repo is None:
            return []  # this job was not mirrored
        if self._stage(info)[0] in ("succeeded", "failed", "cancelled"):
            lost, why = self._final_upload(job_id)
            if lost != []:
                raise CheckpointsUnmirrored(f"job {job_id} ended and {why}", names=lost, gone=True)
        path = f"rplat/{key}"
        api = self._client()
        files = self._call("list_repo_files", api.list_repo_files, self.mirror_repo, repo_type="dataset")
        stage = Path(tempfile.mkdtemp(prefix="rplat-hf-pull-"))
        try:
            for f in sorted(files or ()):
                name = f[len(path) + 1:] if isinstance(f, str) and f.startswith(path + "/") else None
                if not name or "/" in name or name.startswith("."):
                    continue
                got = self._call("hf_hub_download", api.hf_hub_download, self.mirror_repo, f, repo_type="dataset",
                                 local_dir=str(stage / ".dl"))
                shutil.copyfile(got, stage / name)
            return copy_checkpoints(stage, Path(dest))
        finally:
            shutil.rmtree(stage, ignore_errors=True)
