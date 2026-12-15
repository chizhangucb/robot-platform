"""Compute jobs anywhere: this machine, a rented GPU or an on-prem box, chosen by config. Checkpoints are mirrored
while the job runs, a lost job resumes from the mirror by default, every paid resource is tracked until the provider
says it stopped, a leftover raises an alert, and estimates are labelled with how they were made.

Data shape
----------

- **Targets**, from ``<home>/compute.yaml`` (no file: one target, ``local``)::

      targets:
        gpu:
          adapter: fake_cloud          # a registered compute adapter
          options: {usd_per_hour: 0.5} # its constructor arguments

  A target name is ``[a-z0-9][a-z0-9_-]*``. An unknown key, adapter or a value of the wrong type is refused by
  name, and so is a fake adapter unless the platform allows fakes. Adapters that keep books on this machine
  (``local``, ``fake_cloud``) get ``root: <home>/work/compute/<target>`` unless the options name one, so every
  process reads the same books.
- **A run** is one job asked for once: its id is a ``job_`` id, and it is made of **attempts**. Each attempt is one
  submit to the adapter, admitted to A11's ledger first (``Ledger.admit``: its maximum cost, the cap and the ask
  threshold checked in the same step) and given its actual when it is over.
- **The journal** of a run is its ``Event`` records of type ``JOURNAL``, in order: entry ``n`` has the id
  ``derived_id("ev", workspace, "compute", run, n)`` and ``data = {"run_id", "seq", "entry", ...}``. Each entry
  is written with ``put_if_unmoved`` into a free slot, so two writers never both write entry ``n``: the loser reads
  again. A journal with a gap, a foreign id or an entry it cannot read is shown as broken, never guessed at.
  Entries: ``run`` (target, adapter, name, command and its digest, cap, attempts allowed, mirror on or off),
  ``claim`` (an attempt number taken by one runner before any money is admitted for it; a second claim of the
  same number is refused), ``attempt`` (number, adapter job id, ledger estimate id, the mirror files it resumed from, start time), ``mirror``
  (files mirrored: name, sha256, size, blob key), ``attempt_end`` (state, detail, dropped, cost, seconds),
  ``stopped`` (the attempt's resources the provider says stopped), ``leftover`` (those it says still bill),
  ``actual`` (the ledger actual), ``end`` (the run's state and why).
- **The mirror** is in the platform's blob store, content addressed: ``jobs/<workspace>/<run>/mirror/<sha256>``.
  A resume rebuilds the checkpoint directory from the newest journal entry for each name and checks every sha256
  first: one that does not match refuses the resume, by name.
- **Leftovers.** ``sweep`` reads the provider's own list (``resources()``) and compares it with every journal. A
  resource an attempt of another target names (two targets can share one provider account) is that target's to
  judge: never a leftover here, never terminated here. A resource that still bills is a leftover when no attempt of
  any target names it, when its attempt ended, or when its attempt is past its cap plus ``STALE_S`` with no end (the
  process that ran it died). While an attempt (of any target) is claimed and not yet named (its runner is inside
  ``submit``), a resource no attempt names that started after the claim is in flight, not a leftover. A claim past
  its cap plus ``STALE_S`` is closed as failed. Each leftover raises one ``compute_leftover`` alert (severity error,
  a derived id per resource, so it is raised once). Once the provider says an attempt's resources stopped, its
  actual is recorded at what the provider charged. Recording an actual is idempotent: whoever records it first (the
  runner or a sweep) wins, and the other keeps that one.
- **A run with no end.** A run whose attempts all ended and have their actuals, and whose runner is gone (each claim
  names the runner's host and pid; a pid on this host that no longer runs, or a journal quiet for ``STALE_S``), is
  given its end by the next sweep: the last attempt's state (succeeded, cancelled, else failed). A runner whose run
  was ended under it claims nothing more.

Money: an attempt is admitted at its adapter's estimate for the whole cap, rounded up to the cent, and the adapter
is given that amount as the job's ``max_cost_usd``, so the job cannot charge more than the ledger admitted. An
attempt whose resources the provider does not confirm stopped keeps its estimate outstanding in the ledger (it
counts against the cap) until a sweep records the actual. Retries happen only for an attempt the adapter says was
``dropped`` (the provider lost it); a command that failed is not paid for again on a guess.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

import yaml

from rplat.improve.ledger import (ApprovalNeeded, Estimate, Ledger, SpendPolicy, SpendRefused, approvals_of,
                                  request_approval)

CONFIG_FILE = "compute.yaml"
TARGET_KEYS = frozenset({"adapter", "options"})
LOCAL_TARGET = "local"
JOURNAL = "compute_journal"
LEFTOVER = "compute_leftover"
DEFAULT_ATTEMPTS = 3
MAX_ATTEMPTS = 10
MAX_SECONDS = 7 * 24 * 3600.0
#: A resource that started this long before an attempt was claimed is not that attempt's (clocks differ a little).
CLOCK_SLACK_S = 5.0
STALE_S = 120.0  # an attempt this long past its cap with no end: the process that ran it is gone
TEARDOWN_S = 30.0  # how long teardown waits for the provider to say a resource stopped
STATUS_FAILURES = 20  # status reads that may fail in a row before the attempt is stopped
MEASURED_RUNS = 5
CENT = Decimal("0.01")
_TARGET = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_TRIES = 32


class JobsRefused(ValueError):
    """Nothing started. ``stage`` says where (arguments, target, leftover, ledger, resume); ``reasons`` why."""

    def __init__(self, stage: str, reasons: str | Sequence[str]):
        self.stage = stage
        self.reasons = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        super().__init__(f"{stage}: " + "; ".join(self.reasons))


# ---------------------------------------------------------------- targets


@dataclass(frozen=True)
class Target:
    name: str
    adapter: str
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "adapter": self.adapter, "options": dict(self.options)}


def config_path(home: str | Path, path: str | Path | None = None) -> Path:
    return Path(path) if path is not None else Path(home) / CONFIG_FILE


def load_targets(home: str | Path, path: str | Path | None = None) -> dict[str, Target]:
    """Every configured target. No file: ``local`` only. Anything malformed raises ``JobsRefused("target")``."""
    from rplat import slots

    p = config_path(home, path)
    if not p.exists():
        if path is not None:
            raise JobsRefused("target", f"{p}: no such compute settings file")
        return {LOCAL_TARGET: Target(LOCAL_TARGET, "local")}
    try:
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        raise JobsRefused("target", f"{p}: cannot read compute settings: {' '.join(str(e).split())}") from None
    if not isinstance(d, dict) or set(map(str, d)) != {"targets"} or not isinstance(d["targets"], dict) \
            or not d["targets"]:
        raise JobsRefused("target", f"{p}: must be a mapping with one key, targets, naming at least one target")
    known = slots.adapters("compute")
    out, problems = {}, []
    for name, t in d["targets"].items():
        if not isinstance(name, str) or not _TARGET.fullmatch(name):
            problems.append(f"{p}: target name {name!r} must match {_TARGET.pattern}")
            continue
        if not isinstance(t, dict) or not set(map(str, t)) <= TARGET_KEYS or "adapter" not in t:
            problems.append(f"{p}: target {name} must be a mapping with adapter and optional options")
            continue
        if not isinstance(t["adapter"], str) or t["adapter"] not in known:
            problems.append(f"{p}: target {name}: no compute adapter {t.get('adapter')!r}; known: {sorted(known)}")
            continue
        opts = t.get("options") or {}
        if not isinstance(opts, dict) or not all(isinstance(k, str) for k in opts):
            problems.append(f"{p}: target {name}: options must be a mapping of names")
            continue
        out[name] = Target(name, t["adapter"], dict(opts))
    if problems:
        raise JobsRefused("target", problems)
    return out


def open_target(platform: Any, target: Target) -> Any:
    """The adapter for ``target``, built. Refused by name: a fake without ``allow_fakes``, an unmet requirement,
    options its constructor does not take."""
    import inspect

    from rplat import slots
    from rplat.slots.base import is_fake

    cls = slots.adapters("compute")[target.adapter]
    if is_fake(cls) and not getattr(platform.config, "allow_fakes", False):
        raise JobsRefused("target", f"target {target.name}: {target.adapter} is a fake (tests only); set allow_fakes "
                                    "to use it")
    ok, why = cls.available()
    if not ok:
        raise JobsRefused("target", f"target {target.name}: {target.adapter} is unavailable: {why}")
    opts = dict(target.options)
    params = inspect.signature(cls.__init__).parameters
    if "root" in params and "root" not in opts:
        opts["root"] = str(platform.workdir("compute", target.name))
    unknown = sorted(set(opts) - set(params) - {"self"})
    if unknown:
        raise JobsRefused("target", f"target {target.name}: {target.adapter} takes no options {unknown}")
    try:
        return cls(**opts)
    except (TypeError, ValueError) as e:
        raise JobsRefused("target", f"target {target.name}: {target.adapter} refused its options: {e}") from None


class SharedDisk:
    """Mirror and resume for ``local`` jobs: the checkpoint directory is a directory on this machine that outlives
    the job, so a pull is a copy and nothing is ever billed."""

    ADAPTER_NAME = "local"

    def __init__(self, inner: Any, root: Path):
        self.inner, self.root = inner, Path(root)
        self._dirs: dict[str, Path] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def has(self, capability: str) -> bool:
        return self.inner.has(capability)

    def submit_resumable(self, job: Any, resume_from: Any) -> str:
        import secrets

        from rplat.adapters.compute._paid import CHECKPOINT_ENV, copy_checkpoints

        d = self.root / secrets.token_hex(6)
        d.mkdir(parents=True)
        if resume_from is not None:
            copy_checkpoints(Path(resume_from), d)
        jid = self.inner.submit(replace(job, env={**dict(job.env), CHECKPOINT_ENV: str(d)}))
        self._dirs[jid] = d
        return jid

    def submit(self, job: Any) -> str:
        return self.submit_resumable(job, None)

    def pull_checkpoints(self, job_id: str, dest: Any) -> list[str]:
        from rplat.adapters.compute._paid import copy_checkpoints

        return copy_checkpoints(self._dirs[job_id], Path(dest))

    def resources(self) -> tuple:
        return ()

    def terminate(self, resource_id: str) -> None:
        raise KeyError(f"local compute has no resource {resource_id!r}")

    def dropped(self, job_id: str) -> bool:
        return False


def _tracked(platform: Any, adapter: Any, target: str) -> tuple[Any, bool, list[str]]:
    """(adapter to use, whether it mirrors, problems). A paid adapter that cannot be tracked is a problem."""
    from rplat.adapters.compute._paid import tracking_problems
    from rplat.adapters.compute.local import LocalCompute

    if isinstance(adapter, LocalCompute):
        return SharedDisk(adapter, platform.workdir("compute", target, "checkpoints")), True, []
    missing = tracking_problems(adapter)
    if missing and adapter.has("paid"):
        return adapter, False, [f"{_name(adapter)} is paid and cannot be tracked to termination: "
                                + ", ".join(missing)]
    return adapter, not missing, []


# ---------------------------------------------------------------- the journal


def entry_id(workspace_id: str, run_id: str, seq: int) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, "compute", run_id, str(seq))


def leftover_id(workspace_id: str, target: str, resource_id: str) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, "compute-leftover", target, resource_id)


@dataclass
class Journal:
    run_id: str
    workspace_id: str
    entries: list[dict[str, Any]]
    problems: list[str] = field(default_factory=list)

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.entries if e.get("entry") == kind]

    @property
    def head(self) -> dict[str, Any] | None:
        runs = self.of("run")
        return runs[0] if runs else None

    @property
    def end(self) -> dict[str, Any] | None:
        ends = self.of("end")
        return ends[-1] if ends else None

    def attempts(self) -> list[dict[str, Any]]:
        return self.of("attempt")

    def attempt_end(self, n: int) -> dict[str, Any] | None:
        return next((e for e in self.of("attempt_end") if e.get("attempt") == n), None)

    def actual(self, n: int) -> dict[str, Any] | None:
        return next((e for e in self.of("actual") if e.get("attempt") == n), None)

    def mirror(self) -> dict[str, dict[str, Any]]:
        """name -> the newest mirrored file of that name."""
        out: dict[str, dict[str, Any]] = {}
        for e in self.of("mirror"):
            for name, f in (e.get("files") or {}).items():
                out[name] = dict(f)
        return out


def _all_entries(meta: Any) -> dict[tuple[str, str], list[Any]]:
    from rplat.schema import Event

    by: dict[tuple[str, str], list[Any]] = {}
    for ev in meta.find(Event, type=JOURNAL):
        rid = ev.data.get("run_id") if isinstance(ev.data, Mapping) else None
        by.setdefault((ev.workspace_id, rid if isinstance(rid, str) else ""), []).append(ev)
    return by


def _fold(workspace_id: str, run_id: str, events: list[Any]) -> Journal:
    j = Journal(run_id, workspace_id, [])
    by_id = {e.id: e for e in events}
    seq = 0
    while (eid := entry_id(workspace_id, run_id, seq)) in by_id:
        d = dict(by_id[eid].data)
        if d.get("seq") != seq or d.get("run_id") != run_id or not isinstance(d.get("entry"), str):
            j.problems.append(f"journal entry {seq} ({eid}) does not name its place")
        j.entries.append(_thaw(d))
        seq += 1
    stray = sorted(set(by_id) - {entry_id(workspace_id, run_id, n) for n in range(seq)})
    if stray:
        j.problems.append(f"journal events {stray[:3]} are not in the run's sequence")
    if not events:
        j.problems.append("no such run")
    elif not j.entries or j.entries[0].get("entry") != "run":
        j.problems.append("the journal does not start with its run entry")
    return j


def _thaw(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {k: _thaw(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_thaw(x) for x in v]
    return v


def journal(meta: Any, workspace_id: str, run_id: str) -> Journal:
    return _fold(workspace_id, run_id, _all_entries(meta).get((workspace_id, run_id), []))


def journals(meta: Any, workspace_id: str | None = None) -> list[Journal]:
    out = [_fold(ws, rid, evs) for (ws, rid), evs in _all_entries(meta).items()
           if workspace_id is None or ws == workspace_id]
    return sorted(out, key=lambda j: (j.head or {}).get("at", 0.0))


class Claimed(RuntimeError):
    """``append`` was told not to write: ``unless`` named a reason in the journal it read."""


def append(meta: Any, workspace_id: str, run_id: str, entry: str, *,
           unless: Callable[[Journal], str | None] | None = None, **data: Any) -> dict[str, Any]:
    """Write the run's next journal entry, into a slot no one else wrote. Returns the entry as written.

    ``unless(journal)`` is asked on every read: a reason it returns raises ``Claimed`` and nothing is written. The
    read it judged and the write are one step: the write goes into the slot right after what was read, and fails
    (then reads again) if anyone wrote there first."""
    from rplat.schema import Event
    from rplat.store.integrity import StaleVersion

    for _ in range(_TRIES):
        j = journal(meta, workspace_id, run_id)
        if unless is not None and (why := unless(j)):
            raise Claimed(why)
        seq = len(j.entries)
        eid = entry_id(workspace_id, run_id, seq)
        body = {**data, "run_id": run_id, "seq": seq, "entry": entry, "at": time.time()}
        ev = Event(id=eid, workspace_id=workspace_id, type=JOURNAL,
                   severity="warn" if entry in ("leftover",) else "info", data=body)
        try:
            meta.put_if_unmoved(ev, {(Event.record_kind(), eid): None})
            return body
        except StaleVersion:
            continue
    raise RuntimeError(f"journal of {run_id} moved on every one of {_TRIES} tries: entry {entry} not written")


# ---------------------------------------------------------------- money


def cents_up(usd: float) -> Decimal:
    """A provider's float charge as money, rounded up to the cent: the ledger never shows less than was charged."""
    if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not math.isfinite(usd) or usd < 0:
        raise ValueError(f"a cost must be a finite number >= 0, got {usd!r}")
    return Decimal(repr(float(usd))).quantize(CENT, rounding=ROUND_CEILING)


def _name(adapter: Any) -> str:
    return str(getattr(type(adapter), "ADAPTER_NAME", "") or type(adapter).__name__)


def command_digest(command: Sequence[str], gpu: str | None) -> str:
    return hashlib.sha256(json.dumps({"command": list(command), "gpu": gpu}, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Measured:
    """Expected cost from earlier runs of the same command on the same target: labelled measured."""

    runs: int
    longest_s: float
    usd: Decimal
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"runs": self.runs, "longest_s": self.longest_s, "usd": str(self.usd), "basis": "measured",
                "detail": self.detail}


def measured(meta: Any, workspace_id: str, target: str, digest: str, adapter: Any, spec: Any) -> Measured | None:
    """From the newest ``MEASURED_RUNS`` succeeded runs with this command digest on this target: their longest run
    time (every attempt summed), priced by the adapter. None when there is no such run."""
    secs = []
    for j in reversed(journals(meta, workspace_id)):
        h, end = j.head, j.end
        if j.problems or h is None or end is None or end.get("state") != "succeeded":
            continue
        if h.get("target") != target or h.get("command_digest") != digest:
            continue
        s = sum(float(e.get("seconds") or 0.0) for e in j.of("attempt_end"))
        if s > 0:
            secs.append(s)
        if len(secs) >= MEASURED_RUNS:
            break
    if not secs:
        return None
    longest = max(secs)
    try:
        est = adapter.estimate(replace(spec, max_seconds=min(longest, float(spec.max_seconds))))
    except ValueError:
        return None
    return Measured(len(secs), longest, cents_up(est.usd),
                    f"measured: the longest of {len(secs)} earlier runs took {longest:.1f} s; {est.detail}")


def attempt_estimate(adapter: Any, spec: Any, *, target: str, run_id: str, attempt: int, currency: str,
                     expected: Measured | None) -> Estimate:
    """What the ledger admits for one attempt: the adapter's price for the whole cap, rounded up to the cent."""
    est = adapter.estimate(spec)
    amount = cents_up(est.usd)
    if adapter.has("paid") and amount <= 0:
        raise ValueError(f"{_name(adapter)} is paid and estimated {est.usd}: a paid estimate is never 0")
    basis = f"{est.basis}: at most {amount} for the {spec.max_seconds:g} s cap ({est.detail})"
    if expected is not None:
        basis += f"; expected {expected.usd} ({expected.detail})"
    else:
        basis += "; no measured runs of this command yet"
    return Estimate(amount=amount, currency=currency, provider=_name(adapter),
                    resource=f"target {target} attempt {attempt} of {run_id}" + (f" on {spec.gpu}" if spec.gpu else ""),
                    basis=basis)


# ---------------------------------------------------------------- the mirror


def _mirror_key(workspace_id: str, run_id: str, sha: str) -> str:
    return f"jobs/{workspace_id}/{run_id}/mirror/{sha}"


def _mirror_pull(platform: Any, adapter: Any, job_id: str, workspace_id: str, run_id: str, attempt: int,
                 known: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pull the job's finished checkpoint files and put the new or changed ones in the blob store. Returns the
    files that changed (also merged into ``known``); the caller journals them."""
    changed: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="rplat-mirror-") as tmp:
        for name in adapter.pull_checkpoints(job_id, tmp):
            data = (Path(tmp) / name).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if known.get(name, {}).get("sha256") == sha:
                continue
            key = _mirror_key(workspace_id, run_id, sha)
            if not platform.blob.exists(key):
                platform.blob.put(key, data)
            if hashlib.sha256(platform.blob.get(key)).hexdigest() != sha:
                raise RuntimeError(f"mirror blob {key} does not read back as written")
            changed[name] = {"sha256": sha, "size": len(data), "key": key, "attempt": attempt}
    known.update(changed)
    return changed


def _materialize(platform: Any, files: Mapping[str, Mapping[str, Any]], dest: Path) -> list[str]:
    """Write the mirrored files into ``dest``, each checked against its sha256. Problems are returned, by name."""
    problems = []
    for name, f in sorted(files.items()):
        if not isinstance(name, str) or not name or "/" in name or name.startswith("."):
            problems.append(f"mirror file name {name!r} is not a plain checkpoint name")
            continue
        try:
            data = platform.blob.get(f["key"])
        except (KeyError, FileNotFoundError, OSError) as e:
            problems.append(f"mirror file {name} ({f.get('key')}) cannot be read: {e}")
            continue
        if hashlib.sha256(data).hexdigest() != f.get("sha256"):
            problems.append(f"mirror file {name} does not match its recorded sha256")
            continue
        (dest / name).write_bytes(data)
    return problems


# ---------------------------------------------------------------- one run


@dataclass
class Attempt:
    number: int
    job_id: str | None
    estimate_id: str
    state: str
    detail: str = ""
    dropped: bool = False
    cost_usd: float = 0.0
    actual_id: str | None = None
    leftovers: list[str] = field(default_factory=list)
    resumed_from: list[str] = field(default_factory=list)
    #: Why the teardown could not be confirmed (the provider's list could not be read): the estimate stays
    #: outstanding and a leftover alert is raised. Empty when the provider confirmed it.
    teardown_unconfirmed: str = ""
    #: Why the last mirror after the job ended failed: its machine is kept, not terminated.
    unmirrored: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"attempt": self.number, "job_id": self.job_id, "estimate_id": self.estimate_id, "state": self.state,
                "detail": self.detail, "dropped": self.dropped, "cost_usd": self.cost_usd,
                "actual_id": self.actual_id, "leftovers": self.leftovers, "resumed_from": self.resumed_from,
                "teardown_unconfirmed": self.teardown_unconfirmed, "unmirrored": self.unmirrored}


@dataclass
class RunResult:
    run_id: str
    state: str  # succeeded, failed, cancelled, waiting_approval, refused
    reason: str
    attempts: list[Attempt]
    mirrored: list[str]
    request_id: str | None = None
    expected: Measured | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "state": self.state, "reason": self.reason,
                "attempts": [a.to_dict() for a in self.attempts], "mirrored": self.mirrored,
                "request_id": self.request_id, "expected": self.expected.to_dict() if self.expected else None}


def _argument_problems(*, name: Any, command: Any, max_seconds: Any, gpu: Any, env: Any, max_attempts: Any,
                       workspace_id: Any, member_id: Any) -> list[str]:
    from rplat.schema import is_id

    out = []
    if not is_id(workspace_id, "ws"):
        out.append(f"workspace {workspace_id!r} is not a workspace id (ws_...)")
    if not is_id(member_id, "mem"):
        out.append(f"member {member_id!r} is not a member id (mem_...)")
    if not isinstance(name, str) or not name.strip() or len(name) > 200:
        out.append(f"name must be a non-blank string of at most 200 characters, got {name!r}")
    if not isinstance(command, (list, tuple)) or not command or not all(isinstance(c, str) and c for c in command):
        out.append("command must be a non-empty list of non-empty strings")
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)) or not (
            math.isfinite(max_seconds) and 0 < max_seconds <= MAX_SECONDS):
        out.append(f"max_seconds must be a finite number above 0 and at most {MAX_SECONDS:g}, got {max_seconds!r}")
    if gpu is not None and (not isinstance(gpu, str) or not gpu.strip()):
        out.append(f"gpu must be a non-blank name or none, got {gpu!r}")
    if not isinstance(env, Mapping) or not all(isinstance(k, str) and k and isinstance(v, str) for k, v in env.items()):
        out.append("env must map names to strings")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 1 <= max_attempts <= MAX_ATTEMPTS:
        out.append(f"max_attempts must be a whole number from 1 to {MAX_ATTEMPTS}, got {max_attempts!r}")
    return out


def run_job(platform: Any, *, target: str, name: str, command: Sequence[str], max_seconds: float, workspace_id: str,
            member_id: str, gpu: str | None = None, env: Mapping[str, str] | None = None,
            max_attempts: int = DEFAULT_ATTEMPTS, policy: SpendPolicy | None = None, request_id: str | None = None,
            settings: str | Path | None = None, adapter: Any = None, resume_run: str | None = None,
            before_attempt: Callable[[Any, int], None] | None = None, poll_s: float = 0.1,
            mirror_every_s: float = 1.0, teardown_s: float = TEARDOWN_S) -> RunResult:
    """Run ``command`` on ``target`` as one run of one or more attempts (see the module doc).

    Raises ``JobsRefused`` or ``ApprovalNeeded`` when nothing started (nothing is journaled for a new run, and a
    request is recorded for ``ApprovalNeeded``). Otherwise returns how the run ended. ``adapter`` replaces the
    target's adapter (tests); ``before_attempt(adapter, n)`` runs before each submit (fault injection);
    ``resume_run`` continues an earlier run from its mirror."""
    from rplat.schema import is_id, new_id

    env = dict(env or {})
    bad = _argument_problems(name=name, command=command, max_seconds=max_seconds, gpu=gpu, env=env,
                             max_attempts=max_attempts, workspace_id=workspace_id, member_id=member_id)
    if bad:
        raise JobsRefused("arguments", bad)
    command = tuple(command)
    if adapter is None:
        targets = load_targets(platform.home, settings)
        if target not in targets:
            raise JobsRefused("target", f"no target {target!r}; configured: {sorted(targets)}")
        adapter = open_target(platform, targets[target])
        adapter_name = targets[target].adapter
    else:
        adapter_name = _name(adapter)
    adapter, mirror_on, problems = _tracked(platform, adapter, target)
    if problems:
        raise JobsRefused("target", problems)
    paid = adapter.has("paid")
    if paid:
        rep = sweep(platform, target, adapter=adapter, workspace_id=workspace_id)
        if rep.unchecked:  # what the provider bills cannot be checked: no new spend on top of it
            raise JobsRefused("leftover", rep.problems)
        if rep.billing_leftovers:
            raise JobsRefused("leftover", [f"target {target} has resources still billing that no running job uses: "
                                           f"{rep.billing_leftovers}; stop them first (rplat jobs sweep "
                                           "--terminate)"])
    policy = policy or SpendPolicy.load(platform.home)
    ledger = Ledger(platform.meta, workspace_id, policy)
    from rplat.slots import JobSpec

    spec = JobSpec(name=name, command=command, max_cost_usd=0.0, max_seconds=float(max_seconds), gpu=gpu, env=env)
    digest = command_digest(command, gpu)
    meta = platform.meta
    if resume_run is not None:
        j = journal(meta, workspace_id, resume_run)
        h = j.head
        if j.problems or h is None:
            raise JobsRefused("resume", [f"run {resume_run}: " + "; ".join(j.problems or ["no such run"])])
        why = []
        if h.get("target") != target or h.get("command_digest") != digest:
            why.append(f"run {resume_run} ran another command or target")
        if j.end is None:
            why.append(f"run {resume_run} has not ended: a runner may still follow it (a sweep ends a run whose "
                       "runner is gone)")
        elif j.end.get("state") not in ("failed", "waiting_approval", "cancelled"):
            why.append(f"run {resume_run} ended {j.end.get('state')}: only a failed, cancelled or waiting run resumes")
        if not h.get("mirror"):
            why.append(f"run {resume_run} has no mirror to resume from")
        open_attempts = [a for a in j.of("claim") + j.attempts() if j.attempt_end(a["attempt"]) is None]
        if open_attempts:
            why.append(f"run {resume_run} has attempt {open_attempts[0]['attempt']} with no end yet")
        if why:
            raise JobsRefused("resume", why)
        run_id, started, seen_end = resume_run, True, j.end.get("seq")
        first = max([int(x.get("attempt") or 0) for x in j.of("claim") + j.attempts()], default=0) + 1
        max_total = first - 1 + max_attempts
    else:
        run_id, first, started, max_total, seen_end = new_id("job"), 1, False, max_attempts, None
        if request_id is not None:  # the run that asked for this yes: its id was named in the request
            asked = dict(_request(meta, request_id, workspace_id).data.get("context") or {}).get("run_id")
            if not is_id(asked, "job") or journal(meta, workspace_id, asked).entries:
                raise JobsRefused("ledger", f"request {request_id} names no new run ({asked!r})")
            run_id = asked
    expected = measured(meta, workspace_id, target, digest, adapter, spec)
    known: dict[str, dict[str, Any]] = journal(meta, workspace_id, run_id).mirror() if started else {}
    attempts: list[Attempt] = []

    def end(state: str, reason: str, request: str | None = None) -> RunResult:
        append(meta, workspace_id, run_id, "end", state=state, reason=reason, request_id=request)
        sweep(platform, target, adapter=adapter, workspace_id=workspace_id)
        return RunResult(run_id, state, reason, attempts, sorted(known), request, expected)

    n = first
    while True:
        try:
            est = attempt_estimate(adapter, spec, target=target, run_id=run_id, attempt=n, currency=policy.currency,
                                   expected=expected)
        except ValueError as e:
            if not started:
                raise JobsRefused("ledger", f"no estimate: {e}") from None
            return end("refused", f"attempt {n}: no estimate: {e}")
        req, approval = None, None
        ctx = {"run_id": run_id, "attempt": n, "target": target, "command_digest": digest,
               "max_seconds": float(max_seconds)}
        if est.paid and policy.ask_above is not None and est.amount > policy.ask_above:
            cannot = ledger.fits(est)
            if cannot:
                if not started:
                    raise JobsRefused("ledger", cannot)
                return end("refused", f"attempt {n}: " + "; ".join(cannot))
            req = _request(meta, request_id, workspace_id) if (request_id and n == first) else None
            if req is None:
                req = request_approval(meta, workspace_id, est, requested_by=member_id, context=ctx)
                msg = (f"attempt {n} is estimated at {est.amount} {est.currency}, above the ask threshold "
                       f"{policy.ask_above}: waiting for a person's yes to request {req.id}")
                if not started:
                    raise ApprovalNeeded([msg], req.id)
                return end("waiting_approval", msg, req.id)
            if dict(req.data.get("context") or {}) != ctx:
                raise JobsRefused("ledger", f"request {req.id} was for another attempt "
                                            f"({dict(req.data.get('context') or {})}), not this one ({ctx})")
            found = approvals_of(meta, req)
            if not found:
                raise ApprovalNeeded([f"request {req.id} has no approval yet: a signed-in person approves it with "
                                      f"rplat ledger approve {req.id}"], req.id)
            approval = found[-1]
        if started:  # one writer per attempt: claimed before any money is admitted for it
            def taken(j: Journal, n: int = n) -> str | None:
                if any(c.get("attempt") == n for c in j.of("claim")):
                    return f"attempt {n} of run {run_id} was claimed by another runner"
                if (j.end or {}).get("seq") != seen_end:
                    return f"run {run_id} was ended by someone else (a sweep) while this runner followed it"
                return None
            try:
                append(meta, workspace_id, run_id, "claim", unless=taken, attempt=n, runner=_runner())
            except Claimed as e:
                raise JobsRefused("resume", str(e)) from None
        try:
            row = ledger.admit(est, requested_by=member_id, request=req, approval=approval)
        except SpendRefused as e:
            if not started:
                raise JobsRefused("ledger", e.reasons) from None
            append(meta, workspace_id, run_id, "attempt_end", attempt=n, state="refused",
                   detail="; ".join(e.reasons)[:1000], dropped=False, cost_usd=0.0, seconds=0.0)
            return end("refused", f"attempt {n}: " + "; ".join(e.reasons))
        if not started:
            try:
                append(meta, workspace_id, run_id, "run", target=target, adapter=adapter_name, name=name,
                       command=list(command), command_digest=digest, gpu=gpu, max_seconds=float(max_seconds),
                       max_attempts=max_attempts, mirror=mirror_on, paid=paid, member_id=member_id,
                       env_keys=sorted(env))
            except BaseException:
                ledger.record_actual(row.id, "0", recorded_by=member_id, training_job_id=run_id,
                                     note="the run could not be journaled: nothing started")
                raise
            started = True
            append(meta, workspace_id, run_id, "claim", attempt=n, runner=_runner())
        a = _one_attempt(platform, adapter, spec, est, row, n, target=target, workspace_id=workspace_id,
                         run_id=run_id, member_id=member_id, ledger=ledger, known=known, mirror_on=mirror_on,
                         before_attempt=before_attempt, poll_s=poll_s, mirror_every_s=mirror_every_s,
                         teardown_s=teardown_s)
        attempts.append(a)
        left = f"; its resources {a.leftovers} still bill (a leftover alert is raised)" if a.leftovers else ""
        if a.unmirrored:
            left += (f"; its checkpoints are not mirrored ({a.unmirrored}): its machine was kept and an alert "
                     "raised")
        if a.teardown_unconfirmed:
            left += (f"; its teardown is unconfirmed ({a.teardown_unconfirmed}): its estimate stays outstanding and "
                     "a leftover alert is raised")
        if a.state == "succeeded":
            return end("succeeded", f"attempt {n} succeeded{left}")
        if a.state == "cancelled":
            return end("cancelled", f"attempt {n} was cancelled: {a.detail}{left}")
        if a.state == "refused":
            return end("failed", f"attempt {n} did not start: {a.detail}")
        if not a.dropped:
            return end("failed", f"attempt {n} failed: {a.detail}{left}")
        if not mirror_on:
            return end("failed", f"attempt {n} was dropped and the target has no mirror to resume from")
        if n >= max_total:
            return end("failed", f"attempt {n} was dropped and no attempts are left ({max_attempts} allowed)")
        n += 1


def _runner() -> dict[str, Any]:
    """Who follows an attempt: this machine and process, so a sweep can tell whether that runner is gone."""
    import os
    import socket

    return {"host": socket.gethostname(), "pid": os.getpid()}


def _request(meta: Any, request_id: str, workspace_id: str) -> Any:
    from rplat.improve.ledger import REQUEST_EVENT
    from rplat.schema import Event

    req = meta.try_get(Event, request_id)
    if req is None or req.type != REQUEST_EVENT or req.workspace_id != workspace_id:
        raise JobsRefused("ledger", f"no spend approval request {request_id} in workspace {workspace_id}")
    return req


def _one_attempt(platform: Any, adapter: Any, spec: Any, est: Estimate, row: Any, n: int, *, target: str,
                 workspace_id: str, run_id: str, member_id: str, ledger: Ledger, known: dict[str, dict[str, Any]],
                 mirror_on: bool, before_attempt: Callable[[Any, int], None] | None, poll_s: float,
                 mirror_every_s: float, teardown_s: float) -> Attempt:
    """Submit, follow (mirroring), end, tear down, record the actual. Never raises for the job's own failure; an
    interrupt still tears the job down and records it, then propagates."""
    from rplat.slots import OverBudget

    meta = platform.meta
    a = Attempt(n, None, row.id, "running")
    spec_n = replace(spec, max_cost_usd=float(est.amount))
    seed = Path(tempfile.mkdtemp(prefix="rplat-resume-"))
    try:
        if known:
            problems = _materialize(platform, known, seed)
            if problems:
                return _refused(a, "the mirror does not verify: " + "; ".join(problems), meta=meta, ledger=ledger,
                                workspace_id=workspace_id, run_id=run_id, member_id=member_id)
            a.resumed_from = sorted(known)
        if before_attempt is not None:
            before_attempt(adapter, n)
        try:
            a.job_id = adapter.submit_resumable(spec_n, seed if known else None) if mirror_on \
                else adapter.submit(spec_n)
        except (OverBudget, ValueError) as e:  # refused before anything started (the slot's contract)
            return _refused(a, f"{type(e).__name__}: {e}", meta=meta, ledger=ledger, workspace_id=workspace_id,
                            run_id=run_id, member_id=member_id)
        except BaseException as e:  # unknown: something may have started; the estimate stays outstanding
            a.state, a.detail = "failed", f"submit failed: {type(e).__name__}: {e}"
            append(meta, workspace_id, run_id, "attempt", attempt=n, job_id=None, estimate_id=row.id,
                   max_cost_usd=str(est.amount), max_seconds=float(spec.max_seconds), started_at=time.time(),
                   resumed_from={})
            append(meta, workspace_id, run_id, "attempt_end", attempt=n, state="failed", detail=a.detail[:1000],
                   dropped=False, cost_usd=0.0, seconds=0.0)
            if not isinstance(e, Exception):
                raise
            return a
        t0 = time.time()
        append(meta, workspace_id, run_id, "attempt", attempt=n, job_id=a.job_id, estimate_id=row.id,
               max_cost_usd=str(est.amount), max_seconds=float(spec.max_seconds), started_at=t0,
               resumed_from={k: known[k]["sha256"] for k in sorted(known)})
        st = _follow(platform, adapter, a, spec, workspace_id=workspace_id, run_id=run_id, known=known,
                     mirror_on=mirror_on, poll_s=poll_s, mirror_every_s=mirror_every_s)
        _finish(platform, adapter, a, st, t0, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
                ledger=ledger, known=known, mirror_on=mirror_on, teardown_s=teardown_s)
        return a
    except BaseException as e:
        if a.job_id is not None and a.state == "running":
            _interrupted(platform, adapter, a, e, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
                         ledger=ledger, known=known, mirror_on=mirror_on, teardown_s=teardown_s)
        raise
    finally:
        shutil.rmtree(seed, ignore_errors=True)


def _refused(a: Attempt, why: str, *, meta: Any, ledger: Ledger, workspace_id: str, run_id: str,
             member_id: str) -> Attempt:
    """An attempt that never started: journaled, and its actual is 0."""
    a.state, a.detail = "refused", why
    append(meta, workspace_id, run_id, "attempt", attempt=a.number, job_id=None, estimate_id=a.estimate_id,
           max_cost_usd="0", max_seconds=0.0, started_at=time.time(), resumed_from={})
    append(meta, workspace_id, run_id, "attempt_end", attempt=a.number, state="refused", detail=why[:1000],
           dropped=False, cost_usd=0.0, seconds=0.0)
    a.actual_id = _record_actual(ledger, meta, workspace_id, run_id, a.number, a.estimate_id, 0.0, member_id,
                                 why)[0].id
    return a


def _follow(platform: Any, adapter: Any, a: Attempt, spec: Any, *, workspace_id: str, run_id: str,
            known: dict[str, dict[str, Any]], mirror_on: bool, poll_s: float, mirror_every_s: float) -> Any:
    """Poll the job to its end, mirroring checkpoints as it goes. Past its cap plus slack, or after
    ``STATUS_FAILURES`` unreadable statuses in a row, the job is cancelled."""
    from rplat.slots import JobStatus

    deadline = time.monotonic() + float(spec.max_seconds) + STALE_S
    last_mirror, failures = 0.0, 0
    while True:
        try:
            st = adapter.status(a.job_id)
            failures = 0
        except Exception as e:  # noqa: BLE001 - a status that cannot be read is counted, then stops the job
            failures += 1
            st = None
            if failures >= STATUS_FAILURES:
                said = _try_cancel(adapter, a.job_id)
                return JobStatus(a.job_id, "failed", said.cost_usd if said else 0.0,
                                 f"status could not be read {failures} times: {e}; cancelled"
                                 + ("" if said else " (the cancel failed too)"))
        if mirror_on and (st is None or st.done or time.monotonic() - last_mirror >= mirror_every_s):
            last_mirror = time.monotonic()
            failed = _mirror_now(platform, adapter, a, workspace_id, run_id, known)
            if st is not None and st.done:
                a.unmirrored = failed  # the last pull, after the job ended: failed means keep its machine
        if st is not None and st.done:
            return st
        if time.monotonic() > deadline:
            said = _try_cancel(adapter, a.job_id)
            return JobStatus(a.job_id, "failed", said.cost_usd if said else 0.0,
                             f"still running past its cap plus {STALE_S:g} s: cancelled"
                             + (f" ({said.detail})" if said else " (the cancel failed)"))
        time.sleep(poll_s)


def _try_cancel(adapter: Any, job_id: str) -> Any:
    try:
        return adapter.cancel(job_id)
    except Exception:  # noqa: BLE001 - teardown reads the provider's own list next
        return None


def _mirror_now(platform: Any, adapter: Any, a: Attempt, workspace_id: str, run_id: str,
                known: dict[str, dict[str, Any]]) -> str:
    """Pull and journal the job's checkpoints. Returns why the pull failed (journaled as ``mirror_failed``), or
    ``""``."""
    try:
        changed = _mirror_pull(platform, adapter, a.job_id, workspace_id, run_id, a.number, known)
    except Exception as e:  # noqa: BLE001 - a pull from a lost machine fails; what was mirrored before stays
        why = f"{type(e).__name__}: {e}"[:500]
        append(platform.meta, workspace_id, run_id, "mirror_failed", attempt=a.number, detail=why)
        return why
    if changed:
        append(platform.meta, workspace_id, run_id, "mirror", attempt=a.number, files=changed)
    return ""


def _teardown(adapter: Any, job_id: str, teardown_s: float,
              terminate: bool = True) -> tuple[list[Any], list[Any], str]:
    """Terminate every resource of ``job_id`` the provider says still bills, then read the provider again until it
    says each stopped or ``teardown_s`` passes. Returns (stopped, still billing, problem). With ``terminate`` False
    nothing is stopped: the provider is read once."""
    try:
        mine = [r for r in adapter.resources() if r.job_id == job_id]
    except Exception as e:  # noqa: BLE001
        return [], [], f"the provider's resources could not be read: {type(e).__name__}: {e}"
    if not terminate:
        return [r for r in mine if not r.billing], [r for r in mine if r.billing], ""
    problem = ""
    for r in mine:
        if r.billing:
            try:
                adapter.terminate(r.id)
            except Exception as e:  # noqa: BLE001 - checked below against the provider's own list
                problem = f"terminate {r.id}: {type(e).__name__}: {e}"
    end = time.monotonic() + teardown_s
    while True:
        try:
            mine = [r for r in adapter.resources() if r.job_id == job_id]
        except Exception as e:  # noqa: BLE001
            return [], [], f"the provider's resources could not be read: {type(e).__name__}: {e}"
        billing = [r for r in mine if r.billing]
        if not billing or time.monotonic() >= end:
            return [r for r in mine if not r.billing], billing, problem
        time.sleep(0.1)


def _finish(platform: Any, adapter: Any, a: Attempt, st: Any, t0: float, *, workspace_id: str, run_id: str,
            member_id: str, ledger: Ledger, known: dict[str, dict[str, Any]], mirror_on: bool,
            teardown_s: float) -> None:
    meta = platform.meta
    a.state, a.detail = st.state, st.detail
    if st.state != "succeeded":
        try:
            tail = " | ".join([x for x in adapter.logs(a.job_id).splitlines() if x.strip()][-3:])
        except Exception:  # noqa: BLE001 - a lost machine may have no logs
            tail = ""
        if tail:
            a.detail = f"{st.detail}; log: {tail}"[:1000]
    try:
        a.dropped = bool(adapter.dropped(a.job_id)) if st.state == "failed" else False
    except Exception:  # noqa: BLE001 - unknown cause: never retried
        a.dropped = False
    if a.dropped:
        a.unmirrored = ""  # the provider lost the machine and its disk: nothing is left to keep
    append(meta, workspace_id, run_id, "attempt_end", attempt=a.number, state=st.state, detail=a.detail[:1000],
           dropped=a.dropped, cost_usd=float(st.cost_usd), seconds=time.time() - t0)
    _settle(platform, adapter, a, st.cost_usd, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
            ledger=ledger, teardown_s=teardown_s)


def _settle(platform: Any, adapter: Any, a: Attempt, reported_usd: float, *, workspace_id: str, run_id: str,
            member_id: str, ledger: Ledger, teardown_s: float) -> None:
    """Tear the attempt's resources down and record its actual once the provider says every one stopped. Anything
    still billing is a leftover: alerted, and the estimate stays outstanding. A teardown the provider's list cannot
    confirm is said on the attempt (``teardown_unconfirmed``) and alerted, and the estimate stays outstanding. An
    attempt whose last checkpoints could not be mirrored keeps its machine (a leftover, alerted) so they are not
    lost; a sweep with ``--terminate`` stops it. Settling is idempotent: an actual a sweep recorded first is kept."""
    meta = platform.meta
    keep = bool(a.unmirrored)
    stopped, billing, problem = _teardown(adapter, a.job_id, teardown_s, terminate=not keep)
    if keep:
        _alert_problem(meta, workspace_id, run_id, a.number, f"the last mirror after the job ended failed "
                       f"({a.unmirrored}); its machine was not terminated so they are not lost: pull them, then "
                       "rplat jobs sweep --terminate", lead="its checkpoints are not mirrored")
    if stopped:
        append(meta, workspace_id, run_id, "stopped", attempt=a.number, resources=[r.to_dict() for r in stopped])
    if billing or problem:
        a.leftovers = [r.id for r in billing]
        why = (f"kept so its checkpoints are not lost (the last mirror failed: {a.unmirrored}); pull them, then "
               "rplat jobs sweep --terminate" if keep else "still billing after its job ended and a terminate")
        append(meta, workspace_id, run_id, "leftover", attempt=a.number, resources=[r.to_dict() for r in billing],
               problem=problem or (why if keep else ""))
        for r in billing:
            _alert(meta, workspace_id, target_of(meta, workspace_id, run_id), r, run_id, a.number, why)
        if problem and not billing:
            a.teardown_unconfirmed = problem
            _alert_problem(meta, workspace_id, run_id, a.number, problem)
        return
    unknown = [r.id for r in stopped if not r.cost_known]
    if unknown:  # stopped, but what it charged cannot be told: the estimate stays outstanding
        problem = f"the provider cannot say what {', '.join(unknown)} charged; its estimate stays outstanding"
        append(meta, workspace_id, run_id, "leftover", attempt=a.number, resources=[], problem=problem)
        _alert_problem(meta, workspace_id, run_id, a.number, problem, lead="its charge cannot be told")
        return
    cost = max([float(reported_usd)] + [sum(r.cost_usd for r in stopped)])
    row, _ = _record_actual(ledger, meta, workspace_id, run_id, a.number, a.estimate_id, cost, member_id,
                            f"attempt {a.number}: {a.state}")
    a.actual_id, a.cost_usd = row.id, cost


def _interrupted(platform: Any, adapter: Any, a: Attempt, e: BaseException, *, workspace_id: str, run_id: str,
                 member_id: str, ledger: Ledger, known: dict[str, dict[str, Any]], mirror_on: bool,
                 teardown_s: float) -> None:
    """The runner was interrupted mid-attempt: stop the job, mirror what is there, end and settle it."""
    try:
        st = adapter.cancel(a.job_id)
        cost = float(st.cost_usd)
    except BaseException:  # noqa: BLE001
        cost = 0.0
    try:
        if mirror_on:
            _mirror_now(platform, adapter, a, workspace_id, run_id, known)
        a.state, a.detail = "cancelled", f"the runner was interrupted: {type(e).__name__}: {e}"[:500]
        append(platform.meta, workspace_id, run_id, "attempt_end", attempt=a.number, state="cancelled",
               detail=a.detail, dropped=False, cost_usd=cost, seconds=0.0)
        _settle(platform, adapter, a, cost, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
                ledger=ledger, teardown_s=teardown_s)
        append(platform.meta, workspace_id, run_id, "end", state="cancelled", reason=a.detail, request_id=None)
    except BaseException:  # noqa: BLE001 - the interrupt is what propagates; a sweep finds anything left
        pass


def _record_actual(ledger: Ledger, meta: Any, workspace_id: str, run_id: str, n: int, estimate_id: str, usd: float,
                   member_id: str | None, why: str) -> tuple[Any, bool]:
    """Record attempt ``n``'s actual once, whoever gets there first (the runner, a sweep in another process, a sweep
    after a crash between the ledger row and its journal entry). Returns (the ledger row, whether this call wrote
    it): the actual already recorded wins, and the journal names it once."""
    try:
        row, mine = ledger.record_actual(estimate_id, cents_up(usd), recorded_by=member_id, training_job_id=run_id,
                                         note=why[:400]), True
    except SpendRefused:
        found = ledger.state().actual_of(estimate_id)
        if found is None:
            raise
        row, mine = found.entry, False

    def journaled(j: Journal) -> str | None:
        return "already journaled" if j.actual(n) is not None else None

    try:
        append(meta, workspace_id, run_id, "actual", unless=journaled, attempt=n, actual_id=row.id,
               amount=str(row.amount), provider_usd=float(usd))
    except Claimed:
        pass
    return row, mine


def target_of(meta: Any, workspace_id: str, run_id: str) -> str:
    h = journal(meta, workspace_id, run_id).head
    return str((h or {}).get("target") or "")


def _alert(meta: Any, workspace_id: str, target: str, r: Any, run_id: str | None, attempt: int | None,
           why: str) -> Any:
    """One leftover alert per resource (a derived id): raised once, however many sweeps see it."""
    from rplat.schema import Event
    from rplat.store.integrity import StaleVersion

    eid = leftover_id(workspace_id, target, r.id)
    ev = Event(id=eid, workspace_id=workspace_id, type=LEFTOVER, severity="error", data={
        "target": target, "resource": r.to_dict(), "run_id": run_id, "attempt": attempt, "why": why})
    try:
        return meta.put_if_unmoved(ev, {(Event.record_kind(), eid): None})
    except StaleVersion:
        return meta.try_get(Event, eid)


def _alert_problem(meta: Any, workspace_id: str, run_id: str, attempt: int, problem: str,
                   lead: str = "teardown could not be confirmed") -> Any:
    from rplat.schema import Event

    return meta.put(Event(workspace_id=workspace_id, type=LEFTOVER, severity="error", data={
        "target": target_of(meta, workspace_id, run_id), "resource": None, "run_id": run_id, "attempt": attempt,
        "why": f"{lead}: {problem}"}))


# ---------------------------------------------------------------- sweep and list


@dataclass
class SweepReport:
    target: str
    leftovers: list[dict[str, Any]] = field(default_factory=list)
    terminated: list[str] = field(default_factory=list)
    actuals: list[str] = field(default_factory=list)
    in_flight: list[str] = field(default_factory=list)
    #: Runs this sweep gave their end (every attempt settled, the runner gone).
    ended: list[str] = field(default_factory=list)
    #: Resources the provider lists for this target that another target's journal names (a shared account).
    elsewhere: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    #: The provider's list could not be read (or the adapter cannot list): nothing above says nothing bills.
    unchecked: bool = False

    @property
    def billing_leftovers(self) -> list[str]:
        return [x["resource"]["id"] for x in self.leftovers if x["resource"]["state"] == "running"]

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.target, "leftovers": self.leftovers, "terminated": self.terminated,
                "actuals": self.actuals, "in_flight": self.in_flight, "elsewhere": self.elsewhere, "ended": self.ended,
                "problems": self.problems,
                "unchecked": self.unchecked}


def _attempts_by_job(meta: Any) -> dict[str, tuple[Journal, dict[str, Any]]]:
    """Every attempt of every target, by the adapter job id it names. Every target's, not only the swept one's: two
    targets can share one provider account and so see each other's resources."""
    out = {}
    for j in journals(meta):
        if j.head is None:
            continue
        for a in j.attempts():
            if isinstance(a.get("job_id"), str):
                out[a["job_id"]] = (j, a)
    return out


def _submits_in_progress(meta: Any, now: float) -> list[float]:
    """When each claimed attempt (of any target: accounts can be shared) that has no attempt entry yet was claimed,
    if its runner may still be inside ``submit`` (within its cap plus ``STALE_S``): a resource it starts is not named
    by any journal yet."""
    out = []
    for j in journals(meta):
        h = j.head
        if j.problems or h is None:
            continue
        numbered = {a.get("attempt") for a in j.attempts()}
        for c in j.of("claim"):
            n, at = c.get("attempt"), float(c.get("at") or 0.0)
            if n in numbered or j.attempt_end(n) is not None:
                continue
            if now <= at + float(h.get("max_seconds") or 0.0) + STALE_S:
                out.append(at)
    return out


def sweep(platform: Any, target: str, *, adapter: Any = None, workspace_id: str | None = None,
          terminate: bool = False, settings: str | Path | None = None, now: float | None = None,
          teardown_s: float = TEARDOWN_S) -> SweepReport:
    """Compare the provider's own list of resources on ``target`` with every journal (see the module doc). Raises an
    alert per leftover, terminates them with ``terminate``, and records the actual of every attempt whose resources
    the provider now says stopped."""
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    rep = SweepReport(target)
    meta = platform.meta
    asked: list[str] = []
    if adapter is None:
        targets = load_targets(platform.home, settings)
        if target not in targets:
            raise JobsRefused("target", f"no target {target!r}; configured: {sorted(targets)}")
        adapter, _, problems = _tracked(platform, open_target(platform, targets[target]), target)
        if problems:
            rep.problems += problems
            rep.unchecked = True
            return rep
    if not callable(getattr(adapter, "resources", None)):
        rep.problems.append(f"target {target}: its adapter cannot list its resources")
        rep.unchecked = True
        return rep
    try:
        resources = list(adapter.resources())
    except Exception as e:  # noqa: BLE001
        rep.problems.append(f"target {target}: the provider's resources could not be read: {type(e).__name__}: {e}")
        rep.unchecked = True
        return rep
    now = time.time() if now is None else now
    linked = _attempts_by_job(meta)
    submitting = _submits_in_progress(meta, now)
    for r in resources:
        if not r.billing:
            continue
        hit = linked.get(r.job_id) if r.job_id else None
        owner = str((hit[0].head or {}).get("target") or "") if hit is not None else target
        if owner != target:  # another target's journal names it: its own sweep judges it, never this one
            rep.elsewhere.append({"resource": r.id, "target": owner, "run_id": hit[0].run_id})
            continue
        if hit is None and submitting and (not r.started_at or r.started_at >= min(submitting) - CLOCK_SLACK_S):
            rep.in_flight.append(r.id)  # may be an attempt's still inside submit: a later sweep can tell
            continue
        if hit is not None:
            j, a = hit
            ended = j.attempt_end(a["attempt"]) is not None
            stale = now > float(a.get("started_at") or 0.0) + float(a.get("max_seconds") or 0.0) + STALE_S
            if not ended and not stale:
                rep.in_flight.append(r.id)
                continue
            why = "its attempt ended" if ended else f"its attempt is past its cap plus {STALE_S:g} s with no end"
            ws, run_id, attempt = j.workspace_id, j.run_id, a["attempt"]
        else:
            why, ws, run_id, attempt = "no run's attempt names it", workspace_id or LOCAL_WORKSPACE_ID, None, None
        _alert(meta, ws, target, r, run_id, attempt, why)
        rep.leftovers.append({"resource": r.to_dict(), "run_id": run_id, "attempt": attempt, "why": why,
                              "workspace_id": ws})
        if terminate:
            try:
                adapter.terminate(r.id)
                asked.append(r.id)
            except Exception as e:  # noqa: BLE001
                rep.problems.append(f"terminate {r.id}: {type(e).__name__}: {e}")
    if asked:  # terminated means the provider says it stopped, not that the call returned
        end = time.monotonic() + teardown_s
        left = set(asked)
        while True:
            try:
                left = {r.id for r in adapter.resources() if r.billing} & set(asked)
            except Exception as e:  # noqa: BLE001
                rep.problems.append(f"target {target}: the provider's resources could not be read: {e}")
                break
            if not left or time.monotonic() >= end:
                break
            time.sleep(0.1)
        rep.terminated = [x for x in asked if x not in left]
        rep.problems += [f"terminate {x}: asked, and the provider still lists it billing" for x in sorted(left)]
    _settle_open(platform, adapter, target, rep, now)
    return rep


def _settle_open(platform: Any, adapter: Any, target: str, rep: SweepReport, now: float) -> None:
    """Record the actual of every ended (or stale) attempt with none yet, once the provider says all its resources
    stopped."""
    meta = platform.meta
    try:
        by_job: dict[str, list[Any]] = {}
        for r in adapter.resources():
            if r.job_id:
                by_job.setdefault(r.job_id, []).append(r)
    except Exception as e:  # noqa: BLE001
        rep.problems.append(f"target {target}: the provider's resources could not be read: {e}")
        return
    for j in journals(meta):
        h = j.head
        if j.problems or h is None or h.get("target") != target:
            continue
        numbered = {a.get("attempt") for a in j.attempts()}
        for c in j.of("claim"):
            n = c.get("attempt")
            if n in numbered or j.attempt_end(n) is not None:
                continue
            if now > float(c.get("at") or 0.0) + float(h.get("max_seconds") or 0.0) + STALE_S:
                try:
                    append(meta, j.workspace_id, j.run_id, "attempt_end", attempt=n, state="failed",
                           detail="its runner stopped before it was submitted; closed by a sweep", dropped=False,
                           cost_usd=0.0, seconds=0.0)
                    if j.end is None or j.end.get("seq", -1) < c.get("seq", 0):
                        append(meta, j.workspace_id, j.run_id, "end", state="failed",
                               reason=f"attempt {n} lost its runner before it started; closed by a sweep",
                               request_id=None)
                except RuntimeError as e:
                    rep.problems.append(f"run {j.run_id} attempt {n}: could not be closed: {e}")
        for a in j.attempts():
            n = a["attempt"]
            if j.actual(n) is not None:
                continue
            ended = j.attempt_end(n)
            stale = now > float(a.get("started_at") or 0.0) + float(a.get("max_seconds") or 0.0) + STALE_S
            if ended is None and not stale:
                continue
            mine = by_job.get(a.get("job_id"), [])
            if any(r.billing for r in mine):
                continue
            if any(not r.cost_known for r in mine):
                rep.problems.append(f"run {j.run_id} attempt {n}: the provider cannot say what "
                                    f"{', '.join(r.id for r in mine if not r.cost_known)} charged, so its estimate "
                                    "stays outstanding")
                continue
            if not mine and h.get("paid"):
                rep.problems.append(f"run {j.run_id} attempt {n}: the provider lists no resource for job "
                                    f"{a.get('job_id')}; its cost is unknown, so its estimate stays outstanding")
                continue
            cost = max([float((ended or {}).get("cost_usd") or 0.0), sum(r.cost_usd for r in mine)])
            ledger = Ledger(meta, j.workspace_id, SpendPolicy.load(platform.home))
            try:
                if mine:
                    append(meta, j.workspace_id, j.run_id, "stopped", attempt=n, resources=[r.to_dict() for r in mine])
                if ended is None:
                    append(meta, j.workspace_id, j.run_id, "attempt_end", attempt=n, state="failed",
                           detail="its runner stopped following it; settled by a sweep", dropped=False,
                           cost_usd=cost, seconds=0.0)
                row, wrote = _record_actual(ledger, meta, j.workspace_id, j.run_id, n, a["estimate_id"], cost,
                                            h.get("member_id"),
                                            f"attempt {n}: settled by a sweep once its resources stopped")
                if wrote:
                    rep.actuals.append(row.id)
                if ended is None and (j.end is None or j.end.get("seq", -1) < a.get("seq", 0)):
                    append(meta, j.workspace_id, j.run_id, "end", state="failed",
                           reason=f"attempt {n} lost its runner; settled by a sweep", request_id=None)
            except (SpendRefused, RuntimeError) as e:
                rep.problems.append(f"run {j.run_id} attempt {n}: the actual could not be recorded: {e}")
        _end_if_settled(meta, j.workspace_id, j.run_id, now, rep)


def _runner_gone(j: Journal, claim: Mapping[str, Any], now: float) -> bool:
    """Whether the runner that made ``claim`` no longer follows the run: its pid no longer runs on this host, or
    (another host, or a claim that names no runner) the journal has been quiet for ``STALE_S``. A live runner
    settles an attempt and writes its next entry within moments."""
    import os
    import socket

    quiet = now > max(float(e.get("at") or 0.0) for e in j.entries) + STALE_S
    who = claim.get("runner")
    if not isinstance(who, Mapping) or who.get("host") != socket.gethostname():
        return quiet
    pid = who.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return quiet
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return quiet  # some process has that pid: maybe the runner
    return quiet  # it runs (or a new process took its pid): only a quiet journal says it is gone


def _end_if_settled(meta: Any, workspace_id: str, run_id: str, now: float, rep: SweepReport) -> None:
    """Give a run its end when every attempt it claimed has ended and has its actual and its runner is gone (it died
    between the last actual and the end, or lost a settle race before the fix). Written only onto the journal as
    judged: a runner that wrote anything meanwhile wins."""
    j = journal(meta, workspace_id, run_id)
    claims = j.of("claim")
    if j.problems or not claims:
        return
    last = claims[-1]
    if j.end is not None and j.end.get("seq", -1) > last.get("seq", 0):
        return
    numbers = {c.get("attempt") for c in claims} | {a.get("attempt") for a in j.attempts()}
    if any(j.attempt_end(n) is None for n in numbers) or any(j.actual(a.get("attempt")) is None
                                                               for a in j.attempts()):
        return
    if not _runner_gone(j, last, now):
        return
    n = max(int(x) for x in numbers if isinstance(x, int))
    said = j.attempt_end(n) or {}
    state = said.get("state") if said.get("state") in ("succeeded", "cancelled") else "failed"
    seen = len(j.entries)

    def moved(jj: Journal) -> str | None:
        return "the journal moved" if len(jj.entries) != seen else None

    try:
        append(meta, workspace_id, run_id, "end", unless=moved, state=state, request_id=None,
               reason=f"attempt {n} {said.get('state')}; its runner stopped before ending the run, so a sweep "
                      "ended it")
        rep.ended.append(run_id)
    except Claimed:
        pass
    except RuntimeError as e:
        rep.problems.append(f"run {run_id}: its end could not be written: {e}")


def list_runs(platform: Any, workspace_id: str) -> list[dict[str, Any]]:
    """Every run of the workspace: state, attempts, cost so far (recorded actuals, else the estimate as a bound)."""
    from rplat.schema import CostEntry

    rows = {e.id: e for e in platform.meta.find(CostEntry) if e.workspace_id == workspace_id}
    out = []
    for j in journals(platform.meta, workspace_id):
        h = j.head or {}
        spent, bound, att = Decimal("0.00"), Decimal("0.00"), []
        for a in j.attempts():
            n = a["attempt"]
            act, ae = j.actual(n), j.attempt_end(n)
            est = rows.get(a.get("estimate_id"))
            if act is not None:
                spent += Decimal(act["amount"])
            elif est is not None:
                bound += est.amount
            att.append({"attempt": n, "job_id": a.get("job_id"), "state": (ae or {}).get("state", "running"),
                        "dropped": (ae or {}).get("dropped", False), "actual": act["amount"] if act else None,
                        "estimate": str(est.amount) if est is not None else None,
                        "leftover": any(x.get("attempt") == n for x in j.of("leftover"))
                        and act is None})
        end = j.end
        state = "broken" if j.problems else (end.get("state") if end else "running")
        out.append({"run_id": j.run_id, "name": h.get("name"), "target": h.get("target"),
                    "adapter": h.get("adapter"), "state": state, "reason": (end or {}).get("reason", ""),
                    "attempts": att, "spent": str(spent), "outstanding": str(bound),
                    "mirrored": sorted(j.mirror()), "problems": j.problems,
                    "started_at": h.get("at")})
    return out


def leftover_alerts(meta: Any, workspace_id: str | None = None) -> list[Any]:
    from rplat.schema import Event

    return [e for e in meta.find(Event, type=LEFTOVER) if workspace_id is None or e.workspace_id == workspace_id]
