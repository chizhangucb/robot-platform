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
  ``claim`` (an attempt number taken by one runner before any money is admitted for it, naming that runner's host
  and pid; a second claim of the same number is refused), ``attempt`` (number, adapter job id, ledger estimate id,
  the mirror files it resumed from, submit and start times), ``mirror`` (files mirrored: name, sha256, size, blob
  key), ``mirror_failed`` (why, and the files known lost), ``outcome`` (how the adapter said the job ended, written
  as soon as the runner sees it, after the last pull: a sweep that settles the attempt of a runner killed before
  its ``attempt_end`` keeps that state instead of calling it failed), ``attempt_end`` (state, detail, dropped, cost,
  seconds; ``unmirrored`` and ``lost`` when its checkpoints were not all mirrored before its machine was stopped;
  ``closed_by`` when a person closed it, ``rplat jobs close``),
  ``stopped`` (the attempt's resources the provider says stopped), ``leftover`` (those it says still bill),
  ``actual`` (the ledger actual), ``end`` (the run's state and why). An attempt's ledger estimate names its run and
  attempt in its note, so a claim whose runner died before journaling the attempt still finds its estimate.
- **One writer per ending.** An attempt's ``attempt_end`` and ``actual``, and a run's ``end`` (per round: a resume
  starts a new one), are each written once: every writer appends them with a check, in the same step, that none is
  there yet, and whoever comes second reads the first and writes nothing.
- **The mirror** is in the platform's blob store, content addressed: ``jobs/<workspace>/<run>/mirror/<sha256>``.
  A resume rebuilds the checkpoint directory from the newest journal entry for each name and checks every sha256
  first: one that does not match refuses the resume, by name.
- **Leftovers.** ``sweep`` reads the provider's own list (``resources()``) and compares it with every journal. A
  resource an attempt of another target names (two targets can share one provider account) is that target's to
  judge: never a leftover here, never terminated here. A resource that still bills is a leftover when no attempt of
  any target names it, when its attempt ended, when its runner is gone, or when its attempt is past its cap plus
  ``STALE_S`` with no end (it bills past what was admitted). While an attempt (of any target) is claimed and not yet
  named (its runner is inside ``submit``), a resource no attempt names that started after the claim (or whose start
  the provider cannot say) is in flight, not a leftover, for at most ``SUBMIT_S`` (or the attempt's cap, if less)
  plus ``STALE_S`` after the claim: a submit takes no longer, so a long cap never hides a leftover for days. Before a sweep terminates the machine of an attempt that has no end, it stops the job first
  (the adapter's ``halt``, so nothing is written after the last pull) and then mirrors that machine's checkpoints,
  pulling again while the attempt's cap has room; what it cannot mirror then is journaled and alerted as lost. Each leftover raises one ``compute_leftover``
  alert (severity error, a derived id per resource, so it is raised once). Once the provider says an attempt's
  resources stopped, its actual is recorded at what the provider charged. Recording an actual is idempotent:
  whoever records it first (the runner or a sweep) wins, and the other keeps that one.
- **Never ended while it could still run.** Only a runner ends its own attempts and run, unless it is proven gone:
  its claim names it (host and pid) and that pid no longer runs on this machine. Time alone never proves it: a
  runner on another host, or a claim that names none, is never ended by a sweep here (said as a problem instead).
  With that proof a sweep closes a claim the runner never submitted, settles an attempt once the provider says its
  resources stopped (at the state its ``outcome`` says, else failed), and gives a run whose attempts all ended and
  settled its end: the last attempt's state (succeeded or cancelled when its checkpoints were all mirrored, else
  failed). A process with the runner's pid that is a zombie is gone.
- **Closed by hand** (``close_attempt``, ``rplat jobs close``): what no runner or sweep can end (a submit whose
  outcome is unknown, a claim whose runner died before naming its job, a runner on another host, a cost the
  provider cannot tell) a person closes, with a reason and the amount it cost. Refused while its runner still runs
  on this machine, while the provider's list cannot be read or lists something billing that could be that
  attempt's, or while its named job is not over. The attempt's estimate is settled in the ledger (``Ledger.settle``:
  anything but the estimate only with a person signed in) in one write, never below what the provider says the job
  charged (a charge above the estimate is recorded as the provider's figure, with no person), and never below the
  estimate unless the provider lists the job's resources stopped with a known charge and its runner is proven gone
  (a runner elsewhere may still be inside submit, a list may lag or not have priced it yet). The attempt gets its end only
  onto the journal the close read (refused if it moved meanwhile), and the run its end once every attempt ended and
  settled. A runner that finds its attempt closed when its submit returns journals its job under it (``closed``),
  stops it, records what it charged, and alerts; a job that will not stop is a leftover a sweep terminates and
  charges.
- **A submit whose outcome is unknown** (it failed other than by refusing) is never called failed. When the adapter
  names the job anyway (``SubmitUnknown.job_id``) the attempt follows that job like any other, until the adapter says
  how it ended or that it never started. When it cannot name it, the attempt is journaled with ``submit_unknown`` and
  gets no end: its estimate stays outstanding, the run gets no end and cannot be resumed, and an alert is raised.
- **A cancel that is not confirmed** (the runner cancels a job past its cap, or after ``STATUS_FAILURES`` unreadable
  statuses) never ends the attempt on its own word: the attempt ends only once the adapter says the job is done
  and the provider lists nothing of it billing, after a teardown. Otherwise it is ``unknown`` like an unknown submit
  (no end, estimate outstanding, alerted), and a sweep settles it once its runner is gone and it stopped.

Money: an attempt is admitted at its adapter's estimate for the whole cap, rounded up to the cent, and the adapter
is given that amount as the job's ``max_cost_usd``, so the job cannot charge more than the ledger admitted. An
attempt whose resources the provider does not confirm stopped keeps its estimate outstanding in the ledger (it
counts against the cap) until a sweep records the actual. Retries happen only for an attempt the adapter says was
``dropped`` (the provider lost it); a command that failed is not paid for again on a guess.

Checkpoints are never lost silently. After the job ends its checkpoints are pulled once more before its machine is
stopped. If that pull fails, the machine is kept (alerted) and the pull tried again, but only while the attempt is
inside its cap: its time cap counted from submit and what the provider says it charged, each less the time a
teardown takes. Every pull gets a deadline from what the cap leaves: a pull still going at it is abandoned and the
machine stopped. At the cap, or when the adapter says the machine is already gone, the cap wins: the machine is
stopped, the files lost are journaled (``attempt_end.lost``) and alerted by name (or said to be unknown when the
adapter cannot name them), the run ends ``failed`` (never ``succeeded``) and ``rplat jobs run`` exits 1. A teardown
asks the provider again, while it still lists a resource billing, until ``teardown_s`` passes.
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
ASK_AGAIN_S = 0.5  # while the provider still lists a terminated resource billing, ask it again this often
MIRROR_RETRY_S = 1.0  # a sweep pulls a stopped job's checkpoints again this often while its cap has room
STATUS_FAILURES = 20  # status reads that may fail in a row before the attempt is stopped
#: The longest a submit takes (the ssh adapter's own call timeout): past this, plus ``STALE_S``, an open claim no
#: longer hides a resource no attempt names.
SUBMIT_S = 300.0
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
        from rplat import yamlfile

        d = yamlfile.load(p.read_text(encoding="utf-8"))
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
    return adapter, not missing and getattr(adapter, "mirrors", True) is not False, []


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


def _end_attempt(meta: Any, workspace_id: str, run_id: str, n: int, **fields: Any) -> dict[str, Any] | None:
    """Write attempt ``n``'s end once: the entry as written, or None when it already had one (nothing is written;
    the first stands)."""
    def ended(j: Journal) -> str | None:
        return f"attempt {n} of run {run_id} already has its end" if j.attempt_end(n) is not None else None

    try:
        return append(meta, workspace_id, run_id, "attempt_end", unless=ended, attempt=n, **fields)
    except Claimed:
        return None


def _end_run(meta: Any, workspace_id: str, run_id: str, after_seq: int, **fields: Any) -> dict[str, Any] | None:
    """Write the run's end for this round once: None (nothing written) when an end newer than entry ``after_seq``
    (the end the round started from, -1 for a new run) is already there."""
    def ended(j: Journal) -> str | None:
        e = j.end
        if e is not None and int(e.get("seq", -1)) > after_seq:
            return f"run {run_id} was already ended: {e.get('reason')}"
        return None

    try:
        return append(meta, workspace_id, run_id, "end", unless=ended, **fields)
    except Claimed:
        return None


def _claim_of(j: Journal, n: Any) -> dict[str, Any] | None:
    """The claim that took attempt ``n`` (it names the runner that follows it)."""
    return next((c for c in reversed(j.of("claim")) if c.get("attempt") == n), None)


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


class PullTimedOut(RuntimeError):
    """A pull did not finish in the time its cap left. Which files it would have copied cannot be told."""


def _pull_within(adapter: Any, job_id: str, dest: str, timeout_s: float | None) -> list[str]:
    """``adapter.pull_checkpoints(job_id, dest)``, given at most ``timeout_s`` (None: no limit). A pull still going
    at its deadline is left to finish on its own into a directory of its own, which it removes; nothing it copies
    late is used, and ``PullTimedOut`` is raised."""
    import threading

    if timeout_s is None:
        return list(adapter.pull_checkpoints(job_id, dest))
    if timeout_s <= 0:
        raise PullTimedOut("no time left before the cap for a pull")
    own = tempfile.mkdtemp(prefix="rplat-pull-")
    lock, box = threading.Lock(), {"done": False, "late": False}

    def pull() -> None:
        try:
            box["names"] = list(adapter.pull_checkpoints(job_id, own))
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            box["error"] = e
        finally:
            with lock:
                box["done"] = True
                late = box["late"]
            if late:
                shutil.rmtree(own, ignore_errors=True)

    t = threading.Thread(target=pull, name=f"rplat-pull-{job_id}", daemon=True)
    t.start()
    t.join(timeout_s)
    with lock:
        if not box["done"]:
            box["late"] = True
            raise PullTimedOut(f"the pull did not finish in the {timeout_s:.1f} s its cap left")
    try:
        if "error" in box:
            raise box["error"]
        for name in box["names"]:
            shutil.move(str(Path(own) / name), str(Path(dest) / name))
        return box["names"]
    finally:
        shutil.rmtree(own, ignore_errors=True)


def _mirror_pull(platform: Any, adapter: Any, job_id: str, workspace_id: str, run_id: str, attempt: int,
                 known: dict[str, dict[str, Any]], timeout_s: float | None = None) -> dict[str, dict[str, Any]]:
    """Pull the job's finished checkpoint files (within ``timeout_s``) and put the new or changed ones in the blob
    store. Returns the files that changed (also merged into ``known``); the caller journals them."""
    changed: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="rplat-mirror-") as tmp:
        for name in _pull_within(adapter, job_id, tmp, timeout_s):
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
    #: Why the job's checkpoints were not all mirrored before its machine was stopped (empty: they were, or the
    #: provider dropped the machine and its disk). The run then ends failed, never succeeded.
    unmirrored: str = ""
    #: The checkpoint files known lost when ``unmirrored``; None: which ones cannot be told.
    lost: list[str] | None = None
    #: The adapter said the machine holding them is gone: pulling again cannot help.
    machine_gone: bool = False
    #: Why the provider's charge for it cannot be told (its resources stopped, its cost unknown): no actual is
    #: recorded, the estimate stays outstanding and it is alerted. Empty when the actual was recorded or not due.
    cost_unknown: str = ""
    #: The runner cancelled the job and nothing confirmed it stopped yet (``_follow``): it is ended only once it is.
    unstopped: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"attempt": self.number, "job_id": self.job_id, "estimate_id": self.estimate_id, "state": self.state,
                "detail": self.detail, "dropped": self.dropped, "cost_usd": self.cost_usd,
                "actual_id": self.actual_id, "leftovers": self.leftovers, "resumed_from": self.resumed_from,
                "teardown_unconfirmed": self.teardown_unconfirmed, "unmirrored": self.unmirrored,
                "lost": self.lost, "cost_unknown": self.cost_unknown}


def _lost_text(a: Attempt) -> str:
    which = f"lost {a.lost}" if a.lost is not None else "which files were lost cannot be told"
    return f"its checkpoints were not all mirrored before its machine was stopped: {which} ({a.unmirrored})"


@dataclass
class RunResult:
    run_id: str
    state: str  # succeeded, failed, cancelled, waiting_approval, refused, unknown (a submit that may have run)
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

    round_seq = -1 if seen_end is None else int(seen_end)  # an end newer than this one is this round's

    def end(state: str, reason: str, request: str | None = None) -> RunResult:
        if _end_run(meta, workspace_id, run_id, round_seq, state=state, reason=reason, request_id=request) is None:
            first_end = journal(meta, workspace_id, run_id).end or {}  # someone else ended it first: theirs stands
            state, reason = str(first_end.get("state")), (f"ended by someone else first ({first_end.get('reason')}); "
                                                          f"this runner had: {reason}")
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
            row = ledger.admit(est, requested_by=member_id, request=req, approval=approval, run=(run_id, n))
        except SpendRefused as e:
            if not started:
                raise JobsRefused("ledger", e.reasons) from None
            _end_attempt(meta, workspace_id, run_id, n, state="refused", detail="; ".join(e.reasons)[:1000],
                         dropped=False, cost_usd=0.0, seconds=0.0)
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
                         teardown_s=teardown_s, round_seq=round_seq)
        attempts.append(a)
        if a.state == "unknown":  # it may run: no end until it is known (a sweep, or a person, settles it)
            sweep(platform, target, adapter=adapter, workspace_id=workspace_id)
            return RunResult(run_id, "unknown", f"attempt {n}: {a.detail}; the run has no end and cannot be resumed "
                             "until that is known", attempts, sorted(known), None, expected)
        left = f"; its resources {a.leftovers} still bill (a leftover alert is raised)" if a.leftovers else ""
        if a.teardown_unconfirmed:
            left += (f"; its teardown is unconfirmed ({a.teardown_unconfirmed}): its estimate stays outstanding and "
                     "a leftover alert is raised")
        if a.cost_unknown:
            left += f"; {a.cost_unknown} (alert raised; rplat jobs close settles it by hand)"
        if a.unmirrored:  # never succeeded with its checkpoints lost
            return end("failed", f"attempt {n} {a.state} but {_lost_text(a)}{left}")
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
                 mirror_every_s: float, teardown_s: float, round_seq: int = -1) -> Attempt:
    """Submit, follow (mirroring), end, tear down, record the actual. Never raises for the job's own failure; an
    interrupt still tears the job down and records it, then propagates.

    A submit that fails other than by refusing (the slot's ``OverBudget`` or ``ValueError``) may have started the
    job. When the adapter names the job anyway (``SubmitUnknown.job_id``) it is followed like any other until the
    adapter says how it ended or that it never started. When it cannot, the attempt is journaled with
    ``submit_unknown`` and no end: its estimate stays outstanding, the run gets no end and cannot be resumed, and a
    leftover alert is raised (the provider's list shows any machine it started as a leftover no attempt names)."""
    from rplat.adapters.compute._paid import SubmitUnknown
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
        submitted_at = time.time()  # the cap runs from here: provisioning bills too
        cap = _Cap(submitted_at + float(spec.max_seconds), est.amount)
        unknown: dict[str, Any] = {}
        try:
            a.job_id = adapter.submit_resumable(spec_n, seed if known else None) if mirror_on \
                else adapter.submit(spec_n)
        except (OverBudget, ValueError) as e:  # refused before anything started (the slot's contract)
            return _refused(a, f"{type(e).__name__}: {e}", meta=meta, ledger=ledger, workspace_id=workspace_id,
                            run_id=run_id, member_id=member_id)
        except BaseException as e:  # unknown: it may have started; never called failed until that is known
            named = e.job_id if isinstance(e, SubmitUnknown) and isinstance(e.job_id, str) and e.job_id else None
            unknown = {"submit_unknown": f"{type(e).__name__}: {e}"[:1000]}
            if named is None:
                a.state, a.detail = "unknown", (f"submit outcome unknown: {type(e).__name__}: {e}; the job may have "
                                                "started and cannot be named")
                if not _journal_attempt(meta, workspace_id, run_id, n, job_id=None, estimate_id=row.id,
                                        max_cost_usd=str(est.amount), max_seconds=float(spec.max_seconds),
                                        submitted_at=submitted_at, started_at=time.time(), resumed_from={}, **unknown):
                    a.detail += "; the attempt was closed (by hand) while its submit ran"
                _alert_problem(meta, workspace_id, run_id, n, a.detail + "; its estimate stays outstanding, and a "
                               "machine it started shows as a leftover no attempt names", lead="submit outcome unknown")
                if not isinstance(e, Exception):
                    raise
                return a
            a.job_id = named  # followed like any submitted job: the adapter says how it ended, or that it never ran
            if not isinstance(e, Exception):
                if not _journal_attempt(meta, workspace_id, run_id, n, job_id=a.job_id, estimate_id=row.id,
                                        max_cost_usd=str(est.amount), max_seconds=float(spec.max_seconds),
                                        submitted_at=submitted_at, started_at=time.time(),
                                        resumed_from={k: known[k]["sha256"] for k in sorted(known)}, **unknown):
                    _closed_under(platform, adapter, a, workspace_id=workspace_id, run_id=run_id,
                                  member_id=member_id, ledger=ledger, teardown_s=teardown_s)
                raise
        t0 = time.time()
        if not _journal_attempt(meta, workspace_id, run_id, n, job_id=a.job_id, estimate_id=row.id,
                                max_cost_usd=str(est.amount), max_seconds=float(spec.max_seconds),
                                submitted_at=submitted_at, started_at=t0,
                                resumed_from={k: known[k]["sha256"] for k in sorted(known)}, **unknown):
            _closed_under(platform, adapter, a, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
                          ledger=ledger, teardown_s=teardown_s)
            return a
        st = _follow(platform, adapter, a, spec, workspace_id=workspace_id, run_id=run_id, known=known,
                     mirror_on=mirror_on, poll_s=poll_s, mirror_every_s=mirror_every_s, cap=cap,
                     margin_s=teardown_s + mirror_every_s)
        _finish(platform, adapter, a, st, t0, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
                ledger=ledger, known=known, mirror_on=mirror_on, teardown_s=teardown_s, cap=cap,
                mirror_every_s=mirror_every_s)
        return a
    except BaseException as e:
        if a.job_id is not None and a.state == "running":
            _interrupted(platform, adapter, a, e, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
                         ledger=ledger, known=known, mirror_on=mirror_on, teardown_s=teardown_s, round_seq=round_seq,
                         cap=cap, margin_s=teardown_s + mirror_every_s)
        raise
    finally:
        shutil.rmtree(seed, ignore_errors=True)


def _journal_attempt(meta: Any, workspace_id: str, run_id: str, n: int, **fields: Any) -> bool:
    """Journal attempt ``n`` once its submit returned, unless the attempt already has its end (a person closed it
    while the submit ran): False then. A job that submit named is journaled under it anyway, marked ``closed``,
    before anything else is done to it: a sweep finds it by that, stops it and charges it if it will not stop."""
    def ended(j: Journal) -> str | None:
        return f"attempt {n} of run {run_id} already has its end" if j.attempt_end(n) is not None else None

    try:
        append(meta, workspace_id, run_id, "attempt", unless=ended, attempt=n, **fields)
        return True
    except Claimed:
        if isinstance(fields.get("job_id"), str):
            append(meta, workspace_id, run_id, "attempt", attempt=n, closed=True, **fields)
        return False


def _closed_under(platform: Any, adapter: Any, a: Attempt, *, workspace_id: str, run_id: str, member_id: str,
                  ledger: Ledger, teardown_s: float) -> None:
    """The attempt was closed (by hand) while its submit ran, and the submit started job ``a.job_id``: nothing may
    run under a closed attempt. Cancel it, tear it down, record what the provider charged beyond the hand settlement
    (``_record_actual``), and alert."""
    meta = platform.meta
    try:
        cost = float(adapter.cancel(a.job_id).cost_usd)
    except Exception:  # noqa: BLE001 - the teardown below says whether it stopped
        cost = 0.0
    a.state = "cancelled"
    a.detail = (f"attempt {a.number} was closed by hand while its submit ran; job {a.job_id}, started by that "
                "submit, is cancelled and torn down here")
    append(meta, workspace_id, run_id, "leftover", attempt=a.number, resources=[], problem=a.detail)
    _alert_problem(meta, workspace_id, run_id, a.number, a.detail, lead="a job started under a closed attempt")
    _settle(platform, adapter, a, cost, workspace_id=workspace_id, run_id=run_id, member_id=member_id, ledger=ledger,
            teardown_s=teardown_s)


def _refused(a: Attempt, why: str, *, meta: Any, ledger: Ledger, workspace_id: str, run_id: str,
             member_id: str) -> Attempt:
    """An attempt that never started: journaled, and its actual is 0."""
    a.state, a.detail = "refused", why
    append(meta, workspace_id, run_id, "attempt", attempt=a.number, job_id=None, estimate_id=a.estimate_id,
           max_cost_usd="0", max_seconds=0.0, started_at=time.time(), resumed_from={})
    _end_attempt(meta, workspace_id, run_id, a.number, state="refused", detail=why[:1000], dropped=False,
                 cost_usd=0.0, seconds=0.0)
    a.actual_id = _record_actual(ledger, meta, workspace_id, run_id, a.number, a.estimate_id, 0.0, member_id,
                                 why)[0].id
    return a


def _follow(platform: Any, adapter: Any, a: Attempt, spec: Any, *, workspace_id: str, run_id: str,
            known: dict[str, dict[str, Any]], mirror_on: bool, poll_s: float, mirror_every_s: float, cap: _Cap,
            margin_s: float) -> Any:
    """Poll the job to its end, mirroring checkpoints as it goes. Past its cap plus slack, or after
    ``STATUS_FAILURES`` unreadable statuses in a row, the job is cancelled. The last pull, after the job ended, is
    kept on ``a`` (``unmirrored``, ``lost``, ``machine_gone``). Every pull gets a deadline: while the job runs, what
    its time cap leaves (at least ``margin_s``); after it stopped, what its cap leaves (``_last_pull_s``)."""

    def last() -> tuple[str, list[str] | None, bool]:
        return _mirror_now(platform, adapter, a, workspace_id, run_id, known,
                           _last_pull_s(adapter, a.job_id, cap, margin_s))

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
                st = JobStatus(a.job_id, "failed", said.cost_usd if said else 0.0,
                               f"status could not be read {failures} times: {e}; cancelled"
                               + ("" if said else " (the cancel failed too)"))
                a.unstopped = _unconfirmed(said)
                if mirror_on:
                    a.unmirrored, a.lost, a.machine_gone = last()
                return st
        if st is not None and st.done:
            if mirror_on:
                a.unmirrored, a.lost, a.machine_gone = last()  # the last pull, after the job ended
            _outcome(platform.meta, workspace_id, run_id, a, st)
            return st
        if mirror_on and (st is None or time.monotonic() - last_mirror >= mirror_every_s):
            last_mirror = time.monotonic()
            _mirror_now(platform, adapter, a, workspace_id, run_id, known,
                        max(cap.until - time.time() - margin_s, margin_s))
        if time.monotonic() > deadline:
            said = _try_cancel(adapter, a.job_id)
            st = JobStatus(a.job_id, "failed", said.cost_usd if said else 0.0,
                           f"still running past its cap plus {STALE_S:g} s: cancelled"
                           + (f" ({said.detail})" if said else " (the cancel failed)"))
            a.unstopped = _unconfirmed(said)
            if mirror_on:
                a.unmirrored, a.lost, a.machine_gone = last()
            return st
        time.sleep(poll_s)


def _try_cancel(adapter: Any, job_id: str) -> Any:
    try:
        return adapter.cancel(job_id)
    except Exception:  # noqa: BLE001 - teardown reads the provider's own list next
        return None


def _unconfirmed(said: Any) -> str:
    """Why a cancel's answer does not prove the job stopped (``""``: the adapter said it is done)."""
    if said is None:
        return "the cancel failed, so nothing says the job stopped"
    if not getattr(said, "done", False):
        return f"after the cancel the adapter still says {getattr(said, 'state', None)!r}"
    return ""


def _outcome(meta: Any, workspace_id: str, run_id: str, a: Attempt, st: Any) -> None:
    """Journal how the adapter said the job ended, as soon as the runner sees it (after the last pull), so a sweep
    settling the attempt of a runner killed before its end keeps that state. Best effort: the end comes next."""
    try:
        append(meta, workspace_id, run_id, "outcome", attempt=a.number, state=st.state, detail=str(st.detail)[:1000],
               cost_usd=float(st.cost_usd), unmirrored=a.unmirrored[:1000], lost=a.lost)
    except Exception:  # noqa: BLE001 - without it a sweep settles the attempt failed, as before
        pass


def _confirm_stopped(adapter: Any, job_id: str, teardown_s: float) -> str:
    """After a cancel nothing confirmed: tear the job's resources down. ``""`` once the provider lists every one of
    them stopped (nothing of the job runs where it ran), or, when it lists none for the job (a local job), once the
    adapter says the job is done; else why not."""
    stopped, billing, problem = _teardown(adapter, job_id, teardown_s)
    if billing:
        return f"the provider still lists {[r.id for r in billing]} billing"
    if problem:
        return problem
    if stopped:
        return ""
    end = time.monotonic() + teardown_s
    while True:
        try:
            st = adapter.status(job_id)
        except Exception as e:  # noqa: BLE001
            why = f"its status cannot be read ({type(e).__name__}: {e})"
        else:
            if st.done:
                return ""
            why = f"the adapter still says {st.state!r}"
        if time.monotonic() >= end:
            return why
        time.sleep(0.1)


def _mirror_now(platform: Any, adapter: Any, a: Attempt, workspace_id: str, run_id: str,
                known: dict[str, dict[str, Any]], timeout_s: float | None = None) -> tuple[str, list[str] | None, bool]:
    """Pull (within ``timeout_s``) and journal the job's checkpoints. Returns (why the pull failed, or ``""``; the
    files it says are lost, None when it cannot tell; whether it says the machine holding them is gone). A failure
    is journaled as ``mirror_failed``."""
    try:
        changed = _mirror_pull(platform, adapter, a.job_id, workspace_id, run_id, a.number, known, timeout_s)
    except Exception as e:  # noqa: BLE001 - a pull from a lost machine fails; what was mirrored before stays
        why = f"{type(e).__name__}: {e}"[:500]
        names = getattr(e, "names", None)
        lost = sorted(str(x) for x in names) if isinstance(names, (list, tuple)) else None
        gone = getattr(e, "gone", False) is True
        append(platform.meta, workspace_id, run_id, "mirror_failed", attempt=a.number, detail=why, lost=lost,
               machine_gone=gone)
        return why, lost, gone
    if changed:
        append(platform.meta, workspace_id, run_id, "mirror", attempt=a.number, files=changed)
    return "", None, False


@dataclass(frozen=True)
class _Cap:
    """Where an attempt's admitted money runs out: its time cap counted from submit, and the amount admitted."""

    until: float  # unix seconds
    usd: Decimal


def _room(adapter: Any, job_id: str, cap: _Cap, margin_s: float) -> tuple[float, str, bool]:
    """How many seconds the job's machine can still be kept (a pull, a wait) and leave ``margin_s`` (a teardown and
    one round) inside its cap: its time cap counted from submit, and at what the provider says its resources bill,
    the money admitted. Returns (seconds, why there are none, whether anything of it still bills). What cannot be
    told has none and counts as billing (the cap comes first)."""
    now = time.time()
    try:
        mine = [r for r in adapter.resources() if r.job_id == job_id]
    except Exception as e:  # noqa: BLE001
        return 0.0, (f"what it charges cannot be checked (the provider's resources could not be read: "
                     f"{type(e).__name__})"), True
    unknown = [r.id for r in mine if not r.cost_known]
    if unknown:
        return 0.0, f"what {unknown} charges cannot be told", True
    billing = any(r.billing for r in mine)
    left = cap.until - now - margin_s
    if left <= 0:
        return 0.0, (f"its time cap ends in {max(0.0, cap.until - now):.1f} s, within the {margin_s:g} s a teardown "
                     "needs"), billing
    spent = sum(r.cost_usd for r in mine)
    rate = sum(r.usd_per_hour for r in mine if r.billing)
    if spent > float(cap.usd) or (rate > 0 and spent + rate * margin_s / 3600.0 >= float(cap.usd)):
        return 0.0, (f"it has charged {spent:.4f} USD of the {cap.usd} admitted, too close to keep it {margin_s:g} s "
                     "more"), billing
    if rate > 0:
        left = min(left, (float(cap.usd) - spent) / rate * 3600.0 - margin_s)
    return max(0.0, left), ("" if left > 0 else f"the {cap.usd} admitted runs out within {margin_s:g} s"), billing


def _last_pull_s(adapter: Any, job_id: str, cap: _Cap, margin_s: float) -> float:
    """The time one pull after the job stopped may take: what its cap leaves while anything of it bills; while
    nothing does, the pull costs nothing, so at least ``margin_s`` even at the cap."""
    room, _, billing = _room(adapter, job_id, cap, margin_s)
    return room if billing else max(room, margin_s)


def _keep_for_mirror(platform: Any, adapter: Any, a: Attempt, *, workspace_id: str, run_id: str,
                     known: dict[str, dict[str, Any]], cap: _Cap, teardown_s: float, mirror_every_s: float) -> None:
    """The job ended and its last pull failed: keep its machine (alerted once) and pull again, only while it stays
    inside its cap. Returns when the pull succeeds (``a.unmirrored`` empty), when the adapter says the machine is
    gone, or at the cap: what is still unmirrored then is lost, and the machine is stopped next."""
    alerted = False
    margin = teardown_s + mirror_every_s
    while a.unmirrored and not a.machine_gone:
        room, near, _ = _room(adapter, a.job_id, cap, margin)
        if room <= 0:
            a.unmirrored += f"; kept no longer: {near}"
            return
        if not alerted:
            _alert_problem(platform.meta, workspace_id, run_id, a.number,
                           f"the last pull after the job ended failed ({a.unmirrored}); its machine is kept and the "
                           f"pull tried again until its cap", lead="its checkpoints are not mirrored yet")
            alerted = True
        time.sleep(min(mirror_every_s, room))
        room, near, _ = _room(adapter, a.job_id, cap, margin)  # the pull gets only what is left: it may be slow
        if room <= 0:
            a.unmirrored += f"; kept no longer: {near}"
            return
        a.unmirrored, a.lost, a.machine_gone = _mirror_now(platform, adapter, a, workspace_id, run_id, known, room)


def _teardown(adapter: Any, job_id: str, teardown_s: float) -> tuple[list[Any], list[Any], str]:
    """Terminate every resource of ``job_id`` the provider says still bills, then read the provider again until it
    says each stopped or ``teardown_s`` passes, asking again (every ``ASK_AGAIN_S``) while it still lists one
    billing. Returns (stopped, still billing, problem)."""
    try:
        mine = [r for r in adapter.resources() if r.job_id == job_id]
    except Exception as e:  # noqa: BLE001
        return [], [], f"the provider's resources could not be read: {type(e).__name__}: {e}"
    problem = ""

    def ask(billing: list[Any]) -> None:
        nonlocal problem
        for r in billing:
            try:
                adapter.terminate(r.id)
            except Exception as e:  # noqa: BLE001 - checked below against the provider's own list
                problem = f"terminate {r.id}: {type(e).__name__}: {e}"

    ask([r for r in mine if r.billing])
    asked = time.monotonic()
    end = asked + teardown_s
    while True:
        try:
            mine = [r for r in adapter.resources() if r.job_id == job_id]
        except Exception as e:  # noqa: BLE001
            return [], [], f"the provider's resources could not be read: {type(e).__name__}: {e}"
        billing = [r for r in mine if r.billing]
        if not billing or time.monotonic() >= end:
            return [r for r in mine if not r.billing], billing, problem
        if time.monotonic() - asked >= ASK_AGAIN_S:  # it still bills: the ask may have been lost or ignored
            ask(billing)
            asked = time.monotonic()
        time.sleep(0.1)


def _finish(platform: Any, adapter: Any, a: Attempt, st: Any, t0: float, *, workspace_id: str, run_id: str,
            member_id: str, ledger: Ledger, known: dict[str, dict[str, Any]], mirror_on: bool,
            teardown_s: float, cap: _Cap, mirror_every_s: float) -> None:
    meta = platform.meta
    if a.unstopped:  # the runner's own cancel: ended only once the job is known stopped
        why = _confirm_stopped(adapter, a.job_id, teardown_s)
        if why:
            a.state = "unknown"
            a.detail = (f"{st.detail}; {a.unstopped}, and it is not confirmed stopped: {why}. It has no end and its "
                        "estimate stays outstanding until it is (a sweep settles it once its runner is gone)")[:1000]
            append(meta, workspace_id, run_id, "leftover", attempt=a.number, resources=[], problem=a.detail)
            _alert_problem(meta, workspace_id, run_id, a.number, a.detail, lead="a cancelled job is not confirmed "
                           "stopped")
            return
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
    if a.dropped:  # the provider lost the machine and its disk: the retry resumes from the mirror
        a.unmirrored, a.lost = "", None
    elif a.unmirrored:
        _keep_for_mirror(platform, adapter, a, workspace_id=workspace_id, run_id=run_id, known=known, cap=cap,
                         teardown_s=teardown_s, mirror_every_s=mirror_every_s)
    fields: dict[str, Any] = dict(state=st.state, detail=a.detail[:1000], dropped=a.dropped,
                                  cost_usd=float(st.cost_usd), seconds=time.time() - t0)
    if a.unmirrored:
        fields.update(unmirrored=a.unmirrored[:1000], lost=a.lost)
    if _end_attempt(meta, workspace_id, run_id, a.number, **fields) is None:
        a.detail += "; its end was already written by someone else (theirs stands)"
    if a.unmirrored:
        _alert_lost(meta, workspace_id, run_id, a)
    _settle(platform, adapter, a, st.cost_usd, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
            ledger=ledger, teardown_s=teardown_s)


def _alert_lost(meta: Any, workspace_id: str, run_id: str, a: Attempt) -> Any:
    mirrored = sorted(journal(meta, workspace_id, run_id).mirror())
    return _alert_problem(meta, workspace_id, run_id, a.number, f"{_lost_text(a)}; mirrored before: {mirrored}",
                          lead="checkpoints lost")


def _settle(platform: Any, adapter: Any, a: Attempt, reported_usd: float, *, workspace_id: str, run_id: str,
            member_id: str, ledger: Ledger, teardown_s: float) -> None:
    """Tear the attempt's resources down and record its actual once the provider says every one stopped. Anything
    still billing is a leftover: alerted, and the estimate stays outstanding. A teardown the provider's list cannot
    confirm is said on the attempt (``teardown_unconfirmed``) and alerted, and the estimate stays outstanding.
    Settling is idempotent: an actual a sweep recorded first is kept."""
    meta = platform.meta
    stopped, billing, problem = _teardown(adapter, a.job_id, teardown_s)
    if stopped:
        append(meta, workspace_id, run_id, "stopped", attempt=a.number, resources=[r.to_dict() for r in stopped])
    if billing or problem:
        a.leftovers = [r.id for r in billing]
        why = "still billing after its job ended and a terminate"
        append(meta, workspace_id, run_id, "leftover", attempt=a.number, resources=[r.to_dict() for r in billing],
               problem=problem)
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
        a.cost_unknown = problem
        return
    cost = max([float(reported_usd)] + [sum(r.cost_usd for r in stopped)])
    row, _ = _record_actual(ledger, meta, workspace_id, run_id, a.number, a.estimate_id, cost, member_id,
                            f"attempt {a.number}: {a.state}")
    a.actual_id, a.cost_usd = row.id, cost


def _interrupted(platform: Any, adapter: Any, a: Attempt, e: BaseException, *, workspace_id: str, run_id: str,
                 member_id: str, ledger: Ledger, known: dict[str, dict[str, Any]], mirror_on: bool,
                 teardown_s: float, cap: _Cap, margin_s: float, round_seq: int = -1) -> None:
    """The runner was interrupted mid-attempt: stop the job, mirror what is there (once: nobody will follow a kept
    machine, so what that pull misses is recorded as lost), end and settle it."""
    try:
        st = adapter.cancel(a.job_id)
        cost = float(st.cost_usd)
        said = "" if st.done else f"the adapter says {st.state!r} after the cancel"
    except BaseException as x:  # noqa: BLE001
        cost, said = 0.0, f"the cancel failed ({type(x).__name__}: {x})"
    try:
        if said and (why := _confirm_stopped(adapter, a.job_id, teardown_s)):
            # like the runner's own cancel: no end until the job is known stopped (a sweep settles it later)
            a.state = "unknown"
            a.detail = (f"the runner was interrupted ({type(e).__name__}: {e}); {said}, and it is not confirmed "
                        f"stopped: {why}. It has no end and its estimate stays outstanding until it is")[:1000]
            append(platform.meta, workspace_id, run_id, "leftover", attempt=a.number, resources=[], problem=a.detail)
            _alert_problem(platform.meta, workspace_id, run_id, a.number, a.detail,
                           lead="a cancelled job is not confirmed stopped")
            return
        if mirror_on:
            a.unmirrored, a.lost, a.machine_gone = _mirror_now(platform, adapter, a, workspace_id, run_id, known,
                                                               _last_pull_s(adapter, a.job_id, cap, margin_s))
        a.state, a.detail = "cancelled", f"the runner was interrupted: {type(e).__name__}: {e}"[:500]
        fields: dict[str, Any] = dict(state="cancelled", detail=a.detail, dropped=False, cost_usd=cost, seconds=0.0)
        if a.unmirrored:
            fields.update(unmirrored=a.unmirrored[:1000], lost=a.lost)
        _end_attempt(platform.meta, workspace_id, run_id, a.number, **fields)
        if a.unmirrored:
            _alert_lost(platform.meta, workspace_id, run_id, a)
        _settle(platform, adapter, a, cost, workspace_id=workspace_id, run_id=run_id, member_id=member_id,
                ledger=ledger, teardown_s=teardown_s)
        _end_run(platform.meta, workspace_id, run_id, round_seq, state="cancelled",
                 reason=a.detail + (f"; {_lost_text(a)}" if a.unmirrored else ""), request_id=None)
    except BaseException:  # noqa: BLE001 - the interrupt is what propagates; a sweep finds anything left
        pass


def _record_actual(ledger: Ledger, meta: Any, workspace_id: str, run_id: str, n: int, estimate_id: str, usd: float,
                   member_id: str | None, why: str) -> tuple[Any, bool]:
    """Record attempt ``n``'s actual once, whoever gets there first (the runner, a sweep in another process, a sweep
    after a crash between the ledger row and its journal entry). Returns (the ledger row, whether this call wrote
    it): the actual already recorded wins, and the journal names it once. When the provider's figure is above what is
    recorded (an actual settled by hand while the job still billed), the difference is recorded too (a shortfall row)
    and alerted: the ledger never holds less than the provider charged."""
    try:
        row, mine = ledger.record_actual(estimate_id, cents_up(usd), recorded_by=member_id, training_job_id=run_id,
                                         note=why[:400]), True
    except SpendRefused:
        st = ledger.state()
        found = st.actual_of(estimate_id)
        if found is None:
            raise
        row, mine = found.entry, False
        if cents_up(usd) > st.charged(estimate_id):
            short = ledger.record_shortfall(estimate_id, cents_up(usd), recorded_by=member_id, training_job_id=run_id,
                                            note=f"attempt {n}: the provider charged {cents_up(usd)}, above the "
                                                 f"{st.charged(estimate_id)} already recorded ({row.id})")
            if short is not None:
                append(meta, workspace_id, run_id, "shortfall", attempt=n, actual_id=short.id,
                       amount=str(short.amount), provider_usd=float(usd))
                _alert_problem(meta, workspace_id, run_id, n, f"the provider charged {cents_up(usd)} for attempt {n}, "
                               f"above the {st.charged(estimate_id)} recorded as its actual ({row.id}); the difference "
                               f"{short.amount} is recorded ({short.id})", lead="charged more than its actual")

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
    if its runner may still be inside ``submit`` (not proven gone, and within ``SUBMIT_S`` or its cap if less, plus
    ``STALE_S``: no submit takes longer, and past its cap a resource it started bills past what was admitted): a
    resource it starts is not named by any journal yet."""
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
            window = min(float(h.get("max_seconds") or 0.0), SUBMIT_S) + STALE_S  # a submit takes no longer
            if now <= at + window and _runner_state(c)[0] != "gone":
                out.append(at)
    return out


def sweep(platform: Any, target: str, *, adapter: Any = None, workspace_id: str | None = None,
          terminate: bool = False, settings: str | Path | None = None, now: float | None = None,
          teardown_s: float = TEARDOWN_S) -> SweepReport:
    """Compare the provider's own list of resources on ``target`` with every journal (see the module doc). Raises an
    alert per leftover, terminates them with ``terminate`` (mirroring first the checkpoints of an attempt that has
    no end), and records the actual of every attempt whose resources the provider now says stopped."""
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
        unended = None
        if hit is not None:
            j, a = hit
            ended = j.attempt_end(a["attempt"]) is not None
            runner, said = _runner_state(_claim_of(j, a["attempt"]))
            stale = now > float(a.get("started_at") or 0.0) + float(a.get("max_seconds") or 0.0) + STALE_S
            if not ended and runner != "gone" and not stale:
                rep.in_flight.append(r.id)  # its runner may still follow it, inside its cap
                continue
            why = ("its attempt ended" if ended else f"{said}, and its attempt has no end" if runner == "gone"
                   else f"its attempt is past its cap plus {STALE_S:g} s with no end (it bills past what was "
                        "admitted)")
            ws, run_id, attempt = j.workspace_id, j.run_id, a["attempt"]
            unended = None if ended else (j, a)
        else:
            why, ws, run_id, attempt = "no run's attempt names it", workspace_id or LOCAL_WORKSPACE_ID, None, None
        _alert(meta, ws, target, r, run_id, attempt, why)
        rep.leftovers.append({"resource": r.to_dict(), "run_id": run_id, "attempt": attempt, "why": why,
                              "workspace_id": ws})
        if terminate:
            if unended is not None and (unended[0].head or {}).get("mirror"):
                _stop_then_pull(platform, adapter, unended[0], unended[1], r.id, rep, teardown_s)
            try:
                adapter.terminate(r.id)
                asked.append(r.id)
            except Exception as e:  # noqa: BLE001
                rep.problems.append(f"terminate {r.id}: {type(e).__name__}: {e}")
    if asked:  # terminated means the provider says it stopped, not that the call returned
        end = time.monotonic() + teardown_s
        left, again = set(asked), time.monotonic()
        while True:
            try:
                left = {r.id for r in adapter.resources() if r.billing} & set(asked)
            except Exception as e:  # noqa: BLE001
                rep.problems.append(f"target {target}: the provider's resources could not be read: {e}")
                break
            if not left or time.monotonic() >= end:
                break
            if time.monotonic() - again >= ASK_AGAIN_S:  # still billing: ask again (the ask may have been lost)
                for x in sorted(left):
                    try:
                        adapter.terminate(x)
                    except Exception:  # noqa: BLE001 - the provider's list says what happened
                        pass
                again = time.monotonic()
            time.sleep(0.1)
        rep.terminated = [x for x in asked if x not in left]
        rep.problems += [f"terminate {x}: asked, and the provider still lists it billing" for x in sorted(left)]
    _settle_open(platform, adapter, target, rep, now)
    return rep


def _attempt_cap(a: Mapping[str, Any]) -> _Cap:
    """An attempt's cap from its journal entry: its time cap counted from submit, and the amount admitted (what
    cannot be read admits nothing)."""
    try:
        usd = Decimal(str(a.get("max_cost_usd")))
        if not usd.is_finite():
            raise ValueError
    except (ValueError, ArithmeticError):
        usd = Decimal("0")
    start = float(a.get("submitted_at") or a.get("started_at") or 0.0)
    return _Cap(start + float(a.get("max_seconds") or 0.0), usd)


def _stop_then_pull(platform: Any, adapter: Any, j: Journal, a: Mapping[str, Any], resource_id: str,
                    rep: SweepReport, teardown_s: float) -> None:
    """Before a sweep terminates the machine of an attempt that has no end (its runner is gone, or it bills past its
    cap): stop the job first, so nothing it writes (a save on SIGTERM included) comes after the last pull, then pull
    its checkpoints into the run's mirror, again every ``MIRROR_RETRY_S`` while its cap leaves room. With an adapter
    that cannot ``halt`` a job and keep its disk, the machine is terminated first. What the last pull cannot get,
    and anything a job not confirmed stopped may still write, is lost with the machine: journaled and alerted, never
    silent."""
    meta, n, job_id = platform.meta, a["attempt"], a["job_id"]
    if any(e.get("attempt") == n and e.get("by") == "sweep" for e in j.of("mirror_failed")):
        return  # an earlier sweep tried, and journaled and alerted the loss
    cap, margin = _attempt_cap(a), teardown_s + MIRROR_RETRY_S
    known = j.mirror()
    unstopped = ""
    halt = getattr(adapter, "halt", None)
    try:
        if callable(halt):
            if not halt(job_id, _room(adapter, job_id, cap, margin)[0]):
                unstopped = "the job could not be confirmed stopped before its last pull"
        else:
            adapter.terminate(resource_id)
            unstopped = "" if _teardown_one(adapter, resource_id, teardown_s) else \
                "the provider did not confirm the machine stopped before its last pull"
    except Exception as e:  # noqa: BLE001 - nothing proves it stopped: the pull below is not the last word
        unstopped = f"the job could not be stopped before its last pull ({type(e).__name__}: {e})"
    while True:
        try:
            changed = _mirror_pull(platform, adapter, job_id, j.workspace_id, j.run_id, n, known,
                                   _last_pull_s(adapter, job_id, cap, margin))
        except Exception as e:  # noqa: BLE001 - tried again while the cap has room; at the cap the loss is recorded
            names = getattr(e, "names", None)
            lost = sorted(str(x) for x in names) if isinstance(names, (list, tuple)) else None
            why = f"{type(e).__name__}: {e}"[:500]
            room, near, _ = _room(adapter, job_id, cap, margin)
            if room > 0 and getattr(e, "gone", False) is not True:
                time.sleep(min(MIRROR_RETRY_S, room))
                continue
            which = f"lost {lost}" if lost is not None else "which files were lost cannot be told"
            _sweep_loss(meta, j, n, rep, lost, f"a sweep stopped its machine (its attempt has no end) and could not "
                        f"mirror its checkpoints first: {which} ({why}; pulled no longer: "
                        f"{near or 'the machine is gone'}); mirrored before: {sorted(known)}")
            return
        if changed:
            append(meta, j.workspace_id, j.run_id, "mirror", attempt=n, files=changed, by="sweep")
        if unstopped:
            _sweep_loss(meta, j, n, rep, None, f"{unstopped}: anything it wrote after that pull is lost with the "
                        f"machine (which files cannot be told); mirrored: {sorted(known)}")
        return


def _sweep_loss(meta: Any, j: Journal, n: int, rep: SweepReport, lost: list[str] | None, msg: str) -> None:
    try:
        append(meta, j.workspace_id, j.run_id, "mirror_failed", attempt=n, detail=msg, lost=lost, by="sweep")
    except RuntimeError as e2:
        rep.problems.append(f"run {j.run_id} attempt {n}: the loss could not be journaled: {e2}")
    _alert_problem(meta, j.workspace_id, j.run_id, n, msg, lead="checkpoints lost")
    rep.problems.append(f"run {j.run_id} attempt {n}: {msg}")


def _teardown_one(adapter: Any, resource_id: str, teardown_s: float) -> bool:
    """Wait (up to ``teardown_s``) for the provider to list ``resource_id`` stopped, asking again while it bills."""
    end, asked = time.monotonic() + teardown_s, time.monotonic()
    while True:
        try:
            if not any(r.id == resource_id and r.billing for r in adapter.resources()):
                return True
        except Exception:  # noqa: BLE001 - unreadable: not confirmed
            return False
        if time.monotonic() >= end:
            return False
        if time.monotonic() - asked >= ASK_AGAIN_S:
            try:
                adapter.terminate(resource_id)
            except Exception:  # noqa: BLE001 - the provider's list says what happened
                pass
            asked = time.monotonic()
        time.sleep(0.1)


def _settle_open(platform: Any, adapter: Any, target: str, rep: SweepReport, now: float) -> None:
    """Record the actual of every ended attempt with none yet, once the provider says all its resources stopped.
    An attempt or claim with no end is ended here only when its runner is proven gone."""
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
        links: tuple[dict[str, Any], dict[tuple[str, int], Any], dict[str, Any]] | None = None
        for c in j.of("claim"):
            n = c.get("attempt")
            if n in numbered:
                continue
            if j.attempt_end(n) is not None:  # closed with no job named: an estimate admitted for it waits for a person
                links = links or _ledger_links(meta, j.workspace_id)
                est = links[1].get((j.run_id, n))
                if est is not None and est.id not in links[2]:
                    rep.problems.append(f"run {j.run_id} attempt {n}: its runner stopped after estimate {est.id} "
                                        f"({est.amount} {est.currency}) was admitted and before it named a job, so "
                                        "what it cost cannot be told here (a machine it started shows as a leftover "
                                        f"no attempt names); settle it: rplat jobs close {j.run_id} --attempt {n}")
                continue
            runner, said = _runner_state(c)
            if runner != "gone":
                if now > float(c.get("at") or 0.0) + float(h.get("max_seconds") or 0.0) + STALE_S:
                    rep.problems.append(f"run {j.run_id} attempt {n}: claimed past its cap with no job named; "
                                        f"{said}, so it is not closed here (a person can: rplat jobs close "
                                        f"{j.run_id} --attempt {n})")
                continue
            try:
                _end_attempt(meta, j.workspace_id, j.run_id, n, state="failed", dropped=False, cost_usd=0.0,
                             seconds=0.0, detail=f"{said} before it named a job; closed by a sweep")
            except RuntimeError as e:
                rep.problems.append(f"run {j.run_id} attempt {n}: could not be closed: {e}")
                continue
            links = links or _ledger_links(meta, j.workspace_id)
            est = links[1].get((j.run_id, n))
            if est is not None and est.id not in links[2]:
                rep.problems.append(f"run {j.run_id} attempt {n}: closed ({said} before it named a job), but estimate "
                                    f"{est.id} ({est.amount} {est.currency}) was admitted for it, so what it cost "
                                    "cannot be told here (a machine it started shows as a leftover no attempt names); "
                                    f"settle it: rplat jobs close {j.run_id} --attempt {n}")
        for a in j.attempts():
            n = a["attempt"]
            if j.actual(n) is not None:  # settled; a job that billed on past it (closed while it ran) is charged too
                mine = by_job.get(a.get("job_id"), [])
                cost = sum(r.cost_usd for r in mine)
                if mine and isinstance(a.get("estimate_id"), str) and not any(r.billing or not r.cost_known
                                                                              for r in mine) \
                        and cents_up(cost) > _journaled_charge(j, n):
                    try:
                        _record_actual(Ledger(meta, j.workspace_id, SpendPolicy.load(platform.home)), meta,
                                       j.workspace_id, j.run_id, n, a["estimate_id"], cost, h.get("member_id"),
                                       f"attempt {n}: charged by its provider past its settlement")
                    except (SpendRefused, RuntimeError) as e:
                        rep.problems.append(f"run {j.run_id} attempt {n}: what it charged could not be recorded: {e}")
                continue
            ended = j.attempt_end(n)
            said = ""
            if ended is None and not isinstance(a.get("job_id"), str):  # a submit whose outcome is unknown
                rep.problems.append(f"run {j.run_id} attempt {n}: its submit's outcome is unknown and names no job, "
                                    "so whether it runs cannot be told: it is not ended here (a machine it started "
                                    "shows as a leftover no attempt names; a person closes it: rplat jobs close "
                                    f"{j.run_id} --attempt {n})")
                continue
            if ended is None:  # only its runner ends it, unless that runner is proven gone
                runner, said = _runner_state(_claim_of(j, n))
                if runner != "gone":
                    if now > float(a.get("started_at") or 0.0) + float(a.get("max_seconds") or 0.0) + STALE_S:
                        rep.problems.append(f"run {j.run_id} attempt {n}: past its cap with no end; {said}, so it "
                                            f"is not ended here (a person can: rplat jobs close {j.run_id} --attempt "
                                            f"{n})")
                    continue
            mine = by_job.get(a.get("job_id"), [])
            if any(r.billing for r in mine):
                continue
            if any(not r.cost_known for r in mine):
                rep.problems.append(f"run {j.run_id} attempt {n}: the provider cannot say what "
                                    f"{', '.join(r.id for r in mine if not r.cost_known)} charged, so its estimate "
                                    f"stays outstanding (settle it: rplat jobs close {j.run_id} --attempt {n})")
                continue
            if not mine and h.get("paid"):
                rep.problems.append(f"run {j.run_id} attempt {n}: the provider lists no resource for job "
                                    f"{a.get('job_id')}; its cost is unknown, so its estimate stays outstanding "
                                    f"(settle it: rplat jobs close {j.run_id} --attempt {n})")
                continue
            seen = next((e for e in j.of("outcome") if e.get("attempt") == n), None) if ended is None else None
            cost = max([float((ended or seen or {}).get("cost_usd") or 0.0), sum(r.cost_usd for r in mine)])
            ledger = Ledger(meta, j.workspace_id, SpendPolicy.load(platform.home))
            try:
                if mine:
                    append(meta, j.workspace_id, j.run_id, "stopped", attempt=n, resources=[r.to_dict() for r in mine])
                if ended is None:
                    lost = [e for e in j.of("mirror_failed") if e.get("attempt") == n and e.get("by") == "sweep"]
                    fields: dict[str, Any] = {}
                    if lost:
                        fields.update(unmirrored=str(lost[-1].get("detail") or "")[:1000], lost=lost[-1].get("lost"))
                    elif seen is not None and seen.get("unmirrored"):
                        fields.update(unmirrored=str(seen["unmirrored"])[:1000], lost=seen.get("lost"))
                    state, how = "failed", ""
                    if seen is not None and seen.get("state") in ("succeeded", "failed", "cancelled"):
                        state, how = seen["state"], f"; the adapter had said it {seen['state']} ({seen.get('detail')})"
                    _end_attempt(meta, j.workspace_id, j.run_id, n, state=state, dropped=False, cost_usd=cost,
                                 seconds=0.0, detail=(f"{said}; settled by a sweep once the provider said its "
                                                      f"resources stopped{how}")[:1000], **fields)
                row, wrote = _record_actual(ledger, meta, j.workspace_id, j.run_id, n, a["estimate_id"], cost,
                                            h.get("member_id"),
                                            f"attempt {n}: settled by a sweep once its resources stopped")
                if wrote:
                    rep.actuals.append(row.id)
            except (SpendRefused, RuntimeError) as e:
                rep.problems.append(f"run {j.run_id} attempt {n}: the actual could not be recorded: {e}")
        _end_if_settled(meta, j.workspace_id, j.run_id, now, rep)


def _journaled_charge(j: Journal, n: int) -> Decimal:
    """What the journal says attempt ``n`` was charged: its actual and any shortfall recorded after it."""
    total = Decimal("0")
    for e in [j.actual(n) or {}] + [x for x in j.of("shortfall") if x.get("attempt") == n]:
        try:
            total += Decimal(str(e.get("amount") or "0"))
        except ArithmeticError:
            pass
    return total


def _runner_state(claim: Mapping[str, Any] | None) -> tuple[str, str]:
    """Whether the runner that made ``claim`` could still write: ``("gone", why)`` only with proof (its pid no
    longer runs on this machine), ``("alive", why)`` while a process has its pid (it, or one that took its pid: the
    safe side), ``("unknown", why)`` for a runner on another host or a claim that names none. Time is never proof:
    a runner can be slow, paused or swapped out for longer than any window."""
    import os
    import socket

    who = (claim or {}).get("runner")
    if not isinstance(who, Mapping):
        return "unknown", "its claim names no runner, so whether it still runs cannot be told"
    host, pid = who.get("host"), who.get("pid")
    if host != socket.gethostname():
        return "unknown", f"its runner ran on {host!r}, not this machine, so only a sweep there can tell"
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return "unknown", f"its claim names no usable pid ({pid!r})"
    if pid == os.getpid():
        return "alive", "its runner is this process"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "gone", f"its runner (pid {pid} on {host}) no longer runs"
    except PermissionError:
        return "alive", f"a process with its runner's pid {pid} still runs (its runner, or one that took its pid)"
    if _zombie(pid):
        return "gone", f"its runner (pid {pid} on {host}) has exited (a zombie not yet reaped)"
    return "alive", f"a process with its runner's pid {pid} still runs (its runner, or one that took its pid)"


def _zombie(pid: int) -> bool:
    """True only when ``ps`` says ``pid`` is a zombie: it exited and runs nothing. Unreadable: False (alive)."""
    import subprocess

    try:
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip().upper().startswith("Z")


def _end_if_settled(meta: Any, workspace_id: str, run_id: str, now: float, rep: SweepReport) -> None:
    """Give a run its end when every attempt it claimed has ended and has its actual and its runner is proven gone
    (it died between the last actual and the end). Written only onto the journal as judged: a runner that wrote
    anything meanwhile wins."""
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
    runner, said = _runner_state(last)
    if runner == "unknown":
        rep.problems.append(f"run {run_id}: every attempt ended and settled and the run has no end; {said} (a "
                            f"person ends it: rplat jobs close {run_id} --attempt <its last> --amount 0)")
    if runner != "gone":
        return
    n = max(int(x) for x in numbers if isinstance(x, int))
    ae = j.attempt_end(n) or {}
    lost = bool(ae.get("unmirrored"))
    state = ae.get("state") if ae.get("state") in ("succeeded", "cancelled") and not lost else "failed"
    seen = len(j.entries)

    def moved(jj: Journal) -> str | None:
        return "the journal moved" if len(jj.entries) != seen else None

    try:
        append(meta, workspace_id, run_id, "end", unless=moved, state=state, request_id=None,
               reason=f"attempt {n} {ae.get('state')}" + ("; its checkpoints were not all mirrored" if lost else "")
                      + f"; {said} and it did not end the run, so a sweep ended it")
        rep.ended.append(run_id)
    except Claimed:
        pass
    except RuntimeError as e:
        rep.problems.append(f"run {run_id}: its end could not be written: {e}")


def _ledger_links(meta: Any, workspace_id: str) -> tuple[dict[str, Any], dict[tuple[str, int], Any], dict[str, Any]]:
    """The workspace's ledger rows read as stored (a ledger that does not check out is still shown, never trusted
    for spend): by id, each estimate a compute attempt admitted by (run, attempt), and each actual by its estimate."""
    from rplat.schema import CostEntry

    rows = {e.id: e for e in meta.find(CostEntry) if e.workspace_id == workspace_id}
    linked: dict[tuple[str, int], Any] = {}
    actual_of: dict[str, Any] = {}
    for e in rows.values():
        try:
            note = json.loads(e.note)
        except (TypeError, ValueError):
            continue
        if not isinstance(note, dict):
            continue
        if e.kind == "estimate" and isinstance(note.get("run_id"), str) and isinstance(note.get("attempt"), int):
            linked[(note["run_id"], note["attempt"])] = e
        elif e.kind == "actual" and isinstance(note.get("against"), str) and note.get("adds_to") is None:
            actual_of[note["against"]] = e  # its first actual; a shortfall adds to it (``_shortfalls``)
    return rows, linked, actual_of


def _shortfalls(rows: Mapping[str, Any]) -> dict[str, Decimal]:
    """What shortfall rows (``Ledger.record_shortfall``) add to each estimate's actual."""
    out: dict[str, Decimal] = {}
    for e in rows.values():
        try:
            note = json.loads(e.note)
        except (TypeError, ValueError):
            continue
        if isinstance(note, dict) and e.kind == "actual" and isinstance(note.get("adds_to"), str) \
                and isinstance(note.get("against"), str):
            out[note["against"]] = out.get(note["against"], Decimal("0.00")) + e.amount
    return out


def list_runs(platform: Any, workspace_id: str) -> list[dict[str, Any]]:
    """Every run of the workspace: state, attempts and cost so far (recorded actuals, else the estimate as a bound).
    A claim whose runner died before it named its attempt shows too, with the estimate admitted for it. A run being
    resumed (a claim newer than its end) is running, not the state its last round ended in."""
    rows, linked, actual_of = _ledger_links(platform.meta, workspace_id)
    extra = _shortfalls(rows)
    out = []
    for j in journals(platform.meta, workspace_id):
        h = j.head or {}
        spent, bound, att = Decimal("0.00"), Decimal("0.00"), []
        entries = {a["attempt"]: a for a in j.attempts()}
        numbers = sorted({x for x in [c.get("attempt") for c in j.of("claim")] + list(entries)
                          if isinstance(x, int) and not isinstance(x, bool)})
        for n in numbers:
            a = entries.get(n)
            act, ae = j.actual(n), j.attempt_end(n)
            est = rows.get(a.get("estimate_id")) if a is not None else linked.get((j.run_id, n))
            amount = act["amount"] if act is not None else None
            if amount is None and est is not None and est.id in actual_of:  # settled in the ledger, not journaled
                amount = str(actual_of[est.id].amount)
            if amount is not None and est is not None and est.id in extra:  # the provider charged more
                amount = str(Decimal(amount) + extra[est.id])
            if amount is not None:
                spent += Decimal(amount)
            elif est is not None:
                bound += est.amount
            if a is None:
                open_state = "claimed"  # its runner had not named a job yet
            else:
                open_state = "unknown" if a.get("submit_unknown") and not a.get("job_id") else "running"
            att.append({"attempt": n, "job_id": (a or {}).get("job_id"), "state": (ae or {}).get("state", open_state),
                        "dropped": (ae or {}).get("dropped", False), "actual": amount,
                        "unmirrored": (ae or {}).get("unmirrored", ""), "lost": (ae or {}).get("lost"),
                        "estimate": str(est.amount) if est is not None else None,
                        "estimate_id": est.id if est is not None else None,
                        "closed_by": (ae or {}).get("closed_by"),
                        "leftover": any(x.get("attempt") == n for x in j.of("leftover")) and amount is None})
        end = j.end
        claims = j.of("claim")
        resumed = end is not None and bool(claims) and int(claims[-1].get("seq", -1)) > int(end.get("seq", -1))
        if j.problems:
            state, reason = "broken", ""
        elif end is None:
            state, reason = "running", ""
        elif resumed:
            state = "running"
            reason = f"resumed at attempt {claims[-1].get('attempt')}; the round before ended {end.get('state')}"
        else:
            state, reason = end.get("state"), end.get("reason", "")
        out.append({"run_id": j.run_id, "name": h.get("name"), "target": h.get("target"),
                    "adapter": h.get("adapter"), "state": state, "reason": reason,
                    "attempts": att, "spent": str(spent), "outstanding": str(bound),
                    "mirrored": sorted(j.mirror()), "problems": j.problems,
                    "started_at": h.get("at")})
    return out


@dataclass
class Closed:
    """What ``close_attempt`` did: the attempt's end (None when it had one), the ledger actual (None when there was no
    estimate), whether this call wrote that actual, and the run's end (None when the run is not over yet)."""

    run_id: str
    attempt: int
    attempt_end: dict[str, Any] | None
    actual_id: str | None
    amount: str | None
    wrote_actual: bool
    run_end: dict[str, Any] | None
    #: Said to the person: an amount given that was not used (the estimate was settled already).
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "attempt": self.attempt, "attempt_end": self.attempt_end,
                "actual_id": self.actual_id, "amount": self.amount, "wrote_actual": self.wrote_actual,
                "run_end": self.run_end, "note": self.note}


def close_attempt(platform: Any, *, workspace_id: str, run_id: str, attempt: int, amount: Any, reason: str,
                  member_id: str, approver: Any = None, adapter: Any = None, settings: str | Path | None = None,
                  policy: SpendPolicy | None = None) -> Closed:
    """A person closes attempt ``attempt`` of ``run_id``: what no runner or sweep can end (see the module doc).

    Refused (``JobsRefused("close", ...)``, nothing written) for: a run or attempt that does not read, an attempt
    already ended and settled, a blank reason, a runner still running on this machine (whatever the attempt's
    state), a provider list that cannot be read, anything on it billing that is this attempt's or that no attempt
    names (it may be this one's machine), a named job whose status the adapter reads and is not over, or an amount
    for an attempt with no estimate. The settlement itself is ``Ledger.settle``: any amount but the estimate needs
    ``approver`` to name a person signed in (``ApprovalRefused`` otherwise). What is recorded is never below what
    the provider (or the runner's journal) says the job charged, whole cents up, written once at that figure (so the
    estimate never holds less in between), and said; a charge above the estimate is recorded as the provider's
    figure (``record_actual``, no person). It is never below the estimate either (an amount below it is raised to
    it, and said) when the attempt names no job, its runner was on another host, or the provider's list does not
    show the job's resources stopped with a known charge: that runner may still be inside submit, the list may lag
    or not have priced it, and nothing here can tell. Then the attempt's end is written (``closed_by``, its cost the ledger's), only onto the
    journal as this close read it (anything else written meanwhile refuses the end, by name) and, once every
    attempt of the run ended and settled, the run's end. Each step is written once, so a close that stopped part way
    is run again to finish."""
    from rplat.improve.ledger import money
    from rplat.schema import is_id

    bad = []
    if not is_id(workspace_id, "ws"):
        bad.append(f"workspace {workspace_id!r} is not a workspace id (ws_...)")
    if not is_id(member_id, "mem"):
        bad.append(f"member {member_id!r} is not a member id (mem_...)")
    if not is_id(run_id, "job"):
        bad.append(f"run {run_id!r} is not a run id (job_...)")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        bad.append(f"attempt must be a whole number >= 1, got {attempt!r}")
    if not isinstance(reason, str) or not reason.strip():
        bad.append("a close needs a reason")
    try:
        amt = money(amount, "amount")
    except ValueError as e:
        bad.append(str(e))
    if bad:
        raise JobsRefused("close", bad)
    reason = " ".join(reason.split())[:400]
    meta, n = platform.meta, attempt
    j = journal(meta, workspace_id, run_id)
    h = j.head
    if j.problems or h is None:
        raise JobsRefused("close", f"run {run_id}: " + "; ".join(j.problems or ["no such run"]))
    claim = _claim_of(j, n)
    entry = next((a for a in j.attempts() if a.get("attempt") == n), None)
    if claim is None and entry is None:
        raise JobsRefused("close", f"run {run_id} has no attempt {n}")
    policy = policy or SpendPolicy.load(platform.home)
    ledger = Ledger(meta, workspace_id, policy)
    try:
        st = ledger.state()
    except SpendRefused as e:
        raise JobsRefused("close", [f"the ledger does not check out: {x}" for x in e.reasons]) from None
    if entry is not None and isinstance(entry.get("estimate_id"), str):
        est = next((r for r in st.rows if r.entry.id == entry["estimate_id"]), None)
        if est is None or est.entry.kind != "estimate":
            raise JobsRefused("close", f"attempt {n} of run {run_id} names estimate {entry['estimate_id']}, which is "
                                       "not an estimate in the ledger")
    else:
        est = next((r for r in st.rows if r.run_id == run_id and r.attempt == n), None)
    ended, journaled = j.attempt_end(n), j.actual(n)
    settled = est is not None and st.actual_of(est.entry.id) is not None
    runner, said = _runner_state(claim)
    if runner == "alive":  # whatever its state: it may be between its end and its teardown and actual
        raise JobsRefused("close", f"attempt {n} of run {run_id}: {said}; it ends, tears down and settles the attempt "
                                   "itself (stop it first)")
    if ended is not None and (est is None or (settled and journaled is not None)):
        if _runner_state(_claim_of(j, max(_numbers(j))))[0] != "alive":  # all settled, no end: a runner elsewhere
            end_entry = _end_closed(meta, workspace_id, run_id, n, member_id, reason)
            if end_entry is not None:
                return Closed(run_id, n, None, (journaled or {}).get("actual_id"), (journaled or {}).get("amount"),
                              False, end_entry)
        raise JobsRefused("close", f"attempt {n} of run {run_id} already ended ({ended.get('state')}) and is settled")
    if est is None and amt != 0:
        raise JobsRefused("close", f"attempt {n} of run {run_id} has no estimate in the ledger (its runner stopped "
                                   "before any money was admitted): there is nothing to settle; give the amount 0")
    note = ""
    named = isinstance((entry or {}).get("job_id"), str)
    if est is not None and not settled and (runner != "gone" or not named) and amt < est.entry.amount:
        # its runner may still be inside submit, or its job still bill: no clock here can tell, so nothing is freed
        note = (f"attempt {n} {'names no job' if not named else 'had its runner elsewhere'} ({said}), so a close "
                f"records at least its estimate: {est.entry.amount}, not the {amt} given")
        amt = est.entry.amount
    if est is not None and not settled and approver is not None and amt != est.entry.amount:
        who = approver.person(meta, workspace_id)  # the yes first, then the provider: nothing starts unseen between

        class _Said:
            def person(self, meta: Any, workspace_id: str) -> dict[str, Any]:
                return who  # the ledger reads this person again, pinned, in the step that writes

        approver = _Said()
    if (ended is None and (entry is not None or est is not None)) or (est is not None and not settled):
        charged, sure = _provider_clear(platform, h, entry, run_id, n, adapter, settings)  # a job may have started
        if not sure and est is not None and not settled and amt < est.entry.amount:
            note = (f"the provider's list does not show the resources of job {(entry or {}).get('job_id')} stopped "
                    "with a known charge (it may lag, or not have priced them yet), so a close records at least its "
                    f"estimate: {est.entry.amount}, not the {amt} given")
            amt = est.entry.amount
        told = ended if ended is not None and not ended.get("closed_by") else \
            next((e for e in j.of("outcome") if e.get("attempt") == n), None)
        try:  # what its runner was told, as a sweep counts it: the larger figure, whole cents up
            charged = max(charged, cents_up(float((told or {}).get("cost_usd") or 0.0)))
        except (TypeError, ValueError):
            pass
    else:
        charged = Decimal("0.00")
    actual_id, amount_s, wrote = None, None, False
    seen, mine = len(j.entries), set()  # the journal as read, and what this close writes to it
    if est is not None:
        found = st.actual_of(est.entry.id)
        if found is None:  # one write, at the charge if that is more: the estimate never holds less in between
            try:
                if charged > max(amt, est.entry.amount):  # the provider's figure, a fact: recorded as a sweep would
                    row = ledger.record_actual(est.entry.id, charged, recorded_by=member_id, training_job_id=run_id,
                                               note=f"run {run_id} attempt {n} closed: {reason}; the provider says "
                                                    f"its job {(entry or {}).get('job_id')} charged {charged}"[:400])
                else:
                    row = ledger.settle(est.entry.id, max(amt, charged),
                                        reason=f"run {run_id} attempt {n} closed: {reason}", member_id=member_id,
                                        approver=approver, run=(run_id, n) if est.run_id else None)
                wrote = True
                if row.amount > amt:
                    note = "; ".join(x for x in (note, f"the provider says its job charged {charged}, more than the "
                                                       f"{amt} given: {row.amount} is recorded") if x)
            except SpendRefused as e:
                again = ledger.state().actual_of(est.entry.id)  # recorded meanwhile (a sweep, the runner): theirs
                if again is None:
                    raise JobsRefused("close", e.reasons) from None
                row = again.entry
        else:
            row = found.entry
        if charged > ledger.state().charged(est.entry.id):  # the provider's figure, as a sweep would record it
            short = ledger.record_shortfall(est.entry.id, charged, recorded_by=member_id, training_job_id=run_id,
                                            note=f"run {run_id} attempt {n}: the provider says its job "
                                                 f"{(entry or {}).get('job_id')} charged {charged}")
            if short is not None:
                mine.add(append(meta, workspace_id, run_id, "shortfall", attempt=n, actual_id=short.id,
                                amount=str(short.amount), provider_usd=float(charged))["seq"])
                note = "; ".join(x for x in (note, f"the provider says its job charged {charged}, more than the "
                                                   f"{row.amount} settled: the difference {short.amount} is recorded "
                                                   f"too ({short.id})") if x)
        total = ledger.state().charged(est.entry.id)
        actual_id, amount_s = row.id, str(total)
        if not wrote and row.amount != amt:  # (and any charge above it is a shortfall row, above)
            note = "; ".join(x for x in (note, f"estimate {est.entry.id} was already settled at {row.amount} ({row.id}, "
                                                f"by {row.recorded_by}); the amount {amt} given is not used") if x)

        def journaled_already(jj: Journal) -> str | None:
            return "already journaled" if jj.actual(n) is not None else None

        try:
            mine.add(append(meta, workspace_id, run_id, "actual", unless=journaled_already, attempt=n,
                            actual_id=row.id, amount=str(row.amount), provider_usd=None,
                            **({"closed_by": member_id} if wrote else {}))["seq"])
        except Claimed:
            pass
    end_entry = None
    if ended is None:  # the state the adapter said, if its runner journaled it before it stopped; else failed
        said_ = next((e for e in j.of("outcome") if e.get("attempt") == n), None) or {}
        state = said_.get("state") if said_.get("state") in ("succeeded", "failed", "cancelled") else "failed"
        fields = {"unmirrored": str(said_["unmirrored"])[:1000], "lost": said_.get("lost")} \
            if said_.get("unmirrored") else {}
        how = f"; the adapter had said it {state} ({said_.get('detail')})" if said_ else ""

        def moved(jj: Journal) -> str | None:  # compare and set: the end goes only onto the journal judged above
            new = [f"{e.get('entry')} (entry {e.get('seq')})" for e in jj.entries[seen:] if e.get("seq") not in mine]
            return ", ".join(new) or None

        try:
            end_entry = append(meta, workspace_id, run_id, "attempt_end", unless=moved, attempt=n, state=state,
                               dropped=False, cost_usd=float(amount_s if amount_s is not None else amt),
                               seconds=0.0, closed_by=member_id,
                               detail=f"closed by hand by {member_id}: {reason} ({said}){how}"[:1000], **fields)
        except Claimed as e:
            raise JobsRefused("close", f"attempt {n} of run {run_id}: its journal moved while this close ran ({e}), "
                                       "so the attempt is not ended on what was judged; read it again (rplat jobs "
                                       f"list) and run the close again{'; ' + note if note else ''}") from None
    return Closed(run_id, n, end_entry, actual_id, amount_s, wrote, _end_closed(meta, workspace_id, run_id, n,
                                                                               member_id, reason), note)


def _provider_clear(platform: Any, h: Mapping[str, Any], entry: Mapping[str, Any] | None, run_id: str, n: int,
                    adapter: Any, settings: str | Path | None) -> tuple[Decimal, bool]:
    """Refuse a close while the provider's list cannot be read, or shows billing either this attempt's job or, when
    the attempt names no job (its submit's outcome is unknown, or its runner died before naming it), anything no
    attempt of any run names: that may be this attempt's machine. Returns what the provider says this attempt's job
    charged (whole cents up; 0 when it names no job or lists nothing it can price), and whether that is the word on
    it: False when the list does not show the job's resources stopped with a known charge (a lagging list shows
    nothing for a job that still bills; an unpriced one counts nothing yet)."""
    target = str(h.get("target") or "")
    if adapter is None:
        try:
            targets = load_targets(platform.home, settings)
        except JobsRefused as e:
            raise JobsRefused("close", e.reasons) from None
        if target not in targets:
            raise JobsRefused("close", f"run {run_id} ran on target {target!r}, which is not configured now: its "
                                       "provider cannot be asked")
        try:
            adapter, _, problems = _tracked(platform, open_target(platform, targets[target]), target)
        except JobsRefused as e:
            raise JobsRefused("close", e.reasons) from None
        if problems:
            raise JobsRefused("close", problems)
    if not callable(getattr(adapter, "resources", None)):
        raise JobsRefused("close", f"target {target}: its adapter cannot list its resources")
    try:
        resources = list(adapter.resources())
    except Exception as e:  # noqa: BLE001
        raise JobsRefused("close", f"target {target}: the provider's resources could not be read ({type(e).__name__}: "
                                   f"{e}), so whether attempt {n} still bills cannot be told") from None
    job_id = (entry or {}).get("job_id")
    if isinstance(job_id, str):
        mine = [r.id for r in resources if r.billing and r.job_id == job_id]
        if mine:
            raise JobsRefused("close", f"attempt {n} of run {run_id}: the provider lists {mine} of its job {job_id} "
                                       "still billing; stop it first (rplat jobs sweep --terminate once it is a "
                                       "leftover, or at the provider)")
        try:  # a job the list does not show may still run: the adapter must say it is over, if it can name it
            st = adapter.status(job_id)
        except KeyError:  # an adapter opened here cannot name a job another process started: only a list that shows
            st = None  # its resources stopped and priced says it is over
        except Exception as e:  # noqa: BLE001
            raise JobsRefused("close", f"attempt {n} of run {run_id}: the status of its job {job_id} cannot be read "
                                       f"({type(e).__name__}: {e}), so whether it still runs cannot be told") from None
        if st is not None and not st.done:
            raise JobsRefused("close", f"attempt {n} of run {run_id}: the adapter says its job {job_id} is "
                                       f"{st.state!r}; stop it first (rplat jobs sweep --terminate, or at the "
                                       "provider)")
        its = [r for r in resources if r.job_id == job_id]
        sure = bool(its) and all(r.cost_known for r in its)  # else it may lag, or not have priced it yet
        return cents_up(sum(float(r.cost_usd) for r in its if r.cost_known)), sure
    named = _attempts_by_job(platform.meta)
    stray = [r.id for r in resources if r.billing and not (r.job_id and r.job_id in named)]
    if stray:
        raise JobsRefused("close", f"attempt {n} of run {run_id} names no job, and target {target} lists {stray} "
                                   "billing that no attempt names: one may be this attempt's machine; stop them first "
                                   "(rplat jobs sweep --terminate)")
    return Decimal("0.00"), True


def _numbers(j: Journal) -> set[int]:
    """Every attempt number the run claimed or journaled."""
    return {x for x in [c.get("attempt") for c in j.of("claim")] + [a.get("attempt") for a in j.attempts()]
            if isinstance(x, int) and not isinstance(x, bool)}


def _end_closed(meta: Any, workspace_id: str, run_id: str, n: int, member_id: str, reason: str) -> dict[str, Any] | None:
    """The run's end after a close, once every attempt it claimed ended and every estimate it admitted is settled,
    and only onto the journal as judged (anything written meanwhile wins). None when it is not over, or already
    has an end newer than its last claim."""
    j = journal(meta, workspace_id, run_id)
    claims = j.of("claim")
    if j.problems or not claims:
        return None
    if j.end is not None and int(j.end.get("seq", -1)) > int(claims[-1].get("seq", 0)):
        return None
    numbers = _numbers(j)
    if any(j.attempt_end(x) is None for x in numbers):
        return None
    if any(j.actual(a.get("attempt")) is None and isinstance(a.get("estimate_id"), str) for a in j.attempts()):
        return None
    last = j.attempt_end(max(numbers)) or {}
    state = last.get("state") if last.get("state") in ("succeeded", "cancelled") and not last.get("unmirrored") \
        else "failed"
    seen = len(j.entries)

    def moved(jj: Journal) -> str | None:
        return "the journal moved" if len(jj.entries) != seen else None

    try:
        return append(meta, workspace_id, run_id, "end", unless=moved, state=state, request_id=None,
                      reason=f"attempt {max(numbers)} {last.get('state')}; ended by hand by {member_id} (closing "
                             f"attempt {n}): {reason}")
    except Claimed:
        return None


def leftover_alerts(meta: Any, workspace_id: str | None = None) -> list[Any]:
    from rplat.schema import Event

    return [e for e in meta.find(Event, type=LEFTOVER) if workspace_id is None or e.workspace_id == workspace_id]
