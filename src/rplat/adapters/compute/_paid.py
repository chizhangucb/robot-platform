"""What a compute adapter adds, beyond the frozen ``Compute`` slot, so B14 can track its jobs to termination.

The slot (``rplat.slots.Compute``) is frozen: submit, status, cancel, active, logs, a cap per job. B14's job runner
(``rplat.improve.jobs``) needs four more things from an adapter whose jobs cost money or run off this machine. They
are plain methods, checked by name (``tracking_problems``); an adapter that declares ``paid`` and lacks one is
refused by the runner, never run untracked.

- ``resources() -> tuple[Resource, ...]``: every resource the provider itself reports for this adapter's account
  (instances, cloud jobs, clusters), billing or not. Provider truth, read fresh: the runner compares it with its
  journal to find leftovers. A provider state the adapter does not know is reported as billing.
- ``terminate(resource_id) -> None``: ask the provider to stop it. Returning is not proof: the runner reads
  ``resources()`` again and counts a resource as gone only when the provider says it stopped.
- ``dropped(job_id) -> bool``: True only when the provider lost the job (an instance preempted or gone), not when
  the command failed. Only a dropped attempt is retried on its own; an unknown cause is never retried (no spend on
  a guess).
- ``submit_resumable(job, resume_from) -> str``: ``submit``, with the files of ``resume_from`` (a local directory, or
  None) placed in the job's checkpoint directory before the command starts. The command finds that directory in
  the environment variable ``CHECKPOINT_ENV``.
- ``pull_checkpoints(job_id, dest) -> list[str]``: copy the checkpoint files the job has written so far into
  ``dest`` (a local directory) and return their names. Called while the job runs (the mirror) and once after. A
  pull that cannot copy every finished file the job wrote raises (``CheckpointsUnmirrored`` when it can say which
  files, or that the machine holding them is gone); it never returns less as if that were all.
- ``halt(job_id, timeout_s) -> bool`` (optional): stop the job's command and keep its checkpoints on the machine for
  one last pull (the machine may still bill: ``terminate`` stops that). True only once the adapter has proof nothing
  of the job runs any more (so nothing writes after the pull); False when it has none within ``timeout_s``. Works
  from any process, not only the one that submitted the job (a sweep stops a dead runner's job this way). Without
  it a sweep must terminate first and pull after, and what that pull cannot get is recorded lost.

An adapter that cannot mirror at all (``mirrors`` is False, say a cloud job service with no storage to mirror to) is run with its
mirror off: nothing is promised, so nothing is resumed.

Checkpoint files: a job writes each one whole under a temporary name starting with ``.`` and renames it into
place, so a pull never copies half a file. Names starting with ``.`` are never pulled.
"""
from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path

CHECKPOINT_ENV = "RPLAT_CHECKPOINT_DIR"
TRACKING_METHODS = ("resources", "terminate", "dropped", "submit_resumable", "pull_checkpoints")
RESOURCE_STATES = ("running", "stopped")  # running: billing until the provider says it stopped


@dataclass(frozen=True)
class Resource:
    """One paid thing as the provider reports it. ``cost_usd`` is what it has charged so far (final once stopped).
    ``cost_known`` is False when the adapter cannot tell (no price or start time): ``cost_usd`` is then not a charge
    and no actual is recorded from it."""

    id: str
    job_id: str | None
    state: str
    usd_per_hour: float
    cost_usd: float
    started_at: float  # unix seconds
    stopped_at: float | None = None
    detail: str = ""
    cost_known: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.cost_known, bool):
            raise ValueError(f"resource {self.id!r}: cost_known must be True or False, got {self.cost_known!r}")
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"a resource needs an id, got {self.id!r}")
        if self.state not in RESOURCE_STATES:
            raise ValueError(f"resource {self.id}: state must be one of {RESOURCE_STATES}, got {self.state!r}")
        for k in ("usd_per_hour", "cost_usd", "started_at"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v >= 0):
                raise ValueError(f"resource {self.id}: {k} must be a finite number >= 0, got {v!r}")

    @property
    def billing(self) -> bool:
        return self.state == "running"

    def to_dict(self) -> dict:
        return {"id": self.id, "job_id": self.job_id, "state": self.state, "usd_per_hour": self.usd_per_hour,
                "cost_usd": self.cost_usd, "started_at": self.started_at, "stopped_at": self.stopped_at,
                "detail": self.detail, "cost_known": self.cost_known}


class CheckpointsUnmirrored(RuntimeError):
    """``pull_checkpoints`` could not copy every finished checkpoint file the job wrote.

    ``names``: the files known not copied (None: which ones cannot be told). ``gone``: the machine that held them is
    gone, so pulling again cannot help."""

    def __init__(self, message: str, names: list[str] | None = None, gone: bool = False):
        super().__init__(message)
        self.names = None if names is None else sorted(names)
        self.gone = bool(gone)


class SubmitUnknown(RuntimeError):
    """``submit`` (or ``submit_resumable``) cannot say whether the job started (its answer was lost, it timed out).

    ``job_id``: the id the job has if it started, when the adapter chose it before asking (None: it cannot name it).
    The runner then follows that id like any submitted job until the adapter confirms how it ended (or that it never
    started); a job it cannot name keeps its attempt open (no end, its estimate outstanding)."""

    def __init__(self, message: str, job_id: str | None = None):
        super().__init__(message)
        self.job_id = job_id


def tracking_problems(adapter: object) -> list[str]:
    """Which tracking methods ``adapter`` lacks (empty: it can be tracked to termination)."""
    return [f"{type(adapter).__name__} has no {m}()" for m in TRACKING_METHODS
            if not callable(getattr(adapter, m, None))]


def checkpoint_names(directory: Path) -> list[str]:
    """The finished checkpoint files directly in ``directory``: regular files whose names do not start with ``.``."""
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_file() and not p.is_symlink()
                  and not p.name.startswith("."))


def copy_checkpoints(src: Path, dest: Path) -> list[str]:
    """Copy the finished checkpoint files of ``src`` into ``dest`` (each through a temporary name, then renamed)."""
    dest.mkdir(parents=True, exist_ok=True)
    names = []
    for name in checkpoint_names(src):
        tmp = dest / f".{name}.part"
        try:
            shutil.copyfile(src / name, tmp)
        except FileNotFoundError:  # renamed away or wiped while copying: not a finished file any more
            tmp.unlink(missing_ok=True)
            continue
        tmp.replace(dest / name)
        names.append(name)
    return names
