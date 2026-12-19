"""What the B14 tests share: a home with a spend cap, a fake cloud, a resumable training script, and a run helper."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from rplat.adapters.compute.fake_cloud import FakeCloud
from rplat.improve import jobs
from rplat.improve.ledger import Ledger, SpendPolicy
from rplat.platform import Platform
from rplat.schema import new_id

WS = "ws_000000000000000a"
MEM = new_id("mem")
SCRIPT = str(Path(__file__).resolve().parents[1] / "lessons" / "training_jobs" / "resumable_train.py")
RATE = 36.0  # USD per hour: one cent per started second, so every attempt shows in the ledger


def policy(cap: str = "5.00", ask: str = "5.00") -> SpendPolicy:
    return SpendPolicy.from_dict({"total_cap": cap, "ask_above": ask}, "test")


def home(tmp_path: Path) -> Platform:
    return Platform.ephemeral(tmp_path / "home")


def cloud(tmp_path: Path, rate: float = RATE) -> FakeCloud:
    return FakeCloud(root=tmp_path / "fake_cloud", usd_per_hour=rate, poll_s=0.01)


def train_cmd(steps: int = 60, every: int = 10, sleep_s: float = 0.02) -> list[str]:
    return [sys.executable, SCRIPT, str(steps), str(every), str(sleep_s)]


def run(p: Platform, fc: Any, cmd: list[str] | None = None, **kw: Any) -> jobs.RunResult:
    args = dict(
        target="gpu",
        name="fit",
        command=cmd or train_cmd(),
        max_seconds=60,
        workspace_id=WS,
        member_id=MEM,
        policy=kw.pop("policy", policy()),
        adapter=fc,
        poll_s=0.01,
        mirror_every_s=0.01,
        teardown_s=1.0,
    )
    args.update(kw)
    return jobs.run_job(p, **args)


def drop_first(after_checkpoints: int = 3):
    def inject(adapter: Any, n: int) -> None:
        if n == 1:
            adapter.drop_next(after_checkpoints=after_checkpoints, reason="spot instance reclaimed")

    return inject


def dead_runner() -> dict:
    """A claim's runner that is proven gone: this machine, a pid that ran and was reaped."""
    import socket
    import subprocess

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return {"host": socket.gethostname(), "pid": proc.pid}


def ledger_rows(p: Platform, pol: SpendPolicy | None = None) -> list[dict]:
    return Ledger(p.meta, WS, pol or policy()).summary()["rows"]


def final(p: Platform, r: jobs.RunResult) -> dict:
    import json

    f = jobs.journal(p.meta, WS, r.run_id).mirror()["final.json"]
    return json.loads(p.blob.get(f["key"]))


def uninterrupted(steps: int = 60) -> dict:
    """The weights the script ends with when nothing stops it (the same arithmetic, in process)."""
    import random

    w = b = 0.0
    for step in range(steps):
        x = random.Random(step).uniform(-1, 1)
        err = (w * x + b) - (3 * x + 1)
        w -= 0.1 * err * x
        b -= 0.1 * err
    return {"w": w, "b": b}
