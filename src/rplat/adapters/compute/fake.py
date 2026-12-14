"""In-memory compute: jobs run on paper. `true` succeeds, `false` fails, every job has a cost line."""
from __future__ import annotations

import itertools

from rplat.slots import Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

RATE_USD_PER_HOUR = 0.5  # made up, for the fake ledger only


@register("compute", "fake")
class FakeCompute(Compute):
    """Jobs finish on the second status check; a cost ledger; failures on demand. Tests only."""

    CAPABILITIES = frozenset({"paid", "fault_injection"})
    FAKE = True

    def __init__(self):
        self._ids = itertools.count(1)
        self._jobs: dict[str, dict] = {}
        self._fail_next: str | None = None
        self.ledger: list[tuple[str, float]] = []

    def estimate(self, job: JobSpec) -> CostEstimate:
        return CostEstimate(round(RATE_USD_PER_HOUR * job.max_seconds / 3600, 6), "estimate",
                            f"{RATE_USD_PER_HOUR} USD per hour for at most {job.max_seconds} s")

    def submit(self, job: JobSpec) -> str:
        if not job.command:
            raise ValueError("a job needs a command")
        est = self.estimate(job)
        if est.usd > job.max_cost_usd:
            raise OverBudget(f"job {job.name!r} is estimated at {est.usd} USD, above its cap {job.max_cost_usd}")
        jid = f"fake-{next(self._ids)}"
        fail, self._fail_next = self._fail_next, None
        self._jobs[jid] = {"job": job, "state": "running", "polls": 0, "fail": fail, "cost": 0.0, "log": ""}
        return jid

    def _job(self, job_id: str) -> dict:
        if job_id not in self._jobs:
            raise KeyError(f"no job {job_id!r}")
        return self._jobs[job_id]

    def status(self, job_id: str) -> JobStatus:
        j = self._job(job_id)
        if j["state"] == "running":
            j["polls"] += 1
            if j["polls"] >= 2:
                cmd = j["job"].command
                ok = j["fail"] is None and cmd[0] != "false"
                j["state"] = "succeeded" if ok else "failed"
                j["log"] = " ".join(cmd) if ok else (j["fail"] or "exit status 1")
                self._charge(job_id, j)
        return JobStatus(job_id, j["state"], j["cost"], j["log"])

    def _charge(self, job_id: str, j: dict) -> None:
        j["cost"] = self.estimate(j["job"]).usd
        self.ledger.append((job_id, j["cost"]))

    def cancel(self, job_id: str) -> JobStatus:
        j = self._job(job_id)
        if j["state"] == "running":
            j["state"] = "cancelled"
            self._charge(job_id, j)
        return JobStatus(job_id, j["state"], j["cost"], j["log"])

    def active(self) -> tuple[str, ...]:
        return tuple(k for k, j in self._jobs.items() if j["state"] in ("queued", "running"))

    def logs(self, job_id: str) -> str:
        return self._job(job_id)["log"]

    def fail_next(self, reason: str) -> None:
        self._fail_next = reason
