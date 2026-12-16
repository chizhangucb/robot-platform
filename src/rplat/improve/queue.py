"""The training queue: every job goes preflight, then the ledger, then A10's ``train_checkpoint``, then its actual.

``submit`` runs one job to the end, in this order:

1. **Preflight** (``rplat.improve.preflight``). Any failed check refuses the job before the ledger sees it.
2. **A yes, if it costs more than the ask threshold.** With no ``request_id`` such a job records a spend approval
   request and stops (``ApprovalNeeded``, ``status`` ``waiting_approval``): it blocks until a signed-in person
   approves the request (``rplat ledger approve``) and the job is submitted again naming it.
3. **Admission.** ``Ledger.admit`` records the estimate in the same step that checks the cap and the threshold, so
   two jobs cannot both pass a cap only one fits under. A job refused here records nothing (its recipe version is
   stored only once it is admitted).
4. **The job.** ``train_checkpoint`` (A10), as merged: its own checks, rights re-reads and records.
5. **The actual**, recorded against the estimate whatever the job did: a refused or failed job still costs what it
   cost. Local compute costs 0.

Rungs 1 and 2 run on this machine at no cost. Paid compute (B14) plugs in at the estimate and the actual.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rplat.improve.ledger import (ApprovalNeeded, Estimate, Ledger, SpendPolicy, SpendRefused, approvals_of,
                                  request_approval)
from rplat.improve.preflight import preflight

LOCAL_ACTUAL = "0"  # local compute on this machine is free


class JobRefused(ValueError):
    """The job did not start. ``reasons`` names each problem; ``stage`` says where (preflight, ledger)."""

    def __init__(self, stage: str, reasons: list[str] | tuple[str, ...]):
        self.stage, self.reasons = stage, tuple(reasons)
        super().__init__(f"{stage}: " + "; ".join(self.reasons))


@dataclass
class JobResult:
    status: str  # succeeded, failed
    estimate: Any
    actual: Any
    recipe: Any
    preflight: Any
    outcome: Any = None  # A10's TrainOutcome when it succeeded
    error: str | None = None
    training_job_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "recipe_id": self.recipe.id if self.recipe else None,
                "rung": self.recipe.rung if self.recipe else None,
                "estimate_id": self.estimate.id, "estimate": str(self.estimate.amount),
                "actual_id": self.actual.id, "actual": str(self.actual.amount), "currency": self.actual.currency,
                "training_job_id": self.training_job_id, "error": self.error,
                "checkpoint_id": self.outcome.checkpoint.id if self.outcome else None,
                "preflight": self.preflight.to_dict()}


def _request(meta: Any, request_id: str | None, workspace_id: str) -> Any:
    from rplat.improve.ledger import REQUEST_EVENT
    from rplat.schema import Event

    if request_id is None:
        return None
    req = meta.try_get(Event, request_id)
    if req is None or req.type != REQUEST_EVENT or req.workspace_id != workspace_id:
        raise JobRefused("ledger", [f"no spend approval request {request_id} in workspace {workspace_id}"])
    return req


def submit(platform: Any, recipe: Any, *, revision_id: str, member_id: str, workspace_id: str,
           policy: SpendPolicy | None = None, request_id: str | None = None, index: Any = None,
           raw_dir: Path | None = None, train: Any = None, quote: Any = None,
           base_checkpoint_id: str | None = None) -> JobResult:
    """Run ``recipe`` (a ``RecipeConfig``) on ``revision_id`` through preflight, the ledger and A10's training.

    Raises ``JobRefused`` (nothing started, nothing recorded) or ``ApprovalNeeded`` (a request is recorded, nothing
    started). Otherwise returns the job's result, succeeded or failed, with its estimate and actual. ``train`` is
    A10's ``train_checkpoint`` unless a test passes a stand-in with its signature. ``quote`` is a price for the job
    from outside preflight (B14's compute quotes, tests, the live proof): it may raise the estimate, never lower it
    below preflight's, and it is in the ledger's currency. ``base_checkpoint_id`` is the checkpoint a rung with
    ``needs_base`` starts from (C04); it is part of what a spend approval is for."""
    from rplat.improve.checkpoint import TrainingFailed, TrainingRefused, train_checkpoint
    from rplat.improve.recipe import RecipeRefused, store_recipe
    from rplat.schema import is_id

    if not is_id(member_id, "mem"):
        raise JobRefused("preflight", [f"member {member_id!r} is not a member id (mem_...)"])
    if not is_id(workspace_id, "ws"):
        raise JobRefused("preflight", [f"workspace {workspace_id!r} is not a workspace id (ws_...)"])
    policy = policy or SpendPolicy.load(platform.home)
    pf = preflight(platform, recipe, revision_id, workspace_id=workspace_id, index=index, currency=policy.currency,
                   base_checkpoint_id=base_checkpoint_id)
    if not pf.ok:
        raise JobRefused("preflight", pf.problems)
    est = pf.estimate
    if quote is not None:
        if not isinstance(quote, Estimate):
            raise JobRefused("preflight", [f"quote {type(quote).__name__} is not an Estimate"])
        if quote.amount < est.amount or quote.currency != est.currency or quote.provider != est.provider:
            raise JobRefused("preflight", [f"quote {quote.amount} {quote.currency} ({quote.provider}) is below "
                                           f"preflight's {est.amount} {est.currency} or for other compute "
                                           f"({est.provider})"])
        est = quote
    if est.provider != "local":  # preflight refuses it already; the actual below is metered for local only
        raise JobRefused("preflight", [f"compute {est.provider} has no actual cost meter yet (B14)"])
    meta = platform.meta
    ledger = Ledger(meta, workspace_id, policy)
    req = _request(meta, request_id, workspace_id)
    approval = None
    job = {"recipe_key": recipe.key, "rung": recipe.rung.number, "recipe_digest": recipe.train.digest(),
           "revision_id": revision_id}
    if base_checkpoint_id is not None:
        job["base_checkpoint_id"] = base_checkpoint_id
    if est.paid and policy.ask_above is not None and est.amount > policy.ask_above:
        cannot = ledger.fits(est)
        if cannot:  # nobody is asked to approve a job that could not run whatever they say
            raise JobRefused("ledger", cannot)
        if req is None:
            req = request_approval(meta, workspace_id, est, requested_by=member_id, context=job)
            raise ApprovalNeeded([f"estimated {est.amount} {est.currency}, above the ask threshold "
                                  f"{policy.ask_above}: waiting for a person's yes to request {req.id}"], req.id)
        asked = dict(req.data.get("context") or {})
        if asked != job:
            raise JobRefused("ledger", [f"request {req.id} was for another job ({asked}), not this one ({job}): a yes "
                                        "is for the job it was asked for"])
        found = approvals_of(meta, req)
        if not found:
            raise ApprovalNeeded([f"request {req.id} has no approval yet: a signed-in person approves it with "
                                  f"rplat ledger approve {req.id}"], req.id)
        approval = found[-1]
    try:
        estimate = ledger.admit(est, requested_by=member_id, request=req, approval=approval)
    except SpendRefused as e:
        raise JobRefused("ledger", e.reasons) from None
    train = train or train_checkpoint
    rec = None
    try:
        rec, _ = store_recipe(meta, workspace_id, recipe)
        base = {} if base_checkpoint_id is None else {"base_checkpoint_id": base_checkpoint_id}
        out = train(platform, revision_id=revision_id, recipe=recipe.train, member_id=member_id, index=index,
                    raw_dir=raw_dir, **base)
    except (TrainingRefused, TrainingFailed, RecipeRefused) as e:
        job_id = getattr(e, "job_id", None)
        actual = ledger.record_actual(estimate.id, LOCAL_ACTUAL, recorded_by=member_id, training_job_id=job_id,
                                      note=f"{type(e).__name__}: {e}"[:500])
        return JobResult("failed", estimate, actual, rec, pf, error=f"{type(e).__name__}: {e}",
                         training_job_id=job_id)
    except BaseException as e:
        try:  # an interrupt or a crash still leaves the job's actual; the original error is what propagates
            ledger.record_actual(estimate.id, LOCAL_ACTUAL, recorded_by=member_id,
                                 note=f"{type(e).__name__}: {e}"[:500])
        except Exception:  # noqa: BLE001
            pass
        raise
    actual = ledger.record_actual(estimate.id, LOCAL_ACTUAL, recorded_by=member_id, training_job_id=out.job.id)
    return JobResult("succeeded", estimate, actual, rec, pf, outcome=out, training_job_id=out.job.id)
