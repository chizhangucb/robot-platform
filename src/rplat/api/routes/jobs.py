"""Jobs and spend: every training job (``rplat train``, ``rplat queue run``), every compute run with its attempts and
cost so far (``rplat jobs list``, from the run journals), leftovers recorded as still billing, and the cost ledger:
spend against the cap with every estimate and actual (``rplat ledger``) and each spend approval request with its yes
(``rplat ledger requests``).

Read only, and from the records: unlike ``rplat jobs list`` the screen asks no provider what is running now (that
needs the provider's keys and a network call on every page load); it shows what was recorded, including the
leftover alerts a sweep wrote. Approving spend stays a signed-in person's command (``rplat ledger approve``).

Data shape: ``{"training_jobs": [{"id", "task_id", "trainer", "compute", "status", "dataset_revision_id",
"output_checkpoint_id", "requested_by", "created_at"}], "runs": list_runs(...), "alerts": [{"id", "at", "data"}],
"ledger": Ledger.summary() without the settings file's path, "requests": [{"request_id", "amount", "currency",
"provider", "resource", "approvals"}]}``. Needs ``data:read``.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import answer, file_names_only, frame, store

router = APIRouter()

CLI = {
    "jobs list": "/web/workspaces/{workspace_id}/jobs",
    "jobs run": "/web/workspaces/{workspace_id}/jobs",
    "jobs resume": "/web/workspaces/{workspace_id}/jobs",
    "jobs close": "/web/workspaces/{workspace_id}/jobs",
    "train": "/web/workspaces/{workspace_id}/jobs",
    "queue run": "/web/workspaces/{workspace_id}/jobs",
    "ledger": "/web/workspaces/{workspace_id}/jobs",
    "ledger requests": "/web/workspaces/{workspace_id}/jobs",
    "ledger approve": "/web/workspaces/{workspace_id}/jobs",
    "ledger settle": "/web/workspaces/{workspace_id}/jobs",
}


def jobs_view(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.improve.jobs import leftover_alerts, list_runs
    from rplat.improve.ledger import REQUEST_EVENT, Ledger, SpendPolicy, approvals_of
    from rplat.schema import Event, TrainingJob

    platform = request.app.state.platform
    st = store(request, p)
    jobs = [{"id": j.id, "task_id": j.task_id, "trainer": j.trainer, "compute": j.compute, "status": j.status,
             "dataset_revision_id": j.dataset_revision_id, "output_checkpoint_id": j.output_checkpoint_id,
             "requested_by": j.requested_by, "created_at": j.created_at.isoformat()}
            for j in sorted(st.find(TrainingJob), key=lambda j: (j.created_at, j.id), reverse=True)]
    # the ledger's own checks need the store's version reads (a scoped store has none); it reads only rows of the
    # caller's workspace (``Ledger.state`` filters on it) and writes nothing in ``summary``
    ledger = Ledger(platform.meta, p.workspace_id, SpendPolicy.load(platform.home)).summary()
    settings = dict(ledger.get("settings") or {})
    for k in ("source", "path"):
        settings.pop(k, None)  # where the server keeps its settings file is not the reader's business
    settings["problems"] = [file_names_only(x) for x in settings.get("problems") or []]
    ledger["settings"] = settings
    ledger["problems"] = [file_names_only(x) for x in ledger.get("problems") or []]
    requests = []
    for e in sorted(st.find(Event, type=REQUEST_EVENT), key=lambda e: e.created_at, reverse=True):
        d = e.model_dump(mode="json")["data"]
        requests.append({"request_id": e.id, "at": e.created_at.isoformat(), "amount": d.get("amount"),
                         "currency": d.get("currency"), "provider": d.get("provider"), "resource": d.get("resource"),
                         "approvals": [a.id for a in approvals_of(st, e)]})
    alerts = [{"id": e.id, "at": e.created_at.isoformat(), "data": e.model_dump(mode="json")["data"]}
              for e in leftover_alerts(st, p.workspace_id)]
    return {"training_jobs": jobs, "runs": list_runs(platform, p.workspace_id), "alerts": alerts,
            "ledger": ledger, "requests": requests}


@router.get("/workspaces/{workspace_id}/jobs")
def get_jobs(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: jobs_view(request, p))


@router.get("/web/workspaces/{workspace_id}/jobs")
def jobs_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: jobs_view(request, p))
    return web.screen("recorded/jobs.html", view=view, **frame(request, p, "data"))
