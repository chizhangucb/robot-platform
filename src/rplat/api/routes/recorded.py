"""Recorded data: every session of the workspace in the session index (``rplat session list``), one session with its
streams, episodes, their rights and the gate exceptions recorded for it (``rplat session show``), every dataset
revision, and one revision with what a trainer would read from it (``rplat data audit``).

Read only, and a read never writes: the dataset reads open the stores as they are, without the one-time upgrades a
command's first open runs (``Datasets.from_platform``).

Data shape. ``sessions_view`` is ``{"sessions": [{"id", "station_id", "station", "mode", "sealed", "started_at_ns",
"ended_at_ns", "episodes"}], "total"}``, newest first. ``session_view`` is ``rplat.data.index.describe``'s dict plus
``station``, ``exceptions`` (``CheckException`` records naming the session: check, who, why) and, per episode,
``rights`` (provenance, licence, owner) and ``allowed_exports``. ``datasets_view`` is ``{"revisions": [...]}`` and
``dataset_view`` the revision, its splits, and ``audit`` (``AuditReport.to_dict()``, or ``{"ok": false, "problem"}``
when the audit itself could not run: never shown as passing).

Sessions and revisions are this workspace's only: the index holds every workspace's rows, and each row is checked
against the caller's before it is shown; an id of another workspace is the same 404 as none. Needs ``data:read``.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import Missing, answer, file_names_only, frame, get, store

router = APIRouter()

CLI = {
    "collect": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "session list": "/web/workspaces/{workspace_id}/sessions",
    "session show": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "run": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "agent run": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "line run": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "import lerobot": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "data gate": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "data except": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "data license": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "data allow-export": "/web/workspaces/{workspace_id}/sessions/{session_id}",
    "twin generate": "/web/workspaces/{workspace_id}/datasets/{revision_id}",
    "data audit": "/web/workspaces/{workspace_id}/datasets/{revision_id}",
}

SHOWN = 300  # the newest this many sessions


def _index(request: Request) -> Any:
    from rplat.data.index import Index

    return Index(request.app.state.platform.home / "index")


def sessions_view(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.schema import Station

    idx = _index(request)
    names = {s.id: s.name for s in store(request, p).find(Station)}
    mine = sorted((s for s in idx.sessions() if s.workspace_id == p.workspace_id),
                  key=lambda s: (s.started_at_ns or 0, s.id), reverse=True)
    counts: dict[str, int] = {}
    for e in idx.episodes():
        if e.workspace_id == p.workspace_id and e.derived_from is None:
            counts[e.session_id] = counts.get(e.session_id, 0) + 1
    return {"total": len(mine), "sessions": [
        {"id": s.id, "station_id": s.station_id, "station": names.get(s.station_id, s.station_id), "mode": s.mode,
         "sealed": s.sealed, "started_at_ns": s.started_at_ns, "ended_at_ns": s.ended_at_ns,
         "episodes": counts.get(s.id, 0)} for s in mine[:SHOWN]]}


def session_view(request: Request, p: Principal, session_id: str) -> dict[str, Any]:
    from rplat.data.index import describe
    from rplat.schema import CheckException, Station, is_id

    idx = _index(request)
    try:
        ses = idx.session(session_id) if is_id(session_id, "ses") else None
    except KeyError:
        ses = None
    if ses is None or ses.workspace_id != p.workspace_id:
        raise Missing(f"session {session_id} not found")
    st = store(request, p)
    eps = [e for e in idx.episodes(session_id) if e.workspace_id == p.workspace_id]
    out = describe(ses, idx.streams(session_id), eps)
    s = st.try_get(Station, ses.station_id)
    out["station"] = s.name if s is not None else ses.station_id
    by_id = {e.id: e for e in eps}
    labels: dict[str, list[dict[str, Any]]] = {}
    for r in idx.rows("label"):
        if r["episode_id"] in by_id:
            labels.setdefault(r["episode_id"], []).append(r)
    for row in out["episodes"]:
        e = by_id[row["episode_id"]]
        row["rights"] = {"provenance": e.rights.provenance, "license": e.rights.license, "owner": e.rights.owner,
                         "restrictions": list(e.rights.restrictions)}
        row["allowed_exports"], row["export_problems"] = _counted_exports(
            request.app.state.platform.meta, e, labels.get(e.id, []))
        row["failure_label"] = e.failure_label
    out["exceptions"] = [{"id": x.id, "check": x.check, "skipped_by": x.skipped_by, "reason": x.reason,
                          "approved_by": x.approved_by, "episode_id": x.episode_id,
                          "created_at": x.created_at.isoformat()}
                         for x in sorted(st.find(CheckException, session_id=session_id), key=lambda x: x.created_at)]
    out.pop("raw_log_key", None)
    out.pop("recovered_log_key", None)
    return out


def _counted_exports(meta: Any, e: Any, rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """The formats the export would count for ``e``, and why any other the index lists is not one: a grant row with
    no recorded decision behind it (``unbacked_grant_problem``) does not count, and a decision record that does not
    check out allows nothing (the export refuses on it)."""
    from rplat.data.index import recorded_export_decisions, unbacked_grant_problem

    if not e.allowed_exports:
        return [], []
    recs, bad = recorded_export_decisions(meta, e.id)
    if bad:
        return [], [f"export decision record(s) {', '.join(sorted(bad))} do not check out: no export counts"]
    allowed, problems = [], []
    for f in e.allowed_exports:
        why = unbacked_grant_problem(rows, recs, f)
        if why is None:
            allowed.append(f)
        else:
            problems.append(why)
    return allowed, problems


def _revision(r: Any) -> dict[str, Any]:
    return {"id": r.id, "name": r.name, "task_id": r.task_id, "task_version": r.task_version,
            "parent_id": r.parent_id, "derivation_id": r.derivation_id, "episodes": len(r.episode_ids),
            "splits": [{"name": s.name, "role": s.role, "episodes": len(s.episode_ids)} for s in r.splits],
            "mix": dict(r.mix), "held_out_set_id": r.held_out_set_id, "digest": r.digest,
            "created_at": r.created_at.isoformat()}


def datasets_view(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.schema import DatasetRevision

    revs = sorted(store(request, p).find(DatasetRevision), key=lambda r: (r.created_at, r.id), reverse=True)
    return {"revisions": [_revision(r) for r in revs]}


def dataset_view(request: Request, p: Principal, revision_id: str) -> dict[str, Any]:
    """One revision and its audit: what a trainer would read from it, without a model."""
    from rplat.data.loader import audit_view
    from rplat.data.revision import Datasets
    from rplat.data.stats import stats_for
    from rplat.schema import DatasetRevision

    rev = get(store(request, p), DatasetRevision, revision_id, "ds")
    platform = request.app.state.platform
    out = _revision(rev)
    try:
        ds = Datasets(meta=platform.meta, blob=platform.blob, index=_index(request), home=platform.home)
        out["audit"] = audit_view(ds, rev, stats=stats_for(ds, rev), recompute_stats=True).to_dict()
        out["audit"]["problem"] = None
    except Exception as e:  # noqa: BLE001 (an audit that cannot run is said, never shown as passing)
        out["audit"] = {"ok": False, "problem": f"the audit could not run: {type(e).__name__}: "
                                                f"{file_names_only(' '.join(str(e).split()))}", "findings": [], "exports": []}
    return out


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/sessions")
def list_sessions(workspace_id: str, request: Request,
                  p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: sessions_view(request, p))


@router.get("/workspaces/{workspace_id}/sessions/{session_id}")
def get_session(workspace_id: str, session_id: str, request: Request,
                p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: session_view(request, p, session_id))


@router.get("/workspaces/{workspace_id}/datasets")
def list_datasets(workspace_id: str, request: Request,
                  p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: datasets_view(request, p))


@router.get("/workspaces/{workspace_id}/datasets/{revision_id}")
def get_dataset(workspace_id: str, revision_id: str, request: Request,
                p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: dataset_view(request, p, revision_id))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/sessions")
def sessions_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: sessions_view(request, p))
    return web.screen("recorded/sessions.html", view=view, **frame(request, p, "data"))


@router.get("/web/workspaces/{workspace_id}/sessions/{session_id}")
def session_page(workspace_id: str, session_id: str, request: Request,
                 p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    s = answer(lambda: session_view(request, p, session_id))
    return web.screen("recorded/session.html", s=s, **frame(request, p, "data"))


@router.get("/web/workspaces/{workspace_id}/datasets")
def datasets_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: datasets_view(request, p))
    return web.screen("recorded/datasets.html", view=view, **frame(request, p, "data"))


@router.get("/web/workspaces/{workspace_id}/datasets/{revision_id}")
def dataset_page(workspace_id: str, revision_id: str, request: Request,
                 p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    d = answer(lambda: dataset_view(request, p, revision_id))
    return web.screen("recorded/dataset.html", d=d, **frame(request, p, "data"))
