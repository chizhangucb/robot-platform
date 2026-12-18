"""Lineage: what any record came from (or, with ``impact``, what depended on it), inside the caller's workspace.
The same query ``rplat lineage`` prints (``rplat.store.lineage``). Needs ``data:read``.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import Missing, answer, frame, store

router = APIRouter()

CLI = {  # command -> the page that shows what it does or records (tests/web/test_cli_routes.py)
    "lineage": "/web/workspaces/{workspace_id}/lineage/{record_id}",
    "data lineage": "/web/workspaces/{workspace_id}/lineage/{record_id}",
}

#: record kinds that have a screen of their own: kind -> path under the workspace
SCREENS = {"round": "rounds", "comparison": "comparisons", "station": "stations"}


def lineage_view(request: Request, p: Principal, record_id: str, impact: bool = False) -> dict[str, Any]:
    """``rplat lineage <id>`` (or ``--impact``) as data: the nodes in order with depth, the field that names each,
    and whether it is stored here. An id that is not stored in this workspace is ``Missing``, the same words as
    one that is not stored at all."""
    from rplat.store.lineage import impact as impact_of
    from rplat.store.lineage import lineage as lineage_of
    from rplat.store.lineage import record_class

    st = store(request, p)
    cls = record_class(record_id)
    rec = st.try_get(cls, record_id) if cls is not None else None
    if rec is None:
        raise Missing(f"{record_id} not found")
    nodes = impact_of(st, record_id) if impact else lineage_of(st, record_id)
    return {"id": record_id, "kind": cls.record_kind(), "workspace_id": p.workspace_id,
            "direction": "impact" if impact else "lineage",
            "nodes": [{**n.to_dict(), "screen": SCREENS.get(n.kind) if n.found else None} for n in nodes]}


@router.get("/workspaces/{workspace_id}/lineage/{record_id}")
def get_lineage(workspace_id: str, record_id: str, request: Request, impact: bool = False,
                p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: lineage_view(request, p, record_id, impact))


@router.get("/web/workspaces/{workspace_id}/lineage/{record_id}")
def lineage_page(workspace_id: str, record_id: str, request: Request, impact: bool = False,
                 p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: lineage_view(request, p, record_id, impact))
    return web.render("lineage.html", view=view, **frame(request, p, "lineage"))
