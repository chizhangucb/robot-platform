"""Define: what a workspace has defined before anything runs. Its tasks (every version, with its success rule and
judge), its judges and whether their verdicts count (``rplat judge list``), its stored recipes (``rplat recipe
list``), the ladder of improvement methods (``rplat ladder``) and its planner configs. Then one task version with
what was made for it (dataset revisions, checkpoints, rounds, experiments), and one checkpoint as ``rplat checkpoint
show`` prints it (lineage, execution settings, metrics, the latency measured on each host).

Read only: a task, a recipe or a judge validation is written from the command line (no API operation yet).

Data shape. ``define_view``::

    {"tasks": [{"key", "name", "latest": task, "versions": [task, ...]}],    # newest version first
     "judges": [{"id", "name", "kind", "adapter", "counts", "why", "agreement", "interval", "validated_on"}],
     "recipes": [{"id", "key", "version", "name", "rung", "trainer", "config"}],
     "ladder": {"rungs": [Rung.to_dict()], "planned": [{"name", "pr"}]},
     "planners": [{"id", "task_id", "adapter", "version", "skills"}]}
    task = {"id", "key", "version", "name", "instruction", "success_criteria", "judge_id", "variations", "takt_s",
            "created_at"}

A judge's ``counts`` is its standing now (``judge_validation.standing``), never its stored ``validated`` flag alone.
Every read needs ``data:read``.
"""
from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import Refused, answer, file_names_only, frame, get, store

router = APIRouter()

CLI = {
    "ladder": "/web/workspaces/{workspace_id}/define",
    "recipe list": "/web/workspaces/{workspace_id}/define",
    "recipe add": "/web/workspaces/{workspace_id}/define",
    "judge list": "/web/workspaces/{workspace_id}/define",
    "judge validate": "/web/workspaces/{workspace_id}/define",
    "data revise": "/web/workspaces/{workspace_id}/tasks/{task_id}",
    "data add": "/web/workspaces/{workspace_id}/tasks/{task_id}",
    "checkpoint show": "/web/workspaces/{workspace_id}/checkpoints/{checkpoint_id}",
    "checkpoint latency": "/web/workspaces/{workspace_id}/checkpoints/{checkpoint_id}",
    "advise": "/web/workspaces/{workspace_id}/comparisons/{comparison_id}/advice",
}


def _task(t: Any) -> dict[str, Any]:
    return {"id": t.id, "key": t.key, "version": t.version, "previous_id": t.previous_id, "name": t.name,
            "instruction": t.instruction, "success_criteria": t.success_criteria, "judge_id": t.judge_id,
            "variations": list(t.variations), "takt_s": t.takt_s, "created_at": t.created_at.isoformat()}


def _judges(request: Request, st: Any) -> list[dict[str, Any]]:
    from rplat.data.index import Index
    from rplat.eval.judge_validation import parse_evidence, standing
    from rplat.schema import Judge

    idx = Index(request.app.state.platform.home / "index")
    rows = []
    for j in sorted(st.find(Judge), key=lambda j: j.id):
        s = standing(st, idx, j.id)
        rep = parse_evidence(j.validation_evidence) or {}
        rows.append({"id": j.id, "name": j.name, "kind": j.kind, "adapter": j.adapter, "counts": s.counts is True,
                     "why": s.reason, "agreement": rep.get("agreement"), "interval": rep.get("interval"),
                     "validated_on": rep.get("session_ids")})
    return rows


def define_view(request: Request, p: Principal) -> dict[str, Any]:
    from rplat.improve.ladder import PLANNED, RUNGS
    from rplat.schema import PlannerConfig, Recipe, Task

    st = store(request, p)
    by_key: dict[str, list[Any]] = {}
    for t in st.find(Task):
        by_key.setdefault(t.key, []).append(t)
    tasks = []
    for key, vs in sorted(by_key.items()):
        vs.sort(key=lambda t: (t.version, t.created_at), reverse=True)
        tasks.append({"key": key, "name": vs[0].name, "latest": _task(vs[0]), "versions": [_task(t) for t in vs]})
    recipes = [{"id": r.id, "key": r.key, "version": r.version, "name": r.name, "rung": r.rung, "trainer": r.trainer,
                "config": r.model_dump(mode="json")["config"]} for r in sorted(st.find(Recipe), key=lambda r: (r.key, -r.version))]
    planners = [{"id": c.id, "task_id": c.task_id, "adapter": c.adapter, "version": c.version,
                 "skills": list(c.skill_checkpoint_ids)} for c in sorted(st.find(PlannerConfig), key=lambda c: c.id)]
    return {"tasks": tasks, "judges": _judges(request, st), "recipes": recipes, "planners": planners,
            "ladder": {"rungs": [r.to_dict() for r in RUNGS], "planned": [{"name": n, "pr": pr} for n, pr in PLANNED]}}


def task_view(request: Request, p: Principal, task_id: str) -> dict[str, Any]:
    """One task version: its fields, every version of its key, its judge's standing, and what was made for this
    version (dataset revisions, checkpoints, rounds, experiment rounds), newest first."""
    from rplat.schema import Checkpoint, DatasetRevision, Experiment, Round, Station, Task

    st = store(request, p)
    t = get(st, Task, task_id, "task")
    versions = sorted(st.find(Task, key=t.key), key=lambda x: x.version, reverse=True)
    judge = next((j for j in _judges(request, st) if j["id"] == t.judge_id), None) if t.judge_id else None
    stations = {s.id: s.name for s in st.find(Station)}

    def newest(rows: list[Any]) -> list[Any]:
        return sorted(rows, key=lambda r: (r.created_at, r.id), reverse=True)

    return {**_task(t), "versions": [_task(x) for x in versions],
            "judge": judge if judge is not None or not t.judge_id else
            {"id": t.judge_id, "counts": False, "why": f"judge {t.judge_id} is not in this workspace"},
            "revisions": [{"id": r.id, "name": r.name, "episodes": len(r.episode_ids), "parent_id": r.parent_id,
                           "splits": {s.name: len(s.episode_ids) for s in r.splits},
                           "created_at": r.created_at.isoformat()}
                          for r in newest(st.find(DatasetRevision, task_id=t.id))],
            "checkpoints": [{"id": c.id, "policy_adapter": c.policy_adapter, "dataset_revision_id":
                             c.dataset_revision_id, "recipe_id": c.recipe_id, "parent_id": c.parent_id,
                             "created_at": c.created_at.isoformat()}
                            for c in newest(st.find(Checkpoint, task_id=t.id))],
            "rounds": [{"id": r.id, "index": r.index, "station": stations.get(r.station_id, r.station_id),
                        "state": r.state, "decision": r.decision, "created_at": r.created_at.isoformat()}
                       for r in newest(st.find(Round, task_id=t.id))],
            "experiments": [{"id": e.id, "status": e.status, "run_id": _run_of(e),
                             "arm": (e.recipe or {}).get("arm"), "index": (e.recipe or {}).get("index")}
                            for e in newest(st.find(Experiment, task_id=t.id))]}


def _run_of(e: Any) -> str | None:
    """The Experimenter run an experiment round belongs to, when its recipe names one as an id."""
    from rplat.schema import is_id

    run = (e.recipe or {}).get("run_id")
    return run if is_id(run, "ev") else None


def checkpoint_view(request: Request, p: Principal, checkpoint_id: str) -> dict[str, Any]:
    """``rplat checkpoint show`` as data, with the promotions and rounds that name it."""
    from rplat.schema import Checkpoint, Promotion, Round, Station

    st = store(request, p)
    ck = get(st, Checkpoint, checkpoint_id, "ck")
    d = ck.model_dump(mode="json")
    stations = {s.id: s.name for s in st.find(Station)}
    d["promotions"] = [{"id": x.id, "action": x.action, "station_id": x.station_id,
                        "station": stations.get(x.station_id, x.station_id), "comparison_id": x.comparison_id,
                        "created_at": x.created_at.isoformat()}
                       for x in sorted(st.find(Promotion, checkpoint_id=ck.id), key=lambda x: x.created_at)]
    d["rounds"] = [{"id": r.id, "index": r.index, "station": stations.get(r.station_id, r.station_id)}
                   for r in st.find(Round) if r.checkpoint_id == ck.id]
    return d


def advice_view(request: Request, p: Principal, comparison_id: str, rung: str | None,
                target: float | None) -> dict[str, Any]:
    """``rplat advise`` on a stored comparison of this workspace: continue, climb or stop, a recommendation only.
    With no rung given there is no advice yet (the page asks for one). A rung or target the advisor refuses is a
    409 with its reason; a target that is not a number in (0, 1] is a 422 before the advisor runs."""
    from rplat.data.index import Index
    from rplat.improve.advisor import AdviceRefused, advise_stored
    from rplat.improve.ladder import RUNGS
    from rplat.schema import Comparison

    st = store(request, p)
    c = get(st, Comparison, comparison_id, "cmp")
    out: dict[str, Any] = {"comparison_id": c.id, "rung": rung, "target": target,
                           "rungs": [r.name for r in RUNGS], "advice": None}
    if target is not None and not (math.isfinite(target) and 0.0 < target <= 1.0):
        raise ValueError(f"target must be a success rate in (0, 1], not {target!r}")
    if rung is None or not rung.strip():
        return out
    try:
        a = advise_stored(st, c.id, rung_of_candidate=rung.strip(), target=target,
                          index=Index(request.app.state.platform.home / "index"))
    except AdviceRefused as e:
        raise Refused(file_names_only(str(e))) from None
    out["advice"] = a.to_dict()
    return out


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/define")
def get_define(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: define_view(request, p))


@router.get("/workspaces/{workspace_id}/tasks/{task_id}")
def get_task(workspace_id: str, task_id: str, request: Request,
             p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: task_view(request, p, task_id))


@router.get("/workspaces/{workspace_id}/checkpoints/{checkpoint_id}")
def get_checkpoint(workspace_id: str, checkpoint_id: str, request: Request,
                   p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: checkpoint_view(request, p, checkpoint_id))


@router.get("/workspaces/{workspace_id}/comparisons/{comparison_id}/advice")
def get_advice(workspace_id: str, comparison_id: str, request: Request, rung: str | None = Query(None, max_length=64),
               target: float | None = Query(None), p: Principal = Depends(requires("data:read"))) -> dict[str, Any]:
    return answer(lambda: advice_view(request, p, comparison_id, rung, target))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/define")
def define_page(workspace_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: define_view(request, p))
    return web.screen("tasks/define.html", view=view, **frame(request, p, "define"))


@router.get("/web/workspaces/{workspace_id}/tasks/{task_id}")
def task_page(workspace_id: str, task_id: str, request: Request, p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    t = answer(lambda: task_view(request, p, task_id))
    return web.screen("tasks/task.html", t=t, **frame(request, p, "define"))


@router.get("/web/workspaces/{workspace_id}/checkpoints/{checkpoint_id}")
def checkpoint_page(workspace_id: str, checkpoint_id: str, request: Request,
                    p: Principal = Depends(requires("data:read"))) -> Any:
    from rplat.api import web

    ck = answer(lambda: checkpoint_view(request, p, checkpoint_id))
    return web.screen("tasks/checkpoint.html", ck=ck, **frame(request, p, "define"))


@router.get("/web/workspaces/{workspace_id}/comparisons/{comparison_id}/advice")
def advice_page(workspace_id: str, comparison_id: str, request: Request, rung: str | None = Query(None, max_length=64),
                target: str | None = Query(None, max_length=32), p: Principal = Depends(requires("data:read"))) -> Any:
    """The form sends an empty target when none is wanted; anything else must read as a number."""
    from rplat.api import web

    t: float | None = None
    if target is not None and target.strip():
        try:
            t = float(target)
        except ValueError:
            t = math.nan  # refused by the read with its reason, as the API refuses it
    a = answer(lambda: advice_view(request, p, comparison_id, rung, t))
    return web.screen("tasks/advice.html", a=a, **frame(request, p, "compare"))
