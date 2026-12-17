"""Switching planner is a new planner config plus a comparison, the same as switching checkpoint.

``compare_planners`` builds a cell per planner (each with its planner config record), freezes a paired, interleaved
trial plan over the two configs (``rplat.eval.plan``), runs every trial in its order as one recorded episode
(``rplat.agent.cell.run_plan_session``), stores a ``Trial`` per run, and compares them (``rplat.eval.compare``).

How a trial is judged. A planner that gives no plan, or one the cell refuses (``PlanRefused``), failed the task:
``success`` False, the reason in a ``planner_trial`` event. Such a trial has no episode, so its outcome is recorded
first as a ``planner_refusal`` event tied to the trial (``rplat.eval.provenance.record_refusal``): the comparison
counts it from that record, never from the trial's word (C09, ADR 0021). A refusal that cannot be recorded leaves the
trial unjudged. Anything else that stops a trial before or while it runs
(the station, the recording, a planner that raised for another reason, such as a network error) says nothing about
the planner: the trial stays unjudged (``success`` None), and its pair is left out of the comparison. A run is judged
only when its episode started from the plan's initial condition, the session ended normally and the station gave an
outcome: success exactly when the station's own success signal says so.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def compare_planners(platform: Any, wiring: Any, *, workspace_id: str, baseline: tuple[str, Mapping[str, Any] | None],
                     candidate: tuple[str, Mapping[str, Any] | None], instruction: str, pairs: int, seed: int = 0,
                     allow_fakes: bool = False, episode_s: float | None = None) -> dict[str, Any]:
    from rplat.agent.cell import DEFAULT_EPISODE_S, Cell, PlanRefused, ensure_enrolled
    from rplat.eval.compare import compare, save_comparison
    from rplat.eval.plan import build_plan, freeze
    from rplat.eval.provenance import planner_trial_id, record_refusal
    from rplat.improve.promote import _start_pose
    from rplat.schema import Episode, Event, InitialCondition, Trial

    if isinstance(pairs, bool) or not isinstance(pairs, int) or pairs < 1:
        raise ValueError("pairs must be a whole number >= 1")
    es = DEFAULT_EPISODE_S if episode_s is None else episode_s
    cells = [Cell(platform, wiring=wiring, workspace_id=workspace_id, planner=a,
                  planner_config=None if c is None else dict(c),
                  allow_fakes=allow_fakes, episode_s=es) for a, c in (baseline, candidate)]
    by_id = {c.planner_record.id: c for c in cells}
    if len(by_id) != 2:
        raise ValueError("the baseline and the candidate are the same planner config: nothing to compare")
    station, expected, *_ = ensure_enrolled(platform, wiring, workspace_id, allow_fakes)
    start = _start_pose(expected, wiring.role)
    ics = [InitialCondition(seed=seed + i, arm_start={wiring.role: start}) for i in range(pairs)]
    task = cells[0].task
    plan = freeze(platform.meta, build_plan(workspace_id=workspace_id, task_id=task.id, task_version=task.version,
                                            station_id=station.id, initial_conditions=ics,
                                            planner_config_ids=[c.planner_record.id for c in cells],
                                            sequential=False))
    trials = []
    for spec in sorted(plan.trials, key=lambda s: s.index):
        cell = by_id[spec.planner_config_id]
        success, episode_id, why = None, None, None
        try:
            planned = cell.plan(instruction)
        except PlanRefused as e:
            why = f"the planner gave no plan the cell would run: {e}"
            try:  # the record comes first: a refusal counts only from it
                record_refusal(platform.meta, plan, spec, why)
            except Exception as e2:  # noqa: BLE001 - no record, no verdict: unjudged
                why = f"{why}; and its refusal could not be recorded: {type(e2).__name__}: {e2}"
            else:
                success = False
        except Exception as e:  # noqa: BLE001 - says nothing about the planner: unjudged
            why = f"planning failed: {type(e).__name__}: {e}"
        if why is None:
            from rplat.agent.cell import run_plan_session

            try:
                run = run_plan_session(platform, wiring, plan=planned["plan"], make_skills=cell.make_skills,
                                       planner_config=cell.planner_record, task=task, workspace_id=workspace_id,
                                       seed=spec.initial_condition.seed, episode_s=es, sim_time=True,
                                       allow_fakes=allow_fakes, trial_plan_id=plan.id, trial_index=spec.index,
                                       initial_condition=spec.initial_condition, instruction=instruction,
                                       tool_server_version="")
            except Exception as e:  # noqa: BLE001 - the station or the recording: unjudged
                why = f"the run failed: {type(e).__name__}: {e}"
                made = getattr(e, "run", None)  # it ran, but its result was not all recorded: name the episode
                if made is not None and made.episode is not None and made.episode.episode_id and \
                        platform.meta.try_get(Episode, made.episode.episode_id) is not None:
                    episode_id = made.episode.episode_id
            else:
                res = run.episode
                ep = platform.meta.try_get(Episode, res.episode_id) if res is not None and res.episode_id else None
                episode_id = ep.id if ep is not None else None
                if ep is not None and ep.initial_condition == spec.initial_condition and run.session.stopped is None \
                        and res.outcome in ("success", "failure"):
                    success = res.outcome == "success"
                else:
                    why = (f"not judged: stopped {run.session.stopped!r}, outcome "
                           f"{res.outcome if res else None!r}, initial condition as planned "
                           f"{ep is not None and ep.initial_condition == spec.initial_condition}")
        t = platform.meta.put(Trial(id=planner_trial_id(plan.id, spec.index), workspace_id=workspace_id,
                                    plan_id=plan.id, index=spec.index,
                                    planner_config_id=spec.planner_config_id, station_id=spec.station_id,
                                    episode_id=episode_id, initial_condition=spec.initial_condition, success=success))
        platform.meta.put(Event(workspace_id=workspace_id, station_id=station.id, type="planner_trial",
                                severity="info" if why is None else "warn",
                                data={"trial_id": t.id, "plan_id": plan.id, "index": spec.index,
                                      "planner_config_id": spec.planner_config_id, "success": success,
                                      "reason": why}))
        trials.append(t)
    a, b = (c.planner_record.id for c in cells)
    from rplat.improve.round import _index

    # who recorded each trial's outcome is read from the index and meta (C09): a trial that names an episode
    # counts only from its record, a refused plan only from its refusal record
    result = compare(plan, trials, a, b, meta=platform.meta, index=_index(platform))
    c = save_comparison(platform.meta, result)
    return {"plan_id": plan.id, "comparison_id": c.id, "baseline": {"adapter": baseline[0], "planner_config_id": a},
            "candidate": {"adapter": candidate[0], "planner_config_id": b},
            "p_baseline": c.p_baseline, "p_candidate": c.p_candidate, "pairs_judged": result.pairs.n,
            "pairs_planned": result.pairs_planned, "pairs_excluded": result.pairs_excluded,
            "trials": [{"index": t.index, "planner_config_id": t.planner_config_id, "success": t.success,
                        "episode_id": t.episode_id} for t in trials]}
