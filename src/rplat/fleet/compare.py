"""Cross-station and cross-site comparison: tell a station problem from a policy problem.

A fleet run holds the policy fixed and varies the station. One checkpoint runs the same initial conditions on every
station of a template's fleet, under one frozen trial plan (pair ``p`` is initial condition ``p``, run once on every
station). Every trial links to its episode, so every number traces to snapshot, checkpoint and plan.

Each comparison is a difference in success rate with Newcombe's hybrid score interval for two independent proportions
(Newcombe 1998, Stat Med 17:873, method 10), at the Bonferroni level ``1 - alpha / stations`` for stations and
``1 - alpha / sites`` for sites, so ten looks do not buy a false flag. The rules (C01 round 1):

- Matched pairs. A comparison counts only the pairs (initial conditions) judged at the station and at every station
  of its rest, so a seed judged on one side only never moves a difference. Unjudged trials make the run incomplete.
- Rests. A station's rest is the other stations of the fleet that ran on the template and have a judged trial. It is
  compared with the rest of its site when that holds at least ``MIN_REST`` (two) stations, and always with the rest
  of the fleet; it is flagged only when every comparison made says the same (worse, or better). So a whole bad site
  of three or more flags no station (its stations match each other), and a station unlike its own site but not
  unlike the fleet is not flagged. A site with one other station is too few: that test is symmetric.
- Worse first. Worse stations are found step by step: each step compares the stations not yet found with rests that
  hold none of those found, until no new one is; a worse station keeps the comparison it was found by. So one bad
  station never makes a good mate look ``better``: "better" is only ever said against rests with no worse station.
- Two left. A station whose rest holds one station is not told apart from it: if they differ, both are flagged
  ``differs`` and the reason says the comparison cannot say which.
- Whole site. A site of two or more stations that are all worse is a site problem: they are not flagged as stations
  and are counted in the site comparison.
- Sites. Each site is compared with the other sites on matched pairs, its worse and off-template stations left out
  (its ``better`` ones kept). A site left with no station is shown as not compared, with the reason, never as 0/0.

What it says:

- ``station``: one or more stations stand out (or ran on a snapshot that does not match the template).
- ``incomplete``: no station stands out and some trials have no judged outcome, so nothing more is claimed.
- ``site``: no station stands out, but a site does.
- ``inconclusive``: nothing stands out, but some interval does not rule out a difference of ``min_effect``: these
  trials could not have shown one, so neither ``consistent`` nor ``policy`` is claimed.
- ``policy``: nothing stands out, every interval rules out ``min_effect``, and the fleet's interval lies below the
  target asked for: the rate is the policy's.
- ``consistent``: nothing stands out and every interval rules out ``min_effect`` (no target, or the fleet is not
  shown below it).

Intervals are always shown. When the trials could not have seen a station effect of ``min_effect``, the result says
so and is labelled exploratory.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rplat.schema import InitialCondition, Station, Trial, TrialPlan, derived_id

__all__ = ["RUN_EVENT", "ResultError", "diff_interval", "fleet_plan", "check_fleet_plan", "scripted_checkpoint",
           "run_fleet", "record_trials", "compare_fleet", "load_comparison", "FleetComparison", "StationRun"]

RUN_EVENT = "fleet_run"


class ResultError(ValueError):
    """Trials or a plan that are not a fleet run, with the reason."""


def diff_interval(k1: int, n1: int, k2: int, n2: int, level: float) -> tuple[float, float, float]:
    """``(p1 - p2, low, high)``: Newcombe's hybrid score interval for the difference of two independent proportions
    (method 10), built from the two Wilson intervals at ``level``. A side with no trials gives ``(d, -1, 1)``."""
    from rplat.eval.stats import wilson

    if n1 == 0 or n2 == 0:
        p1 = k1 / n1 if n1 else 0.0
        p2 = k2 / n2 if n2 else 0.0
        return p1 - p2, -1.0, 1.0
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, level)
    l2, u2 = wilson(k2, n2, level)
    d = p1 - p2
    return d, max(-1.0, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)), \
        min(1.0, d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


# ---------------------------------------------------------------- the plan


def _start(profile: Mapping[str, Any], role: str) -> list[float]:
    from rplat.station.limits import start_pose_of

    pose, _ = start_pose_of(profile)
    return [x for r, x in zip(profile["joint_order"], pose) if r.startswith(f"{role}/")]


def fleet_plan(*, workspace_id: str, task: Any, template: Any, stations: Sequence[Station], checkpoint_id: str,
               trials: int, seed: int = 0) -> TrialPlan:
    """The frozen plan of a fleet run: ``trials`` initial conditions (seeds ``seed`` on), each run once on every
    station, all of one checkpoint. The start pose is the template's, which every station's snapshot matches."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ResultError(f"trials per station is a whole number >= 1, got {trials!r}")
    if len(stations) < 2:
        raise ResultError(f"a fleet comparison needs at least two stations, the fleet has {len(stations)}")
    arms = [d.role for d in template.devices if d.kind == "arm"]
    if len(arms) != 1:
        raise ResultError(f"template {template.name!r} has {len(arms)} arms; a fleet run needs one")
    start = _start(template.safety_profile, arms[0])
    specs, index = [], 0
    for p in range(trials):
        ic = InitialCondition(seed=seed + p, arm_start={arms[0]: start})
        for st in stations:
            specs.append({"index": index, "station_id": st.id, "pair": p, "initial_condition": ic,
                          "checkpoint_id": checkpoint_id})
            index += 1
    plan = TrialPlan(workspace_id=workspace_id, task_id=task.id, task_version=task.version,
                     checkpoint_ids=(checkpoint_id,), trials=specs, sequential=False)
    check_fleet_plan(plan)
    return plan


def check_fleet_plan(plan: TrialPlan) -> list[str]:
    """The plan's stations in run order, after checking it is a fleet plan: one checkpoint, and every pair runs one
    initial condition once on each of the same stations. Anything else is refused (``ResultError``)."""
    if len(plan.checkpoint_ids) != 1 or plan.planner_config_ids:
        raise ResultError(f"plan {plan.id} is not a fleet plan: it runs {len(plan.checkpoint_ids)} checkpoints and "
                          f"{len(plan.planner_config_ids)} planner configs, a fleet plan runs one checkpoint")
    pairs: dict[int, list] = {}
    for s in sorted(plan.trials, key=lambda s: s.index):
        pairs.setdefault(s.pair, []).append(s)
    if sorted(pairs) != list(range(len(pairs))):
        raise ResultError(f"plan {plan.id}: pairs are not numbered 0 to {len(pairs) - 1}")
    order = [s.station_id for s in pairs[0]]
    if len(set(order)) != len(order) or len(order) < 2:
        raise ResultError(f"plan {plan.id}: a fleet plan runs each of two or more stations once per pair")
    for p, specs in pairs.items():
        if [s.station_id for s in specs] != order:
            raise ResultError(f"plan {plan.id}: pair {p} does not run the same stations as pair 0")
        if any(s.initial_condition != specs[0].initial_condition for s in specs):
            raise ResultError(f"plan {plan.id}: pair {p} does not run one initial condition on every station")
    return order


def scripted_checkpoint(platform: Any, workspace_id: str, wiring: Any, allow_fakes: bool) -> tuple[Any, Any]:
    """``(task, checkpoint)`` the scripted baseline runs as on a station with this wiring: the same records
    ``run_sim_session`` uses for ``policy_name="scripted"`` with its defaults (5 steps per call of 10-row chunks)."""
    from rplat import slots
    from rplat.data.index import Index
    from rplat.station.discovery import require_allowed
    from rplat.station.loop import ensure_checkpoint, ensure_task, scripted_policy

    require_allowed("robot", wiring.robot, allow_fakes)
    robot = slots.create("robot", wiring.robot, role=wiring.role, control_hz=wiring.control_hz)
    role = robot.equipment().arms[0].role
    policy = scripted_policy(role, float(wiring.control_hz), 10, robot=robot)
    task = ensure_task(platform.meta, workspace_id, Index(platform.home / "index").locked())
    ck = ensure_checkpoint(platform.meta, task, policy, "scripted", 5, Index(platform.home / "index").locked())
    return task, ck


# ---------------------------------------------------------------- running it


@dataclass
class StationRun:
    station_id: str
    name: str
    result: dict | None  # ``SessionResult.to_dict()``
    error: str | None
    seconds: float
    delay_s: float = 0.0


def _run_one(config: Any, wiring: Any, kw: dict[str, Any]) -> tuple[dict | None, str | None, float]:
    """One station's session, in a worker process (or this one): its result, or the error that stopped it."""
    from rplat.platform import Platform
    from rplat.station.loop import run_sim_session

    t0 = time.monotonic()
    platform = config if isinstance(config, Platform) else Platform(config)
    try:
        r = run_sim_session(platform, wiring, **kw)
    except Exception as e:  # noqa: BLE001 (a station that does not run is recorded, never a crash of the fleet)
        return None, f"{type(e).__name__}: {' '.join(str(e).split())}", time.monotonic() - t0
    return r.to_dict(), None, time.monotonic() - t0


def _die_with_parent(parent: int) -> None:
    """A fleet worker's initializer: the worker ends as soon as the process that started it is gone, even killed
    with SIGKILL, so no station keeps running and storing episodes that no trial of the run will ever name. macOS
    has no parent death signal, so a daemon thread checks the parent every 0.2 s."""
    import os
    import threading

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(0.2)
        os._exit(70)

    if os.getppid() != parent:
        os._exit(70)
    threading.Thread(target=watch, name="fleet-worker-parent-watch", daemon=True).start()


def _worker_pool(workers: int) -> Any:
    """The process pool of a fleet run: spawned workers that die with this process (``_die_with_parent``)."""
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_die_with_parent, initargs=(os.getpid(),))


def run_fleet(platform: Any, plan: TrialPlan, *, workspace_id: str, wirings: Mapping[str, Any], episode_s: float,
              allow_fakes: bool, policy_name: str | None, workers: int = 1,
              delays: Mapping[str, float] | None = None) -> list[StationRun]:
    """Run every station's trials of ``plan`` as one session per station, stations side by side in ``workers``
    processes (1: one after another in this process). ``wirings`` maps station id to its wiring; ``delays`` adds
    a simulated policy reply delay at a station (fault injection, simulated stations only)."""
    order = check_fleet_plan(plan)
    delays = dict(delays or {})
    missing = [sid for sid in order if sid not in wirings]
    if missing:
        raise ResultError(f"no wiring for stations {', '.join(missing)}")
    seeds = sorted({s.pair: s.initial_condition.seed for s in plan.trials}.items())
    first = seeds[0][1]
    if first is None or [s for _, s in seeds] != list(range(first, first + len(seeds))):
        raise ResultError(f"plan {plan.id}: seeds must run consecutively from pair 0")
    base = {"episodes": len(seeds), "workspace_id": workspace_id, "seed": first, "episode_s": episode_s,
            "sim_time": True, "threaded": False, "allow_fakes": allow_fakes}
    if policy_name is not None:
        base["policy_name"] = policy_name
    else:
        base["checkpoint_id"] = plan.checkpoint_ids[0]
    from rplat.fleet.template import station_dir

    jobs = {sid: (wirings[sid], {**base, "sim_latency_s": float(delays.get(sid, 0.0)),
                                 "station_dir": station_dir(platform, workspace_id, sid)}) for sid in order}
    out: dict[str, tuple] = {}
    if workers <= 1:
        for sid, (w, kw) in jobs.items():
            out[sid] = _run_one(platform, w, kw)
    else:
        with _worker_pool(workers) as pool:
            futs = {sid: pool.submit(_run_one, platform.config, w, kw) for sid, (w, kw) in jobs.items()}
            for sid, f in futs.items():
                try:
                    out[sid] = f.result()
                except Exception as e:  # noqa: BLE001 (a worker that died: the station is recorded as not run)
                    out[sid] = (None, f"the worker running it failed: {type(e).__name__}: {e}", 0.0)
    return [StationRun(sid, wirings[sid].station, *out[sid], delay_s=float(delays.get(sid, 0.0))) for sid in order]


def record_trials(meta: Any, plan: TrialPlan, runs: Sequence[StationRun]) -> tuple[list[Trial], dict[int, str]]:
    """A ``Trial`` per planned trial, linked to its episode. Judged only when the episode is stored, ran on the
    planned station, checkpoint and initial condition, ended with an outcome, and its session ran to the end
    indexed; otherwise unjudged, and the reason is returned by trial index."""
    from rplat.fleet.template import _insert
    from rplat.schema import Episode
    from rplat.station.loop import FILE_INDEXED

    by_station = {r.station_id: r for r in runs}
    ck = plan.checkpoint_ids[0]
    out, why = [], {}
    for spec in sorted(plan.trials, key=lambda s: s.index):
        run = by_station.get(spec.station_id)
        res, reason, ep = None, None, None
        if run is None:
            reason = "the station did not run"
        elif run.error is not None:
            reason = run.error
        else:
            r = run.result
            eps = r.get("episodes") or []
            res = eps[spec.pair] if spec.pair < len(eps) else None
            ep = meta.try_get(Episode, res.get("episode_id")) if res and res.get("episode_id") else None
            if r.get("stopped"):
                reason = f"the session stopped: {r['stopped']}"
            elif r.get("file_state") != FILE_INDEXED:
                reason = f"the session file is {r.get('file_state')}"
            elif r.get("checkpoint_id") != ck:
                reason = f"the session ran checkpoint {r.get('checkpoint_id')}, the plan says {ck}"
            elif ep is None:
                reason = "no stored episode"
            elif ep.station_id != spec.station_id or ep.checkpoint_id != ck:
                reason = "the episode ran on another station or checkpoint"
            elif ep.initial_condition != spec.initial_condition:
                reason = "the episode did not start from the plan's initial condition"
            elif res.get("outcome") not in ("success", "failure"):
                reason = f"the episode has no outcome ({res.get('outcome')})"
        t = Trial(id=derived_id("tr", plan.id, str(spec.index)), workspace_id=plan.workspace_id, plan_id=plan.id,
                  index=spec.index, checkpoint_id=ck, station_id=spec.station_id,
                  episode_id=ep.id if ep is not None else None, initial_condition=spec.initial_condition,
                  success=None if reason else res["outcome"] == "success")
        out.append(_insert(meta, t))
        if reason:
            why[spec.index] = reason
    return out, why


# ---------------------------------------------------------------- the comparison

#: a station is told apart only against at least this many other stations: against one, a difference is symmetric
#: and says only that the two differ, never which one is off
MIN_REST = 2


@dataclass(frozen=True)
class Test:
    """One comparison with a rest, counted on matched pairs: the pairs (initial conditions) judged at this side and
    at every station of the rest, so a seed judged on one side only never moves the difference."""

    vs: str  # "site" (the other stations of its site), "fleet" (the other stations of the fleet), "sites" (a site)
    k: int
    n: int
    rest_k: int
    rest_n: int
    rest: tuple[str, ...]  # names of the stations in the rest
    pairs: int
    diff: float
    ci: tuple[float, float]

    @property
    def direction(self) -> str | None:
        if not self.n or not self.rest_n:
            return None
        return "worse" if self.ci[1] < 0 else "better" if self.ci[0] > 0 else None

    def reaches(self, effect: float) -> bool:
        """The interval does not rule out a difference of ``effect`` either way (no data rules out nothing)."""
        return not self.n or not self.rest_n or self.ci[0] < -effect or self.ci[1] > effect

    def to_dict(self) -> dict[str, Any]:
        return {"vs": self.vs, "successes": self.k, "judged": self.n, "rest_successes": self.rest_k,
                "rest_judged": self.rest_n, "rest": list(self.rest), "pairs": self.pairs, "diff": self.diff,
                "ci": list(self.ci)}


@dataclass(frozen=True)
class Row:
    """One station, one site or the whole fleet: successes of its judged trials, and its comparisons."""

    id: str | None
    name: str
    k: int
    n: int
    pending: int
    ci: tuple[float, float]
    site: str | None = None
    flag: str | None = None  # worse, better, differs (two stations, cannot say which), mismatch
    notes: tuple[str, ...] = ()
    site_test: Test | None = None  # against the other stations of its site (a site row: against the other sites)
    fleet_test: Test | None = None  # against the other stations of the fleet

    @property
    def test(self) -> Test | None:
        """The comparison its flag is read from first: its site's when it has one, else the fleet's."""
        return self.site_test or self.fleet_test

    @property
    def rate(self) -> float | None:
        return self.k / self.n if self.n else None

    @property
    def diff(self) -> float | None:
        t = self.test
        return t.diff if t is not None and t.n and t.rest_n else None

    @property
    def diff_ci(self) -> tuple[float, float] | None:
        return self.test.ci if self.test is not None else None

    @property
    def fleet_diff_ci(self) -> tuple[float, float] | None:
        return self.fleet_test.ci if self.fleet_test is not None else None

    @property
    def rest_k(self) -> int:
        return self.test.rest_k if self.test is not None else 0

    @property
    def rest_n(self) -> int:
        return self.test.rest_n if self.test is not None else 0

    @property
    def vs(self) -> str | None:
        return self.test.vs if self.test is not None else None

    @property
    def pairs(self) -> int:
        return self.test.pairs if self.test is not None else 0

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "site": self.site, "successes": self.k, "judged": self.n,
                "pending": self.pending, "rate": self.rate, "ci": list(self.ci), "diff_vs_rest": self.diff,
                "diff_ci": list(self.diff_ci) if self.diff_ci else None, "rest_successes": self.rest_k,
                "rest_judged": self.rest_n, "rest_is": self.vs, "pairs": self.pairs, "flag": self.flag,
                "notes": list(self.notes),
                "vs_site": self.site_test.to_dict() if self.site_test else None,
                "vs_fleet": self.fleet_test.to_dict() if self.fleet_test else None}


@dataclass
class FleetComparison:
    plan_id: str
    checkpoint_id: str
    level: float
    station_level: float
    site_level: float
    stations: list[Row]
    sites: list[Row]
    fleet: Row
    diagnosis: str
    reasons: list[str]
    exploratory_reasons: list[str] = field(default_factory=list)
    target: float | None = None
    injected: dict[str, float] = field(default_factory=dict)  # station name -> policy reply delay, seconds

    @property
    def exploratory(self) -> bool:
        return bool(self.exploratory_reasons)

    @property
    def flagged(self) -> list[str]:
        return [r.name for r in self.stations if r.flag]

    def to_dict(self) -> dict[str, Any]:
        return {"plan_id": self.plan_id, "checkpoint_id": self.checkpoint_id, "level": self.level,
                "station_level": self.station_level, "site_level": self.site_level, "target": self.target,
                "diagnosis": self.diagnosis, "reasons": list(self.reasons), "flagged": self.flagged,
                "exploratory": self.exploratory, "exploratory_reasons": list(self.exploratory_reasons),
                "injected": dict(self.injected), "fleet": self.fleet.to_dict(),
                "sites": [r.to_dict() for r in self.sites], "stations": [r.to_dict() for r in self.stations]}

    def text(self) -> str:
        def iv(t: Test | None) -> str:
            return "-" if t is None else f"[{t.ci[0]:+.3f}, {t.ci[1]:+.3f}]"

        def dv(t: Test | None) -> str:
            return "-" if t is None or not t.n or not t.rest_n else f"{t.diff:+.3f}"

        def rate(r: Row) -> str:
            return "-" if r.rate is None else f"{r.rate:.3f}"

        def success(r: Row) -> str:
            return f"{r.k}/{r.n}" + (f" +{r.pending}?" if r.pending else "")

        head = (f"plan {self.plan_id}  checkpoint {self.checkpoint_id}  {self.level:.0%} intervals; a station stands "
                f"out at {self.station_level:.2%}, a site at {self.site_level:.2%}")
        lines = [head]
        for name, s in sorted(self.injected.items()):
            lines.append(f"injected fault: {name} policy reply delay {s:.3f} s")
        cols = ("site", "station", "success", "rate", "interval", "vs site", "interval", "vs fleet", "interval",
                "flag")
        rows = [cols]
        for r in self.stations:
            rows.append((r.site or "-", r.name, success(r), rate(r), f"[{r.ci[0]:.3f}, {r.ci[1]:.3f}]",
                         dv(r.site_test), iv(r.site_test), dv(r.fleet_test), iv(r.fleet_test), r.flag or ""))
        for r in self.sites:  # a site against the other sites: the rest of the fleet
            rows.append((r.name, "(site)", success(r), rate(r), f"[{r.ci[0]:.3f}, {r.ci[1]:.3f}]", "", "",
                         dv(r.site_test), iv(r.site_test), r.flag or ("not compared" if r.notes and not r.n else "")))
        f = self.fleet
        rows.append(("fleet", "(all)", success(f), rate(f), f"[{f.ci[0]:.3f}, {f.ci[1]:.3f}]", "", "", "", "", ""))
        widths = [max(len(str(r[i])) for r in rows) for i in range(len(cols))]
        lines += ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
        lines.append(f"diagnosis: {self.diagnosis}")
        lines += [f"  {r}" for r in self.reasons]
        if self.exploratory_reasons:
            lines.append("exploratory: " + "; ".join(self.exploratory_reasons))
        return "\n".join(lines)


def _check_trials(plan: TrialPlan, trials: Sequence[Trial]) -> dict[int, Trial]:
    specs = {s.index: s for s in plan.trials}
    by_index: dict[int, Trial] = {}
    for t in trials:
        if t.plan_id != plan.id:
            raise ResultError(f"trial {t.id} belongs to plan {t.plan_id}, not {plan.id}")
        if t.workspace_id != plan.workspace_id:
            raise ResultError(f"trial {t.id} is in another workspace than plan {plan.id}")
        spec = specs.get(t.index)
        if spec is None:
            raise ResultError(f"trial {t.id} has index {t.index}, which the plan does not have")
        if t.index in by_index:
            raise ResultError(f"two results for trial index {t.index}")
        if t.contender != spec.contender or t.station_id != spec.station_id:
            raise ResultError(f"trial {t.index} ran {t.contender} on {t.station_id}, the plan says {spec.contender} "
                              f"on {spec.station_id}")
        if t.initial_condition != spec.initial_condition:
            raise ResultError(f"trial {t.index} did not start from the plan's initial condition")
        if t.success is not None and plan.judge_id is not None and t.judge_id != plan.judge_id:
            raise ResultError(f"trial {t.index} was judged by {t.judge_id}, the plan says {plan.judge_id}")
        by_index[t.index] = t
    return by_index


def _counts(results: Sequence[bool | None]) -> tuple[int, int, int]:
    judged = [r for r in results if r is not None]
    return sum(judged), len(judged), len(results) - len(judged)


def _check_level(name: str, v: float) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v < 1:
        raise ResultError(f"{name} must be a number between 0 and 1, got {v!r}")


def _said(t: Test) -> str:
    return f"{t.k}/{t.n} against {t.rest_k}/{t.rest_n}, difference {t.diff:+.3f} [{t.ci[0]:+.3f}, {t.ci[1]:+.3f}]"


def compare_fleet(plan: TrialPlan, trials: Sequence[Trial], stations: Sequence[Station], sites: Mapping[str, str],
                  *, level: float = 0.95, alpha: float = 0.05, min_effect: float = 0.25, target: float | None = None,
                  mismatches: Mapping[str, Sequence[str]] | None = None,
                  injected: Mapping[str, float] | None = None) -> FleetComparison:
    """Compare every station with the rest of its site and of the fleet, then every site with the others, and say
    which (the rules are in the module docstring). ``sites`` maps site id to name; ``mismatches`` maps station id to
    how the snapshot it ran on differs from the template (such a station is flagged and in no one else's rest)."""
    from rplat.eval.stats import wilson

    for name, v in (("level", level), ("alpha", alpha), ("min_effect", min_effect)):
        _check_level(name, v)
    if target is not None:
        _check_level("target", target)
    order = check_fleet_plan(plan)
    known = {s.id: s for s in stations}
    lost = [sid for sid in order if sid not in known]
    if lost:
        raise ResultError(f"plan {plan.id} runs stations that were not given: {', '.join(lost)}")
    mismatches = {k: list(v) for k, v in (mismatches or {}).items() if v}
    got = _check_trials(plan, trials)
    n_pairs = 1 + max(s.pair for s in plan.trials)
    res: dict[str, list[bool | None]] = {sid: [None] * n_pairs for sid in order}
    for spec in plan.trials:
        t = got.get(spec.index)
        res[spec.station_id][spec.pair] = None if t is None else t.success
    name_of = {sid: known[sid].name for sid in order}
    site_of = {sid: known[sid].site_id for sid in order}
    counts = {sid: _counts(res[sid]) for sid in order}
    # who can be compared: on the template and with a judged trial
    comparable = [sid for sid in order if sid not in mismatches and counts[sid][1]]
    s_level = 1 - alpha / len(order)

    def test(side: Sequence[str], rest: Sequence[str], vs: str, lvl: float) -> Test:
        pairs = [p for p in range(n_pairs) if all(res[o][p] is not None for o in (*side, *rest))]
        k = sum(bool(res[o][p]) for o in side for p in pairs)
        rk = sum(bool(res[o][p]) for o in rest for p in pairs)
        n, rn = len(pairs) * len(side), len(pairs) * len(rest)
        d, lo, hi = diff_interval(k, n, rk, rn, lvl)
        return Test(vs, k, n, rk, rn, tuple(name_of[o] for o in rest), len(pairs), d, (lo, hi))

    def judge(sid: str, out: set[str]) -> tuple[Test | None, Test | None, str | None]:
        fleet_rest = [o for o in comparable if o != sid and o not in out]
        site_rest = [o for o in fleet_rest if site_of[sid] is not None and site_of[o] == site_of[sid]]
        st = test([sid], site_rest, "site", s_level) if len(site_rest) >= MIN_REST else None
        ft = test([sid], fleet_rest, "fleet", s_level) if fleet_rest else None
        if ft is None:
            return st, ft, None
        ways = {t.direction for t in (st, ft) if t is not None}
        if len(ways) != 1 or None in ways:
            return st, ft, None  # flagged only when it differs from its site (if compared there) and from the fleet
        return st, ft, ways.pop() if len(fleet_rest) >= MIN_REST else "differs"

    # Worse stations are found step by step: each step compares every station not yet found with a rest that holds
    # none of those found, until no new one is. A worse station keeps the comparison it was found by.
    worse: dict[str, tuple[Test | None, Test | None, str | None]] = {}
    while True:
        now = {sid: judge(sid, set(worse)) for sid in comparable if sid not in worse}
        new = {sid: j for sid, j in now.items() if j[2] == "worse"}
        if not new:
            break
        worse.update(new)
    # a site whose every station (two or more) is worse is a site problem, not each station's
    whole: set[str] = set()
    for site in dict.fromkeys(site_of[s] for s in comparable if site_of[s] is not None):
        members = [s for s in comparable if site_of[s] == site]
        if len(members) >= MIN_REST and all(s in worse for s in members):
            whole.update(members)

    out_rows: list[Row] = []
    for sid in order:
        k, n, pend = counts[sid]
        notes = tuple(mismatches.get(sid, ()))
        st = ft = flag = None
        if sid in mismatches:
            flag = "mismatch"
        elif sid in worse:
            st, ft, flag = worse[sid]
            if sid in whole:
                flag, notes = None, (*notes, "every station of its site is worse: counted as a site problem")
        elif sid in now:
            st, ft, flag = now[sid]
        site_name = sites.get(site_of[sid], site_of[sid]) if site_of[sid] else None
        out_rows.append(Row(sid, name_of[sid], k, n, pend, wilson(k, n, level), site_name, flag, notes, st, ft))

    reasons: list[str] = []
    # sites, each against the others: worse and off-template stations left out (not "better" ones, and not a
    # whole bad site's), on the pairs judged at every station counted
    left_out = {sid: "off the template" for sid in mismatches}
    left_out.update({sid: "worse" for sid in worse if sid not in whole})
    left_out.update({sid: "no judged trial" for sid in order if not counts[sid][1] and sid not in left_out})
    used = [sid for sid in order if sid not in left_out]
    site_ids = list(dict.fromkeys(site_of[sid] for sid in order if site_of[sid] is not None))
    n_sites = len(site_ids)
    si_level = 1 - alpha / max(1, n_sites)
    site_rows: list[Row] = []
    for site in site_ids:
        name = sites.get(site, site)
        mine = [sid for sid in used if site_of[sid] == site]
        k, n, pend = _counts([x for sid in mine for x in res[sid]])
        if not mine:
            gone = ", ".join(f"{name_of[sid]} {left_out[sid]}" for sid in order if site_of[sid] == site)
            note = f"not compared: every station of the site is left out ({gone})"
            site_rows.append(Row(site, name, 0, 0, 0, wilson(0, 0, level), None, None, (note,)))
            reasons.append(f"site {name} is {note}")
            continue
        rest = [sid for sid in used if site_of[sid] != site]
        t = test(mine, rest, "sites", si_level) if n_sites > 1 and rest else None
        notes = ("its stations are all worse: counted here, not as stations",) if set(mine) & whole else ()
        site_rows.append(Row(site, name, k, n, pend, wilson(k, n, level), None, t.direction if t else None, notes, t))
    k, n, pend = _counts([x for sid in order for x in res[sid]])
    fleet = Row(None, "fleet", k, n, pend, wilson(k, n, level))

    for r in out_rows:
        if r.flag == "mismatch":
            reasons.append(f"{r.name} ran on a snapshot that does not match the template: {'; '.join(r.notes)}")
        elif r.flag == "differs":
            reasons.append(f"{r.name} and {r.fleet_test.rest[0]} differ ({_said(r.fleet_test)}); with only two "
                           "stations to compare, the comparison cannot say which one is off")
        elif r.flag:
            t = r.test
            said = f"{r.name} is {r.flag} than the rest of {'its site' if t.vs == 'site' else 'the fleet'}: {_said(t)}"
            if r.site_test is not None and r.fleet_test is not None:
                said += f"; and than the rest of the fleet: {_said(r.fleet_test)}"
            reasons.append(said)
    if whole:
        for site in dict.fromkeys(site_of[s] for s in order if s in whole):
            names = [name_of[s] for s in order if s in whole and site_of[s] == site]
            reasons.append(f"every station of site {sites.get(site, site)} ({', '.join(names)}) is worse than the "
                           "rest of the fleet: counted as a site problem, not as each station's")
    no_data = [r.name for r in out_rows if r.n == 0]
    if pend:
        pending_at = [f"{r.name} ({r.pending})" for r in out_rows if r.pending]
        reasons.append(f"{pend} trials have no judged outcome: {', '.join(pending_at)}")
        short = [f"{r.name} on {r.pairs} of {n_pairs}" for r in out_rows if r.test is not None and r.pairs < n_pairs]
        if short:
            reasons.append("comparisons count only the pairs judged at the station and at every station it is "
                           f"compared with: {', '.join(short)}")
    if no_data:
        reasons.append(f"no judged trial at {', '.join(no_data)}")

    # power: what these trials could not have shown, for every station and site that is not flagged
    tests = [t for r in out_rows if r.flag != "mismatch" for t in (r.site_test, r.fleet_test) if t is not None]
    reach = [r.name for r in out_rows if r.id in comparable and not r.flag and r.id not in whole and (
        r.fleet_test is None or any(t.reaches(min_effect) for t in (r.site_test, r.fleet_test) if t is not None))]
    if n_sites > 1:
        reach += [f"site {r.name}" for r in site_rows if not r.flag and (r.test is None or r.test.reaches(min_effect))]
    exploratory = []
    if reach:
        width = max(((t.ci[1] - t.ci[0]) / 2 for t in tests), default=1.0)
        exploratory.append(f"with these trials a station must differ from the rest by about {width:.2f} to stand "
                           f"out; differences of {min_effect:.2f} are not ruled out at {', '.join(reach)}")
    site_flags = [r for r in site_rows if r.flag]
    below = target is not None and fleet.n > 0 and fleet.ci[1] < target
    if any(r.flag for r in out_rows):
        diagnosis = "station"
    elif pend:
        diagnosis = "incomplete"
    elif site_flags:
        diagnosis = "site"
        reasons += [f"site {r.name} is {r.flag} than the other sites: {_said(r.test)}" for r in site_flags]
    elif reach:
        diagnosis = "inconclusive"
        said = (f"no station or site stands out, but these trials could not have shown a difference of "
                f"{min_effect:.2f} (see exploratory): this is no sign the stations agree; run more trials")
        if below:
            said += (f"; the fleet's {fleet.k}/{fleet.n} [{fleet.ci[0]:.3f}, {fleet.ci[1]:.3f}] is below the target "
                     f"{target:.3f}, but station effects of {min_effect:.2f} are not ruled out")
        reasons.append(said)
    elif below:
        diagnosis = "policy"
        reasons.append(f"no station or site stands out, and the fleet's {fleet.k}/{fleet.n} "
                       f"[{fleet.ci[0]:.3f}, {fleet.ci[1]:.3f}] is below the target {target:.3f}: the policy, not a "
                       "station")
    else:
        diagnosis = "consistent"
        reasons.append(f"no station or site stands out from the rest, and every interval rules out a difference of "
                       f"{min_effect:.2f}" + (f"; the fleet is not shown below the target {target:.3f}"
                                              if target is not None else
                                              "; whatever the rate, it is the policy's on this task, not a station's"))
    return FleetComparison(plan.id, plan.checkpoint_ids[0], level, s_level, si_level, out_rows, site_rows, fleet,
                           diagnosis, reasons, exploratory, target, dict(injected or {}))


def load_comparison(meta: Any, workspace_id: str, plan_id: str, **kw: Any) -> FleetComparison:
    """The comparison of a stored fleet run, read through this workspace only: its plan, trials, stations, sites,
    the template its ``fleet_run`` event names (each trial's snapshot is checked against it) and any injected fault.
    A plan with no ``fleet_run`` event, or one in another workspace, is refused."""
    from rplat.fleet.template import match
    from rplat.schema import Episode, Event, Session, Site, StationSnapshot, Template
    from rplat.store.scope import scoped

    meta = scoped(meta, workspace_id)
    plan = meta.try_get(TrialPlan, plan_id)
    if plan is None:
        raise ResultError(f"no trial plan {plan_id} in workspace {workspace_id}")
    runs = [e for e in meta.find(Event, type=RUN_EVENT) if e.data.get("plan_id") == plan_id]
    if len(runs) != 1:
        raise ResultError(f"plan {plan_id} has {len(runs)} fleet_run records; a fleet comparison reads exactly one")
    run = runs[0]
    template = meta.try_get(Template, run.data.get("template_id"))
    if template is None:
        raise ResultError(f"the template of plan {plan_id} ({run.data.get('template_id')}) is not in the store")
    order = check_fleet_plan(plan)
    stations = []
    for sid in order:
        st = meta.try_get(Station, sid)
        if st is None:
            raise ResultError(f"station {sid} of plan {plan_id} is not in workspace {workspace_id}")
        stations.append(st)
    sites = {}
    for st in stations:
        if st.site_id and st.site_id not in sites:
            s = meta.try_get(Site, st.site_id)
            sites[st.site_id] = s.name if s is not None else st.site_id
    trials = meta.find(Trial, plan_id=plan_id)
    mismatches: dict[str, list[str]] = {}
    seen: dict[str, list[str]] = {}
    for t in trials:
        if t.episode_id is None:
            continue
        ep = meta.try_get(Episode, t.episode_id)
        ses = meta.try_get(Session, ep.session_id) if ep is not None else None
        if ses is None:
            mismatches.setdefault(t.station_id, []).append(f"trial {t.index}: its episode or session is not stored")
            continue
        if ses.snapshot_id not in seen:
            seen[ses.snapshot_id] = match(template, meta.try_get(StationSnapshot, ses.snapshot_id))
        for d in seen[ses.snapshot_id]:
            if d not in mismatches.get(t.station_id, []):
                mismatches.setdefault(t.station_id, []).append(d)
    names = {st.id: st.name for st in stations}
    injected = {names.get(sid, sid): float(s) for sid, s in (run.data.get("delays") or {}).items() if s}
    return compare_fleet(plan, trials, stations, sites, mismatches=mismatches, injected=injected, **kw)
