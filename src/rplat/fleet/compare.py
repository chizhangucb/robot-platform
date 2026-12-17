"""Cross-station and cross-site comparison: tell a station problem from a policy problem.

A fleet run holds the policy fixed and varies the station. One checkpoint runs the same initial conditions on every
station of a template's fleet, under one frozen trial plan (pair ``p`` is initial condition ``p``, run once on every
station). Every trial links to its episode, so every number traces to snapshot, checkpoint and plan.

Each comparison is a difference in success rate with Newcombe's hybrid score interval for two independent proportions
(Newcombe 1998, Stat Med 17:873, method 10), at the Bonferroni level ``1 - alpha / stations`` for stations and
``1 - alpha / sites`` for sites, so ten looks do not buy a false flag. The rule (C01 round 2): a good station is
never flagged, and a problem of a whole site is the site's, not its stations'. So:

- Matched pairs. A comparison counts only the pairs (initial conditions) judged at the station and at every station
  of its rest, so a seed judged on one side only never moves a difference. Unjudged trials make the run incomplete.
- Sites first. A site is a site problem when it is worse than the rest of the fleet and consistently so: every
  station of it is below that rest and none stands out from its own mates. Whatever its size: a site of one station
  is a site problem too, and the reason says it cannot tell that station from its site. Found step by step, each
  step against a rest that holds no site found before. A site and its rest of one station each are two stations,
  never two sites.
- Then stations, against a rest that never holds a station of a site problem nor a station already found worse
  (found step by step too). A station is compared with the rest of the fleet, with the rest of its site when that
  holds at least ``MIN_REST`` (two) stations, and with the rest of the fleet with each other site left out in turn,
  so a difference that one other site alone makes is never put on this station. It is flagged only when every one
  of these comparisons says the same.
- Only worse is a flag. A station or site with a higher rate than the rest is noted, never flagged: the rest may
  hold worse stations these trials could not single out. Stations that differ only upward make the result
  ``inconclusive``.
- Two stations. When the whole fleet is two stations, they are not told apart: if they differ, both are flagged
  ``differs`` and the reason says the comparison cannot say which. When two are left only because others were set
  aside (a site problem, stations found worse, off the template or with no judged trial), their difference is never
  put on either (C01 round 3): with a target, the one shown below it while the other is not is worse; otherwise
  neither is flagged, their result is inconclusive and the reason names what was set aside.
- Whole site, again. A site whose every station was found worse is a site problem too, not each station's.
- Sites in the table. A site problem keeps the comparison it was found by. Every other site is compared with the
  other sites that are not site problems, its worse and off-template stations left out. A site left with no
  station is shown as not compared, with the reason, never as 0/0.

What it says:

- ``station``: one or more stations stand out (worse, ``differs``, or ran on a snapshot that does not match the
  template), and no site does.
- ``site``: a site stands out (worse) and no station does.
- ``site+station``: both: a site problem, and a station elsewhere that stands out on its own.
- ``incomplete``: nothing stands out and some trials have no judged outcome, so nothing more is claimed.
- ``inconclusive``: nothing stands out, but two stations left once others were set aside differ, a station or site
  is better than the rest, or some interval does not rule out a difference of ``min_effect``: neither
  ``consistent`` nor ``policy`` is claimed.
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

    vs: str  # "site" (the other stations of its site), "fleet" (the other stations of the fleet), "sites" (a site),
    # "fleet without <site>" (the fleet comparison with that site left out)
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
    flag: str | None = None  # worse, differs (two stations, cannot say which), mismatch; a site: worse
    notes: tuple[str, ...] = ()
    site_test: Test | None = None  # against the other stations of its site (a site row: against the other sites)
    fleet_test: Test | None = None  # against the other stations of the fleet
    checks: tuple[Test, ...] = ()  # the fleet comparison with each other site left out; a flag needs them all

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
                "vs_fleet": self.fleet_test.to_dict() if self.fleet_test else None,
                "checks": [t.to_dict() for t in self.checks]}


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
    """Find site problems, then compare every station with the rest of its site and of the fleet, then every site
    with the others, and say which (the rules are in the module docstring). ``sites`` maps site id to name;
    ``mismatches`` maps station id to how the snapshot it ran on differs from the template (such a station is
    flagged and in no one else's rest)."""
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
    site_name = {s: sites.get(s, s) for s in site_of.values() if s is not None}
    counts = {sid: _counts(res[sid]) for sid in order}
    # who can be compared: on the template and with a judged trial
    comparable = [sid for sid in order if sid not in mismatches and counts[sid][1]]
    s_level = 1 - alpha / len(order)
    site_ids = list(dict.fromkeys(site_of[sid] for sid in order if site_of[sid] is not None))
    n_sites = len(site_ids)
    si_level = 1 - alpha / max(1, n_sites)

    def test(side: Sequence[str], rest: Sequence[str], vs: str, lvl: float) -> Test:
        pairs = [p for p in range(n_pairs) if all(res[o][p] is not None for o in (*side, *rest))]
        k = sum(bool(res[o][p]) for o in side for p in pairs)
        rk = sum(bool(res[o][p]) for o in rest for p in pairs)
        n, rn = len(pairs) * len(side), len(pairs) * len(rest)
        d, lo, hi = diff_interval(k, n, rk, rn, lvl)
        return Test(vs, k, n, rk, rn, tuple(name_of[o] for o in rest), len(pairs), d, (lo, hi))

    def at(site: str | None, pool: Sequence[str]) -> list[str]:
        return [o for o in pool if site is not None and site_of[o] == site]

    # 1. Sites first. A site is a site problem when it is worse than the rest of the fleet (sites already found
    # left out) and consistently so: every station of it is below that rest, and none stands out from its mates.
    # Found step by step, like worse stations; a site and its rest of one station each is two stations, not a site.
    def site_problem(site: str, found: Mapping[str, Test]) -> Test | None:
        mine = at(site, comparable)
        ref = [o for o in comparable if site_of[o] != site and site_of[o] not in found]
        if not mine or not ref or len(mine) + len(ref) <= MIN_REST:
            return None
        t = test(mine, ref, "sites", si_level)
        if t.direction != "worse":
            return None
        for x in mine:
            alone = test([x], ref, "fleet", s_level)
            if not alone.n or not alone.rest_n or alone.diff >= 0:
                return None  # one of its stations is not below the rest: not the whole site
            mates = [o for o in mine if o != x]
            if mates and test([x], mates, "site", s_level).direction is not None:
                return None  # a station stands out from its own site: that is a station, not the site
        return t

    bad_sites: dict[str, Test] = {}
    while True:
        new_sites = {s: t for s in site_ids if s not in bad_sites and (t := site_problem(s, bad_sites)) is not None}
        if not new_sites:
            break
        bad_sites.update(new_sites)

    # 2. Stations, against the stations left: never a station of a site problem, never a station found worse.
    pool = [o for o in comparable if site_of[o] not in bad_sites]

    def judge(sid: str, out: set[str]) -> tuple[Test | None, Test | None, tuple[Test, ...], str | None]:
        ref = [o for o in pool if o != sid and o not in out]
        if not ref:
            return None, None, (), None
        site_rest = at(site_of[sid], ref)
        st = test([sid], site_rest, "site", s_level) if len(site_rest) >= MIN_REST else None
        ft = test([sid], ref, "fleet", s_level)
        # the same comparison with each other site left out: a difference that one other site alone makes is that
        # site's, never this station's
        checks = []
        for other in dict.fromkeys(site_of[o] for o in ref if site_of[o] not in (None, site_of[sid])):
            left = [o for o in ref if site_of[o] != other]
            if left and left != site_rest:
                checks.append(test([sid], left, f"fleet without {site_name[other]}", s_level))
            elif left and st is None:
                checks.append(test([sid], left, "site", s_level))
        ways = {t.direction for t in (st, ft, *checks) if t is not None}
        if len(ways) != 1 or None in ways:
            return st, ft, tuple(checks), None  # flagged only when every comparison made says the same
        if len(ref) >= MIN_REST:
            return st, ft, tuple(checks), ways.pop()
        if len(order) == 2:  # the whole fleet is two stations: they differ, and nothing can say which is off
            return st, ft, tuple(checks), "differs"
        # two left because others were set aside: their difference is symmetric and never put on either of them.
        # Only a target can tell them apart: the one shown below it, when the other is not, is the worse one.
        return st, ft, tuple(checks), "worse" if ways == {"worse"} and below_target(ft) else None

    def below_target(t: Test) -> bool:
        """The station of ``t`` is shown below the target and its one-station rest is not (station level)."""
        if target is None or not t.n or not t.rest_n:
            return False
        return wilson(t.k, t.n, s_level)[1] < target <= wilson(t.rest_k, t.rest_n, s_level)[1]

    # Worse stations are found step by step: each step compares every station not yet found with a rest that holds
    # none of those found, until no new one is. A worse station keeps the comparison it was found by.
    worse: dict[str, tuple[Test | None, Test | None, tuple[Test, ...], str | None]] = {}
    while True:
        now = {sid: judge(sid, set(worse)) for sid in pool if sid not in worse}
        new = {sid: j for sid, j in now.items() if j[3] == "worse"}
        if not new:
            break
        worse.update(new)
    # a site whose every station is worse is a site problem too, whatever its size, not each station's
    whole: dict[str, None] = {}
    for site in site_ids:
        mine = at(site, comparable)
        if site not in bad_sites and mine and all(s in worse for s in mine):
            whole[site] = None
    as_site = set(bad_sites) | set(whole)

    def two_left(st: Test | None, ft: Test | None) -> bool:
        """Judged against one station only, in a fleet of more than two: the others were set aside."""
        return st is None and ft is not None and len(order) > 2 and len(ft.rest) == 1

    id_of = {name_of[sid]: sid for sid in order}

    def set_aside(keep: Sequence[str]) -> str:
        """What was left out of the comparison of the stations ``keep``, and why."""
        said = [f"site {site_name[s]} (a site problem)" for s in site_ids if s in as_site]
        for sid in order:
            if sid not in keep and site_of[sid] not in as_site:
                why = ("off the template" if sid in mismatches else "no judged trial" if not counts[sid][1]
                       else "worse" if sid in worse else "set aside")
                said.append(f"{name_of[sid]} ({why})")
        return ", ".join(said)

    out_rows: list[Row] = []
    higher: list[str] = []  # stations and sites with a higher rate than the rest: they differ, but nothing is off
    split: list[str] = []  # the two stations left once others were set aside differ: nothing says which is off
    clean = [o for o in pool if o not in worse]
    for sid in order:
        k, n, pend = counts[sid]
        notes = tuple(mismatches.get(sid, ()))
        st = ft = flag = None
        checks: tuple[Test, ...] = ()
        if sid in mismatches:
            flag = "mismatch"
        elif site_of[sid] in as_site and sid in comparable:
            mates = [o for o in at(site_of[sid], comparable) if o != sid]
            st = test([sid], mates, "site", s_level) if mates else None
            rest = [o for o in clean if site_of[o] != site_of[sid]]
            ft = test([sid], rest, "fleet", s_level) if rest else None
            notes = (*notes, f"its site {site_name[site_of[sid]]} is worse as a whole: counted as a site problem")
        elif sid in worse:
            st, ft, checks, flag = worse[sid]
        elif sid in now:
            st, ft, checks, flag = now[sid]
            if two_left(st, ft):
                other = id_of[ft.rest[0]]
                notes = (*notes, f"compared only with {ft.rest[0]}, the one station left with "
                                 f"{set_aside((sid, other))} set aside: inconclusive, never flagged")
                if ft.direction is not None and other not in split:
                    split.append(sid)
            elif flag == "better":  # a flag says something is off; a higher rate says only that the stations differ
                flag, notes = None, (*notes, f"better than the rest of the {'site' if st else 'fleet'}: not flagged, "
                                             "a station is flagged only when it is worse")
                higher.append(f"{name_of[sid]} is better than the rest of the {'site' if st else 'fleet'}: "
                              f"{_said(st or ft)}")
            elif flag is None and ft is not None and ft.direction is not None:
                held = [t.vs for t in (st, *checks) if t is not None and t.direction != ft.direction]
                notes = (*notes, f"{ft.direction} than the rest of the fleet, but not {', '.join(held)}: not flagged")
        out_rows.append(Row(sid, name_of[sid], k, n, pend, wilson(k, n, level),
                            site_name.get(site_of[sid]) if site_of[sid] else None, flag, notes, st, ft, checks))

    reasons: list[str] = []
    # 3. Sites in the table. A site problem keeps the comparison it was found by. Every other site is compared with
    # the other sites that are not site problems, its worse and off-template stations left out (its better ones
    # kept), so a site is never compared with a site problem. A site left with no station says so, never 0/0.
    left_out = {sid: "off the template" for sid in mismatches}
    left_out.update({sid: "worse" for sid in worse if site_of[sid] not in as_site})
    left_out.update({sid: "no judged trial" for sid in order if not counts[sid][1] and sid not in left_out})
    used = [sid for sid in order if sid not in left_out]
    site_rows: list[Row] = []
    pairwise: set[str] = set()  # sites with nothing to be compared with as a site: two stations in all, or the
    # only other sites are site problems
    for site in site_ids:
        name = site_name[site]
        mine = at(site, used)
        k, n, pend = _counts([x for sid in mine for x in res[sid]])
        if not mine:
            gone = ", ".join(f"{name_of[sid]} {left_out[sid]}" for sid in order if site_of[sid] == site)
            note = f"not compared: every station of the site is left out ({gone})"
            site_rows.append(Row(site, name, 0, 0, 0, wilson(0, 0, level), None, None, (note,)))
            reasons.append(f"site {name} is {note}")
            continue
        if site in as_site:
            t = bad_sites.get(site)
            if t is None:
                rest = [o for o in clean if site_of[o] != site]
                t = test(mine, rest, "sites", si_level) if rest else None
            one = len(mine) == 1
            notes = ((f"one station compared here ({name_of[mine[0]]}): a fault of that station is not ruled out",)
                     if one else ("its stations are all worse: counted here, not as stations",))
            site_rows.append(Row(site, name, k, n, pend, wilson(k, n, level), None, "worse", notes, t))
            continue
        rest = [o for o in used if site_of[o] not in (site, *as_site)]
        if n_sites > 1 and rest and len(mine) + len(rest) <= MIN_REST:  # two stations: their own comparison says it
            pairwise.add(site)
            site_rows.append(Row(site, name, k, n, pend, wilson(k, n, level), None, None,
                                 ("two stations in all: compared as stations, not as sites" if len(order) == 2 else
                                  "two stations left to compare: compared as stations, not as sites",)))
            continue
        if n_sites > 1 and not rest and as_site:
            site_rows.append(Row(site, name, k, n, pend, wilson(k, n, level), None, None,
                                 ("not compared: every other site is a site problem",)))
            pairwise.add(site)
            continue
        t = test(mine, rest, "sites", si_level) if n_sites > 1 and rest else None
        checks = []  # as for stations: the same comparison with each other site left out must agree
        for other in dict.fromkeys(site_of[o] for o in rest):
            left = [o for o in rest if site_of[o] != other]
            if left:
                checks.append(test(mine, left, f"sites without {site_name[other]}", si_level))
        ways = {c.direction for c in (t, *checks) if c is not None}
        flag, notes = (ways.pop() if len(ways) == 1 else None), ()
        if t is not None and t.direction is not None and flag is None:
            held = [c.vs for c in checks if c.direction != t.direction]
            notes = (f"{t.direction} than the other sites, but not {', '.join(held)}: not flagged",)
        if flag == "better":
            flag, notes = None, ("better than the other sites: not flagged, a site is flagged only when it is worse",)
            higher.append(f"site {name} is better than the other sites: {_said(t)}")
        site_rows.append(Row(site, name, k, n, pend, wilson(k, n, level), None, flag, notes, t, None, tuple(checks)))
    k, n, pend = _counts([x for sid in order for x in res[sid]])
    fleet = Row(None, "fleet", k, n, pend, wilson(k, n, level))
    by_id = {r.id: r for r in out_rows}

    for r in out_rows:
        if r.flag == "mismatch":
            reasons.append(f"{r.name} ran on a snapshot that does not match the template: {'; '.join(r.notes)}")
        elif r.flag == "differs":
            reasons.append(f"{r.name} and {r.fleet_test.rest[0]} differ ({_said(r.fleet_test)}); with only two "
                           "stations to compare, the comparison cannot say which one is off")
        elif r.flag == "worse" and two_left(r.site_test, r.fleet_test):
            t, other = r.fleet_test, id_of[r.fleet_test.rest[0]]
            lo, hi = wilson(t.k, t.n, s_level)
            rlo, rhi = wilson(t.rest_k, t.rest_n, s_level)
            reasons.append(f"{r.name} is below the target {target:.3f} and {t.rest[0]} is not ({t.k}/{t.n} "
                           f"[{lo:.3f}, {hi:.3f}] against {t.rest_k}/{t.rest_n} [{rlo:.3f}, {rhi:.3f}] at "
                           f"{s_level:.2%}), and worse than it: {_said(t)}; they are the only two stations left with "
                           f"{set_aside((r.id, other))} set aside, so the target, not their difference, says which "
                           "is off")
        elif r.flag:
            t = r.test
            said = f"{r.name} is {r.flag} than the rest of {'its site' if t.vs == 'site' else 'the fleet'}: {_said(t)}"
            if r.site_test is not None and r.fleet_test is not None:
                said += f"; and than the rest of the fleet: {_said(r.fleet_test)}"
            reasons.append(said)
    for sid in split:
        t = by_id[sid].fleet_test
        said = (f"{name_of[sid]} and {t.rest[0]} differ ({_said(t)}), but they are the only two stations left with "
                f"{set_aside((sid, id_of[t.rest[0]]))} set aside: compared only with each other, the comparison "
                "cannot say which is off, so neither is flagged and their result is inconclusive")
        reasons.append(said + ("; give a target to judge each against it" if target is None else
                               f"; the target {target:.3f} does not tell them apart either (that needs one of them "
                               "shown below it and the other not)"))
    for site, t in bad_sites.items():
        names = ", ".join(name_of[s] for s in at(site, comparable))
        said = f"site {site_name[site]} is worse than the rest of the fleet: {_said(t)}; "
        if len(at(site, comparable)) == 1:
            said += (f"it has one station compared ({names}), so this cannot tell the site from that station; "
                     "counted as a site problem")
        else:
            said += (f"each of its stations ({names}) is below the rest and none stands out from the others there: "
                     "counted as a site problem, not as each station's")
        reasons.append(said)
    for site in whole:
        names = [name_of[s] for s in at(site, comparable)]
        reasons.append(f"every station of site {site_name[site]} ({', '.join(names)}) is worse than the rest of the "
                       "fleet: counted as a site problem, not as each station's")
    if bad_sites or whole:
        reasons.append("stations are compared only with stations of the other sites: "
                       + ", ".join(f"site {site_name[s]}" for s in (*bad_sites, *whole)) + " left out")
    for r in (*out_rows, *site_rows):
        reasons += [f"{'site ' if r.site is None and r.id in site_name else ''}{r.name}: {x}" for x in r.notes
                    if x.endswith("not flagged") and not x.startswith("better")]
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
    tests = [t for r in out_rows if r.flag != "mismatch" for t in (r.site_test, r.fleet_test, *r.checks)
             if t is not None]
    judged = [r for r in out_rows if r.id in comparable and not r.flag and site_of[r.id] not in as_site]
    reach = [r.name for r in judged if r.fleet_test is None or any(
        t.reaches(min_effect) for t in (r.site_test, r.fleet_test, *r.checks) if t is not None)]
    if n_sites > 1:
        reach += [f"site {r.name}" for r in site_rows if not r.flag and r.n and r.id not in pairwise and (
            r.test is None or r.test.reaches(min_effect))]
    exploratory = []
    if reach:
        width = max(((t.ci[1] - t.ci[0]) / 2 for t in tests), default=1.0)
        exploratory.append(f"with these trials a station must differ from the rest by about {width:.2f} to stand "
                           f"out; differences of {min_effect:.2f} are not ruled out at {', '.join(reach)}")
    site_flags = [r for r in site_rows if r.flag]
    station_flags = [r for r in out_rows if r.flag]
    below = target is not None and fleet.n > 0 and fleet.ci[1] < target
    reasons += [f"site {r.name} is {r.flag} than the other sites: {_said(r.test)}" for r in site_flags
                if r.id not in as_site and r.test is not None]
    reasons += [f"{x} (a higher rate is noted, never flagged)" for x in higher]
    if station_flags and site_flags:
        diagnosis = "site+station"
    elif station_flags:
        diagnosis = "station"
    elif site_flags:
        diagnosis = "site"
    elif pend:
        diagnosis = "incomplete"
    elif split:
        diagnosis = "inconclusive"
    elif higher:
        diagnosis = "inconclusive"
        reasons.append("the stations differ, but none is shown worse than the rest: a higher rate is not flagged, "
                       "since the rest may hold worse stations these trials could not single out; run more trials")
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
