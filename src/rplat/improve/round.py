"""A round: one command from what a station runs now to a compared, advised and (when the evidence says so)
promoted checkpoint. Every step is one of the merged parts, called through its own checked path; nothing here
trains, judges, drives the arm or promotes any other way.

Steps, in order (``STEPS``):

1. **baseline**: the station's promoted checkpoint (A11 ``start_selection``), verified for this station and host
   (A10 ``open_for_station``). A station with nothing promoted is refused before anything runs: give it a starting
   point first (``start_station``).
2. **collect**: A07 ``collect_sim_session`` with a teleop device, one recorded session, labelled.
3. **gate**: A02's integrity gate over that session file. Episodes it refuses are named and never train (the
   revision's integrity step drops them). No committed episode passing stops the round.
4. **revise**: an A03 revision of the sessions the baseline was trained on plus the new one (integrity, trim idle,
   curate, stats).
5. **train**: A11's queue (preflight, the ledger, A10 ``train_checkpoint``) with the recipe, then A10's latency
   benchmark on this host, which a checkpoint needs before it may run here. A rung that starts from a base
   checkpoint (``needs_base``: residual RL, distill) starts from the round's baseline. On an upper rung (3 and up,
   C04) rung 1's own recipe is trained on the same revision too: the simpler rung that sits beside the result.
6. **compare**: an A08 paired, interleaved plan of baseline and candidate on fresh initial conditions, frozen, run
   pair by pair through ``run_sim_session`` and System 0 (A11 ``run_plan``) until the comparison's first decision,
   so the decision and the interval come from the same pairs, all that ran. On an upper rung two results sit beside
   it, on the same initial conditions (``beside_step``): the scripted baseline, one session of one episode per
   initial condition with its success rate and Wilson interval, and the simpler rung, an A08 comparison of the
   simpler rung's checkpoint (as baseline) against the candidate. Neither decides the promotion.
7. **advise**: A11's stage advisor on the stored comparison: continue, climb or stop (a recommendation).
8. **promote**: A11 ``promote`` of the candidate, naming the comparison, only when the comparison says
   ``candidate_better``, is not exploratory and its interval is above zero, checked again at the write against the
   stored trials. Otherwise nothing is promoted and the report says why.

Data shape:

- **Round record** (frozen schema ``Round``), id ``derived_id("rnd", workspace, station, index)``, claimed with
  ``put_if_unmoved`` so two rounds on one station cannot take the same index. ``state`` is the step running (then
  ``done`` or ``stopped``); ``decision`` is the advisor's verdict, or ``pause`` for a round that stopped part way;
  ``dataset_revision_id``, ``checkpoint_id`` and ``comparison_id`` are set as their steps finish.
- **Step events** (``round_step``), one per finished step, naming the round, the step and every id it made, so
  ``rplat lineage --impact rnd_...`` lists them. A stopped round gets a ``round_stopped`` event naming the step and
  the reason.
- **Report** (``RoundReport``): every number in it is read back from a stored record and names that record
  (``Number.source_id``), so ``rplat lineage <source>`` opens where it came from. Wall times and load averages are
  kept apart (``timings``): they describe this run on this host and are not records.

A round that stops part way keeps what it made (sessions, revisions, checkpoints and plans are write-once facts) and
says where it stopped; it never reports a finished or promoted round it did not finish or promote. Its recorded end
is read from the records: a round cut short after its promotion landed is recorded promoted, not stopped. When the
end cannot be written the report says so (``recorded`` false) and the command never claims it was.
"""
from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

STEPS = ("baseline", "collect", "gate", "revise", "train", "compare", "advise", "promote")
STEP_EVENT = "round_step"
STOP_EVENT = "round_stopped"
#: marks a trial plan (so every comparison on it) as a result set beside an upper rung's result: written when the plan
#: is frozen, before any trial runs. Such a comparison never decides or backs a promotion (``beside_mark``)
BESIDE_EVENT = "round_beside_comparison"
REVISION_STEPS = ({"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"})
LATENCY_CALLS = 1000
DEFAULT_PAIRS = 30
DEFAULT_MIN_EFFECT = 0.3
DEFAULT_EPISODES = 30
COLLECT_SEED_STEP = 1000  # round n collects from seed 1000 * (n + 1)
TRIAL_SEED_BASE = 100_000  # round n's trials start from 100000 + 1000 * n: never a collected placement
UPPER_RUNG = 3  # from this rung up a scripted baseline and a simpler rung sit beside every result (C04)
SIMPLER_RUNG = 1  # the simpler rung trained beside an upper rung's candidate: rung 1's own recipe
_TRIES = 16


class RoundRefused(ValueError):
    """The round did not start: nothing ran, nothing was recorded. ``reasons`` names each problem."""

    def __init__(self, reasons: str | Sequence[str]):
        self.reasons = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        super().__init__("; ".join(self.reasons))


class RoundStopped(RuntimeError):
    """The round started and stopped part way. ``report`` says where and why; what it made is kept."""

    def __init__(self, report: "RoundReport"):
        self.report = report
        where = f"stopped at {report.stopped_at}" if report.status == "stopped" else report.status
        super().__init__(f"round {report.round_id} {where}: {report.reason}"
                         + ("" if report.recorded else f" (its end could not be recorded: {report.record_error})"))


class TrialUnjudged(RuntimeError):
    """A trial of a comparison has no judged outcome: its run stopped (the stop latch, a System 0 refusal) or did not
    finish. ``run_plan`` keeps no word of why, so it is read as a stop: no comparison is saved and the round ends,
    the beside step included."""


class ScriptedStopped(RuntimeError):
    """The scripted baseline's session stopped (the stop latch and System 0's refusals among the reasons): the round
    ends, as at any other step."""


class StationLatched(RuntimeError):
    """A step was refused before it ran: the stop latch of the round's own station is set. Only a person clears it;
    no step clears, forgets or resets a latch or a spent start token, the station's own or another's (CHI-1178). The
    round ends, the beside step included."""


def station_ids(meta: Any, workspace_id: str, name: str) -> list[str]:
    """The record ids of the stations named ``name`` in ``workspace_id``: whose stop latches a run there reads."""
    from rplat.schema import Station

    return [x.id for x in meta.find(Station, name=name) if x.workspace_id == workspace_id]


def refuse_if_latched(ids: Sequence[str], what: str) -> None:
    """Raise ``StationLatched`` naming each set stop latch of the run's own station ``ids`` (``stop_problems``), before
    ``what`` runs. Reads those latches only."""
    from rplat.station.loop import stop_problems

    bad = stop_problems(list(ids))
    if bad:
        raise StationLatched(f"{what} refused: " + "; ".join(bad))


def ends_the_round(e: BaseException) -> bool:
    """True when ``e``, or any exception it was raised from or while handling, always ends a round, wherever it is
    raised, the beside step included: the stop latch and System 0's refusals (``Stopped``, ``NoStopPath``,
    ``StationBlocked``, ``StartPoseBlocked``, ``SafetyError``, ``StationLatched``), a trial with no judged outcome and a
    stopped scripted session. Only other failures of the beside step are recorded as ``beside_error``."""
    from rplat.safety import SafetyError
    from rplat.station.loop import NoStopPath, StationBlocked, Stopped
    from rplat.station.startpose import StartPoseBlocked

    fatal = (SafetyError, Stopped, NoStopPath, StationBlocked, StartPoseBlocked, TrialUnjudged, ScriptedStopped,
             StationLatched)
    seen: set[int] = set()
    todo: list[BaseException | None] = [e]
    while todo:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, fatal):
            return True
        todo += [x.__cause__, x.__context__]
    return False


@dataclass(frozen=True)
class Number:
    name: str
    value: float
    source_id: str  # the stored record the value was read from: ``rplat lineage <source_id>``

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "source_id": self.source_id}


@dataclass
class RoundReport:
    round_id: str
    index: int
    station: str
    station_id: str
    workspace_id: str
    rung: int
    status: str = "running"  # running, promoted, not_promoted, stopped
    stopped_at: str | None = None
    reason: str = ""
    baseline_id: str | None = None
    baseline_promotion_id: str | None = None
    session_id: str | None = None
    revision_id: str | None = None
    checkpoint_id: str | None = None
    plan_id: str | None = None
    comparison_id: str | None = None
    decision: str | None = None  # the comparison's
    exploratory: bool | None = None
    exploratory_reasons: list[str] = field(default_factory=list)
    verdict: str | None = None  # the advisor's
    verdict_reasons: list[str] = field(default_factory=list)
    promotion_id: str | None = None
    gate_refused: dict[str, str] = field(default_factory=dict)  # episode id -> why
    simpler_checkpoint_id: str | None = None  # upper rungs: the simpler rung's checkpoint, same revision
    scripted_session_id: str | None = None  # upper rungs: the scripted baseline on the same initial conditions
    beside_plan_id: str | None = None
    beside_comparison_id: str | None = None  # upper rungs: the simpler rung (baseline) against the candidate
    beside_error: str | None = None  # upper rungs: why a beside result is missing (informational, never a stop)
    recorded: bool = True  # False when the round's end (stopped, or promoted then cut short) could not be written
    record_error: str | None = None
    numbers: list[Number] = field(default_factory=list)
    timings: list[dict[str, Any]] = field(default_factory=list)  # per step: seconds, load average before and after

    def number(self, name: str) -> Number:
        found = [n for n in self.numbers if n.name == name]
        if len(found) != 1:
            raise KeyError(f"report has {len(found)} numbers named {name!r}")
        return found[0]

    def to_dict(self) -> dict[str, Any]:
        keys = ("round_id", "index", "station", "station_id", "workspace_id", "rung", "status", "stopped_at", "reason",
                "baseline_id", "baseline_promotion_id", "session_id", "revision_id", "checkpoint_id", "plan_id",
                "comparison_id", "decision", "exploratory", "exploratory_reasons", "verdict", "verdict_reasons",
                "promotion_id", "gate_refused", "simpler_checkpoint_id", "scripted_session_id", "beside_plan_id",
                "beside_comparison_id", "beside_error", "recorded", "record_error", "timings")
        return {k: getattr(self, k) for k in keys} | {"numbers": [n.to_dict() for n in self.numbers]}

    def render(self) -> str:
        def num(name: str, fmt: str = "{:g}") -> str:
            try:
                return fmt.format(self.number(name).value)
            except KeyError:
                return "?"

        lines = [f"round {self.round_id} on {self.station}: round {self.index}, rung {self.rung}  [{self.status}]"]
        if self.baseline_id:
            lines.append(f"  baseline  {self.baseline_id}  the station's promoted checkpoint ({self.baseline_promotion_id})")
        if self.session_id:
            lines.append(f"  collect   {self.session_id}  {num('collect.episodes')} episodes committed, "
                         f"{num('collect.successes')} succeeded")
            if any(n.name.startswith("gate.") for n in self.numbers):
                lines.append(f"  gate      {self.session_id}  {num('gate.passed')} passed, {num('gate.refused')} refused")
            for ep, why in sorted(self.gate_refused.items()):
                lines.append(f"            refused {ep}: {why}")
        if self.revision_id:
            lines.append(f"  revise    {self.revision_id}  {num('revision.episodes')} episodes")
        if self.checkpoint_id:
            lines.append(f"  train     {self.checkpoint_id}  loss {num('train.loss', '{:.6f}')}, inference p99 "
                         f"{num('train.inference_p99_ms', '{:.3f}')} ms on this host")
        if self.comparison_id:
            lines += [f"  compare   {self.comparison_id}  plan {self.plan_id}, {num('compare.pairs')} pairs",
                      f"            baseline {num('compare.p_baseline', '{:.3f}')}  candidate "
                      f"{num('compare.p_candidate', '{:.3f}')}  difference {num('compare.difference', '{:+.3f}')}  "
                      f"{num('compare.ci_level', '{:.0%}')} interval [{num('compare.ci_low', '{:+.3f}')}, "
                      f"{num('compare.ci_high', '{:+.3f}')}]  p {num('compare.p_value', '{:.4g}')}",
                      f"            decision {self.decision}"
                      + (f"  (exploratory: {'; '.join(self.exploratory_reasons)})" if self.exploratory else "")]
        if self.scripted_session_id or self.beside_comparison_id:
            lines.append("  beside    on the same initial conditions, never deciding the promotion:")
        if self.scripted_session_id:
            lines.append(f"            scripted baseline  {self.scripted_session_id}  "
                         f"{num('beside.scripted.successes')} of {num('beside.scripted.episodes')} succeeded, rate "
                         f"{num('beside.scripted.rate', '{:.3f}')}  95% interval "
                         f"[{num('beside.scripted.ci_low', '{:.3f}')}, {num('beside.scripted.ci_high', '{:.3f}')}]")
        if self.beside_comparison_id:
            lines.append(f"            simpler rung {SIMPLER_RUNG}     {self.simpler_checkpoint_id}  "
                         f"{num('beside.simpler.p_baseline', '{:.3f}')} against the candidate's "
                         f"{num('beside.simpler.p_candidate', '{:.3f}')} over {num('beside.simpler.pairs')} pairs, "
                         f"difference {num('beside.simpler.difference', '{:+.3f}')} "
                         f"[{num('beside.simpler.ci_low', '{:+.3f}')}, {num('beside.simpler.ci_high', '{:+.3f}')}]  "
                         f"{self.beside_comparison_id}")
        if self.beside_error:
            lines.append(f"  beside    not complete (informational, the round decided on its comparison): "
                         f"{self.beside_error}")
        if self.verdict:
            lines.append(f"  advise    {self.verdict}: {'; '.join(self.verdict_reasons)}")
        if self.promotion_id:
            lines.append(f"  promote   {self.promotion_id}  {self.checkpoint_id} is now {self.station}'s default")
            if self.reason:
                lines.append(f"            note: {self.reason}")
        elif self.status == "not_promoted":
            lines.append(f"  promote   nothing promoted: {self.reason}")
        if self.status == "stopped":
            lines.append(f"  STOPPED at {self.stopped_at}: {self.reason}")
        if not self.recorded:
            lines.append(f"  NOT RECORDED: the round's end could not be written ({self.record_error}); the Round "
                         "record still shows the step it was at")
        if self.comparison_id:
            lines.append(f"  lineage of every compared number: rplat lineage {self.comparison_id}")
        return "\n".join(lines)


@dataclass(frozen=True)
class RoundSettings:
    """What a round runs. ``recipe`` is an A11 ``RecipeConfig`` (default: rung 1's own recipe)."""

    station: str = "sim6"
    teleop: str = "sim_leader"
    episodes: int = DEFAULT_EPISODES
    episode_s: float = 10.0
    seed: int | None = None  # first collect seed; default from the round's index
    recipe: Any = None
    pairs: int = DEFAULT_PAIRS
    min_effect: float = DEFAULT_MIN_EFFECT
    trial_seed: int | None = None  # first trial seed; default from the round's index
    trial_episode_s: float = 12.0
    target: float | None = None  # the advisor's target success rate, if any

    def problems(self) -> list[str]:
        out = []
        for name, v, lo in (("episodes", self.episodes, 1), ("pairs", self.pairs, 1)):
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                out.append(f"{name} must be a whole number >= {lo}, got {v!r}")
        for name, v in (("episode_s", self.episode_s), ("trial_episode_s", self.trial_episode_s)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < float(v) < float("inf"):
                out.append(f"{name} must be a finite number of seconds above 0, got {v!r}")
        for name, v in (("seed", self.seed), ("trial_seed", self.trial_seed)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
                out.append(f"{name} must be a whole number >= 0, got {v!r}")
        if isinstance(self.min_effect, bool) or not isinstance(self.min_effect, (int, float)) \
                or not 0 < self.min_effect < 1:
            out.append(f"min_effect must be strictly between 0 and 1, got {self.min_effect!r}")
        if self.target is not None and (isinstance(self.target, bool) or not isinstance(self.target, (int, float))
                                        or not 0 < self.target <= 1):
            out.append(f"target must be a success rate in (0, 1], got {self.target!r}")
        if not isinstance(self.teleop, str) or not self.teleop:
            out.append(f"teleop must name a teleop adapter, got {self.teleop!r}")
        return out


def default_recipe() -> Any:
    """Rung 1's own recipe, as an A11 ``RecipeConfig``."""
    from rplat.improve.ladder import rung
    from rplat.improve.recipe import RecipeConfig

    return RecipeConfig.from_dict(dict(rung(1).default_recipe))


def round_id(workspace_id: str, station_id: str, index: int) -> str:
    from rplat.schema import derived_id

    return derived_id("rnd", workspace_id, station_id, "round", str(index))


def _load() -> list[float]:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return []


def device_kwargs(teleop: str, wiring: Any) -> dict[str, Any] | None:
    """What a teleop device needs on this station. A simulated leader arm needs a path to follow: the station arm's
    own ball into tray path (the one its scripted baseline runs, ``SCRIPTED_PATH`` on the robot class named by the
    station config), with that arm's joints, as a person at a leader arm would move it. ``wiring`` is the station
    config (``SimWiring``); a bare station name means the sim6 arm, as before B01."""
    if teleop != "sim_leader":
        return None
    from rplat import slots

    if isinstance(wiring, str):  # a station name, as before B01: only sim6 is known by name
        robot = "sim6" if wiring == "sim6" else None
    else:
        robot = getattr(wiring, "robot", None)
    cls = slots.adapters("robot").get(robot) if robot else None
    path = getattr(cls, "SCRIPTED_PATH", None)
    if path is None:
        return None
    return {"waypoints": path, "speed": cls.SCRIPTED_PATH_SPEED, "joints": tuple(cls.JOINTS)}


# ---------------------------------------------------------------- the steps (shared by a round and a starting point)


def collect_step(platform: Any, wiring: Any, *, teleop: str, episodes: int, workspace_id: str, seed: int,
                 episode_s: float, allow_fakes: bool, tags: Sequence[str] = ()) -> Any:
    """A07's collect, hands free, in sim time. Refused or stopped runs raise ``RuntimeError`` naming why: a set stop
    latch of the station (``StationLatched``) before anything runs."""
    from rplat.station.collect import collect_sim_session

    refuse_if_latched(station_ids(platform.meta, workspace_id, wiring.station), "collection")
    r = collect_sim_session(platform, wiring, teleop=teleop, episodes=episodes, workspace_id=workspace_id, seed=seed,
                            episode_s=episode_s, sim_time=True, threaded=False, allow_fakes=allow_fakes,
                            device_kwargs=device_kwargs(teleop, wiring), tags=tuple(tags))
    if r.stopped:
        raise RuntimeError(f"collection stopped: {r.stopped} (session {r.session_id}, {r.file_state})")
    if r.committed < 1:
        raise RuntimeError(f"collection committed no episode (session {r.session_id})")
    return r


def gate_step(platform: Any, session_id: str) -> tuple[list[str], dict[str, str]]:
    """A02's gate over the session file: ``(passed episode ids, {refused episode id: why})`` over its committed
    episodes. A session-level finding refuses every episode."""
    from rplat.data.gate import gate_session
    from rplat.data.index import Index

    idx = Index(platform.home / "index")
    eps = [e for e in idx.episodes(session_id) if e.end_reason == "finished" and "incomplete" not in e.validity_flags]
    report = gate_session(platform.home / "sessions" / f"{session_id}.mcap")
    passed, refused = [], {}
    for e in eps:
        bad = report.failed_for(e.id)
        if bad:
            refused[e.id] = "; ".join(sorted({c.name for c in bad}))
        else:
            passed.append(e.id)
    return passed, refused


def revise_step(platform: Any, *, name: str, sessions: Sequence[str], workspace_id: str) -> Any:
    """An A03 revision of ``sessions`` with the integrity, trim idle, curate and stats steps."""
    from rplat.data.derive import RevisionRecipe, revise
    from rplat.data.index import Index
    from rplat.data.revision import Datasets
    from rplat.station.loop import ensure_task

    idx = Index(platform.home / "index")
    task = ensure_task(platform.meta, workspace_id, idx.locked())
    recipe = RevisionRecipe.from_dict({"name": name, "task": task.id, "sessions": list(dict.fromkeys(sessions)),
                                       "steps": [dict(s) for s in REVISION_STEPS]})
    return revise(Datasets.from_platform(platform, index=idx), recipe)


def train_step(platform: Any, *, recipe: Any, revision_id: str, member_id: str, workspace_id: str,
               base_checkpoint_id: str | None = None) -> Any:
    """A11's queue (preflight, ledger, A10 training), then A10's latency benchmark on this host, recorded on the
    checkpoint. Raises ``RuntimeError`` naming why when the job fails or the checkpoint cannot run here.
    ``base_checkpoint_id``: what a rung with ``needs_base`` starts from."""
    from rplat.improve import latency as lat
    from rplat.improve.checkpoint import open_checkpoint
    from rplat.improve.queue import submit

    res = submit(platform, recipe, revision_id=revision_id, member_id=member_id, workspace_id=workspace_id,
                 base_checkpoint_id=base_checkpoint_id)
    if res.status != "succeeded" or res.outcome is None:
        raise RuntimeError(f"training failed (job {res.training_job_id}): {res.error}")
    op = open_checkpoint(platform.meta, platform.blob, res.outcome.checkpoint.id)
    ck = op.checkpoint
    bench = lat.benchmark(op.policy, artifact_sha256=ck.execution.extra["artifact_sha256"], calls=LATENCY_CALLS)
    ck = lat.record(platform.meta, ck.id, bench)
    why = lat.latency_problem(ck, rate_hz=float(ck.execution.extra["rate_hz"]), host=bench.host)
    if why is not None:
        raise RuntimeError(f"checkpoint {ck.id} cannot run on this host: {why}")
    return ck, bench, res


def _start_pose(snapshot: Any, role: str) -> list[float]:
    from rplat.station.limits import start_pose_of

    pose, _ = start_pose_of(snapshot.safety_profile)
    return [x for r, x in zip(snapshot.safety_profile["joint_order"], pose) if r.startswith(f"{role}/")]


def trained_seeds(meta: Any, checkpoint_ids: Sequence[str]) -> set[int]:
    """The initial condition seeds of every episode the checkpoints were trained on (their revisions). A trial on
    sim6 places the ball from its seed alone (A11's ``run_plan`` passes the seed only and its episodes record no
    ball), so a trial seed that is also a training seed may repeat that training placement."""
    from rplat.schema import Checkpoint, DatasetRevision, Episode

    out: set[int] = set()
    for cid in checkpoint_ids:
        ck = meta.get(Checkpoint, cid)
        if ck.dataset_revision_id is None:
            continue
        for e in meta.get(DatasetRevision, ck.dataset_revision_id).episode_ids:
            seed = meta.get(Episode, e).initial_condition.seed
            if seed is not None:
                out.add(int(seed))
    return out


def compare_step(platform: Any, wiring: Any, *, station: Any, baseline_id: str, candidate_id: str, pairs: int,
                 seed: int, episode_s: float, min_effect: float, workspace_id: str, allow_fakes: bool,
                 on_plan: Any = None) -> Any:
    """A frozen A08 plan of ``pairs`` paired trials (baseline and candidate on the same initial condition, order
    alternating), run pair by pair through ``run_sim_session`` and System 0 (A11 ``run_plan``), compared and saved.
    Returns ``(plan, result, stored comparison)``.

    After each pair the comparison is made again over every trial run so far, and the round stops at its first
    decision (a sequential plan's boundary, or the last pair): the decision and the interval always come from the
    same pairs, all of them that ran, so the stored comparison is what its stored trials give. Refused before
    anything runs when the station's stop latch is set (``StationLatched``) or a trial seed is a contender's training
    seed; saves nothing (raises) when a trial has no judged
    outcome."""
    from types import SimpleNamespace

    from rplat.eval.compare import compare, save_comparison
    from rplat.eval.plan import build_plan, freeze, pairs_of
    from rplat.improve.promote import run_plan
    from rplat.schema import Checkpoint, InitialCondition, Task
    from rplat.station import snapshot as snap

    refuse_if_latched([station.id], "the comparison")  # before the plan is frozen: nothing recorded
    meta = platform.meta
    task = meta.get(Task, meta.get(Checkpoint, candidate_id).task_id)
    expected = snap.current_snapshot(meta, station)
    start = _start_pose(expected, wiring.role)
    ics = [InitialCondition(seed=seed + i, arm_start={wiring.role: start}) for i in range(pairs)]
    clash = sorted(trained_seeds(meta, (baseline_id, candidate_id)) & {ic.seed for ic in ics})
    if clash:  # before anything runs; conservative: a shared seed may draw the same ball
        raise ValueError(f"trial seeds {clash[:5]}{' ...' if len(clash) > 5 else ''} are also seeds of training "
                         "episodes of a contender: refused so no trial can repeat a training placement (choose "
                         "another trial seed)")
    plan = freeze(meta, build_plan(workspace_id=workspace_id, task_id=task.id, task_version=task.version,
                                   station_id=station.id, initial_conditions=ics,
                                   checkpoint_ids=[baseline_id, candidate_id], min_effect=min_effect))
    if on_plan is not None:
        on_plan(plan)
    trials: list[Any] = []
    result = None
    planned = pairs_of(plan)
    for pair, specs in planned:
        # run_plan reads a plan's id and trials: hand it this pair's specs of the frozen plan (a view, never stored;
        # every Trial it stores names the frozen plan and is checked against it by compare)
        view = SimpleNamespace(id=plan.id, workspace_id=plan.workspace_id, trials=tuple(specs))
        got = run_plan(platform, view, wiring=wiring, workspace_id=workspace_id, allow_fakes=allow_fakes,
                       episode_s=episode_s)
        if sorted(t.index for t in got) != sorted(x.index for x in specs):
            raise RuntimeError(f"pair {pair}: the trial runner returned trials {sorted(t.index for t in got)}, not the "
                               f"pair's {sorted(x.index for x in specs)}: no comparison is saved")
        unjudged = sorted(t.index for t in got if t.success is None)
        if unjudged:
            judged = result.pairs.n if result is not None else 0
            who = next(t.checkpoint_id for t in got if t.index == unjudged[0])
            raise TrialUnjudged(f"pair {pair}: trial {unjudged[0]} ({who}) has no judged outcome ({judged} of "
                                f"{len(planned)} pairs judged before it): no comparison is saved and no decision "
                                "rests on it")
        trials += got
        result = compare(plan, trials, baseline_id, candidate_id, meta=meta, index=_index(platform))
        if result.comparison.decision != "continue":
            break
    if result is None:
        raise RuntimeError(f"plan {plan.id} has no pair to run")
    return plan, result, save_comparison(meta, result)


def simpler_recipe() -> Any:
    """The simpler rung trained beside an upper rung's candidate: rung ``SIMPLER_RUNG``'s own recipe."""
    from rplat.improve.ladder import rung
    from rplat.improve.recipe import RecipeConfig

    return RecipeConfig.from_dict(dict(rung(SIMPLER_RUNG).default_recipe))


def scripted_numbers(meta: Any, session_id: str, workspace_id: str, index: Any = None) -> list[Number]:
    """The scripted baseline's episodes, successes, rate and 95% Wilson interval, read from the session's stored
    episodes. Each outcome is read from the index (the episode with what was decided laid over it: where the loop
    stores the sim's verdict), or the meta store's record when no index is given. An episode with no judged outcome
    is refused: an unknown never counts as either."""
    from rplat.eval.stats import wilson

    eps = captured_episodes(meta, session_id, workspace_id)
    outcomes = {}
    for e in eps:
        try:
            outcomes[e.id] = index.episode(e.id).outcome if index is not None else e.outcome
        except KeyError:
            outcomes[e.id] = None
    unjudged = [e.id for e in eps if outcomes[e.id] not in ("success", "failure")]
    if not eps or unjudged:
        raise RuntimeError(f"scripted session {session_id}: {len(eps)} finished episodes, unjudged {unjudged[:5]}: "
                           "the scripted baseline beside the result needs every episode judged")
    k, n = sum(1 for e in eps if outcomes[e.id] == "success"), len(eps)
    lo, hi = wilson(k, n)
    return [Number("beside.scripted.episodes", n, session_id), Number("beside.scripted.successes", k, session_id),
            Number("beside.scripted.rate", k / n, session_id), Number("beside.scripted.ci_low", lo, session_id),
            Number("beside.scripted.ci_high", hi, session_id)]


def beside_event_id(workspace_id: str, plan_id: str) -> str:
    """The one ``BESIDE_EVENT`` of a trial plan: derived, so it is found from any comparison on the plan."""
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, plan_id, BESIDE_EVENT)


def mark_beside(meta: Any, plan: Any, *, round_id: str, station_id: str, candidate_id: str, simpler_id: str) -> Any:
    """Record that trial plan ``plan`` (and so every comparison on it) is the simpler rung set beside round
    ``round_id``'s result: an ``Event`` (no schema change: the comparison has no field for it), written before any
    trial of the plan runs, so no such comparison is ever stored unmarked."""
    from rplat.schema import Event

    return meta.put(Event(id=beside_event_id(plan.workspace_id, plan.id), workspace_id=plan.workspace_id,
                          station_id=station_id, type=BESIDE_EVENT,
                          data={"plan_id": plan.id, "round_id": round_id, "role": "simpler_rung",
                                "rung": SIMPLER_RUNG, "baseline_id": simpler_id, "candidate_id": candidate_id,
                                "decides_promotion": False}))


def beside_mark(meta: Any, c: Any) -> Any:
    """The ``BESIDE_EVENT`` that marks comparison ``c`` as a result set beside a round's (its plan's mark), or None
    when it is not one."""
    from rplat.schema import Event

    ev = meta.try_get(Event, beside_event_id(c.workspace_id, c.plan_id))
    return ev if ev is not None and ev.type == BESIDE_EVENT and ev.data.get("plan_id") == c.plan_id else None


def beside_step(platform: Any, wiring: Any, *, station: Any, candidate_id: str, simpler_id: str, pairs: int,
                seed: int, episode_s: float, min_effect: float, workspace_id: str, allow_fakes: bool,
                round_id: str, on_plan: Any = None) -> tuple[Any, Any, Any, Any]:
    """What sits beside an upper rung's result, on the main comparison's initial conditions (``pairs`` of them from
    trial seed ``seed``, the same start pose): the scripted baseline, one session of ``pairs`` episodes (episode i
    from seed ``seed + i``), and an A08 comparison of the simpler rung's checkpoint (baseline) against the
    candidate (``compare_step``), its plan marked as beside round ``round_id`` (``mark_beside``) before any trial
    runs. Returns ``(scripted session, plan, result, stored comparison)``. Every scripted episode must have started
    from its planned seed and been judged, or the step fails."""
    from rplat.schema import Episode
    from rplat.station.loop import run_sim_session

    refuse_if_latched([station.id], "the beside step")
    ses = run_sim_session(platform, wiring, episodes=pairs, workspace_id=workspace_id, policy_name="scripted",
                          seed=seed, episode_s=episode_s, sim_time=True, threaded=False, allow_fakes=allow_fakes)
    if ses.stopped:
        raise ScriptedStopped(f"the scripted baseline session {ses.session_id} stopped: {ses.stopped}")
    seeds = []
    for r in ses.episodes:
        ep = platform.meta.try_get(Episode, r.episode_id) if r.episode_id else None
        seeds.append(ep.initial_condition.seed if ep is not None else None)
    if seeds != [seed + i for i in range(pairs)]:
        raise RuntimeError(f"the scripted baseline session {ses.session_id} ran seeds {seeds[:5]}..., not the "
                           f"comparison's {seed} to {seed + pairs - 1}: it would not sit on the same initial "
                           "conditions")
    scripted_numbers(platform.meta, ses.session_id, workspace_id, _index_of(platform))  # judged, or fail here

    def marked(plan: Any) -> None:
        mark_beside(platform.meta, plan, round_id=round_id, station_id=station.id, candidate_id=candidate_id,
                    simpler_id=simpler_id)
        if on_plan is not None:
            on_plan(plan)

    plan, result, c = compare_step(platform, wiring, station=station, baseline_id=simpler_id,
                                   candidate_id=candidate_id, pairs=pairs, seed=seed, episode_s=episode_s,
                                   min_effect=min_effect, workspace_id=workspace_id, allow_fakes=allow_fakes,
                                   on_plan=marked)
    return ses, plan, result, c


def promotion_problem(c: Any) -> str | None:
    """Why a comparison does not confirm its candidate (None when it does): only ``candidate_better``, not
    exploratory, with the gain's interval above zero (plan A12: the interval excludes zero) is a confirmed win."""
    import math

    rule = "only a confirmed better candidate (candidate_better, not exploratory, interval above zero) is promoted"
    if c.decision != "candidate_better" or c.exploratory:
        return f"the comparison says {c.decision}" + (" and is exploratory" if c.exploratory else "") + f": {rule}"
    lo, hi = c.ci_diff
    if isinstance(lo, bool) or not isinstance(lo, (int, float)) or not math.isfinite(lo) or lo <= 0:
        return f"the gain's {c.ci_level:.0%} interval [{lo:+.3f}, {hi:+.3f}] does not exclude zero: {rule}"
    return None


# ---------------------------------------------------------------- the round


class _Run:
    """One round's record keeping: the Round record, its step events, the report and the timings."""

    def __init__(self, platform: Any, rec: Any, report: RoundReport, progress: Any = None):
        self.platform, self.rec, self.report, self.progress = platform, rec, report, progress
        self.step: str | None = rec.state
        self._done: set[str] = set()
        self._t0 = 0.0
        self._l0: list[float] = []

    def start(self, step: str) -> None:
        self.step = step
        if self.progress is not None:
            self.progress(f"round {self.rec.index}: {step}")
        self.rec = self.platform.meta.put(self.rec.model_copy(update={"state": step}))
        self._t0, self._l0 = time.perf_counter(), _load()

    def done(self, session_id: str | None = None, **ids: Any) -> None:
        from rplat.schema import Event

        secs = round(time.perf_counter() - self._t0, 2)
        self.report.timings.append({"step": self.step, "seconds": secs, "load_before": self._l0,
                                    "load_after": _load()})
        self.platform.meta.put(Event(workspace_id=self.rec.workspace_id, station_id=self.rec.station_id,
                                     session_id=session_id, type=STEP_EVENT,
                                     data={"round_id": self.rec.id, "step": self.step, **ids}))
        self._done.add(self.step)

    def update(self, **fields: Any) -> None:
        self.rec = self.platform.meta.put(self.rec.model_copy(update=fields))

    def landed_promotion(self) -> tuple[Any, str | None]:
        """``(the promotion row, None)`` when the history holds a promotion of this round's candidate on its
        comparison (the promote step's write landed, whatever came after), else ``(None, why it could not be
        read or None)``."""
        from rplat.improve.promote import history

        r = self.report
        if not (r.comparison_id and r.checkpoint_id):
            return None, None
        try:
            rows = history(self.platform.meta, r.workspace_id, r.station_id).rows
        except Exception as e:  # noqa: BLE001 - said in the stop reason
            return None, f"the promotion history could not be read: {type(e).__name__}: {e}"
        found = [x for x in rows if x.action == "promote" and x.comparison_id == r.comparison_id
                 and x.checkpoint_id == r.checkpoint_id]
        return (found[-1] if found else None), None

    def stop(self, reason: str) -> RoundStopped:
        """Record how the round ended, read from the records: when its promotion landed (the history holds it), the
        round is recorded done and promoted, with what cut it short; otherwise stopped at the running step. The
        writes run whole (``held``). When they fail the report says the end was not recorded."""
        from rplat import stop_signals
        from rplat.improve.promote import reconcile
        from rplat.schema import Event, Station

        r = self.report
        row, unread = self.landed_promotion()
        if unread:
            reason = f"{reason}; {unread}"
        try:
            with stop_signals.held():
                if row is not None:
                    r.status, r.stopped_at, r.promotion_id = "promoted", None, row.id
                    r.reason = (f"promotion {row.id} of {row.checkpoint_id} landed, then the round was cut short "
                                f"at {self.step}: {reason}")
                    reconcile(self.platform.meta, self.platform.meta.get(Station, r.station_id), r.workspace_id)
                    if self.step == "promote" and "promote" not in self._done:
                        self.done(comparison_id=r.comparison_id, promotion_id=row.id)
                    self.update(state="done", decision=r.verdict or "pause", decision_reason=r.reason[:2000])
                else:
                    r.status, r.stopped_at, r.reason = "stopped", self.step, reason
                    self.update(state="stopped", decision="pause",
                                decision_reason=f"stopped at {self.step}: {reason}"[:2000])
                    self.platform.meta.put(Event(workspace_id=self.rec.workspace_id, station_id=self.rec.station_id,
                                                 type=STOP_EVENT, severity="warn",
                                                 data={"round_id": self.rec.id, "step": self.step,
                                                       "reason": reason[:2000]}))
            r.recorded = True
        except Exception as e:  # noqa: BLE001 - the stop itself is what the caller must hear about
            if row is None:
                r.status, r.stopped_at, r.reason = "stopped", self.step, reason
            r.recorded = False
            r.record_error = f"{type(e).__name__}: {e}"
        return RoundStopped(r)


def _claim(meta: Any, *, workspace_id: str, station: Any, task_id: str, rung_name: str) -> Any:
    """The station's next Round record, claimed atomically: two rounds never take the same index."""
    from rplat.schema import Round
    from rplat.store.integrity import StaleVersion

    for _ in range(_TRIES):
        taken = [r for r in meta.find(Round, station_id=station.id) if r.workspace_id == workspace_id]
        index = len(taken)
        rid = round_id(workspace_id, station.id, index)
        rec = Round(id=rid, workspace_id=workspace_id, task_id=task_id, station_id=station.id, index=index,
                    rung=rung_name, state="baseline")
        try:
            return meta.put_if_unmoved(rec, {(Round.record_kind(), rid): None})
        except StaleVersion:
            continue
    raise RoundRefused(f"station {station.name}: another round took the next index on every one of {_TRIES} tries")


def baseline_sessions(meta: Any, checkpoint_id: str) -> list[str]:
    """The raw sessions the checkpoint was trained on (its revision's episodes), in order; none for a checkpoint
    with no revision."""
    from rplat.schema import Checkpoint, DatasetRevision, Episode

    ck = meta.get(Checkpoint, checkpoint_id)
    if ck.dataset_revision_id is None:
        return []
    rev = meta.get(DatasetRevision, ck.dataset_revision_id)
    return list(dict.fromkeys(meta.get(Episode, e).session_id for e in rev.episode_ids))


def captured_episodes(meta: Any, session_id: str, workspace_id: str) -> list[Any]:
    """The session's finished episodes as captured (not the derived copies a revision made of them)."""
    from rplat.schema import Episode

    return [e for e in meta.find(Episode, session_id=session_id)
            if e.workspace_id == workspace_id and e.derived_from is None and e.end_reason == "finished"]


def checkpoint_numbers(ck: Any) -> list[Number]:
    """What training and the latency benchmark on this host recorded on the checkpoint, each read from it."""
    from rplat.improve import latency as lat

    out = []
    for name, key in (("train.episodes", "train/episodes"), ("train.loss", "train/loss")):
        if key in ck.metrics:
            out.append(Number(name, float(ck.metrics[key]), ck.id))
    sha = ck.execution.extra.get("artifact_sha256")
    p99 = ck.metrics.get(lat.key(lat.host_id(), sha, "p99_ms")) if isinstance(sha, str) else None
    if p99 is not None:
        out.append(Number("train.inference_p99_ms", float(p99), ck.id))
    return out


def _numbers_from_records(meta: Any, report: RoundReport, index: Any = None) -> None:
    """Fill the report's numbers, each read back from the stored record it names (scripted outcomes from ``index``
    when given: ``scripted_numbers``)."""
    from rplat.schema import Checkpoint, Comparison, DatasetRevision

    nums: list[Number] = []
    if report.session_id:
        done = captured_episodes(meta, report.session_id, report.workspace_id)
        nums += [Number("collect.episodes", len(done), report.session_id),
                 Number("collect.successes", sum(1 for e in done if e.outcome == "success"), report.session_id)]
    if report.revision_id:
        rev = meta.get(DatasetRevision, report.revision_id)
        nums.append(Number("revision.episodes", len(rev.episode_ids), rev.id))
    if report.checkpoint_id:
        nums += checkpoint_numbers(meta.get(Checkpoint, report.checkpoint_id))
    if report.comparison_id:
        c = meta.get(Comparison, report.comparison_id)
        nums += [Number("compare.pairs", c.n_candidate, c.id), Number("compare.p_baseline", c.p_baseline, c.id),
                 Number("compare.p_candidate", c.p_candidate, c.id),
                 Number("compare.difference", c.p_candidate - c.p_baseline, c.id),
                 Number("compare.ci_level", c.ci_level, c.id), Number("compare.ci_low", c.ci_diff[0], c.id),
                 Number("compare.ci_high", c.ci_diff[1], c.id), Number("compare.p_value", c.p_value, c.id)]
    try:  # the beside results are informational: numbers that cannot be read are named, never a stop
        beside: list[Number] = []
        if report.scripted_session_id:
            beside += scripted_numbers(meta, report.scripted_session_id, report.workspace_id, index)
        if report.beside_comparison_id:
            c = meta.get(Comparison, report.beside_comparison_id)
            beside += [Number("beside.simpler.pairs", c.n_candidate, c.id),
                       Number("beside.simpler.p_baseline", c.p_baseline, c.id),
                       Number("beside.simpler.p_candidate", c.p_candidate, c.id),
                       Number("beside.simpler.difference", c.p_candidate - c.p_baseline, c.id),
                       Number("beside.simpler.ci_low", c.ci_diff[0], c.id),
                       Number("beside.simpler.ci_high", c.ci_diff[1], c.id)]
        nums += beside
    except Exception as e:  # noqa: BLE001 - said in the report
        why = f"the beside numbers could not be read: {type(e).__name__}: {e}"
        report.beside_error = why if not report.beside_error else f"{report.beside_error}; {why}"
    report.numbers = [n for n in report.numbers if n.name.startswith("gate.")] + nums


def run_round(platform: Any, *, member_id: str, workspace_id: str, settings: RoundSettings | None = None,
              wiring: Any = None, allow_fakes: bool = False, progress: Any = None) -> RoundReport:
    """Run one round on ``settings.station``: baseline, collect, gate, revise, train, compare, advise, promote.

    Raises ``RoundRefused`` before anything is recorded (bad settings, no promoted baseline, a baseline that does
    not pass its start verification here, the station's stop latch set), ``RoundStopped`` when a step fails part way (the round is recorded as
    stopped, or as promoted when its promotion had landed), and re-raises an interrupt (Ctrl-C) after recording the
    round's end the same way, with the report on it as ``round_report``. ``report.recorded`` is False when that
    record could not be written. Otherwise returns the report, ``promoted`` or ``not_promoted``."""
    from rplat import stop_signals
    from rplat.improve.advisor import AdviceRefused, advise_stored
    from rplat.improve.checkpoint import CheckpointRefused
    from rplat.improve.promote import PromotionRefused, start_selection, verify_for_station
    from rplat.schema import Checkpoint, Station, is_id
    from rplat.station.discovery import SimWiring

    s = settings or RoundSettings()
    recipe = s.recipe if s.recipe is not None else default_recipe()
    bad = list(s.problems())
    if not is_id(member_id, "mem"):
        bad.append(f"member {member_id!r} is not a member id (mem_...)")
    if not is_id(workspace_id, "ws"):
        bad.append(f"workspace {workspace_id!r} is not a workspace id (ws_...)")
    if bad:
        raise RoundRefused(bad)
    wiring = wiring or SimWiring(station=s.station)
    if wiring.station != s.station:
        raise RoundRefused(f"the wiring is for station {wiring.station}, the round is for {s.station}")
    meta = platform.meta
    baseline_id = None
    try:  # 1. baseline: what the station runs now, verified here, before anything is recorded
        baseline_id, baseline_promotion = start_selection(meta, workspace_id, s.station)
        station = next(x for x in meta.find(Station, name=s.station) if x.workspace_id == workspace_id)
        verify_for_station(platform, baseline_id, station=station, wiring=wiring, workspace_id=workspace_id,
                           allow_fakes=allow_fakes)
    except PromotionRefused as e:
        raise RoundRefused([f"no baseline: {r}" for r in e.reasons] +
                           ["a round needs a promoted checkpoint to beat (a starting point: rplat demo makes one)"]) \
            from None
    except CheckpointRefused as e:
        raise RoundRefused([f"the baseline {baseline_id} does not pass its start verification here: {r}"
                            for r in e.reasons]) from None
    from rplat.station.loop import stop_problems

    latched = stop_problems([station.id])
    if latched:  # a person clears a stop; a round never does (CHI-1178)
        raise RoundRefused(latched)
    task_id = meta.get(Checkpoint, baseline_id).task_id
    run: _Run | None = None
    try:
        with stop_signals.held():  # the claim and its keeper together: an interrupt after the claim is recorded
            rec = _claim(meta, workspace_id=workspace_id, station=station, task_id=task_id,
                         rung_name=recipe.rung.name)
            report = RoundReport(rec.id, rec.index, s.station, station.id, workspace_id, recipe.rung.number,
                                 baseline_id=baseline_id, baseline_promotion_id=baseline_promotion)
            run = _Run(platform, rec, report, progress)
        seed = s.seed if s.seed is not None else COLLECT_SEED_STEP * (rec.index + 1)
        trial_seed = s.trial_seed if s.trial_seed is not None else TRIAL_SEED_BASE + 1000 * rec.index
        run.start("baseline")
        run.done(baseline_id=baseline_id, promotion_id=baseline_promotion)

        run.start("collect")
        col = collect_step(platform, wiring, teleop=s.teleop, episodes=s.episodes, workspace_id=workspace_id,
                           seed=seed, episode_s=s.episode_s, allow_fakes=allow_fakes, tags=(f"round:{rec.id}",))
        report.session_id = col.session_id
        run.done(session_id=col.session_id, teleop=s.teleop, seed=seed, committed=col.committed)

        run.start("gate")
        passed, refused = gate_step(platform, col.session_id)
        report.gate_refused = refused
        report.numbers += [Number("gate.passed", len(passed), col.session_id),
                           Number("gate.refused", len(refused), col.session_id)]
        run.done(session_id=col.session_id, passed=passed, refused=refused)
        if not passed:
            raise RuntimeError(f"the integrity gate refused every committed episode of session {col.session_id}")

        run.start("revise")
        sessions = [*baseline_sessions(meta, baseline_id), col.session_id]
        revised = revise_step(platform, name=f"round-{rec.index}-{s.station}", sessions=sessions,
                              workspace_id=workspace_id)
        report.revision_id = revised.revision.id
        run.update(dataset_revision_id=revised.revision.id)
        run.done(revision_id=revised.revision.id, sessions=sessions, dropped=dict(revised.dropped))

        run.start("train")
        upper = recipe.rung.number >= UPPER_RUNG
        ck, _bench, job = train_step(platform, recipe=recipe, revision_id=revised.revision.id, member_id=member_id,
                                     workspace_id=workspace_id,
                                     base_checkpoint_id=baseline_id if recipe.rung.needs_base else None)
        if ck.id == baseline_id:
            raise RuntimeError(f"training gave back the baseline itself ({ck.id}): nothing new to compare")
        report.checkpoint_id = ck.id
        run.update(checkpoint_id=ck.id)
        beside_ids: dict[str, Any] = {}
        if upper:  # the simpler rung, on the same revision, sits beside the result. Informational: a failure is
            # recorded and the round goes on to decide on its own comparison, unless it is a stop (``ends_the_round``)
            try:
                simple, _sb, sjob = train_step(platform, recipe=simpler_recipe(), revision_id=revised.revision.id,
                                               member_id=member_id, workspace_id=workspace_id)
                if simple.id in (ck.id, baseline_id):
                    raise RuntimeError(f"the simpler rung's checkpoint is {simple.id}, the candidate or the "
                                       "baseline: nothing to set beside the result")
                report.simpler_checkpoint_id = simple.id
                beside_ids = {"simpler_checkpoint_id": simple.id, "simpler_training_job_id": sjob.training_job_id}
            except Exception as e:  # noqa: BLE001 - recorded on the step and the report
                if ends_the_round(e):
                    raise
                report.beside_error = f"the simpler rung did not train: {type(e).__name__}: {e}"
                beside_ids = {"beside_error": report.beside_error[:2000]}
        run.done(checkpoint_id=ck.id, training_job_id=job.training_job_id, recipe_id=job.recipe.id if job.recipe
                 else None, estimate_id=job.estimate.id, actual_id=job.actual.id,
                 base_checkpoint_id=baseline_id if recipe.rung.needs_base else None, **beside_ids)

        run.start("compare")
        plan, result, c = compare_step(platform, wiring, station=station, baseline_id=baseline_id,
                                       candidate_id=ck.id, pairs=s.pairs, seed=trial_seed,
                                       episode_s=s.trial_episode_s, min_effect=s.min_effect,
                                       workspace_id=workspace_id, allow_fakes=allow_fakes,
                                       on_plan=lambda p: setattr(report, "plan_id", p.id))
        report.plan_id, report.comparison_id = plan.id, c.id
        report.decision, report.exploratory = c.decision, c.exploratory
        report.exploratory_reasons = list(result.exploratory_reasons)
        run.update(comparison_id=c.id)
        pairs_run = result.pairs.n + result.pairs_excluded
        beside_ids = {}
        if upper and report.simpler_checkpoint_id is not None:  # informational: a failure is recorded, the round
            # decides on its own comparison. A stop, a System 0 refusal or an unjudged trial ends it (``ends_the_round``)
            try:
                ses, bplan, _bres, bc = beside_step(
                    platform, wiring, station=station, candidate_id=ck.id, simpler_id=report.simpler_checkpoint_id,
                    pairs=pairs_run, seed=trial_seed, episode_s=s.trial_episode_s, min_effect=s.min_effect,
                    workspace_id=workspace_id, allow_fakes=allow_fakes, round_id=rec.id,
                    on_plan=lambda p: setattr(report, "beside_plan_id", p.id))
                report.scripted_session_id, report.beside_comparison_id = ses.session_id, bc.id
                beside_ids = {"scripted_session_id": ses.session_id, "beside_plan_id": bplan.id,
                              "beside_comparison_id": bc.id}
            except Exception as e:  # noqa: BLE001 - recorded on the step and the report
                if ends_the_round(e):
                    raise
                report.beside_error = f"the beside step failed: {type(e).__name__}: {e}"
                beside_ids = {"beside_plan_id": report.beside_plan_id, "beside_error": report.beside_error[:2000]}
        elif upper:
            beside_ids = {"beside_error": (report.beside_error or "no simpler rung checkpoint")[:2000]}
        run.done(plan_id=plan.id, comparison_id=c.id, trial_seed=trial_seed, pairs_run=pairs_run, **beside_ids)

        run.start("advise")
        advice = advise_stored(meta, c.id, rung_of_candidate=recipe.rung.number, target=s.target,
                               index=_index(platform))
        report.verdict, report.verdict_reasons = advice.verdict, list(advice.reasons)
        run.done(comparison_id=c.id, verdict=advice.verdict, reasons=list(advice.reasons))

        run.start("promote")
        not_confirmed = promotion_problem(c)
        if not_confirmed is None:
            pro, stale = landed(lambda: promote_over(platform, ck.id, baseline_id=baseline_id, station=station,
                                                     member_id=member_id, workspace_id=workspace_id,
                                                     comparison_id=c.id, wiring=wiring, allow_fakes=allow_fakes))
            report.promotion_id, report.status = pro.id, "promoted"
            why = f"promoted {ck.id} ({pro.id}) on comparison {c.id}"
            if stale:
                report.reason = stale
                why = f"{why}; {stale}"
        else:
            report.status = "not_promoted"
            report.reason = why = not_confirmed
        run.done(comparison_id=c.id, promotion_id=report.promotion_id)
        _numbers_from_records(meta, report, _index_of(platform))
        run.update(state="done", decision=advice.verdict, decision_reason=f"{'; '.join(advice.reasons)}; {why}"[:2000])
        return report
    except (AdviceRefused, PromotionRefused, CheckpointRefused, RuntimeError, ValueError) as e:
        if run is None:  # the claim itself was refused: nothing recorded
            raise
        _numbers_quietly(meta, run.report, _index_of(platform))
        raise run.stop(f"{type(e).__name__}: {e}") from e
    except BaseException as e:  # Ctrl-C, a stop signal or anything unexpected: its end recorded, then raised
        if run is not None:
            _numbers_quietly(meta, run.report, _index_of(platform))
            run.stop(f"{type(e).__name__}: {e}".rstrip(": "))
            e.round_report = run.report  # type: ignore[attr-defined]  # what the command says about it
        raise


def rests_on_every_pair(meta: Any, c: Any, index: Any) -> str | None:
    """Why the stored comparison's decision does not rest on every pair its plan's stored trials judged (None when
    it does): the comparison is made again from its stored plan and trials with the settings it was saved with
    (A08 ``validate_comparison``) and must match, every judge that scored them must count now (C09, read from
    ``meta`` and ``index``, which every caller passes: None refuses trials that name episodes), and a sequential
    decision must have used every judged pair. A08 keeps a sequential test's first boundary while its interval covers
    every pair, so trials run past the boundary could leave a decision the interval contradicts."""
    from rplat.eval.compare import compare, settings_of, validate_comparison
    from rplat.schema import Trial, TrialPlan

    plan = meta.try_get(TrialPlan, c.plan_id)
    if plan is None or plan.workspace_id != c.workspace_id:
        return f"its plan {c.plan_id} is not stored in workspace {c.workspace_id}"
    trials = [t for t in meta.find(Trial, plan_id=plan.id) if t.workspace_id == c.workspace_id]
    settings = settings_of(meta, c.id)
    try:
        validate_comparison(c, plan, trials, **settings, meta=meta, index=index)
        again = compare(plan, trials, c.baseline_id, c.candidate_id, twin_id=c.twin_id, **settings, meta=meta,
                        index=index)
    except ValueError as e:  # ResultError too
        return f"it does not reproduce from its stored plan and trials: {e}"
    sq = again.sequential
    if sq is not None and sq.decision != "continue" and sq.pairs_used != again.pairs.n:
        return (f"its decision {sq.decision} rests on the first {sq.pairs_used} of the {again.pairs.n} pairs its "
                "trials judged, not on all of them")
    return None


def _index(platform: Any) -> Any:
    """The platform's index: where a judge's trials show which session they ran in. None with no home: then a
    validated judge's trials cannot be shown apart from its validation sessions, and are refused."""
    from pathlib import Path

    from rplat.data.index import Index

    home = getattr(platform, "home", None)
    return Index(Path(home) / "index") if home is not None else None


def landed(fn: Any) -> tuple[Any, str | None]:
    """Run a promotion. A11's ``PointerStale`` means the promotion row is history (what ``station_default`` reads:
    the station runs it) but ``Station.live_checkpoint_id`` lags: that is a promotion, with the lag said."""
    from rplat.improve.promote import PointerStale

    try:
        return fn(), None
    except PointerStale as e:
        return e.record, (f"promotion {e.record.id} is recorded and is the station's default, but the station "
                          f"row's live_checkpoint_id was not updated ({e})")


def _numbers_quietly(meta: Any, report: RoundReport, index: Any = None) -> None:
    """The numbers of a round that is stopping, as far as they can be read: the stop is what must be heard."""
    try:
        _numbers_from_records(meta, report, index)
    except Exception:  # noqa: BLE001
        pass


def _index_of(platform: Any) -> Any:
    """The platform's episode index, or None when it cannot be opened (the meta store's records are read then)."""
    try:
        from rplat.data.index import Index

        return Index(platform.home / "index")
    except Exception:  # noqa: BLE001
        return None


def promote_over(platform: Any, checkpoint_id: str, *, baseline_id: str, station: Any, member_id: str,
                 workspace_id: str, comparison_id: str, wiring: Any, allow_fakes: bool) -> Any:
    """A11's promotion of ``checkpoint_id`` on the comparison that beat ``baseline_id``, only while ``baseline_id``
    is still the station's default: the check and the promotion row are one atomic append (A11's ``_commit``,
    the one path that changes what a station runs, with ``promote``'s own rules). A station whose default moved
    during the round is refused (``PromotionRefused``): the comparison was against what it ran before. So is a
    comparison that is not a confirmed win (``promotion_problem``) or whose decision does not rest on every pair its
    stored trials judged (``rests_on_every_pair``), checked here at the write, whoever saved it."""
    from rplat.improve import promote as pm
    from rplat.schema import Comparison

    c = platform.meta.try_get(Comparison, comparison_id)
    if c is None or c.workspace_id != workspace_id or c.candidate_id != checkpoint_id or c.baseline_id != baseline_id:
        raise pm.PromotionRefused(f"comparison {comparison_id} is not {baseline_id} against {checkpoint_id} in "
                                  f"workspace {workspace_id}")
    mark = beside_mark(platform.meta, c)
    why = (f"it is the simpler rung set beside round {mark.data.get('round_id')}'s result, never a promotion's"
           if mark is not None else None) or promotion_problem(c) or rests_on_every_pair(platform.meta, c,
                                                                                         _index(platform))
    if why:
        raise pm.PromotionRefused(f"comparison {comparison_id}: {why}")
    pm.reconcile(platform.meta, station, workspace_id)

    def decide(h: Any) -> tuple[str, str | None]:
        cur, _ = h.runnable(station.name)
        if cur != baseline_id:
            raise pm.PromotionRefused(f"station {station.name} runs {cur} now, not the round's baseline {baseline_id}: "
                                      "the comparison does not speak for promoting over it")
        if h.regressions_of(checkpoint_id):
            raise pm.PromotionRefused(f"checkpoint {checkpoint_id} has a recorded regression on station "
                                      f"{station.name}: it is never the default again")
        return checkpoint_id, h.last_good(exclude=checkpoint_id)

    return pm._commit(platform, station=station, workspace_id=workspace_id, action="promote", member_id=member_id,
                      comparison_id=comparison_id, wiring=wiring, allow_fakes=allow_fakes, decide=decide)


# ---------------------------------------------------------------- a starting point


@dataclass
class StartReport:
    station: str
    session_id: str
    revision_id: str
    checkpoint_id: str
    promotion_id: str
    numbers: list[Number] = field(default_factory=list)
    timings: list[dict[str, Any]] = field(default_factory=list)
    note: str | None = None  # a promotion that landed with a lagging station row says so

    def to_dict(self) -> dict[str, Any]:
        return {"station": self.station, "session_id": self.session_id, "revision_id": self.revision_id,
                "checkpoint_id": self.checkpoint_id, "promotion_id": self.promotion_id,
                "numbers": [n.to_dict() for n in self.numbers], "timings": self.timings, "note": self.note}

    def render(self) -> str:
        n = {x.name: x.value for x in self.numbers}
        return "\n".join([
            f"starting point on {self.station}: {self.checkpoint_id} promoted as {self.promotion_id}",
            f"  collect   {self.session_id}  {n.get('collect.episodes', '?'):g} episodes committed",
            f"  revise    {self.revision_id}  {n.get('revision.episodes', '?'):g} episodes",
            f"  train     {self.checkpoint_id}  loss {n.get('train.loss', float('nan')):.6f}",
            *([f"  note: {self.note}"] if self.note else [])])


def start_station(platform: Any, *, member_id: str, workspace_id: str, recipe: Any, station: str = "sim6",
                  teleop: str = "sim_leader", episodes: int = 5, episode_s: float = 10.0, seed: int = 0,
                  wiring: Any = None, allow_fakes: bool = False, progress: Any = None) -> StartReport:
    """Give a station with nothing promoted its first default: collect, revise, train ``recipe``, measure it here
    and promote it as the station's starting point (a promotion with no baseline). Refused (``RoundRefused``) when
    the station already has a promotion (a station that has one improves by rounds) or its stop latch is set."""
    from rplat.improve.promote import history
    from rplat.schema import Checkpoint, DatasetRevision, Station, is_id
    from rplat.station.discovery import SimWiring

    if not is_id(member_id, "mem"):
        raise RoundRefused(f"member {member_id!r} is not a member id (mem_...)")
    wiring = wiring or SimWiring(station=station)
    meta = platform.meta
    for st in (x for x in meta.find(Station, name=station) if x.workspace_id == workspace_id):
        if history(meta, workspace_id, st.id).rows:
            raise RoundRefused(f"station {station} already has a promotion history: run a round instead")
    from rplat.station.loop import stop_problems

    latched = stop_problems(station_ids(meta, workspace_id, station))
    if latched:  # a person clears a stop; nothing here does (CHI-1178)
        raise RoundRefused(latched)
    timings: list[dict[str, Any]] = []

    def timed(step: str, fn: Any) -> Any:
        if progress is not None:
            progress(f"starting point: {step}")
        t0, l0 = time.perf_counter(), _load()
        v = fn()
        timings.append({"step": f"start.{step}", "seconds": round(time.perf_counter() - t0, 2), "load_before": l0,
                        "load_after": _load()})
        return v

    col = timed("collect", lambda: collect_step(platform, wiring, teleop=teleop, episodes=episodes,
                                                 workspace_id=workspace_id, seed=seed, episode_s=episode_s,
                                                 allow_fakes=allow_fakes, tags=("starting_point",)))
    revised = timed("revise", lambda: revise_step(platform, name=f"start-{station}", sessions=[col.session_id],
                                                  workspace_id=workspace_id))
    ck, _bench, _job = timed("train", lambda: train_step(platform, recipe=recipe, revision_id=revised.revision.id,
                                                          member_id=member_id, workspace_id=workspace_id))
    pro, stale = timed("promote", lambda: landed(lambda: promote_first(
        platform, ck.id, station=station, member_id=member_id, workspace_id=workspace_id, wiring=wiring,
        allow_fakes=allow_fakes)))
    rev = meta.get(DatasetRevision, revised.revision.id)
    eps = captured_episodes(meta, col.session_id, workspace_id)
    nums = [Number("collect.episodes", len(eps), col.session_id),
            Number("revision.episodes", len(rev.episode_ids), rev.id), *checkpoint_numbers(meta.get(Checkpoint, ck.id))]
    return StartReport(station, col.session_id, rev.id, ck.id, pro.id, nums, timings, note=stale)


def promote_first(platform: Any, checkpoint_id: str, *, station: str, member_id: str, workspace_id: str,
                  wiring: Any, allow_fakes: bool) -> Any:
    """The station's first promotion: refused (``RoundRefused``) when it already has any promotion row, checked
    in the same atomic append that writes the row (A11's ``_commit``), so a promotion that landed while the starting
    point collected and trained is never overwritten."""
    from rplat.improve import promote as pm
    from rplat.schema import Station

    st = next((x for x in platform.meta.find(Station, name=station) if x.workspace_id == workspace_id), None)
    if st is None:
        raise RoundRefused(f"no station {station} in workspace {workspace_id}")

    def decide(h: Any) -> tuple[str, str | None]:
        if h.rows:
            raise RoundRefused(f"station {station} got a promotion history while the starting point was made "
                               f"({h.rows[-1].id}): run a round instead")
        return checkpoint_id, None

    return pm._commit(platform, station=st, workspace_id=workspace_id, action="promote", member_id=member_id,
                      comparison_id=None, wiring=wiring, allow_fakes=allow_fakes, decide=decide)


def numbers_by_source(numbers: Sequence[Number]) -> Mapping[str, list[str]]:
    """Source record id -> the names of the numbers read from it."""
    out: dict[str, list[str]] = {}
    for n in numbers:
        out.setdefault(n.source_id, []).append(n.name)
    return out
