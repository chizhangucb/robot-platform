"""The regression suite: the fixed cases a station's checkpoint is held to, run the same way every time.

A suite is config, not a record: a name, the first initial condition seed, how many cases (one seed each, counting
up), the seconds of policy control per case, the bar and the interval level. The bar (``min_success``) has no
default: it is the station owner's, and a suite with no bar is refused. The same suite always runs the same
cases, so two runs of it are comparable, and its digest says which suite a result is for.

One run of a suite on one checkpoint:

1. **Refused before anything runs** (``RegressionRefused``, nothing recorded) when the suite does not check, the
   checkpoint is not stored in the workspace, the station's stop latch is set (a person clears it; the check never
   clears, forgets or resets a latch or a spent start token, the station's own or another's: CHI-1178), or a case
   seed is also the seed of an episode the checkpoint was trained on (a case must never repeat a training placement).
   A stop or hold during the trials stays set after them.
2. **A frozen plan.** A ``TrialPlan`` with the one checkpoint and one trial per case, on the station's current
   snapshot's start pose, written before any trial runs.
3. **Trials.** Every case runs through A11's ``run_plan``: one episode per session through ``run_sim_session`` (the
   station's health check, the checkpoint's start checks and System 0). A trial whose episode did not start from its
   case, or ended with no outcome, is stored unjudged.
4. **The verdict**, from the stored trials only (``judge``): ``pass`` when every case was judged and the Wilson lower
   bound of the success rate is at least the bar; ``fail`` when every case was judged and it is below; ``incomplete``
   when any case has no judged outcome, the runner returned other trials than planned, or the run raised. An
   incomplete run never passes.

Data shape: the verdict is an ``Event`` of type ``regression_suite`` (id derived from the plan, so one verdict per
plan) whose data names the suite and its digest, the plan, the checkpoint, the station, its snapshot, every trial, the
counts, the rate and its interval, the verdict and the reasons. ``rplat lineage <event id>`` opens the plan, the
checkpoint, its dataset revision and snapshot, and every trial's episode. ``check_recorded`` reads the plan and its
trials again and refuses a verdict that its stored trials no longer give.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

EVENT = "regression_suite"
VERDICTS = ("pass", "fail", "incomplete")
DEFAULT_FIRST_SEED = 200_000  # never a collect seed (1000 * (n + 1)) or a round's trial seed (100000 + 1000 * n)
DEFAULT_CASES = 10
DEFAULT_EPISODE_S = 12.0
MAX_CASES = 1000


class RegressionRefused(ValueError):
    """The suite did not run: nothing was recorded. ``reasons`` names each problem."""

    def __init__(self, reasons: str | Sequence[str]):
        self.reasons = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        super().__init__("; ".join(self.reasons))


class RegressionMismatch(ValueError):
    """A recorded verdict that its stored plan and trials no longer give."""


def _whole(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


@dataclass(frozen=True)
class RegressionSuite:
    name: str = "default"
    first_seed: int = DEFAULT_FIRST_SEED
    cases: int = DEFAULT_CASES
    episode_s: float = DEFAULT_EPISODE_S
    min_success: float | None = None  # the bar on the Wilson lower bound of the success rate: always stated
    level: float = 0.95

    def problems(self) -> list[str]:
        out = []
        if not isinstance(self.name, str) or not self.name.strip():
            out.append(f"name must be a non-empty string, got {self.name!r}")
        if not _whole(self.first_seed) or self.first_seed < 0:
            out.append(f"first_seed must be a whole number >= 0, got {self.first_seed!r}")
        if not _whole(self.cases) or not 1 <= self.cases <= MAX_CASES:
            out.append(f"cases must be a whole number from 1 to {MAX_CASES}, got {self.cases!r}")
        if not _real(self.episode_s) or float(self.episode_s) <= 0:
            out.append(f"episode_s must be a finite number of seconds above 0, got {self.episode_s!r}")
        if self.min_success is None:
            out.append("min_success (the bar) is not stated: a suite never passes against a bar nobody set")
        elif not _real(self.min_success) or not 0 < float(self.min_success) <= 1:
            out.append(f"min_success must be a success rate in (0, 1], got {self.min_success!r}")
        if not _real(self.level) or not 0 < float(self.level) < 1:
            out.append(f"level must be strictly between 0 and 1, got {self.level!r}")
        return out

    def seeds(self) -> list[int]:
        return [self.first_seed + i for i in range(self.cases)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, d: Any) -> "RegressionSuite":
        """A suite from its recorded form: unknown or missing keys are refused (``RegressionMismatch``)."""
        if not isinstance(d, Mapping):
            raise RegressionMismatch(f"a recorded suite is a mapping, got {type(d).__name__}")
        want = set(cls.__dataclass_fields__)
        if set(d) != want:
            raise RegressionMismatch(f"a recorded suite has keys {sorted(d)}, not {sorted(want)}")
        return cls(**dict(d))


@dataclass(frozen=True)
class Verdict:
    """What the stored trials of one run give."""

    planned: int
    judged: int
    successes: int
    rate: float | None  # None when nothing was judged
    ci_low: float
    ci_high: float
    ci_level: float
    verdict: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "reasons": list(self.reasons)}


def judge(suite: RegressionSuite, plan: Any, trials: Sequence[Any], *, extra: Sequence[str] = ()) -> Verdict:
    """The verdict of ``trials`` against ``plan`` and ``suite``. Pure: reads only what it is given. ``extra`` reasons
    (the run raised, the runner returned other trials) make it incomplete whatever the trials say."""
    from rplat.eval.stats import wilson

    planned = {s.index: s for s in plan.trials}
    reasons = list(extra)
    by_index: dict[int, Any] = {}
    for t in trials:
        if t.plan_id != plan.id:
            reasons.append(f"trial {t.id} belongs to plan {t.plan_id}, not {plan.id}")
            continue
        spec = planned.get(t.index)
        if spec is None:
            reasons.append(f"trial {t.id} has index {t.index}, which plan {plan.id} does not plan")
            continue
        if t.index in by_index:
            reasons.append(f"case {t.index} has more than one stored trial")
            continue
        if t.checkpoint_id != spec.checkpoint_id or t.initial_condition != spec.initial_condition \
                or t.station_id != spec.station_id:
            reasons.append(f"trial {t.id} does not run case {t.index} as planned (checkpoint, station or initial "
                           "condition differ)")
            continue
        by_index[t.index] = t
    missing = sorted(set(planned) - set(by_index))
    if missing:
        reasons.append(f"{len(missing)} of {len(planned)} cases have no stored trial (first: case {missing[0]})")
    judged = [t for t in by_index.values() if t.success is not None]
    unjudged = sorted(t.index for t in by_index.values() if t.success is None)
    if unjudged:
        reasons.append(f"{len(unjudged)} cases have no judged outcome (first: case {unjudged[0]})")
    k, n = sum(1 for t in judged if t.success is True), len(judged)
    lo, hi = wilson(k, n, suite.level)
    rate = k / n if n else None
    if reasons:
        verdict = "incomplete"
    elif lo >= float(suite.min_success):
        verdict = "pass"
    else:
        verdict = "fail"
        reasons.append(f"the success rate's {suite.level:.0%} lower bound {lo:.3f} ({k} of {n}) is below the bar "
                       f"{float(suite.min_success):g}")
    return Verdict(len(planned), n, k, rate, lo, hi, float(suite.level), verdict, tuple(reasons))


@dataclass
class RegressionResult:
    event_id: str
    plan_id: str
    checkpoint_id: str
    station_id: str
    snapshot_id: str
    suite: RegressionSuite
    verdict: Verdict
    trial_ids: list[str] = field(default_factory=list)

    def numbers(self) -> list[Any]:
        """The run's numbers, each naming the verdict event it is read from."""
        from rplat.improve.round import Number

        v = self.verdict
        out = [Number("regression.cases", v.planned, self.event_id), Number("regression.judged", v.judged, self.event_id),
               Number("regression.successes", v.successes, self.event_id)]
        if v.rate is not None:
            out += [Number("regression.success_rate", v.rate, self.event_id),
                    Number("regression.ci_low", v.ci_low, self.event_id),
                    Number("regression.ci_high", v.ci_high, self.event_id)]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"event_id": self.event_id, "plan_id": self.plan_id, "checkpoint_id": self.checkpoint_id,
                "station_id": self.station_id, "snapshot_id": self.snapshot_id, "suite": self.suite.to_dict(),
                "suite_digest": self.suite.digest(), **self.verdict.to_dict(), "trial_ids": list(self.trial_ids)}


def event_id(workspace_id: str, plan_id: str) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, plan_id, EVENT)


def _start_pose(snapshot: Any, role: str) -> list[float]:
    from rplat.station.limits import start_pose_of

    pose, _ = start_pose_of(snapshot.safety_profile)
    return [x for r, x in zip(snapshot.safety_profile["joint_order"], pose) if r.startswith(f"{role}/")]


def run_suite(platform: Any, suite: RegressionSuite, *, station: Any, checkpoint_id: str, wiring: Any,
              workspace_id: str, allow_fakes: bool) -> RegressionResult:
    """Run ``suite`` on ``checkpoint_id`` at ``station`` (a ``Station`` record) and record its verdict. See the module
    docstring for what is refused, what is recorded and when a run is incomplete. An interrupt (Ctrl-C) goes on
    with no verdict recorded: the frozen plan and the trials that ran are kept, and nothing claims a pass."""
    from rplat.improve.promote import run_plan
    from rplat.improve.round import trained_seeds
    from rplat.schema import Checkpoint, Event, InitialCondition, Task, TrialPlan
    from rplat.station import snapshot as snap

    problems = suite.problems()
    if problems:
        raise RegressionRefused(problems)
    meta = platform.meta
    ck = meta.try_get(Checkpoint, checkpoint_id)
    if ck is None or ck.workspace_id != workspace_id:
        raise RegressionRefused(f"checkpoint {checkpoint_id} is not stored in workspace {workspace_id}")
    if station.workspace_id != workspace_id:
        raise RegressionRefused(f"station {station.id} is not in workspace {workspace_id}")
    from rplat.station.loop import stop_problems

    latched = stop_problems([station.id])
    if latched:  # a person clears a stop; a regression check never does, nor any other station's (CHI-1178)
        raise RegressionRefused(latched)
    task = meta.get(Task, ck.task_id)
    shot = snap.current_snapshot(meta, station)
    if shot is None:
        raise RegressionRefused(f"station {station.name} has no current snapshot")
    clash = sorted(trained_seeds(meta, [checkpoint_id]) & set(suite.seeds()))
    if clash:
        raise RegressionRefused(f"case seeds {clash[:5]}{' ...' if len(clash) > 5 else ''} are seeds of episodes "
                                f"checkpoint {checkpoint_id} was trained on: a case must never repeat a training "
                                "placement (choose another first seed)")
    start = _start_pose(shot, wiring.role)
    trials = [{"index": i, "station_id": station.id, "pair": i, "checkpoint_id": checkpoint_id,
               "initial_condition": InitialCondition(seed=seed, arm_start={wiring.role: start})}
              for i, seed in enumerate(suite.seeds())]
    from rplat.eval.plan import freeze

    plan = freeze(meta, TrialPlan(workspace_id=workspace_id, task_id=task.id, task_version=task.version,
                                  checkpoint_ids=(checkpoint_id,), trials=trials, sequential=False))
    extra: list[str] = []
    got: list[Any] = []
    try:  # a stop or hold during the trials stays set after them: a person clears it (CHI-1178)
        got = run_plan(platform, plan, wiring=wiring, workspace_id=workspace_id, allow_fakes=allow_fakes,
                       episode_s=float(suite.episode_s))
    except Exception as e:  # noqa: BLE001 (recorded as an incomplete verdict, never a pass)
        extra.append(f"the run stopped: {type(e).__name__}: {' '.join(str(e).split())}")
    stored = _trials_of(meta, plan.id)
    if sorted(t.index for t in got) != sorted(t.index for t in stored) and not extra:
        extra.append(f"the trial runner returned trials {sorted(t.index for t in got)}, the store holds "
                     f"{sorted(t.index for t in stored)}")
    verdict = judge(suite, plan, stored, extra=extra)
    result = RegressionResult(event_id(workspace_id, plan.id), plan.id, checkpoint_id, station.id, shot.id, suite,
                              verdict, sorted(t.id for t in stored))
    data = result.to_dict()
    data.pop("event_id")
    meta.put(Event(id=result.event_id, workspace_id=workspace_id, station_id=station.id, type=EVENT,
                   severity="info" if verdict.verdict == "pass" else "warn", data=data))
    return result


def _trials_of(meta: Any, plan_id: str) -> list[Any]:
    from rplat.schema import Trial

    return sorted(meta.find(Trial, plan_id=plan_id), key=lambda t: t.index)


def check_recorded(meta: Any, event_id_: str, workspace_id: str) -> RegressionResult:
    """The recorded verdict ``event_id_``, read back and checked: the plan and its trials are read again, judged again
    with the recorded suite, and every recorded field must be what they give. ``RegressionMismatch`` names the first
    field that differs, or what is missing."""
    from rplat.schema import Event, TrialPlan

    ev = meta.try_get(Event, event_id_)
    if ev is None or ev.workspace_id != workspace_id or ev.type != EVENT:
        raise RegressionMismatch(f"{event_id_} is not a regression suite verdict in workspace {workspace_id}")
    d = dict(ev.data)
    try:
        suite = RegressionSuite.from_dict(d.get("suite"))
    except TypeError as e:
        raise RegressionMismatch(f"{event_id_}: the recorded suite does not read: {e}") from None
    if suite.problems():
        raise RegressionMismatch(f"{event_id_}: the recorded suite does not check: {'; '.join(suite.problems())}")
    if d.get("suite_digest") != suite.digest():
        raise RegressionMismatch(f"{event_id_}: the recorded suite digest is not the suite's")
    plan = meta.try_get(TrialPlan, d.get("plan_id")) if isinstance(d.get("plan_id"), str) else None
    if plan is None or plan.workspace_id != workspace_id:
        raise RegressionMismatch(f"{event_id_}: plan {d.get('plan_id')!r} is not stored in the workspace")
    if event_id(workspace_id, plan.id) != ev.id:
        raise RegressionMismatch(f"{event_id_} is not the verdict id of plan {plan.id}")
    if tuple(plan.checkpoint_ids) != (d.get("checkpoint_id"),):
        raise RegressionMismatch(f"{event_id_}: plan {plan.id} does not run checkpoint {d.get('checkpoint_id')!r} alone")
    if [s.initial_condition.seed for s in sorted(plan.trials, key=lambda s: s.index)] != suite.seeds():
        raise RegressionMismatch(f"{event_id_}: plan {plan.id} does not run the suite's cases")
    if {s.station_id for s in plan.trials} != {d.get("station_id")}:
        raise RegressionMismatch(f"{event_id_}: plan {plan.id} does not run at station {d.get('station_id')!r}")
    stored = _trials_of(meta, plan.id)
    extra = [r for r in d.get("reasons", []) if isinstance(r, str) and r.startswith(("the run stopped",
                                                                                     "the trial runner returned"))]
    again = judge(suite, plan, stored, extra=extra)
    for k, v in again.to_dict().items():
        got = d.get(k)
        if k == "reasons":
            got = list(got or [])
        if got != v:
            raise RegressionMismatch(f"{event_id_}: recorded {k} {got!r}, its stored trials give {v!r}")
    if sorted(d.get("trial_ids") or []) != sorted(t.id for t in stored):
        raise RegressionMismatch(f"{event_id_}: the recorded trials are not the plan's stored trials")
    return RegressionResult(ev.id, plan.id, d["checkpoint_id"], d.get("station_id"), d.get("snapshot_id"), suite,
                            again, sorted(t.id for t in stored))
