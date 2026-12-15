"""Promotion: a recorded step that makes a checkpoint the one a station runs by default, with automatic restore of
the last good checkpoint when a regression check finds the promoted one worse.

Promotion picks what drives the (simulated) arm, so it is held to the start rules:

- **Verified.** A checkpoint is promoted, or restored, only if it passes A10's start-time verification for this
  station and host now (``open_for_station``: artifact bytes against the recorded sha256, the artifact against the
  record, the norm stats record, artifact and numbers, execution settings against the station's snapshot, a latency
  result on this host). A refusal names every reason and records nothing. Restore goes through the same function
  (``_commit``) as promote, so it is verified the same way.
- **Through System 0 only.** Promotion itself moves nothing. The regression check runs its trials with
  ``rplat.station.loop.run_sim_session``, the one path that drives a station, through its health check, the
  checkpoint's start checks and System 0.

Data shape:

- **History** per station: ``Promotion`` records in a sequence, row ``n`` with id
  ``derived_id("pro", workspace, station, n)``. ``action`` is ``promote`` or ``rollback`` (a restore).
  ``previous_checkpoint_id`` is the **recorded baseline**: on a promote, the station's last good checkpoint (what a
  regression check compares against and what a restore brings back); on a rollback, the checkpoint it replaced. An
  append is ``put_if_unmoved`` expecting row ``n`` free and every row read at version 1: two promotions cannot both
  read the same history and both land, and a row ever changed refuses the history by name.
- **Good.** A station's first promotion is its starting point and counts as good; so does a promotion whose regression
  check passed, and a restored checkpoint. The last good checkpoint is the newest row that is good.
- **Checks** are ``regression_check`` events naming the station, the promotion, both checkpoints, the trial plan, the
  comparison, the rule and the verdict (``regressed`` true, false, or null when the check could not finish).
- **Restore** is its own ``rollback`` row (``comparison_id`` set) plus a ``promotion_restored`` event naming both
  checkpoints, the check and the reason. A restore that cannot be verified writes ``restore_refused`` (critical), and
  the station then has no default (``station_default`` refuses) until a person promotes a verified checkpoint.
- **The station's pointer** ``Station.live_checkpoint_id`` follows the newest row (compare-and-set on the station's
  row version, so a late writer never points it back). The history is the source; ``station_default`` reads it.

The regression rule lives in the ``regression`` section of ``<home>/improve.yaml``::

    regression:
      metric: success_rate   # the only metric today: paired success rates from an A08 comparison
      max_drop: 0.10         # regressed when the baseline's rate minus the candidate's is above this
      pairs: 10              # paired trials (one initial condition each); default 10
      seed: 9000             # first initial condition seed; default 9000
      episode_s: 12          # seconds of policy control per trial; default 12

No section, no ``metric`` or no ``max_drop``: the check is refused by name. A check that cannot judge every pair
is recorded as incomplete and restores nothing; a promoted checkpoint that no longer passes its start verification
counts as regressed (the station could not run it).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rplat.improve.ledger import config_path, read_config

METRICS = frozenset({"success_rate"})
REGRESSION_KEYS = frozenset({"metric", "max_drop", "pairs", "seed", "episode_s"})
DEFAULT_PAIRS, DEFAULT_SEED, DEFAULT_EPISODE_S = 10, 9000, 12.0
CHECK_EVENT = "regression_check"
RESTORE_EVENT = "promotion_restored"
RESTORE_REFUSED_EVENT = "restore_refused"
_TRIES = 16


class PromotionRefused(ValueError):
    def __init__(self, reasons: str | list[str] | tuple[str, ...]):
        self.reasons = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        super().__init__("; ".join(self.reasons))


class PointerStale(RuntimeError):
    """The promotion row landed but ``Station.live_checkpoint_id`` could not be set: never reported as done."""

    def __init__(self, record: Any, msg: str):
        self.record = record
        super().__init__(msg)


class CheckRefused(PromotionRefused):
    """The regression check did not run: nothing was compared and nothing changed."""


# ---------------------------------------------------------------- the rule


@dataclass(frozen=True)
class RegressionRule:
    metric: str | None
    max_drop: float | None
    pairs: int = DEFAULT_PAIRS
    seed: int = DEFAULT_SEED
    episode_s: float = DEFAULT_EPISODE_S
    problems: tuple[str, ...] = ()
    source: str = "settings"

    @classmethod
    def from_dict(cls, d: Any, source: str = "settings") -> "RegressionRule":
        if d is None:
            return cls(None, None, problems=(f"{source}: no regression section: a regression check needs a stated "
                                             "metric and max_drop",), source=source)
        if not isinstance(d, dict):
            return cls(None, None, problems=(f"{source}: regression must be a mapping",), source=source)
        p = []
        unknown = sorted(set(map(str, d)) - REGRESSION_KEYS)
        if unknown:
            p.append(f"{source}: regression has unknown keys {unknown}; known: {sorted(REGRESSION_KEYS)}")
        metric = d.get("metric")
        if metric not in METRICS:
            p.append(f"{source}: regression.metric must be one of {sorted(METRICS)}, got {metric!r}")
            metric = None
        md = d.get("max_drop")
        if isinstance(md, bool) or not isinstance(md, (int, float)) or not math.isfinite(md) or not 0 <= md < 1:
            p.append(f"{source}: regression.max_drop must be a number in [0, 1), got {md!r}")
            md = None
        pairs = d.get("pairs", DEFAULT_PAIRS)
        if isinstance(pairs, bool) or not isinstance(pairs, int) or not 1 <= pairs <= 1000:
            p.append(f"{source}: regression.pairs must be a whole number from 1 to 1000, got {pairs!r}")
            pairs = DEFAULT_PAIRS
        seed = d.get("seed", DEFAULT_SEED)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            p.append(f"{source}: regression.seed must be a whole number >= 0, got {seed!r}")
            seed = DEFAULT_SEED
        es = d.get("episode_s", DEFAULT_EPISODE_S)
        if isinstance(es, bool) or not isinstance(es, (int, float)) or not math.isfinite(es) or not 0 < es <= 600:
            p.append(f"{source}: regression.episode_s must be a number in (0, 600], got {es!r}")
            es = DEFAULT_EPISODE_S
        return cls(metric, None if md is None else float(md), pairs, seed, float(es), tuple(p), source)

    @classmethod
    def load(cls, home: str | Path, path: str | Path | None = None) -> "RegressionRule":
        p = config_path(home, path)
        try:
            d = read_config(p)
        except ValueError as e:
            return cls(None, None, problems=(str(e),), source=str(p))
        if d is None:
            return cls(None, None, problems=(f"{p}: no improve settings file: a regression check needs a stated "
                                             "metric and max_drop",), source=str(p))
        return cls.from_dict(d.get("regression"), str(p))

    def to_dict(self) -> dict[str, Any]:
        return {"metric": self.metric, "max_drop": self.max_drop, "pairs": self.pairs, "seed": self.seed,
                "episode_s": self.episode_s, "problems": list(self.problems), "source": self.source}


# ---------------------------------------------------------------- history


def promotion_id(workspace_id: str, station_id: str, seq: int) -> str:
    from rplat.schema import derived_id

    return derived_id("pro", workspace_id, station_id, str(seq))


@dataclass
class History:
    station_id: str
    rows: list[Any]  # Promotion records, in sequence
    versions: dict[tuple[str, str], int | None]
    checks: list[Any] = field(default_factory=list)  # regression_check events, oldest first

    @property
    def current(self) -> Any:
        return self.rows[-1] if self.rows else None

    def checks_of(self, promotion_id: str) -> list[Any]:
        return [e for e in self.checks if e.data.get("promotion_id") == promotion_id]

    def verdict(self, promotion_id: str) -> bool | None:
        """The newest decisive regression verdict on ``promotion_id``: True regressed, False passed, None never
        decided (an incomplete check decides nothing and never clears an earlier verdict)."""
        found = [e.data.get("regressed") for e in self.checks_of(promotion_id)]
        decisive = [v for v in found if v is not None]
        return decisive[-1] if decisive else None

    def is_good(self, seq: int) -> bool:
        row = self.rows[seq]
        v = self.verdict(row.id)
        if v is True:
            return False
        return seq == 0 or row.action == "rollback" or v is False

    def last_good(self, before: int | None = None) -> str | None:
        """The checkpoint of the newest good row before ``before`` (default: all rows)."""
        end = len(self.rows) if before is None else before
        for seq in range(end - 1, -1, -1):
            if self.is_good(seq):
                return self.rows[seq].checkpoint_id
        return None


def history(meta: Any, workspace_id: str, station_id: str) -> History:
    """The station's promotion history, checked: contiguous, never changed, nothing outside the sequence."""
    from rplat.schema import Event, Promotion

    missing = [m for m in ("get_versioned", "put_if_unmoved") if not callable(getattr(meta, m, None))]
    if missing:
        raise PromotionRefused(f"meta store {type(meta).__name__} has no {missing}: promotions need one lock")
    found = {p.id: p for p in meta.find(Promotion, station_id=station_id) if p.workspace_id == workspace_id}
    rows, versions, problems = [], {}, []
    seq = 0
    while (pid := promotion_id(workspace_id, station_id, seq)) in found:
        rec, version = meta.get_versioned(Promotion, pid)
        versions[(Promotion.record_kind(), pid)] = version
        if version != 1:
            problems.append(f"promotion {seq} ({pid}) was changed after it was written (version {version})")
        rows.append(rec)
        seq += 1
    versions[(Promotion.record_kind(), promotion_id(workspace_id, station_id, seq))] = None
    stray = sorted(set(found) - {r.id for r in rows})
    if stray:
        problems.append(f"promotions {stray[:3]} of station {station_id} are not in its history sequence")
    if problems:
        raise PromotionRefused(problems)
    checks = [e for e in meta.find(Event, type=CHECK_EVENT, station_id=station_id) if e.workspace_id == workspace_id]
    checks.sort(key=lambda e: e.created_at)
    return History(station_id, rows, versions, checks)


# ---------------------------------------------------------------- verification and the one commit path


def _station(meta: Any, name: str, workspace_id: str) -> Any:
    from rplat.schema import Station

    found = [s for s in meta.find(Station, name=name) if s.workspace_id == workspace_id]
    if len(found) != 1:
        raise PromotionRefused(f"station {name!r} is not enrolled in workspace {workspace_id}: run it once "
                               "(rplat run) so it has a snapshot" if not found else
                               f"station name {name!r} is ambiguous in workspace {workspace_id}")
    return found[0]


def verify_for_station(platform: Any, checkpoint_id: str, *, station: Any, wiring: Any, workspace_id: str,
                       allow_fakes: bool) -> Any:
    """A10's start-time verification of ``checkpoint_id`` for this station and host, as ``run_sim_session`` makes
    it: ``open_for_station`` against the station's current snapshot and its live equipment. ``CheckpointRefused``
    names every reason."""
    from rplat.improve.checkpoint import CheckpointRefused, open_for_station
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation

    expected = snap.current_snapshot(platform.meta, station)
    if expected is None:
        raise CheckpointRefused([f"station {station.name} has no snapshot: run it once (rplat run) so it is "
                                 "enrolled"])
    with SimStation(wiring, allow_fakes) as live:
        eq = live.robot.equipment()
    return open_for_station(platform.meta, platform.blob, checkpoint_id, equipment=eq, snapshot=expected,
                            workspace_id=workspace_id)


def _point_station(meta: Any, station_id: str, workspace_id: str) -> bool:
    """Set ``Station.live_checkpoint_id`` to the newest row, by compare-and-set: a writer that read an older
    history loses to one that read a newer one. False if the station row moved on every try."""
    from rplat.schema import Station
    from rplat.store.integrity import StaleVersion

    for _ in range(_TRIES):
        st, v = meta.get_versioned(Station, station_id)
        cur = history(meta, workspace_id, station_id).current
        want = cur.checkpoint_id if cur is not None else None
        if st.live_checkpoint_id == want:
            return True
        try:
            meta.put_expecting(st.model_copy(update={"live_checkpoint_id": want}), v)
            return True
        except StaleVersion:
            continue
    return False


def _commit(platform: Any, *, station: Any, workspace_id: str, checkpoint_id: str, action: str, member_id: str,
            comparison_id: str | None, wiring: Any, allow_fakes: bool, decide: Any) -> Any:
    """The one path that changes what a station runs, for promote and restore alike. Verify the checkpoint for the
    station, read the history, let ``decide(history)`` refuse or give the recorded baseline, then append the row
    only if the history did not move. A writer that lost reads again and decides again."""
    from rplat.improve.checkpoint import CheckpointRefused
    from rplat.schema import Promotion
    from rplat.store.integrity import StaleVersion

    try:
        verify_for_station(platform, checkpoint_id, station=station, wiring=wiring, workspace_id=workspace_id,
                           allow_fakes=allow_fakes)
    except CheckpointRefused as e:
        raise PromotionRefused([f"checkpoint {checkpoint_id} does not pass its start verification on station "
                                f"{station.name}: {r}" for r in e.reasons]) from None
    meta = platform.meta
    for _ in range(_TRIES):
        h = history(meta, workspace_id, station.id)
        previous = decide(h)
        rec = Promotion(id=promotion_id(workspace_id, station.id, len(h.rows)), workspace_id=workspace_id,
                        station_id=station.id, checkpoint_id=checkpoint_id, previous_checkpoint_id=previous,
                        comparison_id=comparison_id, approved_by=member_id, action=action)
        try:
            meta.put_if_unmoved(rec, h.versions)
        except StaleVersion:
            continue
        if not _point_station(meta, station.id, workspace_id):
            raise PointerStale(rec, f"{rec.action} {rec.id} of {checkpoint_id} on station {station.name} is recorded "
                                    "(the history is what station_default reads), but the station row moved on "
                                    f"every one of {_TRIES} tries and its live_checkpoint_id was not updated")
        return rec
    raise PromotionRefused(f"station {station.name}: the promotion history moved on every one of {_TRIES} tries")


def promote(platform: Any, checkpoint_id: str, *, station: str = "sim6", member_id: str, workspace_id: str,
            comparison_id: str | None = None, wiring: Any = None, allow_fakes: bool = False) -> Any:
    """Make ``checkpoint_id`` the station's default, recorded as a ``promote`` row. Refused (``PromotionRefused``,
    nothing recorded) unless it passes A10's start verification here, is in this workspace, and is not already the
    station's default."""
    from rplat.schema import Comparison, is_id
    from rplat.station.discovery import SimWiring

    bad = []
    if not is_id(checkpoint_id, "ck"):
        bad.append(f"{checkpoint_id!r} is not a checkpoint id (ck_...)")
    if not is_id(member_id, "mem"):
        bad.append(f"member {member_id!r} is not a member id (mem_...)")
    if comparison_id is not None:
        c = platform.meta.try_get(Comparison, comparison_id) if is_id(comparison_id, "cmp") else None
        if c is None or c.workspace_id != workspace_id:
            bad.append(f"no comparison {comparison_id} in this workspace")
        elif c.candidate_id != checkpoint_id:
            bad.append(f"comparison {comparison_id} is about {c.candidate_id}, not {checkpoint_id}")
    if bad:
        raise PromotionRefused(bad)
    wiring = wiring or SimWiring(station=station)
    st = _station(platform.meta, wiring.station, workspace_id)

    def decide(h: History) -> str | None:
        if h.current is not None and h.current.checkpoint_id == checkpoint_id:
            raise PromotionRefused(f"checkpoint {checkpoint_id} is already station {st.name}'s default")
        return h.last_good()

    return _commit(platform, station=st, workspace_id=workspace_id, checkpoint_id=checkpoint_id, action="promote",
                   member_id=member_id, comparison_id=comparison_id, wiring=wiring, allow_fakes=allow_fakes,
                   decide=decide)


def station_default(meta: Any, workspace_id: str, station_id: str) -> str:
    """The checkpoint the station runs by default: its newest promotion row. Refused when nothing was promoted, or
    when the newest row's regression check found it regressed and no restore landed (the restore was refused)."""
    h = history(meta, workspace_id, station_id)
    cur = h.current
    if cur is None:
        raise PromotionRefused(f"station {station_id} has no promoted checkpoint")
    if h.verdict(cur.id) is True:
        raise PromotionRefused(f"station {station_id}: its promoted checkpoint {cur.checkpoint_id} regressed and the "
                               "last good one could not be restored; promote a verified checkpoint")
    return cur.checkpoint_id


# ---------------------------------------------------------------- the regression check


@dataclass
class CheckResult:
    status: str  # passed, regressed, incomplete
    station_id: str
    promotion_id: str
    checkpoint_id: str
    baseline_id: str
    event: Any
    comparison: Any = None
    plan_id: str | None = None
    drop: float | None = None
    restored: Any = None  # the rollback Promotion, when restored
    restore_event: Any = None
    reasons: list[str] = field(default_factory=list)
    trials: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        c = self.comparison
        return {"status": self.status, "station_id": self.station_id, "promotion_id": self.promotion_id,
                "checkpoint_id": self.checkpoint_id, "baseline_id": self.baseline_id, "check_event_id": self.event.id,
                "plan_id": self.plan_id, "comparison_id": c.id if c else None,
                "p_baseline": c.p_baseline if c else None, "p_candidate": c.p_candidate if c else None,
                "ci_diff": list(c.ci_diff) if c else None, "drop": self.drop,
                "restored_promotion_id": self.restored.id if self.restored else None,
                "restore_event_id": self.restore_event.id if self.restore_event else None,
                "reasons": list(self.reasons)}


def _start_pose(snapshot: Any, role: str) -> list[float]:
    from rplat.station.limits import start_pose_of

    pose, _ = start_pose_of(snapshot.safety_profile)
    return [x for r, x in zip(snapshot.safety_profile["joint_order"], pose) if r.startswith(f"{role}/")]


def run_plan(platform: Any, plan: Any, *, wiring: Any, workspace_id: str, allow_fakes: bool,
             episode_s: float) -> list[Any]:
    """Run every trial of ``plan`` in its order on the simulated station, one episode per session, through
    ``run_sim_session`` (health check, start checks, System 0), and store a ``Trial`` per run. A trial whose episode
    did not start from the plan's initial condition, or ended with no outcome, is stored unjudged."""
    from rplat.schema import Episode, Trial
    from rplat.station.loop import run_sim_session

    out = []
    for spec in sorted(plan.trials, key=lambda s: s.index):
        r = run_sim_session(platform, wiring, episodes=1, workspace_id=workspace_id, checkpoint_id=spec.checkpoint_id,
                            seed=spec.initial_condition.seed, episode_s=episode_s, sim_time=True, threaded=False,
                            allow_fakes=allow_fakes)
        res = r.episodes[0] if r.episodes else None
        ep = platform.meta.try_get(Episode, res.episode_id) if res is not None and res.episode_id else None
        success = None
        if ep is not None and ep.initial_condition == spec.initial_condition and r.stopped is None \
                and res.outcome in ("success", "failure"):
            success = res.outcome == "success"
        t = Trial(workspace_id=workspace_id, plan_id=plan.id, index=spec.index, checkpoint_id=spec.checkpoint_id,
                  station_id=spec.station_id, episode_id=ep.id if ep is not None else None,
                  initial_condition=spec.initial_condition, success=success)
        out.append(platform.meta.put(t))
    return out


def _record_check(meta: Any, *, workspace_id: str, station: Any, cur: Any, baseline: str, rule: RegressionRule,
                  regressed: bool | None, reasons: list[str], comparison: Any = None, plan_id: str | None = None,
                  drop: float | None = None, member_id: str) -> Any:
    from rplat.schema import Event

    c = comparison
    return meta.put(Event(workspace_id=workspace_id, station_id=station.id, type=CHECK_EVENT,
                          severity="warn" if regressed or regressed is None else "info", data={
        "promotion_id": cur.id, "checkpoint_id": cur.checkpoint_id, "baseline_id": baseline,
        "metric": rule.metric, "max_drop": rule.max_drop, "pairs": rule.pairs, "seed": rule.seed,
        "plan_id": plan_id, "comparison_id": c.id if c else None,
        "p_baseline": c.p_baseline if c else None, "p_candidate": c.p_candidate if c else None,
        "drop": drop, "regressed": regressed, "reasons": list(reasons), "checked_by": member_id}))


def check_regression(platform: Any, *, station: str = "sim6", member_id: str, workspace_id: str,
                     rule: RegressionRule, wiring: Any = None, allow_fakes: bool = False,
                     runner: Any = None) -> CheckResult:
    """Compare the station's promoted checkpoint with its recorded baseline under ``rule`` (an A08 paired comparison
    on the station), record the check, and restore the baseline through the promotion path if it regressed.

    Refused (``CheckRefused``, nothing run or recorded) without a rule, a promotion, or a recorded baseline. A check
    that could not judge every pair is recorded as incomplete and restores nothing. ``runner`` runs the frozen plan
    and returns its stored trials; it is ``run_plan`` (``run_sim_session``, through System 0) unless a test seeds
    the outcomes."""
    from rplat.eval.compare import compare, save_comparison
    from rplat.eval.plan import build_plan, freeze
    from rplat.improve.checkpoint import CheckpointRefused
    from rplat.schema import Checkpoint, InitialCondition, Task, is_id
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimWiring

    if not is_id(member_id, "mem"):
        raise CheckRefused(f"member {member_id!r} is not a member id (mem_...)")
    if rule.problems or rule.metric is None or rule.max_drop is None:
        raise CheckRefused(list(rule.problems) or ["the regression rule states no metric or max_drop"])
    wiring = wiring or SimWiring(station=station)
    meta = platform.meta
    st = _station(meta, wiring.station, workspace_id)
    h = history(meta, workspace_id, st.id)
    cur = h.current
    if cur is None:
        raise CheckRefused(f"nothing is promoted on station {st.name}")
    if cur.action == "rollback":
        raise CheckRefused(f"station {st.name} runs restored checkpoint {cur.checkpoint_id}, its known good "
                           "baseline: nothing to check")
    baseline = cur.previous_checkpoint_id
    if baseline is None:
        raise CheckRefused(f"promotion {cur.id} has no recorded baseline: a station's first promotion is its "
                           "baseline")

    def verdict(regressed: bool | None, reasons: list[str], **kw: Any) -> CheckResult:
        ev = _record_check(meta, workspace_id=workspace_id, station=st, cur=cur, baseline=baseline, rule=rule,
                           regressed=regressed, reasons=reasons, member_id=member_id, **kw)
        status = {True: "regressed", False: "passed", None: "incomplete"}[regressed]
        res = CheckResult(status, st.id, cur.id, cur.checkpoint_id, baseline, ev, kw.get("comparison"),
                          kw.get("plan_id"), kw.get("drop"), reasons=list(reasons))
        if regressed:
            _restore(platform, res, station=st, workspace_id=workspace_id, member_id=member_id, wiring=wiring,
                     allow_fakes=allow_fakes)
        return res

    for side, ck in (("candidate", cur.checkpoint_id), ("baseline", baseline)):  # an unstartable promotion first
        try:
            verify_for_station(platform, ck, station=st, wiring=wiring, workspace_id=workspace_id,
                               allow_fakes=allow_fakes)
        except CheckpointRefused as e:
            if side == "candidate":
                return verdict(True, [f"the promoted checkpoint {ck} no longer passes its start verification: {r}"
                                      for r in e.reasons])
            return verdict(None, [f"the baseline {ck} no longer passes its start verification, so nothing can be "
                                  f"compared or restored: {r}" for r in e.reasons])
    cand = meta.get(Checkpoint, cur.checkpoint_id)
    task = meta.get(Task, cand.task_id)
    expected = snap.current_snapshot(meta, st)
    start = _start_pose(expected, wiring.role)
    ics = [InitialCondition(seed=rule.seed + i, arm_start={wiring.role: start}) for i in range(rule.pairs)]
    plan = freeze(meta, build_plan(workspace_id=workspace_id, task_id=task.id, task_version=task.version,
                                   station_id=st.id, initial_conditions=ics,
                                   checkpoint_ids=[baseline, cur.checkpoint_id], sequential=False))
    trials = (runner or run_plan)(platform, plan, wiring=wiring, workspace_id=workspace_id, allow_fakes=allow_fakes,
                                  episode_s=rule.episode_s)
    r = compare(plan, trials, baseline, cur.checkpoint_id)
    c = save_comparison(meta, r)
    if r.pairs_pending or r.pairs.n + r.pairs_excluded != r.pairs_planned or r.pairs.n == 0:
        return verdict(None, [f"{r.pairs.n} of {r.pairs_planned} pairs judged ({r.pairs_pending} pending, "
                              f"{r.pairs_excluded} excluded): no verdict, nothing restored"],
                       comparison=c, plan_id=plan.id)
    drop = round(c.p_baseline - c.p_candidate, 9)  # rates of whole trials: 0.8 - 0.7 is 0.1, not 0.1000000001
    regressed = drop > rule.max_drop
    why = (f"{rule.metric}: baseline {c.p_baseline:.3f}, candidate {c.p_candidate:.3f}, drop {drop:+.3f} "
           f"{'above' if regressed else 'within'} max_drop {rule.max_drop:g} over {r.pairs.n} pairs")
    out = verdict(regressed, [why], comparison=c, plan_id=plan.id, drop=drop)
    out.trials = trials
    return out


def _restore(platform: Any, res: CheckResult, *, station: Any, workspace_id: str, member_id: str, wiring: Any,
             allow_fakes: bool) -> None:
    """Bring back the recorded baseline through ``_commit``, as its own ``rollback`` row, only while the checked
    promotion is still the station's newest. Recorded either way: ``promotion_restored`` or ``restore_refused``."""
    from rplat.schema import Event

    meta = platform.meta
    reason = "; ".join(res.reasons)

    def decide(h: History) -> str:
        if h.current is None or h.current.id != res.promotion_id:
            raise PromotionRefused(f"station {station.name} moved on since the check (now "
                                   f"{h.current.id if h.current else None}): nothing restored")
        return res.checkpoint_id

    try:
        rec = _commit(platform, station=station, workspace_id=workspace_id, checkpoint_id=res.baseline_id,
                      action="rollback", member_id=member_id,
                      comparison_id=res.comparison.id if res.comparison else None, wiring=wiring,
                      allow_fakes=allow_fakes, decide=decide)
    except PointerStale as e:  # the rollback row landed (station_default reads it); say the pointer is stale
        rec = e.record
        res.reasons.append(str(e))
    except PromotionRefused as e:
        res.restore_event = meta.put(Event(workspace_id=workspace_id, station_id=station.id,
                                           type=RESTORE_REFUSED_EVENT, severity="critical", data={
            "promotion_id": res.promotion_id, "regressed_checkpoint_id": res.checkpoint_id,
            "baseline_id": res.baseline_id, "check_event_id": res.event.id, "reasons": list(e.reasons)}))
        res.reasons.append(f"restore refused: {e}")
        return
    res.restored = rec
    res.restore_event = meta.put(Event(workspace_id=workspace_id, station_id=station.id, type=RESTORE_EVENT,
                                       severity="warn", data={
        "from_checkpoint_id": res.checkpoint_id, "to_checkpoint_id": res.baseline_id,
        "regressed_promotion_id": res.promotion_id, "restore_promotion_id": rec.id, "check_event_id": res.event.id,
        "comparison_id": res.comparison.id if res.comparison else None, "reason": reason}))
