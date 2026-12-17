"""Rollouts (C02): move a checkpoint across a fleet's stations in stages, canary first, with automatic rollback on
regression.

A rollout changes what stations run, so it adds no new way to do that. Every switch is A11's promotion path
(``rplat.improve.promote``): ``promote`` verifies the checkpoint on the station (A10 start verification) and records a
``Promotion`` row; ``check_regression`` runs a paired comparison of the new checkpoint against the station's recorded
baseline through ``run_sim_session`` and System 0, and restores the baseline itself when it finds a regression. A
rollback brings back the checkpoint each station ran before the rollout touched it, through ``restore_to`` (the same
verified commit, recorded as a ``rollback`` row), so the history says the checkpoint was rolled back and the one
brought back is the station's good baseline.

Data shape (all in the rollout's workspace):

- **The rollout**: the frozen ``Rollout`` record. Checkpoint, stations and stages are fixed when it is made; only
  ``current_stage`` and ``status`` change, each by compare-and-set on the record's version and only from the state
  the writer read. ``status``: ``in_progress`` while it runs or was interrupted, ``halted`` when a stage holds (a
  check that is incomplete, missing or failed, a station that cannot be verified or moved on), ``done`` when every
  stage advanced, ``rolled_back`` when a regression (or an abort) took the checkpoint back off its stations.
- **Events**, every one naming the rollout. ``rollout_started`` (derived id, written before the record): who started
  it, the checkpoint, the stations by stage, the canary, the regression rule (frozen with the rollout), and what each
  station ran then. ``rollout_run``: each run, resume, abort or retry, and who. ``rollout_stage_began`` (derived
  per stage, written before any station of the stage is touched): each station's checkpoint then (what a rollback
  brings back)
  and the promotion row a switch by this rollout will be. ``rollout_switch`` (derived per station, row and member,
  written only while that row is still free): the row this rollout is about to write; the row is this rollout's only
  if it is a ``promote`` of the checkpoint approved by a member who claimed it. ``rollout_stage_ended`` (derived per
  stage, written before ``current_stage`` moves): ``advanced`` with each station's promotion, check and comparison
  (the rates, the drop, the rule), or ``regressed`` with the check that found it. ``rollout_held``: why a stage did
  not advance, each station named. ``rollout_rollback_began`` (derived, written before a rollback touches any
  station): why. ``rollout_ended`` (derived, a chain: a run that finishes a rollback again after a stop, or tries
  again the stations it could not bring back, writes the next one, superseding the last): the final status, what
  every station runs, the rollback station by station, and every station the rollback could not bring back to what
  it ran before (``critical``). A ``done`` one is written only while every history it was decided on and the
  rollout record are unmoved; a run that holds after a ``done`` one whose status never landed supersedes it with
  ``reopened``.

Rules:

- **Who and where.** Only a live person member of the rollout's workspace whose roles grant ``PERMISSION`` starts,
  resumes or aborts one (read through A13's ``Access.member_access``, past every cache). An agent never does. Every
  station is a station of the template's fleet in that workspace, still matching the template, with a runnable
  promoted default other than the checkpoint, no recorded regression of the checkpoint, and no other unfinished
  rollout; the checkpoint passes its start verification on every one. Any of these failing refuses the start by
  name before anything is written.
- **One at a time.** A start checks that no unfinished rollout holds any of its stations and records itself under
  the index lock, so two starts cannot both pass. A run holds the rollout's run lock (a file lock on this host) for
  its whole run; a second run of the same rollout is refused while it is held, and ``status`` says whether one is.
- **Fail closed.** A stage advances only when every one of its stations was promoted by this rollout and has a
  decisive passed regression check on that promotion under the rollout's own frozen rule (metric, max_drop, pairs,
  seed, episode_s) against the baseline a check of that promotion compares with now, whose comparison counts now
  (C09 ``comparison_standing``: a judge that stopped counting, or trials that no longer recompute it, and the pass
  stands in for nothing); a check under any other rule or baseline, or one that no longer counts, is never reused,
  the rollout runs its own. A recorded regression counts whoever found it. An incomplete check, a refused check, an
  error, a refused promotion or a station that moved on holds the stage (``halted``) with every reason named; it
  never advances.
- **Read back first.** Before any run touches a station it has not touched, before any stage counts and before
  ``done``, every station of every stage begun so far is read back from its history. A recorded regression of the
  checkpoint on any of them, whoever found it and whenever (a later check by hand, a run stopped between a verdict
  and A11's restore, a stage already recorded advanced), begins the rollback. A station of an advanced stage whose
  pass no longer counts is checked again; anything else not passed and running the checkpoint holds. The ``done``
  write reads every pass afresh once more right before it, and one that stopped counting sends it back to that check.
- **Rollback.** A regression at a station is restored by its own check (A11). The rollout then brings every
  station it switched back to the checkpoint it ran when its stage began (``rollout_stage_began``), newest stage
  first: a station whose newest row is this rollout's promotion, or A11's restore of it, gets a ``restore_to`` of
  that checkpoint over exactly that row; one that already runs it is left alone. A row right after this rollout's
  promotion is A11's restore only when its comparison ties it to a recorded regression verdict on that promotion
  and it is no ``restore_to`` of anyone else (``restore_intents``); any other row is a person's choice. A station
  whose newest row is someone else's, or whose old checkpoint no longer verifies, is named, never skipped, never
  stacked over. A rollback ends by reconciling every staged station's pointer with its history. A rollout that
  ended rolled back with stations named not brought back tries those again on ``abort`` or ``advance``.
- **Interrupted.** Every record a stage depends on is written before the change it describes, so a run stopped at
  any point (Ctrl-C, a crash) is finished by ``advance`` again from the records: a station switched by this rollout
  is found from its claimed row, a recorded verdict is reused, never run twice, and a stage-ended record is applied,
  never decided again. Once a rollback has begun (an abort's run record, ``rollout_rollback_began``, a regressed
  stage, a ``rolled_back`` end record), ``advance`` and ``abort`` only finish it, never advance. No station runs a
  checkpoint its history does not record.
"""
from __future__ import annotations

import contextlib
import functools
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["RolloutRefused", "PERMISSION", "STARTED_EVENT", "RUN_EVENT", "BEGAN_EVENT", "SWITCH_EVENT",
           "ENDED_STAGE_EVENT", "HELD_EVENT", "ROLLBACK_EVENT", "END_EVENT", "default_stages", "check_member", "start", "advance", "abort", "status",
           "rollouts", "RolloutReport"]

#: the permission that lets a member change what a fleet runs (ADR 0012 has no promote permission yet: Admin's
#: ``station:assign``, deciding what stations are for, is the closest; see the PR's "Needs Chi")
PERMISSION = "station:assign"
STARTED_EVENT = "rollout_started"
RUN_EVENT = "rollout_run"
BEGAN_EVENT = "rollout_stage_began"
SWITCH_EVENT = "rollout_switch"
ENDED_STAGE_EVENT = "rollout_stage_ended"
HELD_EVENT = "rollout_held"
ROLLBACK_EVENT = "rollout_rollback_began"
END_EVENT = "rollout_ended"
UNFINISHED = frozenset({"planned", "in_progress", "halted"})
RULE_KEYS = ("metric", "max_drop", "pairs", "seed", "episode_s")  # what a reused check must share with the rollout
_TRIES = 16


class RolloutRefused(ValueError):
    """A rollout that cannot be started, run or read, with every reason. Nothing was changed by the refused call."""

    def __init__(self, reasons: str | Sequence[str]):
        self.reasons = [reasons] if isinstance(reasons, str) else list(reasons)
        super().__init__("; ".join(self.reasons))


def _frozen(v: Any) -> Any:
    """A stored list of lists as tuples of tuples (an event's data reads back frozen)."""
    return tuple(tuple(g) for g in v) if isinstance(v, (list, tuple)) else v


def _plain(v: Any) -> Any:
    """Stored event data (frozen mappings and tuples) as plain JSON values."""
    from collections.abc import Mapping

    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _eid(ro_id: str, *parts: str) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", ro_id, *parts)


# ---------------------------------------------------------------- who may


def check_member(meta: Any, workspace_id: str, member_id: str) -> Any:
    """The ``Principal`` of ``member_id`` if it may run a rollout in ``workspace_id``: a live person member whose
    roles grant ``PERMISSION``, read past every cache at one settled version of the workspace's membership. Else
    ``RolloutRefused`` naming why."""
    from rplat.api.auth import Access, NotFound, WorkspaceNotFound, roles_with
    from rplat.schema import is_id

    if not is_id(member_id, "mem"):
        raise RolloutRefused(f"member {member_id!r} is not a member id (mem_...)")
    try:
        p = Access(meta, None, cache_s=0).member_access(workspace_id, member_id)
    except WorkspaceNotFound:
        raise RolloutRefused(f"workspace {workspace_id} has no record: nobody there may roll out") from None
    except NotFound:
        raise RolloutRefused(f"member {member_id} is not a member of workspace {workspace_id}") from None
    if p.kind != "person":
        raise RolloutRefused(f"member {member_id} is an agent: only a person changes what a fleet runs")
    if not p.can(PERMISSION):
        raise RolloutRefused(f"member {member_id} holds {list(p.roles) or 'no role'}; a rollout needs "
                             f"{' or '.join(roles_with(PERMISSION))} (the {PERMISSION} permission)")
    return p


# ---------------------------------------------------------------- plan


def default_stages(n: int) -> list[int]:
    """Stage sizes for ``n`` stations: the canary alone, then doubling, the last stage taking what is left. Ten:
    1, 2, 4, 3."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise RolloutRefused(f"a rollout needs at least one station, got {n!r}")
    out, left, size = [1], n - 1, 2
    while left > 0:
        out.append(min(size, left))
        left -= out[-1]
        size *= 2
    return out


def _stages(stations: Sequence[Any], sizes: Sequence[int] | None, canary: str | None) -> list[list[Any]]:
    order = list(stations)
    if canary is not None:
        found = [s for s in order if s.name == canary or s.id == canary]
        if not found:
            raise RolloutRefused(f"canary {canary!r} is not one of the rollout's stations "
                                 f"({', '.join(s.name for s in order)})")
        order.remove(found[0])
        order.insert(0, found[0])
    sizes = default_stages(len(order)) if sizes is None else list(sizes)
    bad = [s for s in sizes if isinstance(s, bool) or not isinstance(s, int) or s < 1]
    if bad or not sizes:
        raise RolloutRefused(f"stage sizes are whole numbers >= 1, got {list(sizes)}")
    if sizes[0] != 1:
        raise RolloutRefused(f"the first stage is the canary, one station; the sizes start with {sizes[0]}")
    if sum(sizes) != len(order):
        raise RolloutRefused(f"stage sizes {list(sizes)} add up to {sum(sizes)}, the rollout has {len(order)} "
                             "stations")
    out, i = [], 0
    for n in sizes:
        out.append(order[i:i + n])
        i += n
    return out


@dataclass
class _Ctx:
    """What a run of one rollout works with: the platform, its records, the template and each station's wiring."""

    platform: Any
    ws: str
    rollout: Any
    version: int
    started: Any
    template: Any
    stations: dict[str, Any]  # station id -> Station
    wirings: dict[str, Any]  # station id -> SimWiring
    allow_fakes: bool
    member_id: str
    rule: Any
    runner: Any = None  # a test's seeded trial runner; None: run_plan through run_sim_session
    standing: dict[str, str | None] = field(default_factory=dict)  # comparison id -> why it does not count (None:
    # it counts), read since the last read-back cleared it: every decision reads it afresh

    @property
    def meta(self) -> Any:
        return self.platform.meta

    @property
    def ck(self) -> str:
        return self.rollout.checkpoint_id

    def name(self, sid: str) -> str:
        st = self.stations.get(sid)
        return st.name if st is not None else sid


def _fleet(platform: Any, ws: str, template: Any, names: Sequence[str] | None) -> list[Any]:
    from rplat.fleet.template import FleetRefused, fleet_stations

    try:
        fleet = fleet_stations(platform.meta, ws, template)
    except FleetRefused as e:
        raise RolloutRefused(e.reasons) from None
    if not fleet:
        raise RolloutRefused(f"template {template.name} has no fleet in workspace {ws}: `rplat fleet create` first")
    if not names:
        return fleet
    by = {s.name: s for s in fleet} | {s.id: s for s in fleet}
    missing = [n for n in names if n not in by]
    if missing:
        raise RolloutRefused(f"stations {missing} are not in template {template.name}'s fleet in workspace {ws}")
    picked = list({by[n].id: by[n] for n in names}.values())
    if len(picked) != len(names):
        raise RolloutRefused("a station is named twice")
    return picked


def _held_by_others(meta: Any, ws: str, station_ids: set[str], but: str | None = None) -> list[str]:
    from rplat.schema import Rollout

    out = []
    for r in meta.find(Rollout, workspace_id=ws):
        if r.id != but and r.status in UNFINISHED and station_ids & set(r.station_ids):
            out.append(f"rollout {r.id} ({r.status}) already holds stations "
                       f"{sorted(station_ids & set(r.station_ids))}: finish it (rplat rollout resume) or abort it")
    return out


def _station_problems(platform: Any, ws: str, template: Any, st: Any, wiring: Any, ck: str,
                      allow_fakes: bool) -> list[str]:
    """Why ``st`` cannot take ``ck`` in a rollout now, every reason, or nothing."""
    from rplat.fleet.template import match
    from rplat.improve.checkpoint import CheckpointRefused
    from rplat.improve.promote import PromotionRefused, history, verify_for_station
    from rplat.schema import StationSnapshot

    meta = platform.meta
    out = [f"{st.name}: {d}" for d in match(template, meta.try_get(StationSnapshot, st.current_snapshot_id))]
    try:
        h = history(meta, ws, st.id)
    except PromotionRefused as e:
        return [*out, *(f"{st.name}: its promotion history cannot be read: {r}" for r in e.reasons)]
    now, why = h.runnable(st.name)
    if now is None:
        out.append(f"{st.name}: {why}: a rollout compares against the checkpoint a station runs, so give it a "
                   "starting point first")
    elif now == ck:
        out.append(f"{st.name} already runs {ck}")
    found = h.regressions_of(ck)
    if found:
        out.append(f"{st.name}: {ck} has a recorded regression there (check {found[-1].id})")
    if not out:
        try:
            verify_for_station(platform, ck, station=st, wiring=wiring, workspace_id=ws, allow_fakes=allow_fakes)
        except CheckpointRefused as e:
            out += [f"{st.name}: {ck} does not pass its start verification: {r}" for r in e.reasons]
    return out


def start(platform: Any, checkpoint_id: str, *, workspace_id: str, member_id: str, template: Any, rule: Any,
          stations: Sequence[str] | None = None, stages: Sequence[int] | None = None, canary: str | None = None,
          allow_fakes: bool = False) -> Any:
    """Record a new rollout of ``checkpoint_id`` over the stations of ``template``'s fleet (all, or the named ones,
    in name order unless ``canary`` comes first), staged by ``stages`` (default ``default_stages``). Every check of
    the module docstring's "Who and where" runs first; any failure is ``RolloutRefused`` with every reason and
    nothing written. Returns the stored ``Rollout`` (``in_progress``); ``advance`` runs it."""
    from rplat.data.index import Index
    from rplat.fleet.template import wiring_for
    from rplat.improve.promote import history
    from rplat.schema import Checkpoint, Event, Rollout, is_id, new_id
    from rplat.store.integrity import StaleVersion

    meta = platform.meta
    check_member(meta, workspace_id, member_id)
    if rule.problems or rule.metric is None or rule.max_drop is None:
        raise RolloutRefused(list(rule.problems) or ["the regression rule states no metric or max_drop"])
    if template.workspace_id != workspace_id:
        raise RolloutRefused(f"template {template.id} is not in workspace {workspace_id}")
    ck = meta.try_get(Checkpoint, checkpoint_id) if is_id(checkpoint_id, "ck") else None
    if ck is None or ck.workspace_id != workspace_id:
        raise RolloutRefused(f"no checkpoint {checkpoint_id!r} in workspace {workspace_id}")
    fleet = _fleet(platform, workspace_id, template, stations)
    staged = _stages(fleet, stages, canary)
    wirings = {s.id: wiring_for(template, s.name) for s in fleet}
    problems: list[str] = []
    for s in fleet:
        problems += _station_problems(platform, workspace_id, template, s, wirings[s.id], checkpoint_id, allow_fakes)
    if problems:
        raise RolloutRefused(problems)
    ro_id = new_id("ro")
    with Index(platform.home / "index").locked():  # the check and the record: no second start in between
        held = _held_by_others(meta, workspace_id, {s.id for s in fleet})
        if held:
            raise RolloutRefused(held)
        ran = {s.id: history(meta, workspace_id, s.id).runnable(s.name)[0] for s in fleet}
        started = Event(id=_eid(ro_id, STARTED_EVENT), workspace_id=workspace_id, type=STARTED_EVENT, data={
            "rollout_id": ro_id, "checkpoint_id": checkpoint_id, "started_by": member_id, "template_id": template.id,
            "stages": [[s.id for s in g] for g in staged], "names": {s.id: s.name for s in fleet},
            "canary": staged[0][0].id, "rule": {k: v for k, v in rule.to_dict().items() if k not in ("problems",)},
            "ran_at_start": ran})
        meta.put_if_unmoved(started, {(Event.record_kind(), started.id): None})
        ro = Rollout(id=ro_id, workspace_id=workspace_id, checkpoint_id=checkpoint_id,
                     station_ids=tuple(s.id for s in fleet), stages=tuple(tuple(s.id for s in g) for g in staged),
                     status="in_progress", guard={"max_drop": float(rule.max_drop), "pairs": float(rule.pairs)})
        try:
            return meta.put_if_unmoved(ro, {(Rollout.record_kind(), ro_id): None})
        except StaleVersion:  # a random id already taken: never overwrite it
            raise RolloutRefused(f"rollout id {ro_id} is already taken; start again") from None


# ---------------------------------------------------------------- reading one


def _load(platform: Any, ws: str, ro_id: str) -> tuple[Any, int, Any]:
    from rplat.schema import Event, Rollout, is_id

    if not is_id(ro_id, "ro"):
        raise RolloutRefused(f"{ro_id!r} is not a rollout id (ro_...)")
    got = platform.meta.try_get(Rollout, ro_id)
    if got is None or got.workspace_id != ws:
        raise RolloutRefused(f"no rollout {ro_id} in workspace {ws}")
    ro, version = platform.meta.get_versioned(Rollout, ro_id)
    started = platform.meta.try_get(Event, _eid(ro_id, STARTED_EVENT))
    if started is None or started.workspace_id != ws or started.data.get("checkpoint_id") != ro.checkpoint_id or \
            _frozen(started.data.get("stages")) != ro.stages:
        raise RolloutRefused(f"rollout {ro_id}: its start record is missing or does not match it; nothing is run")
    return ro, version, started


def _context(platform: Any, ws: str, ro_id: str, *, member_id: str, allow_fakes: bool, runner: Any = None) -> _Ctx:
    from rplat.fleet.template import TemplateError, find_template, wiring_for
    from rplat.improve.promote import RegressionRule
    from rplat.schema import Station

    ro, version, started = _load(platform, ws, ro_id)
    try:
        t = find_template(platform.meta, ws, started.data["template_id"])
    except TemplateError as e:
        raise RolloutRefused(f"rollout {ro_id}: {e}") from None
    stations, bad = {}, []
    for sid in ro.station_ids:
        st = platform.meta.try_get(Station, sid)
        if st is None or st.workspace_id != ws:
            bad.append(f"station {sid} of rollout {ro_id} is not in workspace {ws}")
        else:
            stations[sid] = st
    if bad:
        raise RolloutRefused(bad)
    rule = RegressionRule.from_dict({k: v for k, v in started.data["rule"].items() if k != "source"},
                                    source=f"rollout {ro_id}")
    if rule.problems:
        raise RolloutRefused(list(rule.problems))
    return _Ctx(platform, ws, ro, version, started, t, stations, {s: wiring_for(t, stations[s].name) for s in stations},
                allow_fakes, member_id, rule, runner)


def _event(ctx: _Ctx, eid: str | None, type_: str, data: dict[str, Any], severity: str = "info",
           station_id: str | None = None) -> Any:
    """Write an event once: a derived ``eid`` already stored is returned as stored (a resumed run reads what the
    stopped one wrote, never writes a second)."""
    from rplat.schema import Event
    from rplat.store.integrity import StaleVersion

    ev = Event(workspace_id=ctx.ws, type=type_, severity=severity, station_id=station_id,
               data={"rollout_id": ctx.rollout.id, **data}, **({"id": eid} if eid else {}))
    if eid is None:
        return ctx.meta.put(ev)
    try:
        return ctx.meta.put_if_unmoved(ev, {(Event.record_kind(), eid): None})
    except StaleVersion:
        return ctx.meta.get(Event, eid)


def _set(ctx: _Ctx, *, expect_stage: int, expect_status: str | Sequence[str], **update: Any) -> None:
    """Move the rollout record on by compare-and-set, only from the stage and status this run read."""
    from rplat.schema import Rollout
    from rplat.store.integrity import StaleVersion

    want = {expect_status} if isinstance(expect_status, str) else set(expect_status)
    for _ in range(_TRIES):
        ro, v = ctx.meta.get_versioned(Rollout, ctx.rollout.id)
        if ro.current_stage != expect_stage or ro.status not in want:
            raise RolloutRefused(f"rollout {ro.id} moved on meanwhile (stage {ro.current_stage}, {ro.status}); "
                                 "nothing more is done by this run")
        try:
            ctx.meta.put_expecting(ro.model_copy(update=update), v)
        except StaleVersion:
            continue
        ctx.rollout, ctx.version = ctx.meta.get_versioned(Rollout, ro.id)
        return
    raise RolloutRefused(f"rollout {ctx.rollout.id}: its record moved on every one of {_TRIES} tries")


# ---------------------------------------------------------------- one station's state


def _claims(meta: Any, ws: str, ro_id: str, sid: str) -> list[Any]:
    """This rollout's ``rollout_switch`` claims on the station: the rows it set out to write, and by whom."""
    from rplat.schema import Event

    return [e for e in meta.find(Event, type=SWITCH_EVENT, station_id=sid)
            if e.workspace_id == ws and e.data.get("rollout_id") == ro_id]


def _same_check(h: Any, seq: int, ev: Any, rule: dict[str, Any]) -> bool:
    """A passed check of row ``seq`` stands in for the rollout's own only if it ran under the rollout's frozen rule
    and against the baseline a check of that row compares with now (its recorded baseline while eligible, else the
    last good checkpoint before it, as ``check_regression`` chooses)."""
    if any(k not in ev.data or ev.data.get(k) != rule.get(k) for k in RULE_KEYS):
        return False
    row = h.rows[seq]
    rec = row.previous_checkpoint_id
    base = rec if rec and h.baseline_problem(rec, row.id) is None else \
        h.last_good(before=seq, exclude=row.checkpoint_id)
    return base is not None and ev.data.get("baseline_id") == base


@dataclass
class _Station:
    sid: str
    name: str
    state: str  # waiting, planned, promoted, passed, regressed, off, moved_on
    runs: str | None
    runs_problem: str | None = None
    promotion_id: str | None = None
    check: Any = None  # the decisive regression_check event on our promotion (passed: under the rollout's rule)
    after: Any = None  # the row after ours, when the station left our promotion
    n_rows: int = 0  # how many promotion rows the history had when this state was read
    seq: int | None = None  # our promotion's row number
    before: str | None = None  # what the station ran when its stage began: what a rollback brings back
    newest: Any = None  # the station's newest promotion row when this state was read
    pass_problem: str | None = None  # why a pass of our promotion under the rollout's rule does not count now
    regression: Any = None  # the newest recorded regression of the checkpoint on this station, whoever found it
    versions: dict[tuple[str, str], int | None] = field(default_factory=dict)  # the history this was read from

    def to_dict(self) -> dict[str, Any]:
        c = self.check.data if self.check is not None else {}
        return {"station_id": self.sid, "station": self.name, "state": self.state, "runs": self.runs,
                "runs_problem": self.runs_problem, "promotion_id": self.promotion_id, "ran_before": self.before,
                "check_event_id": self.check.id if self.check is not None else None,
                "comparison_id": c.get("comparison_id"), "baseline_id": c.get("baseline_id"),
                "p_baseline": c.get("p_baseline"), "p_candidate": c.get("p_candidate"), "drop": c.get("drop"),
                "max_drop": c.get("max_drop"), "pairs": c.get("pairs"), "pass_problem": self.pass_problem,
                "regression_check_id": self.regression.id if self.regression is not None else None,
                "left_by": None if self.after is None else {"promotion_id": self.after.id, "action":
                                                            self.after.action, "checkpoint_id":
                                                            self.after.checkpoint_id}}


def _counts(platform: Any, cache: dict[str, str | None]) -> Any:
    """``counts(check)``: None if the passed ``check``'s comparison stands now (C09 ``comparison_standing``: its
    plan and trials still recompute it and every judge that scored them counts), else why not. A comparison that is
    missing, of another workspace, or about other checkpoints than the check names never counts. ``cache`` holds
    what was read since the caller last cleared it."""
    from rplat.data.index import Index
    from rplat.eval.compare import comparison_standing
    from rplat.schema import Comparison, is_id

    opened: list[Any] = []

    def counts(ev: Any) -> str | None:
        cid = ev.data.get("comparison_id")
        if not isinstance(cid, str) or not is_id(cid, "cmp"):
            return f"check {ev.id} names no comparison"
        if cid not in cache:
            c = platform.meta.try_get(Comparison, cid)
            if c is None or c.workspace_id != ev.workspace_id:
                cache[cid] = f"its comparison {cid} is not stored in this workspace"
            elif (c.candidate_id, c.baseline_id) != (ev.data.get("checkpoint_id"), ev.data.get("baseline_id")):
                cache[cid] = (f"its comparison {cid} is of {c.candidate_id} against {c.baseline_id}, not what the "
                              "check names")
            else:
                if not opened:
                    opened.append(Index(platform.home / "index"))
                got = comparison_standing(platform.meta, opened[0], c)
                cache[cid] = None if got["counts"] else f"its comparison {cid} does not count now: {got['reason']}"
        why = cache[cid]
        return None if why is None else f"check {ev.id}: {why}"
    return counts


def _station_state(meta: Any, ws: str, ro_id: str, sid: str, name: str, ck: str, began: Any,
                   rule: dict[str, Any], counts: Any) -> _Station:
    from rplat.improve.promote import history

    h = history(meta, ws, sid)
    st = _read_state(h, sid, name, ck, began, _claims(meta, ws, ro_id, sid) if began is not None else [], rule,
                     counts)
    st.n_rows, st.newest, st.versions = len(h.rows), h.current, dict(h.versions)
    found = h.regressions_of(ck)
    st.regression = found[-1] if found else None
    return st


def _read_state(h: Any, sid: str, name: str, ck: str, began: Any, claims: Sequence[Any],
                rule: dict[str, Any], counts: Any) -> _Station:
    runs, why = h.runnable(name)
    if began is None:
        return _Station(sid, name, "waiting", runs, why)
    plan = began.data["stations"][sid]
    slot, before = plan["next_seq"], plan["from_checkpoint_id"]
    by = {c.data.get("by") for c in claims if c.data.get("row_seq") == slot}
    row = h.rows[slot] if slot < len(h.rows) else None
    if row is None or not (row.action == "promote" and row.checkpoint_id == ck and row.approved_by in by):
        moved = len(h.rows) > slot or runs != before  # the slot is someone else's, or the station changed
        return _Station(sid, name, "moved_on" if moved else "planned", runs, why, before=before)
    decisive = [e for e in h.checks_of(row.id) if e.data.get("regressed") is not None]
    regressed = [e for e in decisive if e.data["regressed"] is True]
    same = [e for e in decisive if e.data["regressed"] is False and _same_check(h, slot, e, rule)]
    stale = {e.id: counts(e) for e in same}  # a pass stands in only while its comparison counts now (C09)
    passed = [e for e in same if stale[e.id] is None]
    problem = stale[same[-1].id] if same and not passed else None
    after = h.rows[slot + 1] if slot + 1 < len(h.rows) else None
    common = {"promotion_id": row.id, "seq": slot, "before": before}
    if regressed or ck in h.regressed_checkpoints():
        ev = regressed[-1] if regressed else h.regressions_of(ck)[-1]
        return _Station(sid, name, "regressed", runs, why, check=ev, after=after, **common)
    if after is not None:
        return _Station(sid, name, "off", runs, why, check=passed[-1] if passed else None, after=after,
                        pass_problem=problem, **common)
    if passed:
        return _Station(sid, name, "passed", runs, why, check=passed[-1], **common)
    return _Station(sid, name, "promoted", runs, why, pass_problem=problem, **common)


# ---------------------------------------------------------------- running it


@dataclass
class RolloutReport:
    rollout_id: str
    checkpoint_id: str
    status: str
    current_stage: int
    stages: list[list[dict[str, Any]]]
    reasons: list[str] = field(default_factory=list)
    not_restored: list[str] = field(default_factory=list)  # stations a rollback could not bring back, by name
    running: bool | None = None
    started: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    rolling_back: bool = False  # a rollback has begun: resume or abort only finishes it

    def to_dict(self) -> dict[str, Any]:
        return _plain({"rollout_id": self.rollout_id, "checkpoint_id": self.checkpoint_id, "status": self.status,
                       "current_stage": self.current_stage, "stages": self.stages, "reasons": list(self.reasons),
                       "not_restored": list(self.not_restored), "running": self.running, "started": self.started,
                       "events": self.events, "rolling_back": self.rolling_back})


@contextlib.contextmanager
def _run_lock(platform: Any, ws: str, ro_id: str, shared: bool = False):
    """The rollout's run lock on this host: exclusive for a run, shared for a look (``status``). Yields whether it
    was taken; a run that cannot take it is refused, never waits on another run."""
    import fcntl
    import time

    folder = platform.workdir("rollouts", ws, ro_id)
    fd = os.open(folder / "run.lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
    try:
        got = False
        for _ in range(1 if shared else 20):  # a run waits out a status look (2 s at most), never another run
            try:
                fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
                got = True
                break
            except BlockingIOError:
                if not shared:
                    time.sleep(0.1)
        yield got
    finally:
        os.close(fd)  # closing drops the lock


def _wired(ctx: _Ctx, sid: str) -> dict[str, Any]:
    from rplat.fleet.template import station_dir
    from rplat.improve.promote import run_plan

    runner = ctx.runner or functools.partial(run_plan, station_dir=station_dir(ctx.platform, ctx.ws, sid))
    return {"wiring": ctx.wirings[sid], "allow_fakes": ctx.allow_fakes, "runner": runner}


def _rule(ctx: _Ctx) -> dict[str, Any]:
    return {k: getattr(ctx.rule, k) for k in RULE_KEYS}


def _state(ctx: _Ctx, sid: str, began: Any) -> _Station:
    return _station_state(ctx.meta, ctx.ws, ctx.rollout.id, sid, ctx.name(sid), ctx.ck, began, _rule(ctx),
                          _counts(ctx.platform, ctx.standing))


def _began(meta: Any, ro_id: str, k: int) -> Any:
    from rplat.schema import Event

    return meta.try_get(Event, _eid(ro_id, BEGAN_EVENT, str(k)))


def _begin(ctx: _Ctx, k: int) -> Any:
    """The stage's begin record, written before any of its stations is touched: what each ran then and the
    promotion row a switch by this rollout will be."""
    from rplat.improve.promote import history

    got = _began(ctx.meta, ctx.rollout.id, k)
    if got is not None:
        return got
    plan = {}
    for sid in ctx.rollout.stages[k]:
        h = history(ctx.meta, ctx.ws, sid)
        plan[sid] = {"station": ctx.name(sid), "from_checkpoint_id": h.runnable(ctx.name(sid))[0],
                     "next_seq": len(h.rows)}
    return _event(ctx, _eid(ctx.rollout.id, BEGAN_EVENT, str(k)), BEGAN_EVENT, {
        "stage": k, "station_ids": list(ctx.rollout.stages[k]), "stations": plan, "checkpoint_id": ctx.ck,
        "by": ctx.member_id})


def _claim(ctx: _Ctx, k: int, sid: str, slot: int) -> Any:
    """Claim promotion row ``slot`` of the station for this rollout and this member, only while it is still free.
    The claim, or None when the row was taken first."""
    from rplat.improve.promote import promotion_id
    from rplat.schema import Event, Promotion
    from rplat.store.integrity import StaleVersion

    eid = _eid(ctx.rollout.id, SWITCH_EVENT, sid, str(slot), ctx.member_id)
    got = ctx.meta.try_get(Event, eid)
    if got is not None:
        return got
    pid = promotion_id(ctx.ws, sid, slot)
    ev = Event(id=eid, workspace_id=ctx.ws, type=SWITCH_EVENT, station_id=sid, data={
        "rollout_id": ctx.rollout.id, "stage": k, "station_id": sid, "row_seq": slot, "promotion_id": pid,
        "checkpoint_id": ctx.ck, "by": ctx.member_id})
    try:
        return ctx.meta.put_if_unmoved(ev, {(Event.record_kind(), eid): None, (Promotion.record_kind(), pid): None})
    except StaleVersion:
        return ctx.meta.try_get(Event, eid)


def _hold(ctx: _Ctx, k: int, reasons: list[str], states: list[_Station]) -> list[str]:
    _event(ctx, None, HELD_EVENT, {"stage": k, "reasons": reasons, "by": ctx.member_id,
                                   "stations": [s.to_dict() for s in states]}, severity="warn")
    chain = _end_ids(ctx.meta, ctx.rollout.id)
    if chain and chain[-1].data.get("status") == "done":  # a done record whose status never landed: not done now
        _end(ctx, {"status": "reopened", "stage": k, "by": ctx.member_id, "reasons": list(reasons), "rollback": [],
                   "not_restored": []}, severity="warn")
    _set(ctx, expect_stage=k, expect_status="in_progress", status="halted")
    return reasons


def _regressed_why(s: _Station, ck: str, k: int | None = None) -> str:
    ev = s.regression if s.regression is not None else s.check
    return f"{s.name}" + (f" (stage {k})" if k is not None else "") + f": {ck} regressed (check {ev.id})"


def _check(ctx: _Ctx, sid: str, began: Any) -> tuple[str, list[str]]:
    """The rollout's own regression check of its promotion on the station, under its frozen rule, then read back.
    ``("passed" | "regressed" | "held", reasons)``: a regression recorded before an error still rolls back;
    anything else that is not a pass read back holds."""
    from rplat.improve.promote import CheckRefused, PromotionRefused, check_regression

    s = _state(ctx, sid, began)
    try:
        res = check_regression(ctx.platform, station=s.name, member_id=ctx.member_id, workspace_id=ctx.ws,
                               rule=ctx.rule, **_wired(ctx, sid))
    except (CheckRefused, PromotionRefused) as e:
        failed = [f"{s.name}: the regression check did not run: {r}" for r in e.reasons]
    except Exception as e:  # noqa: BLE001 (an error is no verdict of its own: read back what was recorded)
        failed = [f"{s.name}: the regression check failed: {type(e).__name__}: {' '.join(str(e).split())}"]
    else:
        failed = None
    ctx.standing.clear()  # the verdict is read back afresh
    s = _state(ctx, sid, began)
    if s.state == "regressed" or s.regression is not None:
        return "regressed", [_regressed_why(s, ctx.ck), *(failed if failed is not None else
                                                           [f"{s.name}: {r}" for r in res.reasons])]
    if failed is not None:
        return "held", failed
    if s.state != "passed" or s.runs != ctx.ck:
        return "held", [f"{s.name}: the regression check came back {res.status} and the station reads back "
                        f"{s.state} (runs {s.runs})" + (f", {s.pass_problem}" if s.pass_problem else "")
                        + ", so the stage does not advance" + (f": {'; '.join(res.reasons)}" if res.reasons else "")]
    return "passed", []


def _run_stage(ctx: _Ctx, k: int) -> tuple[str, list[str], list[_Station]]:
    """Promote then check every station of stage ``k``. ``("advanced" | "regressed" | "held", reasons, states)``."""
    from rplat.improve.promote import PointerStale, PromotionRefused, promote

    stage = list(ctx.rollout.stages[k])
    if _began(ctx.meta, ctx.rollout.id, k) is None:  # not begun: check it first
        problems = _held_by_others(ctx.meta, ctx.ws, set(stage), but=ctx.rollout.id)
        for sid in stage:
            problems += _station_problems(ctx.platform, ctx.ws, ctx.template, ctx.stations[sid], ctx.wirings[sid],
                                          ctx.ck, ctx.allow_fakes)
        if problems:
            return "held", [f"stage {k} not begun: {p}" for p in problems], [_state(ctx, sid, None) for sid in stage]
    began = _begin(ctx, k)

    def state(sid: str) -> _Station:
        return _state(ctx, sid, began)

    def moved(s: _Station) -> str:
        return (f"{s.name} moved on since stage {k} began: it runs {s.runs} "
                f"({s.runs_problem or 'its own promotion history says so'}), not {ctx.ck} from this rollout")

    for sid in stage:  # promote: what is left to switch
        s = state(sid)
        if s.state == "regressed" or s.regression is not None:
            return "regressed", [_regressed_why(s, ctx.ck)], [state(x) for x in stage]
        if s.state in ("moved_on", "off"):
            return "held", [moved(s)], [state(x) for x in stage]
        if s.state != "planned":
            continue
        slot = began.data["stations"][sid]["next_seq"]
        if _claim(ctx, k, sid, slot) is None:  # someone else wrote the row first
            return "held", [moved(state(sid))], [state(x) for x in stage]
        try:
            promote(ctx.platform, ctx.ck, station=s.name, member_id=ctx.member_id, workspace_id=ctx.ws,
                    wiring=ctx.wirings[sid], allow_fakes=ctx.allow_fakes,
                    expect_rows=slot)  # exactly the claimed row: never over a switch made since
        except PromotionRefused as e:
            now = state(sid)
            if now.state not in ("promoted", "passed"):
                return "held", [f"{s.name}: not switched to {ctx.ck}: {r}" for r in e.reasons], \
                    [state(x) for x in stage]
            # status reads the claimed row as this rollout's promotion: say so, so the two never disagree
            return "held", [f"{s.name}: this rollout's own promotion was refused ({'; '.join(e.reasons)}), but the row "
                            f"it claimed (row {slot}) holds a promotion of {ctx.ck} by the claiming member, so the "
                            f"station reads back {now.state}, running {now.runs}, as if this rollout had switched it "
                            "(the claim and the row are two records); a person looks first, then resumes (which "
                            "checks it as this rollout's) or aborts"], [state(x) for x in stage]
        except PointerStale as e:  # the row landed; the history is what runs. Hold: a person looks first
            return "held", [f"{s.name}: {e}"], [state(x) for x in stage]
    for sid in stage:  # check: a recorded verdict under the rollout's rule that counts now is reused, never run again
        s = state(sid)
        if s.state == "regressed" or s.regression is not None:
            return "regressed", [_regressed_why(s, ctx.ck)], [state(x) for x in stage]
        if s.state == "passed":
            continue
        if s.state != "promoted":
            return "held", [f"{s.name}: not on {ctx.ck} from this rollout ({s.state}, runs {s.runs})"], \
                [state(x) for x in stage]
        outcome, why = _check(ctx, sid, began)
        if outcome != "passed":
            return outcome, why, [state(x) for x in stage]
    ctx.standing.clear()
    states = [state(x) for x in stage]
    bad = [s for s in states if s.state != "passed" or s.runs != ctx.ck]
    if bad:  # the stage's own result, read back: every station passed and runs the checkpoint, or it holds
        return "held", [f"{s.name}: {s.state}, runs {s.runs}" + (f", {s.pass_problem}" if s.pass_problem else "")
                        for s in bad], states
    return "advanced", [], states


def _settle(ctx: _Ctx, upto: int, whole: bool) -> tuple[str, list[str], list[_Station]]:
    """Every station of every begun stage up to ``upto`` read back, before anything new is touched and before a
    stage counts or the rollout ends. A recorded regression of the checkpoint on any of them, whoever found it,
    begins the rollback (``regressed``). Every station of a stage that ended advanced (each before ``upto``, and
    ``upto`` itself when ``whole``) must be passed and running the checkpoint: one whose pass no longer counts (or
    never did) and that still runs this rollout's promotion is checked again under the rollout's rule; anything
    else holds, each station named. ``("ok" | "regressed" | "held", reasons, states)``."""
    last = upto if whole else upto - 1

    def read() -> list[tuple[int, _Station]]:
        ctx.standing.clear()  # every comparison read afresh
        out = []
        for k in range(upto + 1):
            began = _began(ctx.meta, ctx.rollout.id, k)
            if began is not None:
                out += [(k, _state(ctx, sid, began)) for sid in ctx.rollout.stages[k]]
        return out

    def regressions(found: list[tuple[int, _Station]]) -> list[str]:
        return [_regressed_why(s, ctx.ck, k) for k, s in found if s.state == "regressed" or s.regression is not None]

    found = read()
    if bad := regressions(found):
        return "regressed", bad, [s for _, s in found]
    said: dict[str, list[str]] = {}
    for k, s in found:
        if k <= last and s.state == "promoted" and s.runs == ctx.ck:  # its pass does not count now: check again
            outcome, why = _check(ctx, s.sid, _began(ctx.meta, ctx.rollout.id, k))
            if outcome == "regressed":
                found = read()
                return "regressed", regressions(found) or why, [s for _, s in found]
            said[s.sid] = why
    found = read()
    if bad := regressions(found):
        return "regressed", bad, [s for _, s in found]
    held = []
    for k, s in found:
        if k <= last and (s.state != "passed" or s.runs != ctx.ck):
            held += [f"{s.name} (stage {k}): {s.state}, runs {s.runs or 'nothing: ' + str(s.runs_problem)}, not "
                     f"{ctx.ck} with a passed check from this rollout that counts now"
                     + (f" ({s.pass_problem})" if s.pass_problem else "")] + said.get(s.sid, [])
    return ("held" if held else "ok"), held, [s for _, s in found]


def _restored_by_check(ctx: _Ctx, h: Any, s: _Station) -> bool:
    """The newest row is A11's restore of our promotion: the rollback row right after it, replacing the checkpoint,
    tied by its comparison to a recorded regression verdict on our promotion (``restored_by``), and no
    ``restore_to`` of anyone else (a person's restore is their choice, never A11's)."""
    from rplat.improve.promote import restore_intents, restored_by

    row = h.current
    if row is None or s.seq is None or len(h.rows) != s.seq + 2 or row.action != "rollback" or \
            row.previous_checkpoint_id != ctx.ck:
        return False
    verdict, _ = restored_by(h, row)
    if verdict is None or verdict.data.get("promotion_id") != s.promotion_id:
        return False
    return all((i.data.get("context") or {}).get("rollout_id") == ctx.rollout.id
               for i in restore_intents(ctx.meta, ctx.ws, row))


def _rollback(ctx: _Ctx) -> list[dict[str, Any]]:
    """Bring every station this rollout switched back to what it ran when its stage began, newest stage first,
    read from each station's history. A station that runs it already is left alone; one whose newest row is this
    rollout's promotion, or A11's restore of it, gets ``restore_to`` of that checkpoint over exactly that row (a
    regressed one names the verdict). A station whose newest row is someone else's is named, never touched.
    Returns what happened at each station of a begun stage."""
    from rplat.improve.promote import PointerStale, PromotionRefused, history, restore_to

    done = []
    for k in range(len(ctx.rollout.stages) - 1, -1, -1):
        began = _began(ctx.meta, ctx.rollout.id, k)
        if began is None:
            continue  # never begun: nothing of it was switched
        for sid in reversed(ctx.rollout.stages[k]):
            s = _state(ctx, sid, began)
            back = s.before
            row = {"station": s.name, "station_id": sid, "stage": k, "state_before": s.state, "restore_to": back}
            if s.state in ("planned", "waiting"):
                row["result"] = "never switched"
            elif s.state == "moved_on":
                row["result"] = f"not switched by this rollout, runs {s.runs or 'nothing: ' + str(s.runs_problem)}: " \
                    "not touched"
            elif s.runs is not None and s.runs == back:
                row["result"] = f"runs {back}, what it ran before this rollout"
            else:
                h = history(ctx.meta, ctx.ws, sid)
                cur = h.current
                if back is None:
                    row["result"] = "NOT restored: no checkpoint is recorded as what it ran before this rollout"
                elif not (cur.id == s.promotion_id or _restored_by_check(ctx, h, s)):
                    row["result"] = (f"NOT restored: moved on since this rollout switched it ({cur.action} {cur.id} "
                                     f"of {cur.checkpoint_id} by {cur.approved_by}, runs "
                                     f"{s.runs or 'nothing: ' + str(s.runs_problem)}): a person's choice, not this "
                                     "rollout's to undo")
                else:
                    verdict = s.check if s.state == "regressed" else None
                    why = (f"rollout {ctx.rollout.id} rolled back: {ctx.ck} comes off {s.name}, which ran {back} "
                           f"when stage {k} began")
                    try:
                        rec = restore_to(ctx.platform, back, station=s.name, member_id=ctx.member_id,
                                         workspace_id=ctx.ws, replacing=cur.checkpoint_id, expect_rows=len(h.rows),
                                         reason=why, wiring=ctx.wirings[sid], allow_fakes=ctx.allow_fakes,
                                         comparison_id=verdict.data.get("comparison_id") if verdict else None,
                                         check_event_id=verdict.id if verdict else None,
                                         context={"rollout_id": ctx.rollout.id, "stage": k})
                        row["result"], row["promotion_id"] = f"restored {back}", rec.id
                    except PointerStale as e:
                        row["result"], row["promotion_id"] = f"restored {back} (pointer stale: {e})", e.record.id
                    except PromotionRefused as e:
                        row["result"] = f"NOT restored: {e}"
                    except Exception as e:  # noqa: BLE001 (named, never skipped: read back below)
                        now = _state(ctx, sid, began)
                        row["result"] = f"error while restoring {back}: {type(e).__name__}: " \
                            f"{' '.join(str(e).split())}; runs {now.runs or 'nothing: ' + str(now.runs_problem)}"
            done.append(row)
    return done


def _reconcile_all(ctx: _Ctx) -> list[str]:
    """Every staged station's pointer brought in line with its history (A11's ``reconcile``): a hard kill between a
    restore row and its pointer leaves nothing naming the rolled-back checkpoint."""
    from rplat.improve.promote import PromotionRefused, reconcile

    out = []
    for k, stage in enumerate(ctx.rollout.stages):
        if _began(ctx.meta, ctx.rollout.id, k) is None:
            continue
        for sid in stage:
            try:
                out += [f"{ctx.name(sid)}: {x}" for x in reconcile(ctx.meta, ctx.stations[sid], ctx.ws)]
            except PromotionRefused as e:
                out.append(f"{ctx.name(sid)}: not reconciled: {e}")
    return out


def _not_restored(ctx: _Ctx, rows: Sequence[dict[str, Any]]) -> list[str]:
    """Every station this rollout switched that does not run what it ran before, read back from the histories
    after the rollback, one line each with what the rollback found there."""
    said = {r["station_id"]: r["result"] for r in rows}
    left = []
    for k, stage in enumerate(ctx.rollout.stages):
        began = _began(ctx.meta, ctx.rollout.id, k)
        if began is None:
            continue
        for sid in stage:
            s = _state(ctx, sid, began)
            if s.state not in ("planned", "moved_on") and (s.runs is None or s.runs != s.before):
                left.append(f"{s.name}: runs {s.runs or 'nothing (' + str(s.runs_problem) + ')'}"
                            + (f"; rollback: {said[sid]}" if sid in said else ""))
    return left


def _end_ids(meta: Any, ro_id: str) -> list[Any]:
    """The rollout's ``rollout_ended`` chain, oldest first: the newest one is what it says now."""
    from rplat.schema import Event

    out, n = [], 0
    while (e := meta.try_get(Event, _eid(ro_id, END_EVENT) if n == 0 else _eid(ro_id, END_EVENT, str(n)))) is not None:
        out.append(e)
        n += 1
    return out


def _end(ctx: _Ctx, data: dict[str, Any], severity: str, pin: dict[tuple[str, str], int | None] | None = None) -> Any:
    """Write the next ``rollout_ended`` of the chain, superseding the last one (a run that finishes again after a
    stop, never a second record saying something else under the same id). ``pin``: written only while every record
    named there is still at the version given (the histories a done was decided on, and the rollout); None when
    any moved (nothing written: decide again). A pinned write also reads every pass afresh right before it (never
    ``ctx.standing`` as cached): a station not passed and running the checkpoint with a pass that counts now means
    None too, so the caller's read-back checks it again (C09 ``comparison_standing`` is not pinned by versions)."""
    from rplat.schema import Event
    from rplat.store.integrity import StaleVersion

    chain = _end_ids(ctx.meta, ctx.rollout.id)
    n = len(chain)
    eid = _eid(ctx.rollout.id, END_EVENT) if n == 0 else _eid(ctx.rollout.id, END_EVENT, str(n))
    if pin is not None:
        ctx.standing.clear()  # every pass the done relies on, read afresh now
    states = [_state(ctx, sid, _began(ctx.meta, ctx.rollout.id, k)) for k, g in enumerate(ctx.rollout.stages)
              for sid in g]
    if pin is not None and any(s.state != "passed" or s.runs != ctx.ck for s in states):
        return None
    data = {**data, "supersedes": chain[-1].id if chain else None, "stations": [s.to_dict() for s in states]}
    if pin is None:
        return _event(ctx, eid, END_EVENT, data, severity=severity)
    ev = Event(id=eid, workspace_id=ctx.ws, type=END_EVENT, severity=severity,
               data={"rollout_id": ctx.rollout.id, **data})
    try:
        return ctx.meta.put_if_unmoved(ev, {**pin, (Event.record_kind(), eid): None})
    except StaleVersion:
        return None


def _rollback_reasons(meta: Any, ws: str, ro: Any) -> list[str] | None:
    """Why this rollout is being rolled back, when any record says a rollback (or an abort) has begun; else None."""
    from rplat.schema import Event

    def ours(e: Any) -> bool:
        return e is not None and e.workspace_id == ws and e.data.get("rollout_id") == ro.id

    began = meta.try_get(Event, _eid(ro.id, ROLLBACK_EVENT))
    if ours(began):
        return list(began.data.get("reasons") or [])
    for e in reversed(_end_ids(meta, ro.id)):
        if ours(e) and e.data.get("status") == "rolled_back":
            return list(e.data.get("reasons") or [])
    for k in range(len(ro.stages)):
        e = meta.try_get(Event, _eid(ro.id, ENDED_STAGE_EVENT, str(k)))
        if ours(e) and e.data.get("outcome") == "regressed":
            return list(e.data.get("reasons") or [f"stage {k} regressed"])
    aborts = sorted((e for e in meta.find(Event, type=RUN_EVENT) if ours(e) and e.data.get("abort")),
                    key=lambda e: e.created_at)
    if aborts:
        a = aborts[0].data
        return [f"aborted by {a.get('by')}" + (f": {a['reason']}" if a.get("reason") else "")]
    return None


def _left_unrestored(meta: Any, ws: str, ro: Any) -> list[str]:
    """The stations the newest end record of a rolled-back rollout names as not brought back."""
    chain = [e for e in _end_ids(meta, ro.id) if e.workspace_id == ws]
    if ro.status != "rolled_back" or not chain:
        return []
    return list(chain[-1].data.get("not_restored") or [])


def _end_rolled_back(ctx: _Ctx, reasons: list[str], by: str) -> tuple[list[str], list[str]]:
    """Roll the rollout back and end it ``rolled_back``: the rollback-began record first (before any station is
    touched), every station brought back, every pointer reconciled, the end record, then the status. Run again
    after a stop, or after it ended with stations not brought back, it finishes the same rollback (only stations
    whose newest row is still this rollout's, or A11's restore of it) and supersedes the end record.
    ``(reasons, not restored)``."""
    k = ctx.rollout.current_stage
    began = _event(ctx, _eid(ctx.rollout.id, ROLLBACK_EVENT), ROLLBACK_EVENT,
                   {"stage": k, "reasons": list(reasons), "by": by}, severity="warn")
    first = list(began.data.get("reasons") or [])
    reasons = first + [r for r in reasons if r not in first]
    rows = _rollback(ctx)
    fixed = _reconcile_all(ctx)
    left = _not_restored(ctx, rows)
    _end(ctx, {"status": "rolled_back", "stage": k, "reasons": reasons, "by": by, "rollback": rows,
               "reconciled": fixed, "not_restored": left}, severity="critical" if left else "warn")
    if ctx.rollout.status != "rolled_back":
        _set(ctx, expect_stage=k, expect_status=("in_progress", "halted"), status="rolled_back")
    return reasons, left


def _retry(ctx: _Ctx, member_id: str, **why: Any) -> tuple[list[str], list[str]]:
    """A rolled-back rollout whose end record names stations not brought back: try those again."""
    _event(ctx, None, RUN_EVENT, {"by": member_id, "stage": ctx.rollout.current_stage, "retry": True,
                                  "status_before": ctx.rollout.status, **why})
    back = _rollback_reasons(ctx.meta, ctx.ws, ctx.rollout) or ["rolled back"]
    return _end_rolled_back(ctx, back, member_id)


def advance(platform: Any, rollout_id: str, *, workspace_id: str, member_id: str, allow_fakes: bool = False,
            runner: Any = None) -> RolloutReport:
    """Run (or resume) a rollout until it is done, rolled back or held. A rollout whose rollback (or abort) has
    begun is only rolled back, never advanced; one that ended rolled back with stations not brought back tries
    those again. Before anything new is touched, every station staged so far is read back: a recorded regression
    on any of them rolls the rollout back, a pass that no longer counts is checked again. Refused
    (``RolloutRefused``) when the member may not, the rollout is not in the workspace, or another run holds it.
    ``runner``: a test's seeded trial runner for every regression check."""
    from rplat.schema import Event, Rollout

    check_member(platform.meta, workspace_id, member_id)
    _load(platform, workspace_id, rollout_id)  # a rollout of this workspace, before any lock file is made for it
    with _run_lock(platform, workspace_id, rollout_id) as got:
        if not got:
            raise RolloutRefused(f"rollout {rollout_id} is being run by another process on this host")
        ctx = _context(platform, workspace_id, rollout_id, member_id=member_id, allow_fakes=allow_fakes,
                       runner=runner)
        reasons: list[str] = []
        not_restored: list[str] = []
        if ctx.rollout.status not in UNFINISHED:
            if _left_unrestored(ctx.meta, workspace_id, ctx.rollout):
                reasons, not_restored = _retry(ctx, member_id)
            rep = status(platform, rollout_id, workspace_id=workspace_id, _locked=True)
            rep.reasons = reasons or rep.reasons
            rep.not_restored = not_restored if reasons else rep.not_restored
            return rep
        _event(ctx, None, RUN_EVENT, {"by": member_id, "stage": ctx.rollout.current_stage,
                                      "status_before": ctx.rollout.status})
        back = _rollback_reasons(ctx.meta, workspace_id, ctx.rollout)
        if back is not None:  # a rollback has begun: finish it, never advance
            reasons, not_restored = _end_rolled_back(ctx, back, member_id)
        elif ctx.rollout.status != "in_progress":
            _set(ctx, expect_stage=ctx.rollout.current_stage, expect_status=ctx.rollout.status, status="in_progress")
        tries = 0
        while ctx.rollout.status == "in_progress":
            k = ctx.rollout.current_stage
            ended = ctx.meta.try_get(Event, _eid(rollout_id, ENDED_STAGE_EVENT, str(k)))
            if ended is not None and ended.data["outcome"] == "regressed":
                reasons, not_restored = _end_rolled_back(ctx, list(ended.data.get("reasons") or []), member_id)
                break
            # every station staged so far, read back before anything new is touched and before the stage counts
            outcome, why, states = _settle(ctx, k, whole=ended is not None)
            if outcome == "regressed":
                reasons, not_restored = _end_rolled_back(ctx, why, member_id)
                break
            if outcome == "held":
                reasons = _hold(ctx, k, [f"stage {k}: not every station so far runs {ctx.ck} with a passed check "
                                         f"that counts: {x}" for x in why], states)
                break
            if ended is None:
                outcome, reasons, states = _run_stage(ctx, k)
                if outcome == "held":
                    _hold(ctx, k, reasons, states)
                    break
                _event(ctx, _eid(rollout_id, ENDED_STAGE_EVENT, str(k)), ENDED_STAGE_EVENT, {
                    "stage": k, "outcome": outcome, "reasons": reasons, "by": member_id,
                    "stations": [s.to_dict() for s in states]}, severity="warn" if outcome == "regressed" else "info")
                continue  # read back again, this stage included, before it counts
            reasons = list(ended.data.get("reasons") or [])
            if k + 1 < len(ctx.rollout.stages):
                _set(ctx, expect_stage=k, expect_status="in_progress", current_stage=k + 1)
                continue
            # done only on what was just read back: the end record is pinned to every history it read and the
            # rollout record, so a switch or verdict landing since makes it decide again
            pin = {(Rollout.record_kind(), rollout_id): ctx.version}
            for s in states:
                pin.update(s.versions)
            if _end(ctx, {"status": "done", "stage": k, "by": member_id, "reasons": [], "rollback": [],
                          "not_restored": []}, severity="info", pin=pin) is None:
                tries += 1
                if tries >= _TRIES:
                    reasons = _hold(ctx, k, [f"the stations' histories moved on, or a pass stopped counting, while "
                                             f"done was being recorded, every one of {_TRIES} tries"], states)
                    break
                continue
            _set(ctx, expect_stage=k, expect_status="in_progress", status="done")
        rep = status(platform, rollout_id, workspace_id=workspace_id, _locked=True)
        rep.reasons = reasons or rep.reasons
        rep.not_restored = not_restored or rep.not_restored
        return rep


def abort(platform: Any, rollout_id: str, *, workspace_id: str, member_id: str, allow_fakes: bool = False,
          reason: str = "") -> RolloutReport:
    """End an unfinished rollout by rolling it back: every station it switched is brought back to what it ran
    before, through ``restore_to``, and it is recorded ``rolled_back`` with who aborted it. An abort stopped part
    way is finished by ``abort`` or ``advance`` again; one that ended with stations not brought back tries those
    again. Refused for a rollout that is done, or rolled back with every station brought back."""
    check_member(platform.meta, workspace_id, member_id)
    _load(platform, workspace_id, rollout_id)
    with _run_lock(platform, workspace_id, rollout_id) as got:
        if not got:
            raise RolloutRefused(f"rollout {rollout_id} is being run by another process on this host")
        ctx = _context(platform, workspace_id, rollout_id, member_id=member_id, allow_fakes=allow_fakes)
        if ctx.rollout.status not in UNFINISHED:
            if not _left_unrestored(ctx.meta, workspace_id, ctx.rollout):
                raise RolloutRefused(f"rollout {rollout_id} is {ctx.rollout.status}: nothing to abort")
            reasons, left = _retry(ctx, member_id, abort=True, reason=reason)
        else:
            _event(ctx, None, RUN_EVENT, {"by": member_id, "stage": ctx.rollout.current_stage, "abort": True,
                                          "reason": reason, "status_before": ctx.rollout.status})
            why = [f"aborted by {member_id}" + (f": {reason}" if reason else "")]
            reasons, left = _end_rolled_back(ctx, why, member_id)
        rep = status(platform, rollout_id, workspace_id=workspace_id, _locked=True)
        rep.reasons, rep.not_restored = reasons, left
        return rep


# ---------------------------------------------------------------- status


def status(platform: Any, rollout_id: str, *, workspace_id: str, _locked: bool = False) -> RolloutReport:
    """Where a rollout stands, read from its records and every station's promotion history: each station's state
    (waiting, planned, promoted, passed, regressed, off, moved_on), what it runs, its promotion, check and
    comparison; whether a run holds it now (``running``: None when the caller is that run); whether a rollback has
    begun (``rolling_back``); its events. Reasons and stations not restored come from the newest end record."""
    from rplat.schema import Event

    meta = platform.meta
    ro, _, started = _load(platform, workspace_id, rollout_id)
    names = started.data.get("names") or {}
    rule = _plain(started.data.get("rule") or {})
    counts = _counts(platform, {})
    stages, regressed = [], []
    for k, stage in enumerate(ro.stages):
        began = _began(meta, ro.id, k)
        got = [_station_state(meta, workspace_id, ro.id, sid, names.get(sid, sid), ro.checkpoint_id, began, rule,
                              counts) for sid in stage]
        regressed += [_regressed_why(s, ro.checkpoint_id, k) for s in got
                      if began is not None and (s.state == "regressed" or s.regression is not None)]
        stages.append([s.to_dict() | {"stage": k} for s in got])
    chain = _end_ids(meta, ro.id)
    found = [started, *(meta.try_get(Event, _eid(ro.id, t, str(k))) for k in range(len(ro.stages))
                        for t in (BEGAN_EVENT, ENDED_STAGE_EVENT)), meta.try_get(Event, _eid(ro.id, ROLLBACK_EVENT)),
             *chain]
    found += [e for t in (RUN_EVENT, HELD_EVENT) for e in meta.find(Event, type=t) if e.data.get("rollout_id") == ro.id]
    evs = sorted((e for e in found if e is not None and e.workspace_id == workspace_id), key=lambda e: e.created_at)
    reasons, left = [], []
    back = _rollback_reasons(meta, workspace_id, ro)
    end = next((e for e in reversed(chain) if e.workspace_id == workspace_id), None)
    if end is not None and ro.status not in UNFINISHED:
        reasons, left = list(end.data.get("reasons") or []), list(end.data.get("not_restored") or [])
    elif back is not None:
        reasons = back
    elif ro.status == "halted":
        held = [e for e in evs if e.type == HELD_EVENT]
        reasons = list(held[-1].data.get("reasons") or []) if held else []
    if ro.status in UNFINISHED and back is None and regressed:  # recorded since the last run: the next one rolls back
        reasons = [f"a regression is recorded on a station this rollout reached: {x}; resume or abort rolls the "
                   "rollout back" for x in regressed] + reasons
    running = None
    if not _locked:
        with _run_lock(platform, workspace_id, ro.id, shared=True) as free:
            running = not free
    return RolloutReport(ro.id, ro.checkpoint_id, ro.status, ro.current_stage, stages, reasons, left, running,
                         {k: started.data.get(k) for k in ("started_by", "template_id", "canary", "rule")}
                         | {"at": started.created_at.isoformat(), "canary_name": names.get(started.data.get("canary"))},
                         [{"id": e.id, "type": e.type, "severity": e.severity, "at": e.created_at.isoformat(),
                           **{k: e.data[k] for k in ("stage", "outcome", "status", "by", "reasons") if k in e.data}}
                          for e in evs], rolling_back=back is not None and ro.status in UNFINISHED)


def rollouts(meta: Any, workspace_id: str) -> list[Any]:
    """Every rollout of the workspace, newest first."""
    from rplat.schema import Rollout

    return sorted((r for r in meta.find(Rollout, workspace_id=workspace_id) if r.workspace_id == workspace_id),
                  key=lambda r: r.created_at, reverse=True)
