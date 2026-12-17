"""Rollouts (C02): move a checkpoint across a fleet's stations in stages, canary first, with automatic rollback on
regression.

A rollout changes what stations run, so it adds no new way to do that. Every switch is A11's promotion path
(``rplat.improve.promote``): ``promote`` verifies the checkpoint on the station (A10 start verification) and records a
``Promotion`` row; ``check_regression`` runs a paired comparison of the new checkpoint against the station's recorded
baseline through ``run_sim_session`` and System 0, and restores the baseline itself when it finds a regression. A
rollback of a station that passed is a ``promote`` of the checkpoint it ran before, through the same path.

Data shape (all in the rollout's workspace):

- **The rollout**: the frozen ``Rollout`` record. Checkpoint, stations and stages are fixed when it is made; only
  ``current_stage`` and ``status`` change, each by compare-and-set on the record's version and only from the state
  the writer read. ``status``: ``in_progress`` while it runs or was interrupted, ``halted`` when a stage holds (a
  check that is incomplete, missing or failed, a station that cannot be verified or moved on), ``done`` when every
  stage advanced, ``rolled_back`` when a regression (or an abort) took the checkpoint back off its stations.
- **Events**, every one naming the rollout. ``rollout_started`` (derived id, written before the record): who started
  it, the checkpoint, the stations by stage, the canary, the regression rule (frozen with the rollout), and what each
  station ran then. ``rollout_run``: each run or resume, and who. ``rollout_stage_began`` (derived per stage, written
  before any station of the stage is touched): each station's checkpoint then and the promotion row the switch
  will be at least. ``rollout_stage_ended`` (derived per stage, written before ``current_stage`` moves): ``advanced``
  with each station's promotion, check and comparison (the rates, the drop, the rule), or ``regressed`` with the
  check that found it. ``rollout_held``: why a stage did not advance, each station named. ``rollout_ended``
  (derived): the final status and what every station runs, a station that could not be restored named
  (``critical``).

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
  decisive passed regression check on that promotion. An incomplete check, a refused check, an error, a refused
  promotion or a station that moved on holds the stage (``halted``) with every reason named; it never advances.
- **Rollback.** A regression at a station is restored by its own check (A11). The rollout then takes the checkpoint
  back off every other station it switched, newest stage first, by promoting the checkpoint each ran before the
  stage. A station that cannot be (it moved on, the old checkpoint no longer verifies) is named, never skipped.
- **Interrupted.** Every record a stage depends on is written before the change it describes, so a run stopped at
  any point (Ctrl-C, a crash) is finished by ``advance`` again from the records: a station switched by this rollout
  is found from its promotion history (a ``promote`` row of the checkpoint at or after the row the stage began
  with), a recorded verdict is reused, never run twice, and a stage-ended record is applied, never decided again.
  No station runs a checkpoint its history does not record.
"""
from __future__ import annotations

import contextlib
import functools
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["RolloutRefused", "PERMISSION", "STARTED_EVENT", "RUN_EVENT", "BEGAN_EVENT", "ENDED_STAGE_EVENT",
           "HELD_EVENT", "END_EVENT", "default_stages", "check_member", "start", "advance", "abort", "status",
           "rollouts", "RolloutReport"]

#: the permission that lets a member change what a fleet runs (ADR 0012 has no promote permission yet: Admin's
#: ``station:assign``, deciding what stations are for, is the closest; see the PR's "Needs Chi")
PERMISSION = "station:assign"
STARTED_EVENT = "rollout_started"
RUN_EVENT = "rollout_run"
BEGAN_EVENT = "rollout_stage_began"
ENDED_STAGE_EVENT = "rollout_stage_ended"
HELD_EVENT = "rollout_held"
END_EVENT = "rollout_ended"
UNFINISHED = frozenset({"planned", "in_progress", "halted"})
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


def _ours(h: Any, ck: str, from_seq: int) -> tuple[int, Any] | tuple[None, None]:
    """The promotion this rollout made on the station: the first ``promote`` row of ``ck`` at or after ``from_seq``
    (the row the stage began with)."""
    for i in range(from_seq, len(h.rows)):
        r = h.rows[i]
        if r.action == "promote" and r.checkpoint_id == ck:
            return i, r
    return None, None


@dataclass
class _Station:
    sid: str
    name: str
    state: str  # waiting, planned, promoted, passed, regressed, off, moved_on
    runs: str | None
    runs_problem: str | None = None
    promotion_id: str | None = None
    check: Any = None  # the decisive regression_check event on our promotion
    after: Any = None  # the row after ours, when the station left our promotion
    n_rows: int = 0  # how many promotion rows the history had when this state was read

    def to_dict(self) -> dict[str, Any]:
        c = self.check.data if self.check is not None else {}
        return {"station_id": self.sid, "station": self.name, "state": self.state, "runs": self.runs,
                "runs_problem": self.runs_problem, "promotion_id": self.promotion_id,
                "check_event_id": self.check.id if self.check is not None else None,
                "comparison_id": c.get("comparison_id"), "baseline_id": c.get("baseline_id"),
                "p_baseline": c.get("p_baseline"), "p_candidate": c.get("p_candidate"), "drop": c.get("drop"),
                "max_drop": c.get("max_drop"), "pairs": c.get("pairs"),
                "left_by": None if self.after is None else {"promotion_id": self.after.id, "action":
                                                            self.after.action, "checkpoint_id":
                                                            self.after.checkpoint_id}}


def _station_state(meta: Any, ws: str, sid: str, name: str, ck: str, began: Any) -> _Station:
    from rplat.improve.promote import history

    h = history(meta, ws, sid)
    st = _read_state(h, sid, name, ck, began)
    st.n_rows = len(h.rows)
    return st


def _read_state(h: Any, sid: str, name: str, ck: str, began: Any) -> _Station:
    runs, why = h.runnable(name)
    if began is None:
        return _Station(sid, name, "waiting", runs, why)
    plan = began.data["stations"][sid]
    seq, row = _ours(h, ck, plan["next_seq"])
    if row is None:
        moved = len(h.rows) > plan["next_seq"] or runs != plan["from_checkpoint_id"]
        return _Station(sid, name, "moved_on" if moved else "planned", runs, why)
    decisive = [e for e in h.checks_of(row.id) if e.data.get("regressed") is not None]
    regressed = [e for e in decisive if e.data["regressed"] is True]
    passed = [e for e in decisive if e.data["regressed"] is False]
    after = h.rows[seq + 1] if seq + 1 < len(h.rows) else None
    if regressed or ck in h.regressed_checkpoints():
        ev = regressed[-1] if regressed else h.regressions_of(ck)[-1]
        return _Station(sid, name, "regressed", runs, why, row.id, ev, after)
    if after is not None:
        return _Station(sid, name, "off", runs, why, row.id, passed[-1] if passed else None, after)
    if passed:
        return _Station(sid, name, "passed", runs, why, row.id, passed[-1])
    return _Station(sid, name, "promoted", runs, why, row.id)


# ---------------------------------------------------------------- running it


@dataclass
class RolloutReport:
    rollout_id: str
    checkpoint_id: str
    status: str
    current_stage: int
    stages: list[list[dict[str, Any]]]
    reasons: list[str] = field(default_factory=list)
    not_restored: list[str] = field(default_factory=list)  # station names still on the checkpoint after a rollback
    running: bool | None = None
    started: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _plain({"rollout_id": self.rollout_id, "checkpoint_id": self.checkpoint_id, "status": self.status,
                       "current_stage": self.current_stage, "stages": self.stages, "reasons": list(self.reasons),
                       "not_restored": list(self.not_restored), "running": self.running, "started": self.started,
                       "events": self.events})


@contextlib.contextmanager
def _run_lock(platform: Any, ws: str, ro_id: str, shared: bool = False):
    """The rollout's run lock on this host: exclusive for a run, shared for a look (``status``). Yields whether it
    was taken; a run that cannot take it is refused, never waits on another run."""
    import fcntl
    import time

    folder = platform.workdir("rollouts", ws, ro_id)
    fd = os.open(folder / "run.lock", os.O_RDWR | os.O_CREAT, 0o600)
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


def _begin(ctx: _Ctx, k: int) -> Any:
    """The stage's begin record, written before any of its stations is touched: what each ran then and the first
    promotion row a switch by this rollout can be."""
    from rplat.improve.promote import history

    from rplat.schema import Event

    eid = _eid(ctx.rollout.id, BEGAN_EVENT, str(k))
    got = ctx.meta.try_get(Event, eid)
    if got is not None:
        return got
    plan = {}
    for sid in ctx.rollout.stages[k]:
        h = history(ctx.meta, ctx.ws, sid)
        plan[sid] = {"station": ctx.name(sid), "from_checkpoint_id": h.runnable(ctx.name(sid))[0],
                     "next_seq": len(h.rows)}
    return _event(ctx, eid, BEGAN_EVENT, {"stage": k, "station_ids": list(ctx.rollout.stages[k]), "stations": plan,
                                          "checkpoint_id": ctx.ck, "by": ctx.member_id})


def _hold(ctx: _Ctx, k: int, reasons: list[str], states: list[_Station]) -> list[str]:
    _event(ctx, None, HELD_EVENT, {"stage": k, "reasons": reasons, "by": ctx.member_id,
                                   "stations": [s.to_dict() for s in states]}, severity="warn")
    _set(ctx, expect_stage=k, expect_status="in_progress", status="halted")
    return reasons


def _run_stage(ctx: _Ctx, k: int) -> tuple[str, list[str], list[_Station]]:
    """Promote then check every station of stage ``k``. ``("advanced" | "regressed" | "held", reasons, states)``."""
    from rplat.improve.promote import CheckRefused, PointerStale, PromotionRefused, check_regression, promote

    from rplat.schema import Event

    stage = list(ctx.rollout.stages[k])
    if ctx.meta.try_get(Event, _eid(ctx.rollout.id, BEGAN_EVENT, str(k))) is None:  # not begun: check it first
        problems = _held_by_others(ctx.meta, ctx.ws, set(stage), but=ctx.rollout.id)
        for sid in stage:
            problems += _station_problems(ctx.platform, ctx.ws, ctx.template, ctx.stations[sid], ctx.wirings[sid],
                                          ctx.ck, ctx.allow_fakes)
        if problems:
            return "held", [f"stage {k} not begun: {p}" for p in problems], \
                [_station_state(ctx.meta, ctx.ws, sid, ctx.name(sid), ctx.ck, None) for sid in stage]
    began = _begin(ctx, k)

    def state(sid: str) -> _Station:
        return _station_state(ctx.meta, ctx.ws, sid, ctx.name(sid), ctx.ck, began)

    for sid in stage:  # promote: what is left to switch
        s = state(sid)
        if s.state == "regressed":
            return "regressed", [f"{s.name}: {ctx.ck} regressed (check {s.check.id})"], [state(x) for x in stage]
        if s.state in ("moved_on", "off"):
            return "held", [f"{s.name} moved on since stage {k} began: it runs {s.runs} "
                            f"({s.runs_problem or 'its own promotion history says so'}), not {ctx.ck} from this "
                            "rollout"], [state(x) for x in stage]
        if s.state != "planned":
            continue
        try:
            promote(ctx.platform, ctx.ck, station=s.name, member_id=ctx.member_id, workspace_id=ctx.ws,
                    wiring=ctx.wirings[sid], allow_fakes=ctx.allow_fakes,
                    expect_rows=began.data["stations"][sid]["next_seq"])  # never over a switch made since
        except PromotionRefused as e:
            return "held", [f"{s.name}: not switched to {ctx.ck}: {r}" for r in e.reasons], [state(x) for x in stage]
        except PointerStale as e:  # the row landed; the history is what runs. Hold: a person looks first
            return "held", [f"{s.name}: {e}"], [state(x) for x in stage]
    for sid in stage:  # check: a recorded verdict is reused, never run again
        s = state(sid)
        if s.state in ("passed", "regressed"):
            if s.state == "regressed":
                return "regressed", [f"{s.name}: {ctx.ck} regressed (check {s.check.id})"], [state(x) for x in stage]
            continue
        if s.state != "promoted":
            return "held", [f"{s.name}: not on {ctx.ck} from this rollout ({s.state}, runs {s.runs})"], \
                [state(x) for x in stage]
        try:
            res = check_regression(ctx.platform, station=s.name, member_id=ctx.member_id, workspace_id=ctx.ws,
                                   rule=ctx.rule, **_wired(ctx, sid))
        except (CheckRefused, PromotionRefused) as e:
            failed = [f"{s.name}: the regression check did not run: {r}" for r in e.reasons]
        except Exception as e:  # noqa: BLE001 (an error is no verdict of its own: read back what was recorded)
            failed = [f"{s.name}: the regression check failed: {type(e).__name__}: {' '.join(str(e).split())}"]
        else:
            failed = None
        s = state(sid)
        if failed is not None:  # a regression it recorded before failing still rolls back; anything else holds
            if s.state == "regressed":
                return "regressed", [f"{s.name}: {ctx.ck} regressed (check {s.check.id})", *failed], \
                    [state(x) for x in stage]
            return "held", failed, [state(x) for x in stage]
        if s.state == "regressed":
            return "regressed", [f"{s.name}: {r}" for r in res.reasons], [state(x) for x in stage]
        if s.state != "passed":
            return "held", [f"{s.name}: the regression check is {res.status}, not passed: {r}" for r in res.reasons] or \
                [f"{s.name}: the regression check is {res.status}, not passed"], [state(x) for x in stage]
    states = [state(x) for x in stage]
    bad = [s for s in states if s.state != "passed" or s.runs != ctx.ck]
    if bad:  # the stage's own result, read back: every station passed and runs the checkpoint, or it holds
        return "held", [f"{s.name}: {s.state}, runs {s.runs}" for s in bad], states
    return "advanced", [], states


def _rollback(ctx: _Ctx, upto: int) -> list[dict[str, Any]]:
    """Take ``ctx.ck`` off every station this rollout switched in stages ``0..upto``, newest stage first, read from
    each station's history: a station whose newest row is still this rollout's promotion gets back the checkpoint
    it ran before the stage, through ``promote``, only over that row; one whose regression is recorded but whose
    restore never landed (a run stopped between them) is restored by A11's ``check_regression`` on the stored
    verdict, which runs no trials. Returns what happened at each station of a begun stage."""
    from rplat.improve.promote import CheckRefused, PointerStale, PromotionRefused, check_regression, promote
    from rplat.schema import Event

    def no_trials(*a: Any, **k: Any) -> Any:
        raise RuntimeError("a rollback never runs trials: the verdict it restores on is already recorded")

    done = []
    for k in range(upto, -1, -1):
        began = ctx.meta.try_get(Event, _eid(ctx.rollout.id, BEGAN_EVENT, str(k)))
        if began is None:
            continue  # never begun: nothing of it was switched
        for sid in reversed(ctx.rollout.stages[k]):
            s = _station_state(ctx.meta, ctx.ws, sid, ctx.name(sid), ctx.ck, began)
            back = began.data["stations"][sid]["from_checkpoint_id"]
            row = {"station": s.name, "station_id": sid, "stage": k, "state_before": s.state, "restore_to": back}
            if s.state in ("planned", "waiting"):
                row["result"] = "never switched"
            elif s.state == "moved_on":
                row["result"] = f"moved on outside this rollout, runs {s.runs}"
            elif s.after is not None:  # a row after ours: A11's restore, or a switch made since; not ours to undo
                row["result"] = f"off {ctx.ck}: {s.after.action} {s.after.id} of {s.after.checkpoint_id}, runs " + \
                    (s.runs or f"nothing: {s.runs_problem}")
            elif s.state == "regressed":
                try:
                    res = check_regression(ctx.platform, station=s.name, member_id=ctx.member_id,
                                           workspace_id=ctx.ws, rule=ctx.rule, wiring=ctx.wirings[sid],
                                           allow_fakes=ctx.allow_fakes, runner=no_trials)
                    after = _station_state(ctx.meta, ctx.ws, sid, ctx.name(sid), ctx.ck, began)
                    row["result"] = (f"restored {after.runs} on the recorded verdict {res.event.id}"
                                     if after.after is not None and after.runs not in (None, ctx.ck) else
                                     f"NOT restored on the recorded verdict: {'; '.join(res.reasons)}")
                except (CheckRefused, PromotionRefused) as e:
                    row["result"] = f"NOT restored: {e}"
                except Exception as e:  # noqa: BLE001 (named, never skipped: the station is listed not restored)
                    row["result"] = f"NOT restored: {type(e).__name__}: {' '.join(str(e).split())}"
            else:
                try:
                    rec = promote(ctx.platform, back, station=s.name, member_id=ctx.member_id, workspace_id=ctx.ws,
                                  wiring=ctx.wirings[sid], allow_fakes=ctx.allow_fakes,
                                  expect_rows=s.n_rows)  # only over our promotion, still the newest row
                    row["result"], row["promotion_id"] = f"restored {back}", rec.id
                except PointerStale as e:
                    row["result"], row["promotion_id"] = f"restored {back} (pointer stale: {e})", e.record.id
                except PromotionRefused as e:
                    row["result"] = f"NOT restored: {e}"
            done.append(row)
    return done


def _not_restored(ctx: _Ctx, rows: Sequence[dict[str, Any]]) -> list[str]:
    """Every station this rollout switched that still runs its checkpoint, or runs nothing, read back from the
    histories after the rollback, one line each with what the rollback found there."""
    from rplat.schema import Event

    said = {r["station_id"]: r["result"] for r in rows}
    left = []
    for k, stage in enumerate(ctx.rollout.stages):
        began = ctx.meta.try_get(Event, _eid(ctx.rollout.id, BEGAN_EVENT, str(k)))
        if began is None:
            continue
        for sid in stage:
            s = _station_state(ctx.meta, ctx.ws, sid, ctx.name(sid), ctx.ck, began)
            if s.state not in ("planned", "moved_on") and (s.runs == ctx.ck or s.runs is None):
                left.append(f"{s.name}: runs {s.runs or 'nothing (' + str(s.runs_problem) + ')'}"
                            + (f"; rollback: {said[sid]}" if sid in said else ""))
    return left


def _end_rolled_back(ctx: _Ctx, k: int, reasons: list[str], by: str) -> list[str]:
    rows = _rollback(ctx, k)
    left = _not_restored(ctx, rows)
    _event(ctx, _eid(ctx.rollout.id, END_EVENT), END_EVENT, {
        "status": "rolled_back", "stage": k, "reasons": reasons, "by": by, "rollback": rows, "not_restored": left},
        severity="critical" if left else "warn")
    _set(ctx, expect_stage=k, expect_status=("in_progress", "halted"), status="rolled_back")
    return left


def advance(platform: Any, rollout_id: str, *, workspace_id: str, member_id: str, allow_fakes: bool = False,
            runner: Any = None) -> RolloutReport:
    """Run (or resume) a rollout until it is done, rolled back or held. Refused (``RolloutRefused``) when the member
    may not, the rollout is not in the workspace, or another run holds it. ``runner``: a test's seeded trial runner
    for every regression check."""
    from rplat.schema import Event

    check_member(platform.meta, workspace_id, member_id)
    _load(platform, workspace_id, rollout_id)  # a rollout of this workspace, before any lock file is made for it
    with _run_lock(platform, workspace_id, rollout_id) as got:
        if not got:
            raise RolloutRefused(f"rollout {rollout_id} is being run by another process on this host")
        ctx = _context(platform, workspace_id, rollout_id, member_id=member_id, allow_fakes=allow_fakes,
                       runner=runner)
        if ctx.rollout.status not in UNFINISHED:
            return status(platform, rollout_id, workspace_id=workspace_id, _locked=True)
        _event(ctx, None, RUN_EVENT, {"by": member_id, "stage": ctx.rollout.current_stage,
                                      "status_before": ctx.rollout.status})
        reasons: list[str] = []
        not_restored: list[str] = []
        if ctx.rollout.status != "in_progress":
            _set(ctx, expect_stage=ctx.rollout.current_stage, expect_status=ctx.rollout.status, status="in_progress")
        while ctx.rollout.status == "in_progress":
            k = ctx.rollout.current_stage
            ended = ctx.meta.try_get(Event, _eid(rollout_id, ENDED_STAGE_EVENT, str(k)))
            if ended is None:
                outcome, reasons, states = _run_stage(ctx, k)
                if outcome == "held":
                    _hold(ctx, k, reasons, states)
                    break
                ended = _event(ctx, _eid(rollout_id, ENDED_STAGE_EVENT, str(k)), ENDED_STAGE_EVENT, {
                    "stage": k, "outcome": outcome, "reasons": reasons, "by": member_id,
                    "stations": [s.to_dict() for s in states]}, severity="warn" if outcome == "regressed" else "info")
            reasons = list(ended.data.get("reasons") or [])
            if ended.data["outcome"] == "regressed":
                not_restored = _end_rolled_back(ctx, k, reasons, member_id)
                break
            last = k + 1 == len(ctx.rollout.stages)
            if last:
                _event(ctx, _eid(rollout_id, END_EVENT), END_EVENT, {"status": "done", "stage": k, "by": member_id,
                                                                     "reasons": []})
                _set(ctx, expect_stage=k, expect_status="in_progress", status="done")
            else:
                _set(ctx, expect_stage=k, expect_status="in_progress", current_stage=k + 1)
        rep = status(platform, rollout_id, workspace_id=workspace_id, _locked=True)
        rep.reasons = reasons or rep.reasons
        rep.not_restored = not_restored or rep.not_restored
        return rep


def abort(platform: Any, rollout_id: str, *, workspace_id: str, member_id: str, allow_fakes: bool = False,
          reason: str = "") -> RolloutReport:
    """End an unfinished rollout by rolling it back: the checkpoint comes off every station it switched, through
    ``promote``, and it is recorded ``rolled_back`` with who aborted it."""
    check_member(platform.meta, workspace_id, member_id)
    _load(platform, workspace_id, rollout_id)
    with _run_lock(platform, workspace_id, rollout_id) as got:
        if not got:
            raise RolloutRefused(f"rollout {rollout_id} is being run by another process on this host")
        ctx = _context(platform, workspace_id, rollout_id, member_id=member_id, allow_fakes=allow_fakes)
        if ctx.rollout.status not in UNFINISHED:
            raise RolloutRefused(f"rollout {rollout_id} is {ctx.rollout.status}: nothing to abort")
        _event(ctx, None, RUN_EVENT, {"by": member_id, "stage": ctx.rollout.current_stage, "abort": True,
                                      "status_before": ctx.rollout.status})
        why = [f"aborted by {member_id}" + (f": {reason}" if reason else "")]
        left = _end_rolled_back(ctx, ctx.rollout.current_stage, why, member_id)
        rep = status(platform, rollout_id, workspace_id=workspace_id, _locked=True)
        rep.reasons, rep.not_restored = why, left or rep.not_restored
        return rep


# ---------------------------------------------------------------- status


def status(platform: Any, rollout_id: str, *, workspace_id: str, _locked: bool = False) -> RolloutReport:
    """Where a rollout stands, read from its records and every station's promotion history: each station's state
    (waiting, planned, promoted, passed, regressed, off, moved_on), what it runs, its promotion, check and
    comparison; whether a run holds it now (``running``: None when the caller is that run); its events."""
    from rplat.schema import Event

    meta = platform.meta
    ro, _, started = _load(platform, workspace_id, rollout_id)
    names = started.data.get("names") or {}
    stages = []
    for k, stage in enumerate(ro.stages):
        began = meta.try_get(Event, _eid(ro.id, BEGAN_EVENT, str(k)))
        stages.append([_station_state(meta, workspace_id, sid, names.get(sid, sid), ro.checkpoint_id,
                                      began).to_dict() | {"stage": k} for sid in stage])
    found = [started, *(meta.try_get(Event, _eid(ro.id, t, str(k))) for k in range(len(ro.stages))
                        for t in (BEGAN_EVENT, ENDED_STAGE_EVENT)), meta.try_get(Event, _eid(ro.id, END_EVENT))]
    found += [e for t in (RUN_EVENT, HELD_EVENT) for e in meta.find(Event, type=t) if e.data.get("rollout_id") == ro.id]
    evs = sorted((e for e in found if e is not None and e.workspace_id == workspace_id), key=lambda e: e.created_at)
    reasons, left = [], []
    end = meta.try_get(Event, _eid(ro.id, END_EVENT))
    if end is not None:
        reasons, left = list(end.data.get("reasons") or []), list(end.data.get("not_restored") or [])
    elif ro.status == "halted":
        held = [e for e in evs if e.type == HELD_EVENT]
        reasons = list(held[-1].data.get("reasons") or []) if held else []
    running = None
    if not _locked:
        with _run_lock(platform, workspace_id, ro.id, shared=True) as free:
            running = not free
    return RolloutReport(ro.id, ro.checkpoint_id, ro.status, ro.current_stage, stages, reasons, left, running,
                         {k: started.data.get(k) for k in ("started_by", "template_id", "canary", "rule")}
                         | {"at": started.created_at.isoformat(), "canary_name": names.get(started.data.get("canary"))},
                         [{"id": e.id, "type": e.type, "severity": e.severity, "at": e.created_at.isoformat(),
                           **{k: e.data[k] for k in ("stage", "outcome", "status", "by", "reasons") if k in e.data}}
                          for e in evs])


def rollouts(meta: Any, workspace_id: str) -> list[Any]:
    """Every rollout of the workspace, newest first."""
    from rplat.schema import Rollout

    return sorted((r for r in meta.find(Rollout, workspace_id=workspace_id) if r.workspace_id == workspace_id),
                  key=lambda r: r.created_at, reverse=True)
