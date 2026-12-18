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
  ``previous_checkpoint_id`` is the **recorded baseline**: on a promote, the station's last good checkpoint when it
  landed (what a regression check compares against); on a rollback, the checkpoint it replaced.
- **Checks** are ``regression_check`` events in their own sequence per station, check ``n`` with id
  ``derived_id("ev", workspace, station, "regression_check", n)``, naming the promotion, both checkpoints, the trial
  plan, the comparison, the rule and the verdict (``regressed`` true, false, or null when the check could not finish).
- **One lock for both.** Every append (a promotion, a restore, a check's verdict) is ``put_if_unmoved`` expecting the
  next promotion row and the next check free and every row and check read at version 1. So choosing a baseline or a
  restore target, reading the verdicts it depends on and committing happen atomically: a verdict that lands
  meanwhile makes the writer read again and decide again. A row or check ever changed, or one outside its sequence,
  refuses the history by name.
- **Good.** A promotion with no baseline (the station's first, or one made when no clean checkpoint was left) is a
  starting point and counts as good; so does a promotion whose regression check passed, and a restored checkpoint.
  **Bad**, one definition everywhere: a checkpoint with **any** recorded regression on this station, whatever a
  later verdict says (a pass recorded after one is incomplete). A bad checkpoint is never the runnable default, a
  baseline, a restore target or promoted again; a check of a bad default restores from the recorded regression
  without running trials. The last good checkpoint is the newest good row whose checkpoint is not bad. A promotion
  is never its own baseline: its recorded baseline is the last good checkpoint other than itself (none: a starting
  point).
- **Eligible baseline** (``History.baseline_problem``, the one rule for every verdict, restore and baseline choice):
  the checkpoint of a good promotion before the checked one, with no recorded regression. A verdict of either
  outcome is decisive only if its baseline is eligible when it commits, read with the append (``append_check``, the
  one writer of verdicts). Otherwise it is recorded incomplete (``regressed`` null, ``ineligible_baseline_id``
  naming the baseline, the reason added): no restore or exclusion follows from it, and a later check compares the
  checkpoint against an eligible baseline. A verdict that committed while its baseline was eligible stands.
- **Restore** is its own ``rollback`` row (``comparison_id`` set) plus a ``promotion_restored`` event naming both
  checkpoints, the check and the reason. It follows only from a decisive regression. A check whose regression was
  already restored by another check of the same promotion writes ``restore_already_done`` (info), naming that
  rollback row and check, never ``restore_refused``. A check whose promotion was superseded (the station moved on
  to a newer promotion whose checkpoint has no recorded regression, so the station runs it correctly) writes
  ``restore_superseded`` (info), naming the newer row and what the station runs, never ``restore_refused``. The
  target is the compared baseline if it is still eligible, else the last good checkpoint before the regressed
  promotion, read under the lock. No clean target, a target that cannot be verified, or a station that moved on to
  a row that cannot run either, writes ``restore_refused`` (critical): the station then has no runnable default
  (``station_default`` refuses, so does every session start without an explicit policy) until a person promotes a
  verified checkpoint. The refusal says whether a restore was refused or none is recorded (a run stopped after its
  verdict, or one still restoring), and a restored checkpoint found regressed later is ruled out, never called
  known good. ``restore_to`` is the same kind of row for a caller that knows what the station ran before (a C02
  rollout taking its checkpoint back): only over the exact row it read, never to a checkpoint with a recorded
  regression, logged with the caller's reason. It first writes a ``restore_intent`` event (only while that row is
  still free) naming the row it will write, the caller's reason and context, so a restore killed between its row
  and its log is logged by ``reconcile`` with that reason, and a reader can tell a ``restore_to`` row (a caller's
  choice) from A11's own restore of a regression (``restore_intents``). Intents are a sequence per row; a refused
  ``restore_to`` voids its own (``restore_intent_void``), and every rollback writer voids the row's other intents
  before writing it, while no newer one exists, so only the intent whose ``restore_to`` wrote the row describes it.
- **What runs.** A session started with no explicit policy runs ``start_selection``: the station's promoted
  checkpoint, opened through A10's start verification in ``run_sim_session``, never a fallback.
- **A run stopped part way** (kill -9 between a row and its pointer or log, or between a verdict and its
  restore) is finished from the history by ``reconcile``, which every session start, promote and check runs first:
  a missing ``promotion_restored`` event is written (``recovered`` true, derived id so never twice) and the pointer
  set. Who restored is read from the rollback row (``restored_by``: the regression verdict whose comparison the
  row names), never from the latest verdict; a row that does not single one out is logged with no check and says
  so. A check on a promotion already decided regressed restores it without running the trials again.
- **The station's pointer** ``Station.live_checkpoint_id`` follows the runnable default (``None`` when there is
  none), by compare-and-set on the station's row version, so a late writer never points it back. The history is the
  source; ``station_default`` reads it, and a session start refuses a pointer that disagrees with it.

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
RESTORE_DONE_EVENT = "restore_already_done"
RESTORE_SUPERSEDED_EVENT = "restore_superseded"
RESTORE_INTENT_EVENT = "restore_intent"
RESTORE_INTENT_VOID_EVENT = "restore_intent_void"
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


class _AlreadyRestored(Exception):
    """The checked promotion was already restored, by another check: its rollback row is ``row``."""

    def __init__(self, row: Any):
        self.row = row
        super().__init__(row.id)


class _Superseded(Exception):
    """The checked promotion is no longer the station's newest, and the newer ``row`` runs ``checkpoint_id`` (no
    recorded regression): nothing is left to restore. ``versions`` pins the history this was decided on."""

    def __init__(self, row: Any, checkpoint_id: str, versions: dict[tuple[str, str], int | None]):
        self.row, self.checkpoint_id, self.versions = row, checkpoint_id, versions
        super().__init__(row.id)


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


def check_id(workspace_id: str, station_id: str, seq: int) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, station_id, CHECK_EVENT, str(seq))


def restore_intent_id(workspace_id: str, slot: str, n: int) -> str:
    """The ``n``-th ``restore_intent`` for promotion row ``slot`` (a sequence per row, so a writer can pin the next
    one as unwritten)."""
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, slot, RESTORE_INTENT_EVENT, str(n))


def _void_id(workspace_id: str, intent_id: str) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, intent_id, RESTORE_INTENT_VOID_EVENT)


def _slot_intents(meta: Any, workspace_id: str, slot: str) -> list[str]:
    """The ids of every ``restore_intent`` written for row ``slot``, in sequence."""
    from rplat.schema import Event

    out: list[str] = []
    while meta.try_get(Event, iid := restore_intent_id(workspace_id, slot, len(out))) is not None:
        out.append(iid)
    return out


def _void_intent(meta: Any, *, workspace_id: str, station_id: str, intent_id: str, slot: str, why: str,
                 row_free: bool) -> bool:
    """Mark ``restore_intent`` ``intent_id`` void: it never describes row ``slot``. ``row_free``: only while that
    row is unwritten (a writer about to take the row voids every intent but its own). True when the void is
    stored, False when the row was written first (the intent may be the row's own: left alone)."""
    from rplat.schema import Event, Promotion
    from rplat.store.integrity import StaleVersion

    vid = _void_id(workspace_id, intent_id)
    ev = Event(id=vid, workspace_id=workspace_id, station_id=station_id, type=RESTORE_INTENT_VOID_EVENT,
               data={"intent_id": intent_id, "restore_promotion_id": slot, "reason": why})
    guard: dict[tuple[str, str], int | None] = {(Event.record_kind(), vid): None}
    if row_free:
        guard[(Promotion.record_kind(), slot)] = None
    try:
        meta.put_if_unmoved(ev, guard)
        return True
    except StaleVersion:
        return meta.try_get(Event, vid) is not None


@dataclass
class History:
    station_id: str
    rows: list[Any]  # Promotion records, in sequence
    versions: dict[tuple[str, str], int | None]  # every row and check read, and the next free slot of each
    checks: list[Any] = field(default_factory=list)  # regression_check events, in sequence
    refused: dict[str, str] = field(default_factory=dict)  # promotion id -> its restore_refused event (wording only)

    @property
    def current(self) -> Any:
        return self.rows[-1] if self.rows else None

    def checks_of(self, promotion_id: str) -> list[Any]:
        return [e for e in self.checks if e.data.get("promotion_id") == promotion_id]

    def verdict(self, promotion_id: str) -> bool | None:
        """The verdict on ``promotion_id``: True if any check recorded it regressed (a later pass never clears
        one), else False if a check passed it, else None (never decided: an incomplete check decides nothing)."""
        found = {e.data.get("regressed") for e in self.checks_of(promotion_id)}
        return True if True in found else False if False in found else None

    def regressions_of(self, checkpoint_id: str) -> list[Any]:
        """The checks that recorded ``checkpoint_id`` regressed on this station, in sequence."""
        of_row = {r.id: r.checkpoint_id for r in self.rows}
        return [e for e in self.checks if e.data.get("regressed") is True and checkpoint_id in
                (of_row.get(e.data.get("promotion_id")), e.data.get("checkpoint_id"))]

    def regressed_checkpoints(self) -> set[str]:
        """Every checkpoint with any recorded regression on this station (a later pass never clears one)."""
        of_row = {r.id: r.checkpoint_id for r in self.rows}
        out: set[str] = set()
        for e in self.checks:
            if e.data.get("regressed") is True:
                out |= {c for c in (of_row.get(e.data.get("promotion_id")), e.data.get("checkpoint_id")) if c}
        return out

    def is_good(self, seq: int) -> bool:
        """Row ``seq`` is good: its checkpoint has no recorded regression on this station, and it is a starting
        point, a restore, or a promotion whose check passed."""
        row = self.rows[seq]
        v = self.verdict(row.id)
        if v is True or row.checkpoint_id in self.regressed_checkpoints():
            return False
        starting_point = row.action == "promote" and row.previous_checkpoint_id is None
        return starting_point or row.action == "rollback" or v is False

    def last_good(self, before: int | None = None, exclude: str | None = None) -> str | None:
        """The checkpoint of the newest good row before ``before`` (default: all rows) whose checkpoint has no
        recorded regression and is not ``exclude`` (a promotion is never its own baseline): the only kind of
        baseline or restore target there is."""
        end = len(self.rows) if before is None else before
        bad = self.regressed_checkpoints()
        for seq in range(end - 1, -1, -1):
            ck = self.rows[seq].checkpoint_id
            if self.is_good(seq) and ck not in bad and ck != exclude:
                return self.rows[seq].checkpoint_id
        return None

    def baseline_problem(self, baseline: str | None, promotion_id: str | None) -> str | None:
        """Why ``baseline`` is not an eligible baseline for promotion ``promotion_id`` now, or None if it is: the
        checkpoint of a good promotion before it, with no recorded regression. The one rule for every verdict, its
        restore and every baseline choice."""
        seq = next((i for i, r in enumerate(self.rows) if r.id == promotion_id), None)
        if seq is None:
            return f"promotion {promotion_id} is not in the station's history"
        if not baseline:
            return f"no baseline is named for promotion {promotion_id}"
        if baseline == self.rows[seq].checkpoint_id:
            return f"the baseline {baseline} is the checked checkpoint itself"
        if baseline in self.regressed_checkpoints():
            return f"the baseline {baseline} has a recorded regression"
        if not any(self.rows[i].checkpoint_id == baseline and self.is_good(i) for i in range(seq)):
            return f"the baseline {baseline} is not the checkpoint of a good promotion before {promotion_id}"
        return None

    def runnable(self, station_name: str) -> tuple[str | None, str | None]:
        """``(checkpoint id, None)`` the station runs by default now, or ``(None, why not)``."""
        cur = self.current
        if cur is None:
            return None, f"station {station_name} has no promoted checkpoint"
        if cur.action == "promote" and cur.checkpoint_id in self.regressed_checkpoints():
            check = self.regressions_of(cur.checkpoint_id)[-1].id
            if cur.id in self.refused:
                return None, (f"station {station_name}: its promoted checkpoint {cur.checkpoint_id} regressed and "
                              f"the last good one could not be restored (check {check}, restore refused "
                              f"{self.refused[cur.id]}); promote a verified checkpoint")
            return None, (f"station {station_name}: its promoted checkpoint {cur.checkpoint_id} regressed (check "
                          f"{check}) and no restore of it is recorded (the run that found it may have stopped "
                          "first, or still be restoring): rplat promotion check restores the last good one, or "
                          "promote a verified checkpoint")
        if cur.checkpoint_id in self.regressed_checkpoints():
            return None, (f"station {station_name}: its restored checkpoint {cur.checkpoint_id} has a recorded "
                          "regression; promote a verified checkpoint")
        return cur.checkpoint_id, None


def _sequence(meta: Any, cls: Any, ids: Any, found: dict[str, Any], what: str, station_id: str,
              versions: dict[tuple[str, str], int | None], problems: list[str]) -> list[Any]:
    """Read records ``ids(0), ids(1), ...`` while they exist, each at version 1, and pin the next free slot."""
    out, seq = [], 0
    while (rid := ids(seq)) in found:
        rec, version = meta.get_versioned(cls, rid)
        versions[(cls.record_kind(), rid)] = version
        if version != 1:
            problems.append(f"{what} {seq} ({rid}) was changed after it was written (version {version})")
        out.append(rec)
        seq += 1
    versions[(cls.record_kind(), ids(seq))] = None
    stray = sorted(set(found) - {r.id for r in out})
    if stray:
        problems.append(f"{what}s {stray[:3]} of station {station_id} are not in its {what} sequence")
    return out


def history(meta: Any, workspace_id: str, station_id: str) -> History:
    """The station's promotion history and regression checks, checked: contiguous, never changed, nothing outside
    either sequence."""
    from rplat.schema import Event, Promotion

    missing = [m for m in ("get_versioned", "put_if_unmoved") if not callable(getattr(meta, m, None))]
    if missing:
        raise PromotionRefused(f"meta store {type(meta).__name__} has no {missing}: promotions need one lock")
    versions: dict[tuple[str, str], int | None] = {}
    problems: list[str] = []
    found = {p.id: p for p in meta.find(Promotion, station_id=station_id) if p.workspace_id == workspace_id}
    rows = _sequence(meta, Promotion, lambda n: promotion_id(workspace_id, station_id, n), found, "promotion",
                     station_id, versions, problems)
    found = {e.id: e for e in meta.find(Event, type=CHECK_EVENT, station_id=station_id)
             if e.workspace_id == workspace_id}
    checks = _sequence(meta, Event, lambda n: check_id(workspace_id, station_id, n), found, "regression check",
                       station_id, versions, problems)
    if problems:
        raise PromotionRefused(problems)
    refused = {e.data.get("promotion_id"): e.id for e in sorted(
        meta.find(Event, type=RESTORE_REFUSED_EVENT, station_id=station_id), key=lambda e: e.created_at)
        if e.workspace_id == workspace_id}  # read for wording only, never for a decision
    return History(station_id, rows, versions, checks, refused)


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
    """Set ``Station.live_checkpoint_id`` to the runnable default (``None`` when there is none), by
    compare-and-set: a writer that read an older history loses to one that read a newer one. False if the station
    row moved on every try."""
    from rplat.schema import Station
    from rplat.store.integrity import StaleVersion

    for _ in range(_TRIES):
        st, v = meta.get_versioned(Station, station_id)
        want, _ = history(meta, workspace_id, station_id).runnable(st.name)
        if st.live_checkpoint_id == want:
            return True
        try:
            meta.put_expecting(st.model_copy(update={"live_checkpoint_id": want}), v)
            return True
        except StaleVersion:
            continue
    return False


def _commit(platform: Any, *, station: Any, workspace_id: str, action: str, member_id: str,
            comparison_id: str | None, wiring: Any, allow_fakes: bool, decide: Any, intent: Any = None) -> Any:
    """The one path that changes what a station runs, for promote and restore alike. Read the history, let
    ``decide(history)`` refuse or give ``(checkpoint, recorded baseline)``, verify that checkpoint for the station,
    then append the row only if neither the promotions nor the regression checks moved since the read. A writer
    that lost reads again and decides again, so the choice always rests on the verdicts as they are at the commit.
    The row and the station pointer are written in one ``held`` block: a stop signal's interrupt lands after both,
    so no Ctrl-C leaves the history and the pointer disagreeing (a hard kill between them is what ``reconcile``
    repairs at the next start). A ``rollback`` row first voids every ``restore_intent`` for its slot but
    ``intent`` (a ``restore_to``'s own; None for A11) and is written only while no newer intent exists and its own
    is not void, so an unvoided intent for a rollback row is always the one whose ``restore_to`` wrote it."""
    from rplat import stop_signals
    from rplat.improve.checkpoint import CheckpointRefused
    from rplat.schema import Event, Promotion
    from rplat.store.integrity import StaleVersion

    meta = platform.meta
    verified: set[str] = set()
    for _ in range(_TRIES):
        h = history(meta, workspace_id, station.id)
        checkpoint_id, previous = decide(h)
        if checkpoint_id not in verified:
            try:
                verify_for_station(platform, checkpoint_id, station=station, wiring=wiring,
                                   workspace_id=workspace_id, allow_fakes=allow_fakes)
            except CheckpointRefused as e:
                raise PromotionRefused([f"checkpoint {checkpoint_id} does not pass its start verification on "
                                        f"station {station.name}: {r}" for r in e.reasons]) from None
            verified.add(checkpoint_id)
        rec = Promotion(id=promotion_id(workspace_id, station.id, len(h.rows)), workspace_id=workspace_id,
                        station_id=station.id, checkpoint_id=checkpoint_id, previous_checkpoint_id=previous,
                        comparison_id=comparison_id, approved_by=member_id, action=action)
        guard = dict(h.versions)
        if action == "rollback":
            ids = _slot_intents(meta, workspace_id, rec.id)
            if intent is not None and meta.try_get(Event, _void_id(workspace_id, intent.id)) is not None:
                raise PromotionRefused(f"station {station.name}: restore intent {intent.id} for row {rec.id} was "
                                       "voided by another writer taking that row: nothing restored")
            if not all(_void_intent(meta, workspace_id=workspace_id, station_id=station.id, intent_id=i,
                                    slot=rec.id, row_free=True, why=f"another {action} is writing row {rec.id}")
                       for i in ids if intent is None or i != intent.id):
                continue  # the row was written first: read again
            guard[(Event.record_kind(), restore_intent_id(workspace_id, rec.id, len(ids)))] = None
            if intent is not None:
                guard[(Event.record_kind(), _void_id(workspace_id, intent.id))] = None
        with stop_signals.held():  # the row and the pointer land together: an interrupt comes after both
            try:
                meta.put_if_unmoved(rec, guard)
            except StaleVersion:
                continue
            pointed = _point_station(meta, station.id, workspace_id)
        if not pointed:
            raise PointerStale(rec, f"{rec.action} {rec.id} of {checkpoint_id} on station {station.name} is recorded "
                                    "(the history is what station_default reads), but the station row moved on "
                                    f"every one of {_TRIES} tries and its live_checkpoint_id was not updated")
        return rec
    raise PromotionRefused(f"station {station.name}: the promotion history moved on every one of {_TRIES} tries")


def promote(platform: Any, checkpoint_id: str, *, station: str = "sim6", member_id: str, workspace_id: str,
            comparison_id: str | None = None, wiring: Any = None, allow_fakes: bool = False,
            expect_rows: int | None = None) -> Any:
    """Make ``checkpoint_id`` the station's default, recorded as a ``promote`` row. Refused (``PromotionRefused``,
    nothing recorded) unless it passes A10's start verification here, is in this workspace, and is not already the
    station's default. ``expect_rows``: refused unless the station's promotion history still has exactly that many
    rows at the commit, so a caller that decided on what it read never stacks on a switch made since (C02). A ``comparison_id`` must be about this checkpoint, must not be a result set beside a round's
    (C04 ``beside_mark``: it never backs a promotion), must stand now (``comparison_standing``: it recomputes, and
    every judge that scored it counts), and its baseline must be the checkpoint this promotion replaces (what the
    station runs now), checked at the write."""
    from rplat.improve.round import beside_mark
    from rplat.schema import Comparison, is_id
    from rplat.station.discovery import SimWiring

    bad = []
    c = None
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
        elif (mark := beside_mark(platform.meta, c)) is not None:
            bad.append(f"comparison {comparison_id} is the simpler rung set beside round {mark.data.get('round_id')}'s "
                       "result: it never decides or backs a promotion")
        else:  # a promotion that names a comparison rests on it: only on one that stands now (C09)
            from rplat.data.index import Index
            from rplat.eval.compare import comparison_standing

            got = comparison_standing(platform.meta, Index(Path(platform.home) / "index"), c)
            if not got["counts"]:
                bad.append(f"comparison {comparison_id} does not count now: {got['reason']}")
    if bad:
        raise PromotionRefused(bad)
    wiring = wiring or SimWiring(station=station)
    st = _station(platform.meta, wiring.station, workspace_id)
    reconcile(platform.meta, st, workspace_id)  # log a restore a stopped run left unlogged before stacking on it

    def decide(h: History) -> tuple[str, str | None]:
        if expect_rows is not None and len(h.rows) != expect_rows:
            raise PromotionRefused(f"station {st.name}'s promotion history moved on: {len(h.rows)} rows, not the "
                                   f"{expect_rows} this promotion was decided on (newest: {h.rows[-1].action} of "
                                   f"{h.rows[-1].checkpoint_id})" if h.rows else
                                   f"station {st.name}'s promotion history is not the {expect_rows} rows this "
                                   "promotion was decided on")
        found = h.regressions_of(checkpoint_id)  # first: a regressed current default is not "already the default"
        if found:
            raise PromotionRefused(f"checkpoint {checkpoint_id} has a recorded regression on station {st.name} "
                                   f"(check {found[-1].id}): it is never the default again")
        if h.current is not None and h.current.checkpoint_id == checkpoint_id:
            raise PromotionRefused(f"checkpoint {checkpoint_id} is already station {st.name}'s default")
        if c is not None:  # the comparison speaks only for replacing its own baseline
            replaced, why = h.runnable(st.name)
            if replaced is None:
                raise PromotionRefused(f"comparison {c.id} is against {c.baseline_id}, but {why}: it does not speak "
                                       "for this promotion")
            if c.baseline_id != replaced:
                raise PromotionRefused(f"comparison {c.id} is against {c.baseline_id}, but station {st.name} runs "
                                       f"{replaced}: the comparison does not speak for replacing it")
        return checkpoint_id, h.last_good(exclude=checkpoint_id)

    return _commit(platform, station=st, workspace_id=workspace_id, action="promote", member_id=member_id,
                   comparison_id=comparison_id, wiring=wiring, allow_fakes=allow_fakes, decide=decide)


def restore_to(platform: Any, checkpoint_id: str, *, station: str, member_id: str, workspace_id: str,
               replacing: str, expect_rows: int, reason: str, wiring: Any = None, allow_fakes: bool = False,
               comparison_id: str | None = None, check_event_id: str | None = None,
               context: dict[str, Any] | None = None) -> Any:
    """Take ``replacing`` off the station and bring back ``checkpoint_id``, recorded as a ``rollback`` row (a restore:
    the replaced checkpoint is its ``previous_checkpoint_id``, the restored one counts as good) plus its
    ``promotion_restored`` event naming ``reason``. For a caller that decided what the station ran before it (C02:
    a rollout taking its checkpoint back). Refused (``PromotionRefused``, nothing but the intent and its void
    recorded) unless the
    history still has exactly ``expect_rows`` rows, its newest row runs ``replacing``, and ``checkpoint_id`` has no
    recorded regression on the station and passes its start verification. ``comparison_id`` and
    ``check_event_id``: the regression verdict the restore follows from, when there is one (``restored_by`` then
    names it). ``context``: what the caller is (C02: its rollout id), kept with the intent and the log. The
    ``restore_intent`` event is written first, only while row ``expect_rows`` is still free, so a restore killed
    between its row and its log keeps its reason (``reconcile`` reads it)."""
    from rplat.schema import Event, Promotion, is_id
    from rplat.station.discovery import SimWiring
    from rplat.store.integrity import StaleVersion

    bad = [f"{x!r} is not a checkpoint id (ck_...)" for x in (checkpoint_id, replacing) if not is_id(x, "ck")]
    if not is_id(member_id, "mem"):
        bad.append(f"member {member_id!r} is not a member id (mem_...)")
    if isinstance(expect_rows, bool) or not isinstance(expect_rows, int) or expect_rows < 1:
        bad.append(f"expect_rows must be a whole number >= 1, got {expect_rows!r}")
    if bad:
        raise PromotionRefused(bad)
    wiring = wiring or SimWiring(station=station)
    st = _station(platform.meta, wiring.station, workspace_id)
    reconcile(platform.meta, st, workspace_id)
    slot = promotion_id(workspace_id, st.id, expect_rows)
    for _ in range(_TRIES):
        intent = Event(id=restore_intent_id(workspace_id, slot, len(_slot_intents(platform.meta, workspace_id, slot))),
                       workspace_id=workspace_id, station_id=st.id, type=RESTORE_INTENT_EVENT, data={
            "restore_promotion_id": slot, "checkpoint_id": checkpoint_id, "replacing": replacing, "by": member_id,
            "reason": reason, "comparison_id": comparison_id, "check_event_id": check_event_id,
            "context": dict(context or {})})
        try:
            platform.meta.put_if_unmoved(intent, {(Event.record_kind(), intent.id): None,
                                                  (Promotion.record_kind(), slot): None})
            break
        except StaleVersion:
            if platform.meta.try_get(Promotion, slot) is not None:
                raise PromotionRefused(f"station {st.name}'s promotion history moved on: row {expect_rows} ({slot}), "
                                       "which this restore was decided on, is taken") from None
    else:
        raise PromotionRefused(f"station {st.name}: another restore intent for row {expect_rows} ({slot}) was "
                               f"written first on every one of {_TRIES} tries")

    def decide(h: History) -> tuple[str, str]:
        if len(h.rows) != expect_rows or h.current is None:
            raise PromotionRefused(f"station {st.name}'s promotion history moved on: {len(h.rows)} rows, not the "
                                   f"{expect_rows} this restore was decided on" + (
                                       f" (newest: {h.current.action} of {h.current.checkpoint_id})"
                                       if h.current is not None else ""))
        if h.current.checkpoint_id != replacing:
            raise PromotionRefused(f"station {st.name}'s newest row is {h.current.action} {h.current.id} of "
                                   f"{h.current.checkpoint_id}, not {replacing}: nothing of it to take back")
        if checkpoint_id == replacing:
            raise PromotionRefused(f"checkpoint {checkpoint_id} is what station {st.name} runs already")
        found = h.regressions_of(checkpoint_id)
        if found:
            raise PromotionRefused(f"checkpoint {checkpoint_id} has a recorded regression on station {st.name} "
                                   f"(check {found[-1].id}): it is never restored")
        return checkpoint_id, replacing

    try:
        rec = _commit(platform, station=st, workspace_id=workspace_id, action="rollback", member_id=member_id,
                      comparison_id=comparison_id, wiring=wiring, allow_fakes=allow_fakes, decide=decide,
                      intent=intent)
    except PointerStale as e:
        rec, stale = e.record, e
    except PromotionRefused as e:  # no row of ours: the intent never describes the row someone else writes there
        _void_intent(platform.meta, workspace_id=workspace_id, station_id=st.id, intent_id=intent.id, slot=slot,
                     row_free=False, why=f"restore_to refused: {e}")
        raise
    else:
        stale = None
    _log_restore(platform.meta, workspace_id=workspace_id, station_id=st.id, data={
        "from_checkpoint_id": replacing, "to_checkpoint_id": rec.checkpoint_id, "baseline_id": None,
        "regressed_promotion_id": None, "restore_promotion_id": rec.id, "check_event_id": check_event_id,
        "comparison_id": comparison_id, "reason": reason, "recovered": False, "intent_id": intent.id,
        "context": dict(context or {})})
    if stale is not None:
        raise stale
    return rec


def restore_intents(meta: Any, workspace_id: str, row: Any) -> list[Any]:
    """The ``restore_intent`` events that describe rollback ``row`` exactly (its slot, both checkpoints, who and
    the comparison), oldest first: non-empty means the row is a ``restore_to`` (a caller's choice), never A11's
    own restore of a regression. A void intent (its restore was refused, or another writer took the row) never
    describes it: every rollback writer voids the slot's other intents before its row, so at most one is left."""
    from rplat.schema import Event

    if row is None or row.action != "rollback":
        return []
    found = [meta.try_get(Event, i) for i in _slot_intents(meta, workspace_id, row.id)
             if meta.try_get(Event, _void_id(workspace_id, i)) is None]
    return [e for e in found if e is not None and e.workspace_id == workspace_id and e.station_id == row.station_id
            and e.type == RESTORE_INTENT_EVENT and e.data.get("restore_promotion_id") == row.id
            and e.data.get("checkpoint_id") == row.checkpoint_id
            and e.data.get("replacing") == row.previous_checkpoint_id and e.data.get("by") == row.approved_by
            and e.data.get("comparison_id") == row.comparison_id]


def station_default(meta: Any, workspace_id: str, station_id: str) -> str:
    """The checkpoint the station runs by default: its newest promotion row. Refused when nothing was promoted,
    when the newest row's regression check found it regressed and no restore landed (the restore was refused), or
    when the newest row is a restore of a checkpoint found regressed since."""
    ck, why = history(meta, workspace_id, station_id).runnable(station_id)
    if ck is None:
        raise PromotionRefused(why or f"station {station_id} has no runnable default")
    return ck


def start_selection(meta: Any, workspace_id: str, station_name: str) -> tuple[str, str]:
    """What a session started with no explicit policy runs: ``(checkpoint id, promotion id)`` of the station's
    promoted default. ``PromotionRefused`` by name when the station has none, its history cannot be read, the
    newest promotion cannot run (regressed, restore refused), or ``Station.live_checkpoint_id`` disagrees with the
    history and cannot be brought in line. Never a fallback to the scripted policy or another checkpoint. The
    caller opens the checkpoint through A10's start verification."""
    from rplat.schema import Station

    found = [s for s in meta.find(Station, name=station_name) if s.workspace_id == workspace_id]
    if len(found) > 1:
        raise PromotionRefused(f"station name {station_name!r} is ambiguous in workspace {workspace_id}")
    if not found:
        raise PromotionRefused(f"station {station_name} has no promoted checkpoint (it was never enrolled here)")
    st = found[0]
    reconcile(meta, st, workspace_id)  # a run killed between its row and its pointer or log: finish that first
    h = history(meta, workspace_id, st.id)
    ck, why = h.runnable(st.name)
    if ck is None:
        raise PromotionRefused(why or f"station {st.name} has no runnable default")
    now = meta.get(Station, st.id).live_checkpoint_id
    if now != ck:
        raise PromotionRefused(f"station {st.name}: its pointer names {now} but its promotion history names {ck}, "
                               "and the pointer could not be brought in line; not starting on either")
    return ck, h.current.id


def restore_event_id(workspace_id: str, rollback_id: str) -> str:
    """The one ``promotion_restored`` event of a rollback row: derived, so a run that logs it and a later repair
    write the same record, never two."""
    from rplat.schema import derived_id

    return derived_id("ev", workspace_id, rollback_id, RESTORE_EVENT)


def _log_restore(meta: Any, *, workspace_id: str, station_id: str, data: dict[str, Any]) -> Any:
    """Write the rollback row's ``promotion_restored`` event if it is not there yet; the stored one either way."""
    from rplat.schema import Event
    from rplat.store.integrity import StaleVersion

    eid = restore_event_id(workspace_id, data["restore_promotion_id"])
    ev = Event(id=eid, workspace_id=workspace_id, station_id=station_id, type=RESTORE_EVENT, severity="warn",
               data=data)
    try:
        return meta.put_if_unmoved(ev, {(Event.record_kind(), eid): None})
    except StaleVersion:
        return meta.get(Event, eid)


def restored_by(h: History, row: Any) -> tuple[Any, str | None]:
    """The check whose restore committed rollback ``row``, read from the row itself: the one regression verdict on
    the checkpoint it replaced whose comparison is the row's ``comparison_id`` (written in the row's own atomic
    append). ``(None, why)`` when the row does not single one out; never the latest verdict by default."""
    found = [e for e in h.regressions_of(row.previous_checkpoint_id)
             if e.data.get("comparison_id") == row.comparison_id] if row.previous_checkpoint_id else []
    if len(found) == 1:
        return found[0], None
    return None, (f"the check that restored {row.id} is not recorded: its row names comparison {row.comparison_id}, "
                  f"which {len(found)} regression verdicts on {row.previous_checkpoint_id} share")


def _plain_dict(v: Any) -> dict[str, Any]:
    """Stored event data (a frozen mapping) as a plain dict."""
    from collections.abc import Mapping

    return {str(k): x for k, x in v.items()} if isinstance(v, Mapping) else {}


def reconcile(meta: Any, station: Any, workspace_id: str) -> list[str]:
    """Finish what a run killed part way left behind, from the history (the source): a newest rollback row with
    no ``promotion_restored`` event gets it (``recovered`` true), and ``Station.live_checkpoint_id`` is set to the
    runnable default (``None`` when there is none). Idempotent. Returns what it did, for the caller to say."""
    from rplat.schema import Event

    done = []
    h = history(meta, workspace_id, station.id)
    cur = h.current
    if cur is not None and cur.action == "rollback" and \
            meta.try_get(Event, restore_event_id(workspace_id, cur.id)) is None:
        intents = restore_intents(meta, workspace_id, cur)
        if intents:  # a restore_to killed before its log: its caller's reason and context, as it meant them
            said = {(e.data.get("reason"), e.data.get("check_event_id"), str(e.data.get("context"))) for e in intents}
            i = intents[-1].data
            _log_restore(meta, workspace_id=workspace_id, station_id=station.id, data={
                "from_checkpoint_id": cur.previous_checkpoint_id, "to_checkpoint_id": cur.checkpoint_id,
                "baseline_id": None, "regressed_promotion_id": None, "restore_promotion_id": cur.id,
                "check_event_id": i.get("check_event_id"), "comparison_id": cur.comparison_id,
                "reason": i.get("reason") if len(said) == 1 else (
                    f"{len(said)} restore intents with different reasons describe {cur.id}: "
                    + " | ".join(sorted(str(x[0]) for x in said))),
                "recovered": True, "intent_id": intents[-1].id, "context": _plain_dict(i.get("context"))})
        else:
            regressed = h.rows[-2] if len(h.rows) > 1 else None
            check, unknown = restored_by(h, cur)
            _log_restore(meta, workspace_id=workspace_id, station_id=station.id, data={
                "from_checkpoint_id": cur.previous_checkpoint_id, "to_checkpoint_id": cur.checkpoint_id,
                "baseline_id": check.data.get("baseline_id") if check else None,
                "regressed_promotion_id": regressed.id if regressed else None, "restore_promotion_id": cur.id,
                "check_event_id": check.id if check else None, "comparison_id": cur.comparison_id,
                "reason": "; ".join(check.data.get("reasons") or []) if check else unknown,
                "recovered": True})
        done.append(f"logged restore {cur.id} of {cur.checkpoint_id}, which a stopped run left unlogged")
    want, _ = h.runnable(station.name)
    if meta.get(type(station), station.id).live_checkpoint_id != want:
        if _point_station(meta, station.id, workspace_id):
            done.append(f"station {station.name}'s pointer set to {want}, as its promotion history says")
    return done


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
    restored_by: Any = None  # the rollback Promotion another check wrote for the same regression
    superseded_by: Any = None  # the newer Promotion the station moved on to, which runs: nothing to restore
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
                "restored_checkpoint_id": self.restored.checkpoint_id if self.restored else None,
                "already_restored_promotion_id": self.restored_by.id if self.restored_by else None,
                "superseded_by_promotion_id": self.superseded_by.id if self.superseded_by else None,
                "restore_event_id": self.restore_event.id if self.restore_event else None,
                "reasons": list(self.reasons)}


def _start_pose(snapshot: Any, role: str) -> list[float]:
    from rplat.station.limits import start_pose_of

    pose, _ = start_pose_of(snapshot.safety_profile)
    return [x for r, x in zip(snapshot.safety_profile["joint_order"], pose) if r.startswith(f"{role}/")]


def run_plan(platform: Any, plan: Any, *, wiring: Any, workspace_id: str, allow_fakes: bool,
             episode_s: float, station_dir: Any = None) -> list[Any]:
    """Run every trial of ``plan`` in its order on the simulated station, one episode per session, through
    ``run_sim_session`` (health check, start checks, System 0), and store a ``Trial`` per run. A trial whose episode
    did not start from the plan's initial condition, or ended with no outcome, is stored unjudged. ``station_dir``:
    the station's folder, as ``run_sim_session`` takes it (a fleet station's, C02)."""
    from rplat.schema import Episode, Trial
    from rplat.station.loop import run_sim_session

    out = []
    for spec in sorted(plan.trials, key=lambda s: s.index):
        r = run_sim_session(platform, wiring, episodes=1, workspace_id=workspace_id, checkpoint_id=spec.checkpoint_id,
                            seed=spec.initial_condition.seed, episode_s=episode_s, sim_time=True, threaded=False,
                            allow_fakes=allow_fakes, station_dir=station_dir)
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


def _undecided(h: History, data: dict[str, Any]) -> dict[str, Any]:
    """``data`` as it may be recorded on history ``h``: a verdict (either outcome) is decisive only if its baseline
    is still eligible; otherwise it is incomplete, naming the baseline, and nothing follows from it."""
    d = dict(data)
    if d.get("regressed") is None:
        return d
    why = h.baseline_problem(d.get("baseline_id"), d.get("promotion_id"))
    row = next((r for r in h.rows if r.id == d.get("promotion_id")), None)
    earlier = h.regressions_of(row.checkpoint_id) if row is not None else []
    if why is None and d["regressed"] is False and earlier:
        d.update(regressed=None, reasons=[*(d.get("reasons") or []), (
            f"checkpoint {row.checkpoint_id} already has a recorded regression on this station (check "
            f"{earlier[-1].id}): a later pass never clears one, so this pass decides nothing")])
        return d
    if why is not None:
        found = "regressed" if d["regressed"] else "passed"
        d.update(regressed=None, ineligible_baseline_id=d.get("baseline_id"), reasons=[
            *(d.get("reasons") or []), f"{why} when this verdict was recorded: a verdict against it ({found}) "
                                       "decides nothing; check again against an eligible baseline"])
    return d


def append_check(meta: Any, *, workspace_id: str, station_id: str, data: dict[str, Any]) -> Any:
    """Append a ``regression_check`` event as the station's next check, under the same lock as the promotions. The
    one writer of verdicts: the baseline's eligibility is read with the append (``put_if_unmoved`` pins every check
    and row read), so a verdict whose baseline went bad before it committed is recorded as incomplete, and one that
    lost the race reads again and is judged again."""
    from rplat.schema import Event
    from rplat.store.integrity import StaleVersion

    for _ in range(_TRIES):
        h = history(meta, workspace_id, station_id)
        d = _undecided(h, data)
        regressed = d.get("regressed")
        ev = Event(id=check_id(workspace_id, station_id, len(h.checks)), workspace_id=workspace_id,
                   station_id=station_id, type=CHECK_EVENT,
                   severity="warn" if regressed or regressed is None else "info", data=d)
        try:
            meta.put_if_unmoved(ev, h.versions)
        except StaleVersion:
            continue
        return ev
    raise PromotionRefused(f"station {station_id}: the promotion history moved on every one of {_TRIES} tries; "
                           "the check's verdict is not recorded")


def _record_check(meta: Any, *, workspace_id: str, station: Any, cur: Any, baseline: str, rule: RegressionRule,
                  regressed: bool | None, reasons: list[str], comparison: Any = None, plan_id: str | None = None,
                  drop: float | None = None, member_id: str, recorded_baseline: str | None = None) -> Any:
    c = comparison
    return append_check(meta, workspace_id=workspace_id, station_id=station.id, data={
        "promotion_id": cur.id, "checkpoint_id": cur.checkpoint_id, "baseline_id": baseline,
        "recorded_baseline_id": recorded_baseline if recorded_baseline is not None else baseline,
        "metric": rule.metric, "max_drop": rule.max_drop, "pairs": rule.pairs, "seed": rule.seed,
        "episode_s": rule.episode_s, "plan_id": plan_id, "comparison_id": c.id if c else None,
        "p_baseline": c.p_baseline if c else None, "p_candidate": c.p_candidate if c else None,
        "drop": drop, "regressed": regressed, "reasons": list(reasons), "checked_by": member_id})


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
    from rplat.schema import Checkpoint, Comparison, InitialCondition, Task, is_id
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimWiring

    if not is_id(member_id, "mem"):
        raise CheckRefused(f"member {member_id!r} is not a member id (mem_...)")
    if rule.problems or rule.metric is None or rule.max_drop is None:
        raise CheckRefused(list(rule.problems) or ["the regression rule states no metric or max_drop"])
    wiring = wiring or SimWiring(station=station)
    meta = platform.meta
    st = _station(meta, wiring.station, workspace_id)
    repaired = reconcile(meta, st, workspace_id)
    h = history(meta, workspace_id, st.id)
    cur = h.current
    if cur is None:
        raise CheckRefused(f"nothing is promoted on station {st.name}")
    if cur.action == "rollback" and cur.checkpoint_id in h.regressed_checkpoints():
        raise CheckRefused([f"station {st.name}'s restored checkpoint {cur.checkpoint_id} has a recorded regression "
                            f"since (check {h.regressions_of(cur.checkpoint_id)[-1].id}): it is ruled out and starts "
                            "are refused; promote a verified checkpoint", *repaired])
    if cur.action == "rollback":
        raise CheckRefused([f"station {st.name} runs restored checkpoint {cur.checkpoint_id}, its known good "
                            "baseline: nothing to check", *repaired])
    if cur.checkpoint_id in h.regressed_checkpoints():  # regressed, not restored (a run stopped after it): restore
        ev = h.regressions_of(cur.checkpoint_id)[-1]
        res = CheckResult("regressed", st.id, cur.id, cur.checkpoint_id, ev.data.get("baseline_id") or
                          cur.previous_checkpoint_id, ev, reasons=[*ev.data.get("reasons", []),
                                                                   f"verdict {ev.id} was already recorded: restoring "
                                                                   "without running the trials again", *repaired])
        c = meta.try_get(Comparison, ev.data["comparison_id"]) if ev.data.get("comparison_id") else None
        res.comparison, res.plan_id, res.drop = c, ev.data.get("plan_id"), ev.data.get("drop")
        _restore(platform, res, station=st, workspace_id=workspace_id, member_id=member_id, wiring=wiring,
                 allow_fakes=allow_fakes)
        return res
    recorded = cur.previous_checkpoint_id
    if recorded is None:
        raise CheckRefused(f"promotion {cur.id} has no recorded baseline: it is the station's starting point")
    why_not = h.baseline_problem(recorded, cur.id)
    baseline = recorded if why_not is None else h.last_good(before=len(h.rows) - 1, exclude=cur.checkpoint_id)
    if baseline is None:
        raise CheckRefused(f"promotion {cur.id}: its recorded baseline is no longer eligible ({why_not}), and no "
                           "earlier checkpoint on the station is clean: nothing to compare against")

    def verdict(regressed: bool | None, reasons: list[str], **kw: Any) -> CheckResult:
        if baseline != recorded:
            reasons = [*reasons, f"compared against {baseline}: the recorded baseline {recorded} is no longer "
                                 f"eligible ({why_not})"]
        ev = _record_check(meta, workspace_id=workspace_id, station=st, cur=cur, baseline=baseline, rule=rule,
                           regressed=regressed, reasons=reasons, member_id=member_id, recorded_baseline=recorded,
                           **kw)
        regressed = ev.data["regressed"]  # as recorded under the lock
        status = {True: "regressed", False: "passed", None: "incomplete"}[regressed]
        res = CheckResult(status, st.id, cur.id, cur.checkpoint_id, baseline, ev, kw.get("comparison"),
                          kw.get("plan_id"), kw.get("drop"), reasons=list(ev.data["reasons"]))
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
    from rplat.data.index import Index

    # who recorded each trial's outcome is read from the index (C09): trials that name episodes ran into this
    # platform's index (opened only then: opening makes its folder)
    idx = Index(Path(platform.home) / "index") if any(t.episode_id for t in trials) else None
    r = compare(plan, trials, baseline, cur.checkpoint_id, meta=meta, index=idx)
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
    """Bring back a clean checkpoint through ``_commit``, as its own ``rollback`` row, only while the checked
    promotion is still the station's newest. The target is chosen under the lock, with the verdicts as they are at
    the commit: the compared baseline if it still has no recorded regression, else the last good checkpoint before
    the regressed promotion; none means refused (the station is left with no runnable default, never a known-bad
    one). Recorded either way: ``promotion_restored`` or ``restore_refused``."""
    from rplat.schema import Event

    meta = platform.meta
    reason = "; ".join(res.reasons)

    def decide(h: History) -> tuple[str, str]:
        seq = next((i for i, r in enumerate(h.rows) if r.id == res.promotion_id), None)
        if seq is not None and seq + 1 < len(h.rows) and h.rows[seq + 1].action == "rollback":
            raise _AlreadyRestored(h.rows[seq + 1])  # another check of the same promotion restored it first
        if h.current is None or h.current.id != res.promotion_id:
            now, _ = h.runnable(station.name)
            if h.current is not None and seq is not None and now is not None:  # the newer row runs: not an alarm
                raise _Superseded(h.current, now, h.versions)
            raise PromotionRefused(f"station {station.name} moved on since the check (now "
                                   f"{h.current.id if h.current else None}): nothing restored")
        if res.checkpoint_id not in h.regressed_checkpoints():  # a restore follows only from a decisive verdict
            raise PromotionRefused(f"station {station.name}: checkpoint {res.checkpoint_id} has no decisive "
                                   "regression verdict: nothing restored")
        eligible = h.baseline_problem(res.baseline_id, res.promotion_id) is None
        target = res.baseline_id if eligible else h.last_good(before=len(h.rows) - 1, exclude=res.checkpoint_id)
        if target is None or h.baseline_problem(target, res.promotion_id) is not None:
            raise PromotionRefused(f"station {station.name}: no clean checkpoint to restore (the baseline "
                                   f"{res.baseline_id} and every earlier one is regressed or was never good); "
                                   "the station has no runnable default until a person promotes a verified one")
        return target, res.checkpoint_id

    def refused(e: PromotionRefused) -> None:
        res.restore_event = meta.put(Event(workspace_id=workspace_id, station_id=station.id,
                                           type=RESTORE_REFUSED_EVENT, severity="critical", data={
            "promotion_id": res.promotion_id, "regressed_checkpoint_id": res.checkpoint_id,
            "baseline_id": res.baseline_id, "check_event_id": res.event.id, "reasons": list(e.reasons)}))
        res.reasons.append(f"restore refused: {e}")
        if not _point_station(meta, station.id, workspace_id):  # the pointer must not keep naming the regressed one
            res.reasons.append(f"station {station.name}: its live_checkpoint_id could not be cleared (the station "
                               "row moved on every try); starts read the history and refuse anyway")

    for _ in range(_TRIES):
        try:
            rec = _commit(platform, station=station, workspace_id=workspace_id, action="rollback",
                          member_id=member_id, comparison_id=res.comparison.id if res.comparison else None,
                          wiring=wiring, allow_fakes=allow_fakes, decide=decide)
        except PointerStale as e:  # the rollback row landed (station_default reads it); say the pointer is stale
            rec = e.record
            res.reasons.append(str(e))
        except _AlreadyRestored as e:  # not a refusal: the station already runs the restored checkpoint
            _already_restored(meta, res, e.row, station=station, workspace_id=workspace_id)
            return
        except _Superseded as e:  # not a refusal, if the history it was decided on still stands when recorded
            if _superseded(meta, res, e, station=station, workspace_id=workspace_id):
                return
            continue  # the history moved after the decision: decide again
        except PromotionRefused as e:
            refused(e)
            return
        break
    else:
        refused(PromotionRefused(f"station {station.name}: the promotion history moved on every one of {_TRIES} "
                                 "tries: nothing restored"))
        return
    res.restored = rec
    if rec.checkpoint_id != res.baseline_id:
        reason += f"; restored {rec.checkpoint_id}, not the compared baseline {res.baseline_id}, which was found " \
                  "regressed before the restore"
    res.restore_event = _log_restore(meta, workspace_id=workspace_id, station_id=station.id, data={
        "from_checkpoint_id": res.checkpoint_id, "to_checkpoint_id": rec.checkpoint_id,
        "baseline_id": res.baseline_id,
        "regressed_promotion_id": res.promotion_id, "restore_promotion_id": rec.id, "check_event_id": res.event.id,
        "comparison_id": res.comparison.id if res.comparison else None, "reason": reason, "recovered": False})


def _superseded(meta: Any, res: CheckResult, found: _Superseded, *, station: Any, workspace_id: str) -> bool:
    """Record (info, once per check) that the checked promotion was superseded: the station moved on to the newer
    promotion ``found.row`` and runs ``found.checkpoint_id``, which has no recorded regression. The regressed
    checkpoint is already off the station and stays bad (never a baseline, restore target or default again). The
    write is pinned to the history the decision read: False (nothing written) if any row or check moved since, so
    the caller decides again."""
    from rplat.schema import Event, derived_id
    from rplat.store.integrity import StaleVersion

    row, checkpoint_id = found.row, found.checkpoint_id
    why = (f"station {station.name} moved on since the check to {row.action} {row.id}, which runs {checkpoint_id}: "
           f"{res.checkpoint_id} is no longer what the station runs, so nothing is restored")
    if row.action == "promote" and row.previous_checkpoint_id == res.checkpoint_id:
        why += (f"; {row.id} recorded {res.checkpoint_id} as its baseline, so a check of {row.id} compares against "
                "an earlier eligible baseline instead")
    eid = derived_id("ev", workspace_id, res.event.id, RESTORE_SUPERSEDED_EVENT)
    ev = Event(id=eid, workspace_id=workspace_id, station_id=station.id, type=RESTORE_SUPERSEDED_EVENT,
               severity="info", data={"promotion_id": res.promotion_id, "regressed_checkpoint_id": res.checkpoint_id,
                                      "check_event_id": res.event.id, "superseded_by_promotion_id": row.id,
                                      "station_checkpoint_id": checkpoint_id, "reason": why})
    try:
        res.restore_event = meta.put_if_unmoved(ev, {**found.versions, (Event.record_kind(), eid): None})
    except StaleVersion:
        done = meta.try_get(Event, eid)  # this check recorded it already, or the history moved: decide again
        if done is None:
            return False
        res.restore_event = done
    res.superseded_by = row
    res.reasons.append(f"nothing to restore: {why}")
    return True


def _already_restored(meta: Any, res: CheckResult, row: Any, *, station: Any, workspace_id: str) -> None:
    """Record (info, once per check) that another check of the same promotion already restored it, naming that
    check's rollback row and the check the row names (``restored_by``; None when the row does not single one
    out)."""
    from rplat.schema import Event, derived_id
    from rplat.store.integrity import StaleVersion

    done = meta.try_get(Event, restore_event_id(workspace_id, row.id))
    other, _ = restored_by(history(meta, workspace_id, station.id), row)  # from the row, not from its log
    other = other.id if other is not None else None
    res.restored_by = row
    eid = derived_id("ev", workspace_id, res.event.id, RESTORE_DONE_EVENT)
    ev = Event(id=eid, workspace_id=workspace_id, station_id=station.id, type=RESTORE_DONE_EVENT, severity="info",
               data={"promotion_id": res.promotion_id, "regressed_checkpoint_id": res.checkpoint_id,
                     "check_event_id": res.event.id, "restore_promotion_id": row.id,
                     "restored_checkpoint_id": row.checkpoint_id, "restored_by_check_event_id": other,
                     "restore_event_id": done.id if done is not None else None})
    try:
        res.restore_event = meta.put_if_unmoved(ev, {(Event.record_kind(), eid): None})
    except StaleVersion:
        res.restore_event = meta.get(Event, eid)
    res.reasons.append(f"already restored: {row.checkpoint_id} as {row.id}, by check {other or '(not recorded)'}; "
                       "nothing more to do")
