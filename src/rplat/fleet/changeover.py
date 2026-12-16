"""Changeover: the checklist for moving a station to a new task, and the gate it puts on line cycles.

A changeover is started for one station and one task version, walks a checklist of steps a person confirms, and is
finished only when every step is done. Until then the station runs no line cycle (``gate_problems``, checked by
``rplat.fleet.line`` at every cycle start).

Records. No new schema: a changeover is an append-only list of meta ``Event`` rows on the station, each carrying
the changeover id (the id of its ``changeover_started`` event), its number within the changeover (``seq``) and its
number among the station's changeover events (``station_seq``, 0, 1, 2, ...). Events are read in ``station_seq`` order,
never in store time order, which can tie or step back; a gap or a repeat is a broken record that blocks:

- ``changeover_started``: the task it moves to, the task it moves from (the last finished changeover's, or none),
  the checklist (step names and what each one asks), who started it.
- ``changeover_step``: a step ``done`` or ``skipped``, by whom; a skip also has its reason and the id of the
  ``CheckException`` recorded for it (check ``changeover:<step>``, scoped to the station: the existing who-and-why
  record of a skipped check).
- ``changeover_finished`` or ``changeover_cancelled``, by whom (a cancel also says why).

Rules, all fail closed, each refusal naming why (``ChangeoverRefused``):

- One open changeover per station: a second start is refused while one is open.
- Steps go in order: a step is refused while an earlier one is still pending (done or skipped both count as passed
  for the order). A done step is not done again. A skipped step can be done later.
- A skipped step blocks: ``finish`` is refused while any step is skipped or pending.
- The gate: line cycles are refused while a changeover is open (pending or skipped steps), after a cancelled one
  (the station is half changed; a new changeover must finish first), and for any task other than the one the last
  finished changeover moved the station to. A station never changed over has no gate.
- Every check and its write run under one lock (the index lock, ``Index.locked()``), so two people cannot both
  start, both finish, or finish while a step is skipped.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from rplat.schema.ids import is_id

KIND = "changeover"
STARTED, STEP, FINISHED, CANCELLED = (f"{KIND}_{s}" for s in ("started", "step", "finished", "cancelled"))
TYPES = (STARTED, STEP, FINISHED, CANCELLED)
DONE, SKIPPED, PENDING = "done", "skipped", "pending"


@dataclass(frozen=True)
class Step:
    name: str
    asks: str  # what a person confirms


#: the default checklist for moving a station to a new task, in order
CHECKLIST: tuple[Step, ...] = (
    Step("line_stopped", "The line is stopped and this station is out of its cycle."),
    Step("cell_cleared", "Parts, fixtures and tooling of the old task are out of the cell."),
    Step("tooling_fitted", "Grippers, fixtures and tooling for the new task are fitted and secured."),
    Step("station_checked", "`rplat station check` passes on this station."),
    Step("first_part_ready", "The first part of the new task is staged and the line is ready to restart."),
)


class ChangeoverRefused(RuntimeError):
    """A changeover action refused; the message says why."""


@dataclass
class Changeover:
    """One changeover, folded from its events."""

    id: str
    station_id: str
    workspace_id: str
    to_task_id: str
    from_task_id: str | None
    steps: tuple[Step, ...]
    started_by: str
    state: str = "open"  # open, finished, cancelled
    step_state: dict[str, str] = field(default_factory=dict)  # step -> done, skipped or pending
    history: list[dict[str, Any]] = field(default_factory=list)  # every step event, in order
    exception_ids: list[str] = field(default_factory=list)  # CheckException ids of skips, also ones done later
    ended_by: str | None = None
    seq: int = 0  # the last event's sequence number

    def pending(self) -> list[str]:
        return [s.name for s in self.steps if self.step_state[s.name] == PENDING]

    def skipped(self) -> list[str]:
        return [s.name for s in self.steps if self.step_state[s.name] == SKIPPED]

    def blockers(self) -> list[str]:
        """Why this changeover cannot finish ([] when it can)."""
        out = []
        if self.skipped():
            out.append(f"skipped steps block it: {', '.join(self.skipped())} (do them, then finish)")
        if self.pending():
            out.append(f"steps not done: {', '.join(self.pending())}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "station_id": self.station_id, "workspace_id": self.workspace_id,
                "to_task_id": self.to_task_id, "from_task_id": self.from_task_id, "state": self.state,
                "started_by": self.started_by, "ended_by": self.ended_by,
                "steps": [{"name": s.name, "asks": s.asks, "state": self.step_state[s.name]} for s in self.steps],
                "blockers": self.blockers() if self.state == "open" else [],
                "exception_ids": list(self.exception_ids), "history": list(self.history)}


# ------------------------------------------------------------ reading


def _member(by: Any, what: str) -> str:
    if not is_id(by, "mem"):
        raise ChangeoverRefused(f"{what} needs who does it as a member id (mem_...), got {by!r}")
    return by


def _checklist(raw: Any) -> tuple[Step, ...]:
    """A checklist from the started event or a file: a non-empty list of {name, asks}, unique names."""
    import re

    if not isinstance(raw, (list, tuple)) or not raw:
        raise ChangeoverRefused(f"a checklist is a non-empty list of steps, got {raw!r}")
    steps, seen = [], set()
    for item in raw:
        if isinstance(item, Step):
            item = {"name": item.name, "asks": item.asks}
        if not isinstance(item, Mapping) or set(item) != {"name", "asks"}:
            raise ChangeoverRefused(f"a checklist step is exactly {{name, asks}}, got {item!r}")
        name, asks = item["name"], item["asks"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", name):
            raise ChangeoverRefused(f"step name {name!r}: lower case letters, digits and _, starting with a letter")
        if not isinstance(asks, str) or not asks.strip():
            raise ChangeoverRefused(f"step {name!r}: says nothing about what to confirm")
        if name in seen:
            raise ChangeoverRefused(f"step {name!r} is in the checklist twice")
        seen.add(name)
        steps.append(Step(name, asks.strip()))
    return tuple(steps)


def _events(meta: Any, workspace_id: str, station_id: str) -> list[Any]:
    from rplat.schema import Event

    return [e for e in meta.find(Event, station_id=station_id)
            if e.workspace_id == workspace_id and e.type in TYPES]


def history(meta: Any, workspace_id: str, station_id: str) -> list[Changeover]:
    """Every changeover of the station, oldest first. An event that does not fit (an unknown changeover, a sequence
    out of order, an unknown step or state) is refused, never skipped: the record is broken and nothing may run."""
    return _fold(meta, workspace_id, station_id)[0]


def _ordered(events: list[Any]) -> list[Any]:
    """The station's changeover events in the order they were written: by their station sequence number (0, 1, 2,
    ...), never by store time, which can tie or step back. A gap, a repeat or a missing number is a broken record."""
    nums = [dict(e.data).get("station_seq") for e in events]
    if any(type(n) is not int for n in nums) or sorted(nums) != list(range(len(events))):
        raise ChangeoverRefused(f"the station's changeover events are numbered {sorted(nums, key=str)!r}, not 0 to "
                                f"{len(events) - 1}: the changeover record is broken")
    return [e for _, e in sorted(zip(nums, events), key=lambda p: p[0])]


def _fold(meta: Any, workspace_id: str, station_id: str) -> tuple[list[Changeover], int]:
    """(every changeover, oldest first; how many changeover events the station has)."""
    out: dict[str, Changeover] = {}
    order: list[str] = []
    events = _ordered(_events(meta, workspace_id, station_id))
    for e in events:
        d = dict(e.data)
        if e.type == STARTED:
            co = Changeover(id=e.id, station_id=station_id, workspace_id=workspace_id, to_task_id=d.get("to_task_id"),
                            from_task_id=d.get("from_task_id"), steps=_checklist(d.get("steps")),
                            started_by=d.get("by"), seq=0)
            if d.get("seq") != 0 or not is_id(co.to_task_id, "task"):
                raise ChangeoverRefused(f"changeover {e.id}: its start event is malformed")
            co.step_state = {s.name: PENDING for s in co.steps}
            out[e.id] = co
            order.append(e.id)
            continue
        co = out.get(d.get("changeover_id"))
        if co is None:
            raise ChangeoverRefused(f"event {e.id} ({e.type}) names changeover {d.get('changeover_id')!r}, which has "
                                    "no start: the changeover record is broken")
        if d.get("seq") != co.seq + 1:
            raise ChangeoverRefused(f"changeover {co.id}: event {e.id} is number {d.get('seq')!r}, expected "
                                    f"{co.seq + 1}: the changeover record is broken")
        if co.state != "open":
            raise ChangeoverRefused(f"changeover {co.id}: event {e.id} comes after it was {co.state}")
        co.seq += 1
        if e.type == STEP:
            step, state = d.get("step"), d.get("state")
            if step not in co.step_state or state not in (DONE, SKIPPED):
                raise ChangeoverRefused(f"changeover {co.id}: event {e.id} has step {step!r} state {state!r}")
            co.step_state[step] = state
            co.history.append({k: d.get(k) for k in ("seq", "step", "state", "by", "reason", "exception_id")}
                              | {"event_id": e.id})
            if d.get("exception_id"):
                co.exception_ids.append(d["exception_id"])
        else:
            co.state = "finished" if e.type == FINISHED else "cancelled"
            co.ended_by = d.get("by")
    return [out[i] for i in order], len(events)


def current(meta: Any, workspace_id: str, station_id: str) -> Changeover | None:
    """The station's latest changeover, or None if it never had one."""
    h = history(meta, workspace_id, station_id)
    return h[-1] if h else None


def gate_problems(meta: Any, workspace_id: str, station_id: str, task_id: str | None) -> list[str]:
    """Why this station may not run a line cycle of ``task_id`` now ([] when it may). Read at every cycle start."""
    try:
        h = history(meta, workspace_id, station_id)
    except ChangeoverRefused as e:
        return [str(e)]
    if not h:
        return []
    last = h[-1]
    if last.state == "open":
        why = "; ".join(last.blockers()) or "it is not finished"
        return [f"changeover {last.id} to task {last.to_task_id} is open: {why}"]
    if last.state == "cancelled":
        return [f"changeover {last.id} was cancelled: the station may be half changed over; start and finish a new "
                "changeover first"]
    if task_id != last.to_task_id:
        return [f"the station was changed over to task {last.to_task_id} (changeover {last.id}); this run is task "
                f"{task_id}"]
    return []


# ------------------------------------------------------------ writing (each check and its write under ``lock``)


def _put(meta: Any, workspace_id: str, station_id: str, n: int, type_: str, data: dict[str, Any]) -> Any:
    """Write the station's changeover event number ``n`` (``station_seq``). Caller holds the lock and read ``n``
    under it."""
    from rplat.schema import Event

    return meta.put(Event(workspace_id=workspace_id, station_id=station_id, type=type_,
                          data={**data, "station_seq": n}))


def _open(meta: Any, workspace_id: str, station_id: str) -> tuple[Changeover, int]:
    """The open changeover and the station's changeover event count."""
    h, n = _fold(meta, workspace_id, station_id)
    if not h or h[-1].state != "open":
        raise ChangeoverRefused(f"station {station_id} has no open changeover (start one with `rplat changeover "
                                "start`)")
    return h[-1], n


def _lock(lock: Any) -> Any:
    return lock if lock is not None else contextlib.nullcontext()


def start(meta: Any, workspace_id: str, station_id: str, task_id: str, by: str,
          checklist: Iterable[Step | Mapping[str, Any]] | None = None, lock: Any = None) -> Changeover:
    """Open a changeover of the station to ``task_id`` (a task version in this workspace)."""
    from rplat.schema import Task

    _member(by, "starting a changeover")
    steps = _checklist(list(CHECKLIST if checklist is None else checklist))
    task = meta.try_get(Task, task_id) if is_id(task_id, "task") else None
    if task is None or task.workspace_id != workspace_id:
        raise ChangeoverRefused(f"task {task_id!r} is not a task in workspace {workspace_id}")
    with _lock(lock):
        h, n = _fold(meta, workspace_id, station_id)
        if h and h[-1].state == "open":
            raise ChangeoverRefused(f"changeover {h[-1].id} is still open on this station: finish or cancel it first")
        done = [c for c in h if c.state == "finished"]
        from_task = done[-1].to_task_id if done else None
        e = _put(meta, workspace_id, station_id, n, STARTED, {
            "seq": 0, "to_task_id": task_id, "from_task_id": from_task, "by": by,
            "steps": [{"name": s.name, "asks": s.asks} for s in steps]})
        return _this(meta, workspace_id, station_id, e.id)


def _this(meta: Any, workspace_id: str, station_id: str, changeover_id: str) -> Changeover:
    """The changeover just written, read back while the caller still holds the lock: the result is the one this
    call changed, never one another caller started after the lock was let go."""
    for co in history(meta, workspace_id, station_id):
        if co.id == changeover_id:
            return co
    raise ChangeoverRefused(f"changeover {changeover_id} was written but does not read back: the record is broken")


def mark_done(meta: Any, workspace_id: str, station_id: str, step: str, by: str, lock: Any = None) -> Changeover:
    """Confirm one step. Refused when it is unknown, already done, or an earlier step is still pending."""
    _member(by, "a changeover step")
    with _lock(lock):
        co, n = _open(meta, workspace_id, station_id)
        _check_step(co, step)
        if co.step_state[step] == DONE:
            raise ChangeoverRefused(f"step {step!r} is already done")
        _put(meta, workspace_id, station_id, n, STEP, {"changeover_id": co.id, "seq": co.seq + 1, "step": step,
                                                        "state": DONE, "by": by})
        return _this(meta, workspace_id, station_id, co.id)


def skip(meta: Any, workspace_id: str, station_id: str, step: str, by: str, reason: str,
         lock: Any = None) -> Changeover:
    """Record a step as skipped, with who and why (also a ``CheckException`` on the station). The changeover then
    cannot finish until the step is done."""
    from rplat.schema import CheckException

    _member(by, "skipping a changeover step")
    if not isinstance(reason, str) or not reason.strip():
        raise ChangeoverRefused("a skip needs a reason")
    with _lock(lock):
        co, n = _open(meta, workspace_id, station_id)
        _check_step(co, step)
        if co.step_state[step] != PENDING:
            raise ChangeoverRefused(f"step {step!r} is already {co.step_state[step]}")
        exc = meta.put(CheckException(workspace_id=workspace_id, check=f"{KIND}:{step}", skipped_by=by,
                                      reason=reason.strip(), station_id=station_id))
        _put(meta, workspace_id, station_id, n, STEP, {"changeover_id": co.id, "seq": co.seq + 1, "step": step,
                                                        "state": SKIPPED, "by": by, "reason": reason.strip(),
                                                        "exception_id": exc.id})
        return _this(meta, workspace_id, station_id, co.id)


def _check_step(co: Changeover, step: str) -> None:
    names = [s.name for s in co.steps]
    if step not in names:
        raise ChangeoverRefused(f"changeover {co.id} has no step {step!r}; its steps: {', '.join(names)}")
    before = [n for n in names[: names.index(step)] if co.step_state[n] == PENDING]
    if before:
        raise ChangeoverRefused(f"step {step!r} comes after {', '.join(before)}, still pending: those first")


def finish(meta: Any, workspace_id: str, station_id: str, by: str, lock: Any = None) -> Changeover:
    """Close the changeover. Refused while any step is skipped or pending."""
    _member(by, "finishing a changeover")
    with _lock(lock):
        co, n = _open(meta, workspace_id, station_id)
        why = co.blockers()
        if why:
            raise ChangeoverRefused(f"changeover {co.id} cannot finish: {'; '.join(why)}")
        _put(meta, workspace_id, station_id, n, FINISHED, {"changeover_id": co.id, "seq": co.seq + 1, "by": by})
        return _this(meta, workspace_id, station_id, co.id)


def cancel(meta: Any, workspace_id: str, station_id: str, by: str, reason: str, lock: Any = None) -> Changeover:
    """Abandon the open changeover. The station stays blocked until a new changeover finishes."""
    _member(by, "cancelling a changeover")
    if not isinstance(reason, str) or not reason.strip():
        raise ChangeoverRefused("a cancel needs a reason")
    with _lock(lock):
        co, n = _open(meta, workspace_id, station_id)
        _put(meta, workspace_id, station_id, n, CANCELLED, {"changeover_id": co.id, "seq": co.seq + 1, "by": by,
                                                             "reason": reason.strip()})
        return _this(meta, workspace_id, station_id, co.id)


def resolve_task(meta: Any, workspace_id: str, task: str) -> str:
    """A task id (``task_...``) as given, or a task key's latest version in the workspace. Unknown is refused."""
    from rplat.schema import Task

    if is_id(task, "task"):
        t = meta.try_get(Task, task)
        if t is None or t.workspace_id != workspace_id:
            raise ChangeoverRefused(f"task {task!r} is not a task in workspace {workspace_id}")
        return t.id
    found = [t for t in meta.find(Task, key=task) if t.workspace_id == workspace_id] if isinstance(task, str) else []
    if not found:
        raise ChangeoverRefused(f"no task {task!r} in workspace {workspace_id} (give a task id or key)")
    return max(found, key=lambda t: t.version).id


def load_checklist(path: Any) -> tuple[Step, ...]:
    """A checklist file (YAML): a list of {name, asks}."""
    from pathlib import Path

    import yaml

    from rplat import yamlfile

    try:
        raw = yamlfile.load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        raise ChangeoverRefused(f"{path}: cannot read the checklist: {' '.join(str(e).split())}") from None
    return _checklist(raw)


__all__: Sequence[str] = ("CHECKLIST", "Changeover", "ChangeoverRefused", "Step", "cancel", "current", "finish",
                          "gate_problems", "history", "load_checklist", "mark_done", "resolve_task", "skip", "start")
