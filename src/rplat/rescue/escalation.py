"""The escalation ladder: what a station does when a monitor fires or an episode fails, one rung higher each time.

Six rungs, cheapest first (the spec's order):

==================  ===========================================================================  ================
rung                what it means                                                                needs a person
==================  ===========================================================================  ================
``retry``           try the attempt again                                                        no
``switch_skill``    try a different skill                                                        no
``replan``          ask the planner for a new plan                                               no
``safe_stop``       System 0 holds the station (a stop a person clears)                          yes
``operator_rescue`` a person takes the arm over (``rplat.rescue.takeover``)                      yes
``line_stop``       stop the line the station sits on                                            yes
==================  ===========================================================================  ================

Every report (a monitor alert, a failed episode) climbs one rung from where the station stands, to the next rung that
is available at that moment. A rung that is not available is skipped, and the skip names why (no planner on this
station, no retry in the middle of an episode). Availability is stated for every rung, every time: a missing or
unclear entry is refused, never read as available. At the top rung the ladder stays there and says it is exhausted.
A success, or a person resolving the station's rescue, puts the station back at the bottom.

The ladder only decides. The station runner carries the rung out (``run_rescue_session``): the rungs that need a
person put the station in the rescue queue (``rplat.rescue.queue``).
"""
from __future__ import annotations

import math
import queue as _queue
import signal
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

RUNGS = ("retry", "switch_skill", "replan", "safe_stop", "operator_rescue", "line_stop")
#: the rungs a person must act on: the station waits in the rescue queue
PERSON_RUNGS = frozenset({"safe_stop", "operator_rescue", "line_stop"})


class LadderError(ValueError):
    """An availability map that does not state every rung plainly."""


def check_available(available: Mapping[str, Any]) -> dict[str, bool | str]:
    """Every rung stated: ``True`` (available) or a non-blank reason it is not. Anything else is refused by name."""
    if not isinstance(available, Mapping):
        raise LadderError(f"availability must map each rung to True or a reason, got {type(available).__name__}")
    unknown = sorted(set(map(str, available)) - set(RUNGS))
    if unknown:
        raise LadderError(f"unknown rungs {unknown}; the rungs are {list(RUNGS)}")
    out: dict[str, bool | str] = {}
    for r in RUNGS:
        if r not in available:
            raise LadderError(f"availability does not say whether {r} is available")
        v = available[r]
        if v is True:
            out[r] = True
        elif isinstance(v, str) and v.strip():
            out[r] = v.strip()
        else:
            raise LadderError(f"{r}: give True or a reason it is not available, got {v!r}")
    return out


@dataclass(frozen=True)
class Step:
    """One climb: the rung reached (its 1-based ``level``), the rungs passed over and why, whether the ladder was
    already at its top (``exhausted``), and the report that made it climb."""

    station_id: str
    rung: str
    level: int
    cause: str
    skipped: tuple[tuple[str, str], ...] = ()
    exhausted: bool = False

    @property
    def needs_person(self) -> bool:
        return self.rung in PERSON_RUNGS

    def to_dict(self) -> dict[str, Any]:
        return {"station_id": self.station_id, "rung": self.rung, "level": self.level, "cause": self.cause,
                "skipped": [list(s) for s in self.skipped], "exhausted": self.exhausted,
                "needs_person": self.needs_person}


class NoRungLeft(RuntimeError):
    """Nothing at or above the station's rung is available, and the station stands on no rung that is."""


class Ladder:
    """Per station: how far up the ladder it is. Thread-safe: a monitor's worker and the episode loop share it.

    ``available``: the default availability for every report (``check_available``); a report may pass its own,
    for what the station can do at that moment."""

    def __init__(self, available: Mapping[str, Any]):
        self.available = check_available(available)
        self._lock = threading.Lock()
        self._level: dict[str, int] = {}  # station id -> 1-based level reached, 0 at the bottom
        self.log: list[dict[str, Any]] = []  # every climb and reset, oldest first

    def level(self, station_id: str) -> int:
        with self._lock:
            return self._level.get(station_id, 0)

    def climb(self, station_id: str, cause: str, available: Mapping[str, Any] | None = None) -> Step:
        """One rung up from where the station stands, to the next rung available now. At the top, or with nothing
        available above, the station stays on the highest available rung at or below its own and the step says
        ``exhausted``. Nothing available at all: ``NoRungLeft``."""
        if not isinstance(station_id, str) or not station_id.strip():
            raise LadderError(f"station_id must be a non-blank string, got {station_id!r}")
        if not isinstance(cause, str) or not cause.strip():
            raise LadderError("a climb names its cause")
        av = self.available if available is None else check_available(available)
        with self._lock:
            at = self._level.get(station_id, 0)
            skipped: list[tuple[str, str]] = []
            for i in range(at, len(RUNGS)):
                r = RUNGS[i]
                if av[r] is True:
                    self._level[station_id] = i + 1
                    step = Step(station_id, r, i + 1, cause.strip(), tuple(skipped))
                    break
                skipped.append((r, str(av[r])))
            else:
                below = [i for i in range(at - 1, -1, -1) if av[RUNGS[i]] is True]
                if not below:
                    why = "; ".join(f"{r}: {w}" for r, w in skipped)
                    raise NoRungLeft(f"station {station_id}: no rung is available ({why})")
                i = below[0]
                step = Step(station_id, RUNGS[i], i + 1, cause.strip(), tuple(skipped), exhausted=True)
            self.log.append({"climb": step.to_dict()})
            return step

    def reset(self, station_id: str, why: str) -> None:
        """Back to the bottom: the station succeeded, or a person resolved its rescue."""
        with self._lock:
            self._level.pop(station_id, None)
            self.log.append({"reset": {"station_id": station_id, "why": why}})


# ---------------------------------------------------------------- a monitored session on a simulated station

NOT_MID_EPISODE = ("an episode in progress is not retried: the control loop has no retry verb (retry runs between "
                   "episodes)")
NO_SKILLS = "no skills adapter on this station"
NO_PLANNER = "no planner on this station (planner none)"
NO_LINE = "no line I/O on this station"
ENDED = "ended"  # the state a console run reports once its session is over


def sim_availability(*, in_episode: bool) -> dict[str, bool | str]:
    """What a simulated sim6 station with a leader arm can do: between episodes it retries (the next episode), stops
    safely or asks a person; in an episode a person takes the arm over, and the takeover holds the follower from its
    first tick, so the safe stop is part of the rescue."""
    return {"retry": NOT_MID_EPISODE if in_episode else True, "switch_skill": NO_SKILLS, "replan": NO_PLANNER,
            "safe_stop": ("a person can take the arm over here, and the takeover holds the follower from its first "
                          "tick") if in_episode else True,
            "operator_rescue": True, "line_stop": NO_LINE}


class StuckSeed:
    """A seeded fault for sim runs and tests: the wrapped policy drives normally, then ``after_s`` (station time,
    from its first call after a reset) into an episode it holds the arm where it is, until the next reset (a takeover
    resets the policy at handback). Once: after the reset that ends it, it never sticks again."""

    def __init__(self, inner: Any, after_s: float):
        if isinstance(after_s, bool) or not isinstance(after_s, (int, float)) or not (math.isfinite(after_s)
                                                                                      and after_s >= 0):
            raise ValueError(f"after_s must be a finite number >= 0, got {after_s!r}")
        self._inner, self.after_ns = inner, round(after_s * 1e9)
        self._t0: int | None = None
        self.stuck = False
        self.spent = False
        self.stuck_at_ns: int | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def reset(self) -> None:
        if self.stuck:
            self.stuck, self.spent = False, True
        self._t0 = None
        self._inner.reset()

    def infer(self, inp: Any) -> Any:
        import numpy as np

        from rplat.schema import ActionChunk
        from rplat.slots import check_input

        check_input(self._inner.observation_spec(), inp)
        if not self.spent and not self.stuck:
            self._t0 = inp.time_ns if self._t0 is None else self._t0
            if inp.time_ns - self._t0 >= self.after_ns:
                # one pose for the whole spell: re-reading the arm each call would let it sag under gravity
                self._pose = np.asarray(inp.observations[self._inner.state_key], dtype=float).copy()
                self.stuck, self.stuck_at_ns = True, int(inp.time_ns)
        if not self.stuck:
            return self._inner.infer(inp)
        q = self._pose
        h = self._inner.horizon
        return ActionChunk(names=self._inner.action_spec().names, horizon=h, dt=self._inner.dt,
                           data=tuple(float(x) for x in np.tile(q, h)))


@dataclass
class ScriptedRescuer:
    """The sim person at a station: ``claim_after_s`` (station time) after the station was queued for them, they
    claim it, take the arm over, correct for ``correct_s`` and hand back. Their claim is ``name`` in the queue."""

    name: str = "sim-person"
    claim_after_s: float = 1.0
    correct_s: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a rescuer has a name")
        for what in ("claim_after_s", "correct_s"):
            v = getattr(self, what)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{what} must be a finite number >= 0, got {v!r}")


@dataclass(frozen=True)
class ConsoleRescuer:
    """A person at the rescue console (the web console, or anyone through its API): whoever claims the station's
    request in the queue. From the console they ask for the arm and to hand it back (``RescueQueue.ask``). The station
    reads its queue row every ``poll_s`` (wall time) while it has a request open: it takes the arm over through the
    takeover machine when the claimant asks, and hands back when they ask, give the claim back or the request closes.
    Resolving the request, with their label, is theirs: the station never resolves it for them. Real time only: in sim
    time an episode runs faster than anyone can answer."""

    poll_s: float = 0.1

    def __post_init__(self) -> None:
        v = self.poll_s
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and 0 < v <= 1.0):
            raise ValueError(f"poll_s must be a number in (0, 1] seconds, got {v!r}")


class _RescueOperator:
    """The takeover machine's operator (polled on the control loop's thread, every tick): it never asks for the arm
    on its own. With the sim person the desk tells it a person is on the way (``coming``), it says when they arrive
    (``arrived`` to the desk, which claims in the queue off this thread), takes the arm once the claim holds
    (``claimed``), hands back after ``correct_s`` and tells the desk once the policy drives again (``back``). With a
    person at the console the desk passes on their asks (``claimed``, ``give_back``) and this operator reports every
    state the takeover machine is in to the desk (``state``), for the console to show.

    A take is a rescue only if the person had the arm: the machine reached ``correcting`` under it (the fact the
    session file records, ``_file_facts``). One handed back before that (in ``sync``, ``cued``, ``blend_in`` or
    ``takeover_start``: the takeover machine cancels it) is told to the desk as ``cancelled``, never ``back``."""

    def __init__(self, rescuer: ScriptedRescuer | ConsoleRescuer | None, desk: "_Desk"):
        self.rescuer, self.desk = rescuer, desk
        self.scripted = isinstance(rescuer, ScriptedRescuer)
        self.reports = isinstance(rescuer, ConsoleRescuer)
        self._lock = threading.Lock()
        self._coming: Any = None  # the request a person walks to
        self._claimed: Any = None  # the request whose claim holds: take the arm on the next autonomous tick
        self._walk_from: float | None = None
        self._taken: Any = None  # the request whose takeover is on
        self._handed_back = False
        self._drove = False  # the take on reached ``correcting``: the person had the arm
        self._give_back = False  # the console asked for the arm back (or the claim ended): hand back on the next tick
        self._last_state: str | None = None

    def coming(self, entry: Any) -> None:
        with self._lock:
            self._coming, self._walk_from = entry, None

    def claimed(self, entry: Any) -> None:
        """Take the arm for ``entry`` on the next autonomous tick. A take already on and kept stays as it is (asking
        twice takes once); one being handed back is taken again once the policy drives."""
        with self._lock:
            if self._taken is not None and not self._handed_back and not self._give_back:
                return
            self._claimed = entry

    def give_back(self) -> None:
        """No take for now: a take not yet started is dropped, a take on is handed back on the next tick."""
        with self._lock:
            self._claimed = None
            if self._taken is not None:
                self._give_back = True

    def reset(self) -> None:
        """A new episode: a person still walking keeps walking (the station waits in the queue); a take on or a
        claim not yet acted on ends with the episode it was for (the runner gives the claim back)."""
        with self._lock:
            self._claimed, self._taken, self._handed_back, self._walk_from = None, None, False, None
            self._give_back, self._last_state, self._drove = False, None, False

    def poll(self, state: str, episode_s: float, in_state_s: float) -> str | None:
        from rplat.rescue.takeover import AUTONOMOUS, CORRECTING

        self.desk.pump()  # inline (sim time): the desk's work happens here, before this tick's row
        with self._lock:
            if self.reports and state != self._last_state:
                self._last_state = state
                self.desk.post("state", state)
            if self._taken is not None:
                if state == CORRECTING:
                    self._drove = True
                if not self._handed_back and state != AUTONOMOUS and (
                        self._give_back or (self.scripted and state == CORRECTING
                                            and in_state_s >= self.rescuer.correct_s)):
                    self._handed_back, self._give_back = True, False
                    return "handback"
                if state == AUTONOMOUS and not self._handed_back and self._give_back:
                    self._taken, self._give_back = None, False  # given back before the machine ever left autonomous
                    return None
                if state == AUTONOMOUS and self._handed_back:
                    done, drove = self._taken, self._drove
                    self._taken, self._handed_back, self._give_back, self._drove = None, False, False, False
                    self.desk.post("back" if drove else "cancelled", done)
                return None
            if self._claimed is not None and state == AUTONOMOUS:
                self._taken, self._claimed, self._drove = self._claimed, None, False
                return "takeover"
            if self._coming is not None:
                if self._walk_from is None:
                    self._walk_from = episode_s
                if self.scripted and episode_s - self._walk_from >= self.rescuer.claim_after_s:
                    arrived, self._coming = self._coming, None
                    self.desk.post("arrived", arrived)
            return None


class _Desk:
    """Off the control loop's thread: takes alerts and the person's comings and goings, climbs the ladder, writes the
    queue and records each step in the session file. Whatever fails here while a person is needed holds System 0
    (a safe stop a person clears): an alert never goes unanswered.

    With a person at the console (``ConsoleRescuer``) it also reads the station's queue row every ``poll_s`` while a
    request is open (``poll``): a claim, the claimant's asks for the arm and to hand it back, a claim given back, the
    request closed. Each is recorded in the session file and passed to the operator. It writes the takeover's state
    to the row (``report``) whenever it changes; a report that cannot be written is named, never held for: the arm
    follows the asks, not the report."""

    def __init__(self, *, queue: Any, ladder: Ladder, station_id: str, station: str, session_id: str,
                 rescuer: ScriptedRescuer | ConsoleRescuer | None, hold: Callable[[str], None], inline: bool = False):
        self.queue, self.ladder = queue, ladder
        self.station_id, self.station, self.session_id = station_id, station, session_id
        self.rescuer, self.hold = rescuer, hold
        self.console = isinstance(rescuer, ConsoleRescuer)
        if self.console and inline:
            raise ValueError("a person at the console acts in real time: the desk needs a thread of its own")
        self._seq = 0  # the last ask this desk acted on (asks are numbered on the row and only grow)
        self._claimant: tuple[str, Any] | None = None  # (who, since) of the claim on the open request, as last read
        self._state = "starting"  # the takeover machine's state, as the operator last said
        self._next_poll = 0.0
        self._poll_broken = False
        #: inline (sim time): what is posted is handled when the loop's thread calls ``pump`` (the takeover's
        #: operator poll, before the tick's row), so a run in sim time is the same every time; the store's I/O costs
        #: no sim time. Otherwise a thread of its own handles it, so the store's I/O never delays a tick.
        self.inline = inline
        self.operator: _RescueOperator | None = None
        self._inbox: _queue.SimpleQueue = _queue.SimpleQueue()
        self._record: Callable[[str, dict[str, Any], str | None], bool] | None = None
        self._lock = threading.Lock()
        self.steps: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.problems: list[str] = []
        self.handled = 0
        self.open: Any = None  # this station's open request, as this desk last saw it
        self.claimed: Any = None  # the request this desk's person claimed and has not resolved
        self.rescued: set[str] = set()  # episodes a person took over and handed back in
        self._thread = threading.Thread(target=self._run, name=f"rescue-desk-{station}", daemon=True)
        self._closed = False

    def start(self, record: Callable[[str, dict[str, Any], str | None], bool]) -> None:
        self._record = record
        if not self.inline:
            self._thread.start()

    def post(self, kind: str, item: Any) -> None:
        self._inbox.put((kind, item))

    def pump(self) -> None:
        """Inline only: handle everything posted so far, here."""
        if not self.inline:
            return
        while True:
            try:
                kind, item = self._inbox.get_nowait()
            except _queue.Empty:
                return
            self._handle(kind, item)

    def sync(self, timeout_s: float = 10.0) -> bool:
        """Wait until everything posted before this call is handled. False if it did not finish in time."""
        if self.inline:
            self.pump()
            return True
        ev = threading.Event()
        self._inbox.put(("sync", ev))
        return ev.wait(timeout_s)

    def close(self, timeout_s: float = 10.0) -> bool:
        """Handle what is posted, then stop; nothing is recorded to the session after this returns."""
        ok = True
        try:
            if self.inline:
                self.pump()
            elif self._thread.is_alive():
                if self.console:
                    self._inbox.put(("state", ENDED))  # the console sees the run is over, not a stale state
                self._inbox.put(("stop", None))
                self._thread.join(timeout_s)
                ok = not self._thread.is_alive()
        finally:  # cut short (a second Ctrl-C): still nothing reaches the session file, which is being closed
            with self._lock:
                self._closed = True
        if not ok:
            self.problems.append(f"the rescue desk did not finish within {timeout_s} s")
        return ok

    def _note(self, type_: str, data: dict[str, Any], episode_id: str | None = None) -> None:
        self.events.append({"type": type_, **data})
        with self._lock:
            if self._closed or self._record is None:
                return
            if not self._record(type_, data, episode_id):
                self.problems.append(f"{type_} could not be recorded in the session file")

    def _run(self) -> None:
        import time

        while True:
            try:
                if self.console:
                    kind, item = self._inbox.get(timeout=max(0.0, self._next_poll - time.monotonic()))
                else:
                    kind, item = self._inbox.get()
            except _queue.Empty:
                self._handle("poll", None)
                continue
            if kind == "stop":
                return
            if kind == "sync":
                item.set()
                continue
            self._handle(kind, item)
            if self.console and time.monotonic() >= self._next_poll:  # a busy inbox never starves the poll
                self._handle("poll", None)

    def _handle(self, kind: str, item: Any) -> None:
        if kind == "state":
            try:
                self._report(item)
            except Exception as e:  # noqa: BLE001 (named; the arm follows the asks, so nothing is held for it)
                self.problems.append(f"rescue desk: reporting {item} to the console failed: {type(e).__name__}: {e}")
            return
        try:
            if kind == "alert":
                self._alert(item)
            elif kind == "arrived":
                self._arrived(item)
            elif kind == "back":
                self._back(item)
            elif kind == "cancelled":
                self._cancelled(item)
            elif kind == "poll":
                self.poll()
        except Exception as e:  # noqa: BLE001 (named, and the station held: a person must look)
            why = f"rescue desk: {kind} failed: {type(e).__name__}: {e}"
            self.problems.append(why)
            if kind == "poll":  # held, and no more reads: the console can no longer reach this station
                self._poll_broken = True
            try:
                self.hold(why)
            except Exception as h:  # noqa: BLE001
                self.problems.append(f"holding System 0 after that failed too: {type(h).__name__}: {h}")
        finally:
            self.handled += kind == "alert"

    def _alert(self, a: Any) -> None:
        self._note("monitor_alert", a.to_dict(), a.episode_id)
        if a.severity != "error":
            return  # a warning (drift): recorded for the failures inbox, nothing climbs
        if self.still_open():
            return  # this station already waits for a person: one request per station
        step = self.ladder.climb(self.station_id, f"{a.monitor}: {a.cause}", sim_availability(in_episode=True))
        self.steps.append(step.to_dict())
        self._note("escalation", step.to_dict(), a.episode_id)
        if step.needs_person:
            self.ask(step, a.monitor, a.episode_id, mid_episode=True)

    def still_open(self) -> bool:
        """Whether this station's request is still open in the queue (a person elsewhere may have closed it)."""
        return self.open_now() is not None

    def open_now(self) -> Any:
        """This station's request as the queue holds it now, if this desk had one open and it still is (waiting or
        claimed); else None. The one read is returned: the desk's thread may move ``open`` on meanwhile."""
        if self.open is None:
            return None
        now = [e for e in self.queue.open() if e.station_id == self.station_id]
        self.open = got = now[0] if now else None
        return got

    def ask(self, step: Step, monitor: str, episode_id: str | None, *, mid_episode: bool) -> Any:
        """Put the station in the queue at ``step``'s rung, and send the sim person (a mid-episode rescue) or hold
        (a safe stop mid-episode). The queue refusing holds System 0, by the caller's handler."""
        entry, made = self.queue.request(self.station_id, station=self.station, rung=step.rung, cause=step.cause,
                                         monitor=monitor, session_id=self.session_id, episode_id=episode_id)
        self.open = entry
        self._note("rescue_queued", {"request_id": entry.request_id, "rung": entry.rung, "cause": entry.cause,
                                     "new": made}, episode_id)
        if mid_episode and step.rung == "safe_stop":
            self.hold(f"safe stop: {step.cause}")
        elif mid_episode and step.rung == "operator_rescue" and self.operator is not None and \
                isinstance(self.rescuer, ScriptedRescuer):
            self.operator.coming(entry)
        if self.console:
            if not made:  # a request opened before this run: asks made before now were for an earlier run
                self._seq = max([self._seq, *(a["seq"] for a in self.queue.look(self.station_id).asks)])
            self._handle("state", None)
        return entry

    def poll(self) -> None:
        """A person at the console: read the station's queue row once and act on what changed since the last read.
        A request closed or replaced, or a claim given back or moved to another person, gives the arm back; an ask
        by the claimant under the claim that holds now is passed on, in order, each once."""
        import time

        from rplat.rescue.queue import CLAIMED

        self._next_poll = time.monotonic() + self.rescuer.poll_s
        mine = self.open
        if mine is None or self._poll_broken:
            return
        look = self.queue.look(self.station_id)
        cur = look.open
        if cur is None or cur.request_id != mine.request_id:
            self.operator.give_back()
            closed = next((h for h in look.history if h.get("request_id") == mine.request_id), None)
            if mine.session_id != self.session_id:
                # another run's request this run's alert joined: not this run's rescue, so its episode is not this
                # session's and its close moves this run's ladder no more than it would without a console
                self._note("rescue_request_closed" if closed is not None else "rescue_request_gone",
                           {"request_id": mine.request_id, "session_id": mine.session_id,
                            "episode_id": mine.episode_id, "by": (closed or {}).get("resolved_by"),
                            "open_now": cur.request_id if cur is not None else None}, None)
            elif closed is not None:
                if cur is None:  # the ladder never climbs down while the station has a request open
                    self.ladder.reset(self.station_id,
                                      f"rescue {mine.request_id} resolved by {closed.get('resolved_by')}")
                self._note("rescue_resolved", {"request_id": mine.request_id, "by": closed.get("resolved_by"),
                                               "how": closed.get("how")}, mine.episode_id)
            else:
                self._note("rescue_request_gone", {"request_id": mine.request_id,
                                                   "open_now": cur.request_id if cur is not None else None},
                           mine.episode_id)
            # a request from another run of this station is not this run's to serve: its asks are not acted on here
            self._claimant, self.open = None, cur if cur is not None and cur.session_id == self.session_id else None
            self._handle("state", None)
            return
        self.open = cur
        if cur.session_id != self.session_id:
            return  # another run's request (this run's alert joined it): its claim and asks are that run's to act on
        claim = (cur.claimed_by, cur.claimed_ns) if cur.state == CLAIMED else None
        if claim != self._claimant:
            if self._claimant is not None:
                self.operator.give_back()
                self._note("rescue_released", {"request_id": cur.request_id, "by": self._claimant[0],
                                               "claimed_now_by": cur.claimed_by}, cur.episode_id)
            if claim is not None:
                self._note("rescue_claimed", {"request_id": cur.request_id, "by": cur.claimed_by}, cur.episode_id)
            self._claimant = claim
            self._handle("state", None)
        for a in look.asks:
            if a["seq"] <= self._seq:
                continue
            self._seq = a["seq"]
            if a["what"] == "takeover":
                self.operator.claimed(cur)
            else:
                self.operator.give_back()
            self._note(f"rescue_{a['what']}_asked", {"request_id": cur.request_id, "by": a["by"], "seq": a["seq"]},
                       cur.episode_id)

    def _report(self, state: str | None) -> None:
        """Write where this station stands to its queue row: the takeover's state (``state``, or the last one the
        operator said), this run's session and the request it serves."""
        if state is not None:
            self._state = state
        o = self.open if self.open is not None and self.open.session_id == self.session_id else None
        self.queue.report(self.station_id, {"state": self._state, "session_id": self.session_id, "console": True,
                                            "request_id": o.request_id if o is not None else None,
                                            "claimed_by": self._claimant[0] if self._claimant else None})

    def _arrived(self, entry: Any) -> None:
        from rplat.rescue.queue import QueueRefused

        try:  # the request the person walked to, and only that one: closed or replaced meanwhile, the claim is refused
            got = self.queue.claim(self.station_id, self.rescuer.name, request_id=entry.request_id)
        except QueueRefused as e:
            self._note("rescue_claim_refused", {"request_id": entry.request_id, "by": self.rescuer.name,
                                                "why": str(e)}, entry.episode_id)
            return
        self.claimed = got
        self._note("rescue_claimed", {"request_id": got.request_id, "by": got.claimed_by}, entry.episode_id)
        if self.operator is not None:
            self.operator.claimed(got)

    def _forget(self, request_id: str) -> None:
        """This desk no longer holds ``request_id``: its claim and its view of the open request, if they are that one
        (a newer request this desk saw is kept)."""
        if self.claimed is not None and self.claimed.request_id == request_id:
            self.claimed = None
        if self.open is not None and self.open.request_id == request_id:
            self.open = None

    def _cancelled(self, entry: Any) -> None:
        """A takeover for request ``entry`` was handed back before the person had the arm (the takeover machine
        cancelled it): no rescue happened. Recorded as that; the request stays as it is, open for a person (the sim
        person's claim is given back at the end of the run, a person at the console resolves or gives back theirs)."""
        self._note("rescue_takeover_cancelled", {"request_id": entry.request_id, "by": entry.claimed_by},
                   entry.episode_id)

    def _back(self, entry: Any) -> None:
        """The person handed back the takeover they took for request ``entry``: that request is resolved, never
        another one the station has open by now. The rescue happened whatever the queue says, so it is recorded
        first. A request someone else closed meanwhile is left closed (said in the session file, nothing held); any
        other refusal (it waits again, or another person has it) raises, and the desk holds System 0."""
        from rplat.rescue.queue import QueueRefused

        if entry.episode_id:
            self.rescued.add(entry.episode_id)
        if self.console:  # the person resolves it, with their label, from the console: the station never does
            self._note("rescue_handed_back", {"request_id": entry.request_id, "by": entry.claimed_by},
                       entry.episode_id)
            return
        try:
            done = self.queue.resolve(self.station_id, self.rescuer.name, "took the arm over and handed it back",
                                      request_id=entry.request_id)
        except QueueRefused as e:
            closed = self.queue.closed(self.station_id, entry.request_id)
            if closed is None:
                raise
            self._forget(entry.request_id)
            self.ladder.reset(self.station_id, f"rescue {entry.request_id} resolved by {closed.get('resolved_by')}")
            self._note("rescue_resolve_skipped", {"request_id": entry.request_id, "by": self.rescuer.name,
                                                  "resolved_by": closed.get("resolved_by"), "why": str(e)},
                       entry.episode_id)
            return
        self._forget(entry.request_id)
        self.ladder.reset(self.station_id, f"rescue {done['request_id']} resolved by {done['resolved_by']}")
        self._note("rescue_resolved", {"request_id": done["request_id"], "by": done["resolved_by"],
                                       "how": done["how"]}, entry.episode_id)


@dataclass
class RescueResult:
    session: Any  # ``rplat.station.loop.SessionResult``
    station: str = ""
    transitions: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)  # ``handover_report`` of the session file
    alerts: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)  # ladder climbs, in-episode and between episodes
    desk: list[dict[str, Any]] = field(default_factory=list)  # what the desk recorded, in order
    labels: list[dict[str, Any]] = field(default_factory=list)  # the failure judge's label per episode
    written: dict[str, list[str]] = field(default_factory=dict)  # episode id -> labels written to the index
    rescued: list[str] = field(default_factory=list)  # episodes a person took over and handed back in
    waiting: dict[str, Any] | None = None  # the station's open request at the end, if it still needs a person
    monitor_us: dict[str, float] = field(default_factory=dict)  # the monitors' cost per tick
    seed: dict[str, Any] = field(default_factory=dict)  # the seeded fault, and when it took hold (station ns)
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.session.to_dict(), "station": self.station, "transitions": self.transitions,
                "handover": self.report, "alerts": self.alerts, "steps": self.steps, "desk": self.desk,
                "labels": self.labels, "written": self.written, "rescued": self.rescued, "waiting": self.waiting,
                "monitor_us": self.monitor_us, "seed": self.seed, "problems": self.problems}


def _costs(ns: Sequence[int]) -> dict[str, float]:
    if not ns:
        return {}
    import numpy as np

    a = np.asarray(ns, dtype=float) / 1e3
    return {"ticks": float(len(a)), "p50": round(float(np.percentile(a, 50)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "max": round(float(a.max()), 2)}


class _CtrlC:
    """SIGINT for one rescue run, on the main thread (elsewhere it changes nothing). While the episodes run a Ctrl-C
    does what it did before (the previous handler: ``KeyboardInterrupt``). Once ``finalizing`` is set (the first
    line of the run's finalization) the run's first Ctrl-C waits: it is noted (``deferred``), the desk close, the
    seal, the index and the labels go on to their end, and then the run ends as interrupted. Any further Ctrl-C (the
    run's second, counting one that ended the episodes) raises at once and sets ``again``, so a person can always
    get out; what was not done by then is named. A held block (``rplat.stop_signals.held``) inside finalization runs
    to its end first and then hands the signal on to this handler; Python runs a signal's handler once however many
    times it came meanwhile, so two presses inside one held block count as one."""

    def __init__(self) -> None:
        self.finalizing = False
        self.count = 0
        self.deferred = False
        self.again = False
        self._prev: Any = None

    def install(self) -> "_CtrlC":
        if threading.current_thread() is threading.main_thread():
            prev = signal.getsignal(signal.SIGINT)
            if callable(prev):  # an ignored Ctrl-C stays ignored; one at SIG_DFL is left alone
                self._prev = prev
                signal.signal(signal.SIGINT, self._handle)
        return self

    def restore(self) -> None:
        if self._prev is not None:
            prev, self._prev = self._prev, None
            signal.signal(signal.SIGINT, prev)

    def _handle(self, signum: int, frame: Any) -> None:
        self.count += 1
        if not self.finalizing:
            self._prev(signum, frame)
            return
        if self.count == 1:
            self.deferred = True  # the writes go on; the run ends interrupted once they have landed
            return
        self.again = True
        raise KeyboardInterrupt("Ctrl-C again while the session was being finished")


def _file_facts(path: Any, rows: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Per episode of the indexed session, from the sealed file: the monitors whose alert it records for the
    episode, and whether a person took the arm over in it (a takeover reached ``correcting`` inside its span)."""
    from rplat.data.session import SessionReader
    from rplat.rescue.takeover import CORRECTING

    out: dict[str, dict[str, Any]] = {r.id: {"alerts": set(), "rescued": False} for r in rows}
    spans = {r.id: (r.start_time_ns, r.end_time_ns) for r in rows}
    for e in SessionReader(path).events():
        d = e["data"] if isinstance(e["data"], Mapping) else {}
        if e["type"] == "monitor_alert" and e["episode_id"] in out and isinstance(d.get("monitor"), str):
            out[e["episode_id"]]["alerts"].add(d["monitor"])
        elif e["type"] == "takeover_transition" and d.get("to") == CORRECTING:
            for ep, (lo, hi) in spans.items():
                if lo is not None and lo <= e["log_time_ns"] and (hi is None or e["log_time_ns"] <= hi):
                    out[ep]["rescued"] = True
    return out


def _label_session(idx: Any, path: Any, session_id: str, task_key: str, judge: Any, res: RescueResult, *,
                   returned: Mapping[str, Any], alerts: Sequence[Any], rescued: set[str]) -> BaseException | None:
    """Label every episode the index holds for ``session_id`` (what the sealed file records), however it ended.
    Facts: its end reason as the file records it, the success signal when ``run_episode`` returned it (else
    unknown), the monitors that fired in it (the file's ``monitor_alert`` events and the tap's own) and whether a
    person took the arm over in it: the file's fact (a takeover reached ``correcting`` in its span), never overridden
    by what the desk saw (``rescued``), which stands in only when the file cannot be read. An episode whose outcome
    stays unknown is flagged ``needs_review``, and one whose label write fails gets that flag on its own.

    Each episode's outcome and labels land whole: the index lock is taken first (a Ctrl-C while another writer has
    it still ends the run), then the writes run in ``stop_signals.held``, so a Ctrl-C meanwhile waits for them and
    is raised after. That interrupt ends the labelling: it is returned (the rest are named unlabelled), never
    raised, so the caller ends the run the one way it ends an interrupt."""
    from rplat import stop_signals
    from rplat.rescue.failure import record_label

    rows = idx.episodes(session_id)
    try:
        facts = _file_facts(path, rows)
        took_in = {r.id for r in rows if facts[r.id]["rescued"]}  # the file's facts decide, whatever the desk saw
    except Exception as e:  # noqa: BLE001 (named; the labels still go on what this run saw itself)
        res.problems.append(f"reading the session file for labels failed: {type(e).__name__}: {e}")
        facts = {r.id: {"alerts": set(), "rescued": False} for r in rows}
        took_in = set(rescued)  # no facts to read: what the desk saw (a take that reached correcting)
    except BaseException as e:  # a second Ctrl-C while reading: nothing labelled yet, named
        res.problems.append(f"interrupted while labelling: episodes {[r.id for r in rows]} are not labelled")
        return e
    labels: list[dict[str, Any]] = []
    for n, row in enumerate(rows):
        ep_id = row.id
        r = returned.get(ep_id)
        outcome = r.outcome if r is not None and r.outcome in ("success", "failure") else None
        fired = sorted(facts[ep_id]["alerts"] | {a.monitor for a in alerts if a.episode_id == ep_id})
        lab = judge.label(ep_id, task_key, {"end_reason": row.end_reason,
                                            "in_tray": None if outcome is None else outcome == "success",
                                            "alerts": fired})
        labels.append(lab.to_dict())
        took = ep_id in took_in
        try:
            with idx.locked(), stop_signals.held():
                res.written[ep_id] = []
                if outcome is not None:
                    idx.set_outcome(ep_id, outcome)
                    res.written[ep_id].append(f"outcome={outcome}")
                res.written[ep_id] += record_label(idx, lab, rescued=took, review=outcome is None)
        except Exception as e:  # noqa: BLE001 (named; flagged for review on its own; the others still go on)
            res.written[ep_id] = res.written.get(ep_id, []) + list(getattr(e, "written", []))
            res.problems.append(f"labelling {ep_id} failed: {type(e).__name__}: {e}")
            if "validity_flag=needs_review" not in res.written[ep_id]:
                try:
                    idx.label_committed(ep_id, "validity_flag", "needs_review")
                    res.written[ep_id].append("validity_flag=needs_review")
                except Exception as e2:  # noqa: BLE001
                    res.problems.append(f"flagging {ep_id} for review failed too: {type(e2).__name__}: {e2}")
        except BaseException as e:  # a Ctrl-C held to the end of this episode's writes: stop here, named
            left = [x.id for x in rows[n:] if x.id not in res.written]  # this one too if it came before its writes
            if left:
                res.problems.append(f"interrupted while labelling: episodes {left} are not labelled")
            res.labels, res.rescued = labels, sorted(took_in)
            return e
    res.labels, res.rescued = labels, sorted(took_in)
    return None


def run_rescue_session(platform: Any, wiring: Any, *, workspace_id: str, queue: Any, ladder: Ladder,
                       rescuer: ScriptedRescuer | ConsoleRescuer | None, settings: Any,
                       stuck_after_s: float | None = None,
                       monitors: Callable[[Any], Sequence[Any]] | None = None, episodes: int = 1, seed: int = 0,
                       episode_s: float = 12.0, steps_per_call: int = 5,
                       leader_waypoints: Sequence[Sequence[float]] = (),
                       leader_speed: float = 0.8, sim_time: bool = False, threaded: bool = True,
                       allow_fakes: bool = False) -> RescueResult:
    """Check the station, then run ``episodes`` episodes of the scripted baseline on a simulated station with the
    monitors watching every tick, into one session file. A monitor alert climbs ``ladder``; a rung that needs a
    person puts the station in ``queue``, and ``rescuer`` (the sim person) claims it and takes the arm over through
    the takeover machine (``rplat.rescue.takeover``, unchanged). Between episodes the failure judge labels each one,
    a failure climbs the ladder (the next episode is the retry) and a rung that needs a person stops the run with the
    station waiting. ``stuck_after_s`` seeds a stuck arm (``StuckSeed``). ``monitors(robot)`` builds the monitors
    (default ``default_monitors`` with the robot's own success signal as ``done``).

    The file is sealed and indexed, then every episode it holds is labelled in the index, however it ended (a stop
    latch, a fault, a takeover timeout, Ctrl-C), from what the file records (``_label_session``), and the handover is
    read back from the file (``handover_report``). A request still open at the end stays in the queue: claimed by the
    sim person but not resolved, it is given back (``release``) so a real person sees it waiting.

    ``rescuer`` a ``ConsoleRescuer``: no sim person; a person at the rescue console claims the request and asks for the
    arm and to hand it back (``_Desk.poll``). Their claim is theirs to resolve or give back: the run never does. Between
    episodes the run does what it does with no console: a request still open (handed back but not resolved, given
    back, still waiting) stops it with the station waiting for a person."""
    from rplat import slots
    from rplat.data.index import Index
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.rescue.failure import FailureJudge
    from rplat.rescue.monitors import MonitorTap, default_monitors
    from rplat.rescue.takeover import Takeover, TakeoverLoop, TakeoverSettings, handover_report
    from rplat.safety import SafetyError, System0
    from rplat.safety.system0 import grant_sim_slack
    from rplat.schema import Event, InitialCondition, new_id
    from rplat.station import calibration as cal
    from rplat.station import health
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation, require_allowed
    from rplat.station.folder import station_folder
    from rplat.station.executor import PolicyError
    from rplat.station.limits import limits_from_profile
    from rplat.station.loop import (
        FILE_FAILED,
        FILE_INDEXED,
        FILE_NOT_INDEXED,
        FILE_UNSEALED,
        LoopSettings,
        RealClock,
        RecordingFailed,
        SessionResult,
        SimClock,
        StationBlocked,
        Stopped,
        abandon_setup,
        end_session,
        ensure_checkpoint,
        ensure_task,
        index_pending,
        index_session,
        jitter,
        own_store,
        raise_interrupt,
        scripted_policy,
    )
    from rplat.station.startpose import StartPoseBlocked

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a whole number >= 1")
    if not isinstance(settings, TakeoverSettings):
        raise ValueError("settings must be a TakeoverSettings")
    if not isinstance(ladder, Ladder):
        raise ValueError("ladder must be a Ladder")
    if rescuer is not None and not isinstance(rescuer, (ScriptedRescuer, ConsoleRescuer)):
        raise ValueError("rescuer must be a ScriptedRescuer, a ConsoleRescuer or None (nobody comes: the station waits "
                         "in the queue)")
    if isinstance(rescuer, ConsoleRescuer) and (sim_time or not threaded):
        raise ValueError("a person at the console acts in real time: run it without sim time, threaded")
    if getattr(queue, "workspace_id", None) != workspace_id:
        raise ValueError(f"the queue is for workspace {getattr(queue, 'workspace_id', None)!r}, the run for "
                         f"{workspace_id!r}")
    require_allowed("robot", "sim6", allow_fakes)
    require_allowed("teleop", "sim_leader", allow_fakes)
    meta, blob = platform.meta, platform.blob
    station = snap.ensure_station(meta, wiring.station, workspace_id, Index(platform.home / "index").locked())
    own_store(meta, station.id)
    folder = station_folder(platform, workspace_id, station.id)
    files = cal.CalibrationFile(folder / "calibration", station.id, workspace_id)
    device_cal = cal.SimCalibrationDevice(folder / "device")
    enrolled = snap.enroll_on_first_use(meta, blob, station, wiring, files, device_cal, allow_fakes,
                                        Index(platform.home / "index").locked())
    expected = snap.current_snapshot(meta, station)
    with SimStation(wiring, allow_fakes) as live:
        report = health.run_check(
            station=wiring.station, expected=expected, found=live.found(), sensors=live.sensors, blob=blob, files=files,
            device=device_cal, live_snapshot=lambda: snap.live_snapshot(
                meta, blob, station, live.found(), device_cal, wiring.control_hz, expected.version,
                safety_profile=live.safety_profile()))
    if not report.passed:
        raise StationBlocked(report)

    skipped: list[str] = []
    caught_up = index_pending(platform, skipped)
    clock: RealClock | SimClock = SimClock() if sim_time else RealClock()
    now_ns = lambda: clock.mono_ns() + clock.offset_ns  # noqa: E731
    rate = float(expected.control_hz)
    sim, leader, writer, desk = None, None, None, None
    try:  # whatever fails while building (Ctrl-C included) leaves no live sim, no connected leader, no session file
        sim = SimStation(wiring, allow_fakes, clock=clock.seconds, camera_worker=clock.real).open()
        robot, sensors = sim.robot, sim.sensors
        limits = limits_from_profile(expected.safety_profile, robot.equipment())
        role = robot.equipment().arms[0].role
        leader = slots.create("teleop", "sim_leader", arm=role, waypoints=leader_waypoints, speed=leader_speed,
                              seed=seed, clock_ns=now_ns)
        leader.connect()
        lo, hi = np.asarray(limits.lo), np.asarray(limits.hi)
        own = [i for i, n in enumerate(limits.joint_order) if n.startswith(f"{role}/")]
        start_pose = np.asarray(expected.safety_profile["start_pose"], dtype=float)[own]
        leader.begin(np.clip(start_pose, lo[own] + 0.02, hi[own] - 0.02).tolist())
        task = ensure_task(meta, workspace_id, Index(platform.home / "index").locked())
        base = scripted_policy(role, rate, 10)
        ck = ensure_checkpoint(meta, task, base, "scripted", steps_per_call, Index(platform.home / "index").locked())
        policy = base if stuck_after_s is None else StuckSeed(base, stuck_after_s)
        session_id = new_id("ses")
        path = platform.home / "sessions" / f"{session_id}.mcap"
        path.parent.mkdir(parents=True, exist_ok=True)
        smeta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station.id,
                            snapshot_id=expected.id, snapshot_digest=expected.digest, mode="sim",
                            planner_adapter="none", started_at_ns=now_ns())
        writer = SessionWriter(path, smeta, clock_ns=now_ns)
        out = SessionResult(session_id, str(path), station.id, expected.id, expected.digest, ck.id, rate,
                            enrolled=enrolled, caught_up=caught_up, catch_up_skipped=skipped)
        holder: dict[str, Any] = {}
        kw: dict[str, Any] = {} if clock.real else {"clock_ns": clock.mono_ns}
        s0 = System0(robot, limits, station_id=station.id, workspace_id=workspace_id, session_id=session_id,
                     teleop=leader, on_event=lambda e: holder["loop"].on_system0_event(e) if "loop" in holder else None,
                     **kw)
        grant_sim_slack(s0, (sensors,))  # every other device on the station: the sim slack needs them all fake
        desk = _Desk(queue=queue, ladder=ladder, station_id=station.id, station=wiring.station, session_id=session_id,
                     rescuer=rescuer, hold=s0.hold, inline=sim_time)
        operator = _RescueOperator(rescuer, desk)  # with no rescuer it never takes the arm; it still pumps the desk
        desk.operator = operator
        mons = list(monitors(robot) if monitors is not None else default_monitors(done=robot.task_success))
        tap = MonitorTap(writer, mons, role, lambda a: desk.post("alert", a))
        machine = Takeover(leader, settings, operator=operator)
        loop = TakeoverLoop(robot=robot, system0=s0, policy=policy, writer=tap, profile=expected.safety_profile,
                            settings=LoopSettings(rate_hz=rate, steps_per_call=steps_per_call, episode_s=episode_s),
                            clock=clock, checkpoint=ck, sensors=sensors, instruction=task.instruction,
                            threaded=threaded, takeover=machine)
        holder["loop"] = loop
        start = [x for r, x in zip(limits.joint_order, loop.start_pose.pose) if r.startswith(f"{role}/")]
    except BaseException:
        abandon_setup(writer, sim, [("disconnecting the leader", leader.disconnect if leader is not None
                                     else (lambda: None))])
        raise
    res = RescueResult(out, station=wiring.station)
    judge = FailureJudge()
    interrupt: BaseException | None = None

    def record(type_: str, data: dict[str, Any], episode_id: str | None) -> bool:
        return loop.w.call("event", type_, data, t_ns=now_ns(), episode_id=episode_id)[0]

    guard = _CtrlC().install()  # from here every exit path closes the desk, seals, indexes and labels
    caught: BaseException | None = None
    try:
        try:
            desk.start(record)
            meta.put(Event(workspace_id=workspace_id, station_id=station.id, type="policy_selected", data={
                "session_id": session_id, "checkpoint_id": ck.id, "policy_adapter": ck.policy_adapter,
                "selected_by": "explicit", "promotion_id": None}))
            loop.setup()
            if stuck_after_s is not None:
                record("fault_seeded", {"fault": "stuck", "after_s": float(stuck_after_s),
                                        "what": "the policy holds the arm where it is until its next reset"}, None)
            for i in range(episodes):
                ic = InitialCondition(seed=seed + i, arm_start={role: start})
                ep = loop.run_episode(ic, source="sim", task_id=task.id, task_version=task.version)
                out.episodes.append(ep)
                if not desk.sync():
                    raise RuntimeError("the rescue desk did not answer within 10 s")
                mine = sorted({a.monitor for a in tap.alerts if a.episode_id == ep.episode_id})
                in_tray = {"success": True, "failure": False}.get(ep.outcome)
                lab = judge.label(ep.episode_id or "ep_unknown", task.key, {"end_reason": ep.end_reason,
                                                                             "in_tray": in_tray, "alerts": mine})
                res.labels.append(lab.to_dict())  # for the climb now; the labels written come from the file, at the end
                o = desk.open_now()
                if o is not None:  # whatever a person at the console did, an open request stops the run here
                    out.stopped = f"station waits for a person: {o.rung}: {o.cause}"
                    break
                if lab.outcome == "success":
                    ladder.reset(station.id, f"episode {ep.episode_id} succeeded")
                    continue
                step = ladder.climb(station.id, f"episode {ep.episode_id}: {lab.tag}: {lab.cause}",
                                    sim_availability(in_episode=False))
                res.steps.append(step.to_dict())
                record("escalation", step.to_dict(), ep.episode_id)
                if step.needs_person:
                    try:
                        desk.ask(step, f"failure_judge:{lab.tag}", ep.episode_id, mid_episode=False)
                    except Exception as e:  # noqa: BLE001 (nothing moves between episodes: the run stops, named)
                        desk.problems.append(f"the queue refused the request: {type(e).__name__}: {e}")
                    out.stopped = f"station waits for a person: {step.rung}: {step.cause}"
                    break
        except (Stopped, StartPoseBlocked, SafetyError, PolicyError, RecordingFailed) as e:
            caught = e  # no call in these handlers: a Ctrl-C cannot land between here and the finally
        except BaseException as e:  # Ctrl-C or anything unexpected: the session is still sealed and indexed first
            interrupt = e
        finally:
            guard.finalizing = True  # first, no call before it: from here the run's first Ctrl-C waits (``_CtrlC``)
        # Finalization. Each step catches what a second Ctrl-C raises in it and the next step still runs, up to the
        # seal; after a second Ctrl-C the index and the labels are skipped and named.
        try:
            desk.close()
        except BaseException as e:  # a second Ctrl-C: the desk is left; the file is still sealed below
            interrupt = interrupt or e
        ended = None
        try:
            ended = end_session(loop, writer, path, [("disconnecting the leader failed", leader.disconnect),
                                                     ("closing the simulator failed", sim.close)])
        except BaseException as e:  # end_session catches its own steps' interrupts; anything past them, named
            interrupt = interrupt or e
        try:
            if caught is not None:
                out.stopped = f"{type(caught).__name__}: {caught}"
            elif interrupt is not None:
                out.stopped = f"interrupted: {type(interrupt).__name__}: {interrupt}".rstrip(": ")
            if ended is None:
                out.file_state = FILE_UNSEALED
            else:
                interrupt = interrupt or ended.interrupt
                if ended.problems:
                    out.stopped = out.stopped or "; ".join(ended.problems)
                closed = ended.closed
                if closed is not None and (closed.record_failure is not None or closed.abandoned):
                    out.stopped = out.stopped or (f"recording failed: {closed.record_failure}; abandoned calls "
                                                  f"{closed.abandoned}")
                out.file_state = FILE_NOT_INDEXED if ended.indexable else FILE_FAILED if ended.failed else FILE_UNSEALED
            res.transitions = list(machine.log)
            res.alerts = [a.to_dict() for a in tap.alerts]
            res.steps = desk.steps + res.steps
            res.desk = list(desk.events)
            res.rescued = sorted(desk.rescued)  # with the takeovers the file holds, once it is labelled (below)
            res.monitor_us = _costs(list(tap.costs_ns))
            if isinstance(policy, StuckSeed):
                res.seed = {"fault": "stuck", "after_s": float(stuck_after_s), "stuck_at_ns": policy.stuck_at_ns}
            res.problems = list(desk.problems)
            if desk.handled != len(tap.alerts):
                res.problems.append(f"{len(tap.alerts)} alerts raised, {desk.handled} reached the rescue desk")
        except BaseException as e:  # a second Ctrl-C while summing up: named below
            interrupt = interrupt or e
        try:
            if desk.claimed is not None and not guard.again:  # the sim person did not finish: a person must see it
                queue.release(station.id, rescuer.name, "the sim person's session ended before the rescue finished",
                              request_id=desk.claimed.request_id)
        except Exception as e:  # noqa: BLE001 (named in the result; the session is still indexed below)
            res.problems.append(f"giving back the claim on {desk.claimed.request_id} failed: {type(e).__name__}: {e}")
        except BaseException as e:  # a second Ctrl-C
            interrupt = interrupt or e
        try:
            if not guard.again:
                open_now = [e for e in queue.open() if e.station_id == station.id]
                res.waiting = open_now[0].to_dict() if open_now else None
        except Exception as e:  # noqa: BLE001 (named in the result; the session is still indexed below)
            res.problems.append(f"reading the queue at the end failed: {type(e).__name__}: {e}")
        except BaseException as e:  # a second Ctrl-C
            interrupt = interrupt or e
        try:
            if guard.again:  # a second Ctrl-C: out now; the file stays sealed for a later run to index
                pass
            elif ended is None or not ended.indexable:
                res.problems.append(f"no episode of this session is labelled: the session file is {out.file_state}")
            else:
                idx = Index(platform.home / "index")
                index_session(platform, path)
                out.file_state = FILE_INDEXED
                # every episode the file holds, however it ended (a stop, a timeout, Ctrl-C): never only those
                # run_episode returned
                stop = _label_session(idx, path, session_id, task.key, judge, res,
                                      returned={ep.episode_id: ep for ep in out.episodes if ep.episode_id},
                                      alerts=list(tap.alerts), rescued=set(desk.rescued))
                if stop is not None:  # a further Ctrl-C while labelling: the run ends now, the rest unlabelled
                    interrupt = interrupt or stop
                else:
                    out.jitter = jitter(path)
                    res.report = handover_report(path, limits.max_step)
        except BaseException as e:
            if isinstance(e, Exception) and interrupt is None:
                raise
            interrupt = interrupt or e
        left = [x for x in (ep.episode_id for ep in out.episodes) if x and x not in res.written]
        if guard.again and (left or out.file_state != FILE_INDEXED):
            why = (f"Ctrl-C again while the session was being finished: the file is {out.file_state}; episodes "
                   f"{left} and any episode run_episode did not return are not labelled")
            res.problems.append(why)
            out.stopped = f"{out.stopped}; {why}" if out.stopped else why
        if guard.deferred and interrupt is None:  # the first Ctrl-C waited for the writes: the run ends interrupted now
            interrupt = KeyboardInterrupt("Ctrl-C while the session was being finished (held until it was sealed, "
                                          "indexed and labelled)")
            out.stopped = out.stopped or f"interrupted: {interrupt}"
        if interrupt is not None:
            raise_interrupt(interrupt, out)
        return res
    finally:
        guard.restore()
