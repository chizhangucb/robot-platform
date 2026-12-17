"""A station that waits for the line: cycle start in, an episode, done out, through the line I/O slot.

The handshake, from the station's side (``LineCycle``):

1. Wait for a rising edge of ``cycle_start``: it must read False, then True. A level already True when the station
   starts waiting (left over from before, or never dropped after the last done) is not a start. With
   ``part_present`` declared, it must read True at the edge, or that start is refused and logged, and the station
   waits for the next one.
2. Right at the edge, the changeover gate (``rplat.fleet.changeover.gate_problems``) for this station and the
   session's task: an open, skipped or cancelled changeover, or a changeover to another task, ends the session
   with the reason, before anything moves.
3. The episode starts (``rplat.station.loop``): the policy warms up, then, after the start token, the last checks
   and System 0's start run in one critical section (``arming``): under the index lock, which every changeover
   write takes (``rplat.cli.changeover``), so none lands between the checks and ``System0.start``, whose torque on
   is the first write. The checks: the changeover gate again, then the line again (``cycle_start`` still True, and
   ``part_present`` True if declared): a line that withdrew its start while the station warmed up or waited for
   the lock is not answered. Any of them failing refuses the episode there by name (``GateRefused``): nothing
   armed, nothing written, and the session ends. A changeover written after the lock is let go was opened
   mid-episode: that episode runs to its done. Left open: a changeover written without the lock (the library calls
   with ``lock=None``; the CLI always passes it).

   The lock wait has a deadline, ``LOCK_WAIT_S`` (5 s, ``lock_wait_s``): another process indexing a session on
   the same home holds the lock for well under that, and a line that gives up meanwhile is seen by the line check
   above. Past it, or if the lock cannot be taken at all, the episode is refused by name like a closed gate. The
   wait polls (``Index.locked(timeout_s=...)``), so a stop signal during it ends the run at once. Each motion
   start logs how long the lock took (``lock_wait_ms``).
4. A cycle counts as answered (``cycles``) when System 0 armed for it: when its own record (``motion_started``,
   the event the session file holds) shows a start since the last checks, on every path, an interrupt that lands
   right after the start returned included. Once armed, ``done`` is cleared (False). After the last tick, still
   armed, ``done`` is raised (True) and ``count``, if declared, goes up by one. Every write goes through System 0
   (``line_output``): a real line needs a start token like the arm, and a failed write holds the station. A cycle
   start that never armed (the checks above, a stop latch, a refused start token) is not counted, and the log says
   why it was refused.
5. An episode that does not finish (a stop, a fault) raises no done: System 0 is held and writes nothing more. The
   line's own timeout sees it.

``count`` is a 16-bit counter, 0 to ``COUNT_MAX`` (65535, one Modbus register, the smallest int any line I/O
adapter holds): after 65535 it wraps to 0. A count read outside that range is not this station's counter: the
station holds, as for any failed line step.

No cycle start within ``wait_s`` ends the session (``ended``). Every signal seen or written is logged with the
station's monotonic time and the wall time (``log``) and stored as a ``line_signal`` meta event on the station,
whatever ends the session (a Ctrl-C, SIGTERM, a failed index): ``run_line_session`` stores the rest of the log on
every path out.
"""
from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Callable

from rplat import stop_signals
from rplat.safety.system0 import GateRefused, SafetyError

REQUIRED = {"cycle_start": ("in", "bool"), "done": ("out", "bool")}
OPTIONAL = {"part_present": ("in", "bool"), "count": ("out", "int")}
SIGNAL_EVENT = "line_signal"
CYCLE_EVENT = "line_cycle"
#: the count's top: one 16-bit register (Modbus), which every line I/O adapter's int holds. After it, 0
COUNT_MAX = 0xFFFF
#: the longest the station waits for the index lock before it arms (``arming``); past it the episode is refused
LOCK_WAIT_S = 5.0
#: after a stop signal, the most the station waits for the index lock to index its session before it exits; past
#: it the session stays sealed, not indexed, and the next run indexes it
STOPPED_INDEX_WAIT_S = 1.0


class LineRefused(RuntimeError):
    """The line I/O cannot drive a station; the message says why."""


class LineFault(SafetyError):
    """A line read or write inside an episode failed, after System 0 held: a safety stop, so the session records it
    as stopped and is sealed and indexed like any other stop."""


def check_line(line: Any) -> dict[str, Any]:
    """The line's signals the handshake uses, checked: the required ones exist with their direction and type, and
    an optional one, if declared, has its own. Anything else is refused by name."""
    specs = {s.name: s for s in line.signals()}
    problems = []
    for name, (direction, type_) in (REQUIRED | OPTIONAL).items():
        s = specs.get(name)
        if s is None:
            if name in REQUIRED:
                problems.append(f"no {name!r} signal")
            continue
        if (s.direction, s.type) != (direction, type_):
            problems.append(f"{name!r} is {s.direction} {s.type}, the handshake needs {direction} {type_}")
    if problems:
        raise LineRefused("the line cannot drive a station: " + "; ".join(problems))
    return specs


@dataclass
class LineCycle:
    """The station side of the line handshake, for ``run_sim_session(line_cycle=...)``.

    ``gate(task_id)`` returns why the station may not run a cycle of that task ([] when it may). ``record`` stores
    one log entry (a meta event); a failure to store it ends the wait, since an unlogged signal is not allowed."""

    line: Any
    wait_s: float
    gate: Callable[[str | None], list[str]] = lambda task_id: []
    record: Callable[[dict[str, Any]], None] | None = None
    poll_s: float = 0.001
    clock_ns: Callable[[], int] = time.monotonic_ns
    wall_ns: Callable[[], int] = time.time_ns
    #: the lock every changeover write takes, given the most seconds to wait for it (``Index.locked(timeout_s=)``,
    #: made fresh per use): held from the last checks until System 0 has armed (``arming``). It raises past the
    #: wait (``TimeoutError``). None: no lock (unit tests with a stand-in gate)
    lock: Callable[[float], Any] | None = None
    lock_wait_s: float = LOCK_WAIT_S
    log: list[dict[str, Any]] = field(default_factory=list)
    ended: str | None = None  # why the station stopped waiting for the line, if it did
    cycles: int = 0  # cycle starts answered: System 0 armed for them
    s0: Any = None
    task_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.wait_s, bool) or not isinstance(self.wait_s, (int, float)) or not 0 < self.wait_s < 1e6:
            raise ValueError(f"wait_s must be a positive number of seconds, got {self.wait_s!r}")
        if isinstance(self.poll_s, bool) or not isinstance(self.poll_s, (int, float)) or not 0 < self.poll_s <= 1:
            raise ValueError(f"poll_s must be more than 0 and at most 1 s, got {self.poll_s!r}")
        if (isinstance(self.lock_wait_s, bool) or not isinstance(self.lock_wait_s, (int, float))
                or not 0 < self.lock_wait_s < 1e6):
            raise ValueError(f"lock_wait_s must be a positive number of seconds, got {self.lock_wait_s!r}")
        self.specs = check_line(self.line)
        self._low_seen = False  # cycle_start read False since the last answered start
        self._seen_ns: int | None = None
        #: the cycle a start was taken for (``wait`` returned True), until System 0 arms for it (counted then) or it
        #: is refused (never counted)
        self._pending: int | None = None
        self._gate_ns: int | None = None  # when ``before_arm`` last read the gate (monotonic ns)
        self._lock_wait_ns: int | None = None  # how long ``arming`` waited for the lock, this episode
        #: how many events System 0 had when the last checks passed (``before_arm``): a ``motion_started`` after
        #: that is the start for the pending cycle. None: no start was let go since
        self._mark: int | None = None
        #: set while the station waits with cycle_start seen low (ready for a start); a simulated line waits for it
        self.ready = threading.Event()
        self._unstored: list[dict[str, Any]] = []

    # ------------------------------------------------------------ log

    def _log(self, kind: str, *, cycle: int | None = None, **data: Any) -> dict[str, Any]:
        """One log entry. ``cycle``: the cycle it belongs to (default the current one; a start not yet answered
        names the cycle it would be)."""
        e = {"kind": kind, "cycle": self.cycles if cycle is None else cycle, "t_ns": self.clock_ns(), "wall_ns": self.wall_ns(), **data}
        if self.s0 is not None:
            e["session_id"] = getattr(self.s0, "session_id", None)
        self.log.append(e)
        self._unstored.append(e)
        return e

    def flush(self) -> None:
        """Store the log entries not stored yet (``record``), oldest first. Never while System 0 is armed: a slow
        store would starve the watchdog, so the hooks only append and the wait and the end of the session store.
        Raises what the store raised; what was not stored stays queued."""
        while self._unstored:
            if self.record is not None:
                self.record(self._unstored[0])
            self._unstored.pop(0)

    # ------------------------------------------------------------ run_sim_session hooks

    def bind(self, s0: Any, task_id: str) -> None:
        """System 0 (the only writer of line outputs) and the task this session runs."""
        if getattr(s0, "line", None) is not self.line:
            raise LineRefused("System 0 was built without this line: it could not write done")
        self.s0, self.task_id = s0, task_id

    def wait(self, index: int) -> bool:
        """Block until a cycle start this station may answer (True), or end the session (False, ``ended`` says
        why): no start within ``wait_s``, a line read that fails, or the changeover gate. A True is not yet an
        answered cycle: it counts once System 0 arms for it (``armed``)."""
        if self.s0 is None:
            raise LineRefused("bind first: the station does not know its System 0 and task")
        self.unanswered("the station went back to waiting before System 0 armed for it")
        try:
            self.flush()  # the last cycle's signals, stored before the next start is answered
        except Exception as e:  # noqa: BLE001 (an unlogged signal: no further cycle)
            return self._end(f"storing the line log failed: {type(e).__name__}: {e}")
        deadline = self.clock_ns() + round(self.wait_s * 1e9)
        while True:
            try:
                start = self.line.read("cycle_start")
                if start is not True and start is not False:
                    raise TypeError(f"cycle_start read {start!r}, not True or False")
            except Exception as e:  # noqa: BLE001 (a line that cannot be read answers nothing)
                return self._end(f"reading cycle_start failed: {type(e).__name__}: {e}")
            now = self.clock_ns()
            if not start:
                self._low_seen = True
                self.ready.set()
            elif self._low_seen:
                self._seen_ns = now
                self._low_seen = False
                self.ready.clear()
                self._log("signal", signal="cycle_start", value=True, episode_index=index, cycle=self.cycles + 1)
                if not self._part_present(index):
                    continue
                why = self._gate_closed()
                if why:
                    return self._end(why)
                self._pending = self.cycles + 1
                return True
            if now >= deadline:
                return self._end(f"no cycle start within {self.wait_s:g} s")
            time.sleep(self.poll_s)

    def _part_present(self, index: int) -> bool:
        if "part_present" not in self.specs:
            return True
        try:
            present = self.line.read("part_present")
        except Exception as e:  # noqa: BLE001
            self._log("refused", signal="cycle_start", why=f"reading part_present failed: {type(e).__name__}: {e}",
                      episode_index=index, cycle=self.cycles + 1)
            return False
        if present is not True:
            self._log("refused", signal="cycle_start", why=f"cycle start with part_present {present!r}: no part",
                      episode_index=index, cycle=self.cycles + 1)
            return False
        return True

    def _gate_closed(self) -> str | None:
        """The changeover gate for this session's task, read now: why it is closed, or None when open."""
        try:
            why = self.gate(self.task_id)
        except Exception as e:  # noqa: BLE001 (a gate that cannot be read is closed)
            why = [f"the changeover record cannot be read: {type(e).__name__}: {e}"]
        return "changeover gate: " + "; ".join(why) if why else None

    @staticmethod
    def _bad_count(n: Any) -> None:
        raise ValueError(f"count read {n!r}, not a whole number 0 to {COUNT_MAX}")

    def _end(self, why: str, *, cycle: int | None = None) -> bool:
        self.ready.clear()
        self.ended = why
        self._log("ended", why=why, cycle=cycle)
        return False

    @contextlib.contextmanager
    def arming(self) -> Iterator[None]:
        """Entered by the loop around ``System0.start`` alone, after the policy warm-up and the start token: takes
        the changeover lock (within ``lock_wait_s``), runs the last checks (``before_arm``), and holds the lock until
        the start has returned, so no changeover is written between the last check and the first write (the start's
        torque on). A lock not free in time, or one that cannot be taken, refuses the episode by name
        (``GateRefused``), as a closed gate does. A stop signal during the wait ends it at once (it polls)."""
        self._mark = self._lock_wait_ns = None
        with contextlib.ExitStack() as held:
            if self.lock is not None:
                t0 = self.clock_ns()
                try:
                    held.enter_context(self.lock(self.lock_wait_s))
                except TimeoutError as e:
                    self._refuse(f"the index lock was not free within {self.lock_wait_s:g} s, so the changeover "
                                 f"gate could not be read under it ({type(e).__name__})")
                except Exception as e:  # noqa: BLE001 (a lock that cannot be taken is a closed gate, never a crash)
                    self._refuse(f"the index lock cannot be taken, so the changeover gate could not be read under "
                                 f"it: {type(e).__name__}: {e}")
                self._lock_wait_ns = self.clock_ns() - t0
            self.before_arm()
            yield

    def _refuse(self, why: str) -> None:
        """Refuse this episode before anything arms: the session ends (``ended``), the cycle is not counted."""
        cycle, self._pending, self._mark = self._pending, None, None
        self._end(why, cycle=cycle)
        raise GateRefused([why])

    def before_arm(self) -> None:
        """The last checks before the first write (inside ``arming``, under the lock): the changeover gate again,
        then the line again, last, right before the start: ``cycle_start`` must still read True, and
        ``part_present`` True if declared. Any failing (a changeover opened since the cycle start, a line that
        withdrew its start or lost its part, a read that fails) refuses the episode by name (``GateRefused``, a
        refusal: nothing armed, nothing held) and ends the session (``ended``); that cycle is not counted. Passed,
        the episode is under way for the changeover: one opened from here on runs it to its done."""
        self._gate_ns = self.clock_ns()  # before the read: gate to motion is the most this check can be stale by
        why = ((self._gate_closed() or self._line_withdrew()) if self._pending is not None else
               "no cycle start was taken for this episode (wait first)")
        if why:
            self._refuse(why)
        self._mark = len(getattr(self.s0, "events", ()))  # System 0's start, if it comes, is recorded after this

    def _line_withdrew(self) -> str | None:
        """Why the line no longer asks for the cycle taken (read now), or None while it still does."""
        try:
            start = self.line.read("cycle_start")
        except Exception as e:  # noqa: BLE001 (a line that cannot be read asks for nothing)
            return f"line: reading cycle_start right before arming failed: {type(e).__name__}: {e}"
        if start is not True:
            return (f"line: cycle_start reads {start!r} right before arming (True at the cycle start): the line "
                    "withdrew its start, nothing answered")
        if "part_present" in self.specs:
            try:
                present = self.line.read("part_present")
            except Exception as e:  # noqa: BLE001
                return f"line: reading part_present right before arming failed: {type(e).__name__}: {e}"
            if present is not True:
                return f"line: part_present reads {present!r} right before arming: no part, nothing answered"
        return None

    def _motion_since_mark(self) -> dict[str, Any] | None:
        """System 0's ``motion_started`` for the start let go by the last checks, if it recorded one: what System 0
        actually did, whatever ran or did not run after."""
        if self._mark is None:
            return None
        events = list(getattr(self.s0, "events", ()))[self._mark:]
        return next((e for e in events if isinstance(e, dict) and e.get("type") == "motion_started"), None)

    def _log_motion(self, motion: dict[str, Any] | None, **extra: Any) -> None:
        t_motion = motion.get("t_ns") if motion else None
        timed = isinstance(t_motion, int)
        self._log("motion_started", t_motion_ns=t_motion, signal_to_motion_ms=(
            (t_motion - self._seen_ns) / 1e6 if timed and self._seen_ns is not None else None),
            gate_to_motion_ms=(t_motion - self._gate_ns) / 1e6 if timed and self._gate_ns is not None else None,
            lock_wait_ms=self._lock_wait_ns / 1e6 if self._lock_wait_ns is not None else None, **extra)

    def unanswered(self, why: str) -> None:
        """Settle a cycle start taken and not yet counted, by what System 0 did: armed for it (its own
        ``motion_started`` since the last checks, as when a stop lands right after the start returned, before the
        loop's ``armed`` step), it counts and its motion start is logged with ``why``; never armed (a stop latch, a
        refused start), it is logged as refused with ``why`` and never counted. Nothing when there is none."""
        if self._pending is None:
            return
        cycle, self._pending = self._pending, None
        motion = self._motion_since_mark()
        self._mark = None
        if motion is not None:
            self.cycles = cycle
            self._log_motion(motion, cycle=cycle, note=f"armed; the episode ended before done was cleared: {why}")
        else:
            self._log("refused", signal="cycle_start", why=why, cycle=cycle)

    def close(self, why: str | None, *, interrupted: bool = False) -> str | None:
        """The end of the session, on every path out of it: a cycle start taken that never armed is logged refused
        (``why``), one System 0 armed for is counted (``unanswered``); a session cut short (``interrupted``: a
        Ctrl-C, SIGTERM, a failure after the run) logs its end if nothing did; then the rest of the log is stored.
        Returns why storing failed (what was not stored stays queued), or None."""
        self.unanswered(why or "the session ended before System 0 armed for it")
        if interrupted and self.ended is None:
            self._end(why or "the session ended")
        try:
            self.flush()
        except Exception as e:  # noqa: BLE001 (said by the caller, never dropped)
            return f"storing the line log failed: {type(e).__name__}: {e}"
        return None

    def _guard(self, what: str, fn: Callable[..., Any], *args: Any) -> Any:
        """One line read or System 0 line write inside the episode. Any failure holds System 0 (latch set, nothing
        more sent) and raises a safety stop naming it."""
        try:
            return fn(*args)
        except SafetyError:
            raise  # System 0's own refusal: it has held or was never armed
        except Exception as e:
            why = f"{what} failed: {type(e).__name__}: {e}"
            self.s0.hold(why)
            raise LineFault(why) from e

    def armed(self) -> None:
        """System 0 has armed for the episode: the cycle is answered (counted), and done is cleared, through System
        0. Logs motion start's time too."""
        motion = self._motion_since_mark() or next(
            (e for e in reversed(getattr(self.s0, "events", [])) if e.get("type") == "motion_started"), None)
        with stop_signals.held():  # counted and logged as one: a stop during it lands after
            if self._pending is not None:
                self.cycles, self._pending = self._pending, None
            self._mark = None
            self._log_motion(motion)
        self._guard("line output done", self.s0.line_output, "done", False)
        self._log("signal", signal="done", value=False)

    def finished(self) -> None:
        """The episode's last tick went out, System 0 still armed: raise done (and count up, wrapping after
        ``COUNT_MAX`` to 0), through System 0."""
        if "count" in self.specs:
            n = self._guard("reading count", self.line.read, "count")
            if type(n) is not int or not 0 <= n <= COUNT_MAX:
                self._guard("reading count", self._bad_count, n)
            n = (n + 1) % (COUNT_MAX + 1)
            self._guard("line output count", self.s0.line_output, "count", n)
            self._log("signal", signal="count", value=n)
        self._guard("line output done", self.s0.line_output, "done", True)
        self._log("signal", signal="done", value=True)


class SimulatedLine:
    """The line's side, on a line I/O adapter that can ``inject`` (the fake PLC, a local test server), in a thread:
    raise part_present and cycle_start, wait for done to clear then rise, drop cycle_start, again. Logs when it
    raised each start (``raised``, monotonic ns), for the signal to motion time. For live proofs and tests."""

    def __init__(self, line: Any, cycles: int, *, ready: threading.Event | None = None, timeout_s: float = 60.0,
                 poll_s: float = 0.001, clock_ns: Callable[[], int] = time.monotonic_ns):
        if not line.has("inject"):
            raise LineRefused("a simulated line needs a line I/O adapter that can inject inputs")
        self.line, self.cycles, self.timeout_s, self.poll_s, self.clock_ns = line, cycles, timeout_s, poll_s, clock_ns
        self.ready = ready  # raise each start only once the station waits for it (a LineCycle's ``ready``)
        self.raised: list[int] = []
        self.done_seen: list[int] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="simulated-line", daemon=True)

    def start(self) -> "SimulatedLine":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _until(self, signal: str, value: Any) -> bool:
        deadline = self.clock_ns() + round(self.timeout_s * 1e9)
        while not self._stop.is_set():
            if self.line.read(signal) == value:
                return True
            if self.clock_ns() >= deadline:
                self.error = f"{signal} did not become {value!r} within {self.timeout_s:g} s"
                return False
            time.sleep(self.poll_s)
        return False

    def _station_ready(self) -> bool:
        deadline = self.clock_ns() + round(self.timeout_s * 1e9)
        while not self._stop.is_set():
            if self.ready is None or self.ready.wait(0.05):
                return not self._stop.is_set()
            if self.clock_ns() >= deadline:
                self.error = f"the station did not wait for a cycle start within {self.timeout_s:g} s"
                return False
        return False

    def _run(self) -> None:
        try:
            specs = {s.name for s in self.line.signals()}
            if "part_present" in specs:
                self.line.inject("part_present", True)
            self.line.inject("cycle_start", False)
            for _ in range(self.cycles):
                if not self._station_ready():
                    return
                self.raised.append(self.clock_ns())
                self.line.inject("cycle_start", True)
                # done stays up from the last cycle until the station arms for this one: low first, then up
                if not self._until("done", False) or not self._until("done", True):
                    return
                self.done_seen.append(self.clock_ns())
                self.line.inject("cycle_start", False)
        except Exception as e:  # noqa: BLE001 (reported, never silent)
            self.error = f"{type(e).__name__}: {e}"


def meta_recorder(meta: Any, workspace_id: str, station_id: str) -> Callable[[dict[str, Any]], None]:
    """Store each line log entry as a meta event on the station (``line_signal``)."""
    from rplat.schema import Event

    def record(e: dict[str, Any]) -> None:
        meta.put(Event(workspace_id=workspace_id, station_id=station_id, type=SIGNAL_EVENT,
                       session_id=e.get("session_id"), log_time_ns=e["wall_ns"], data=dict(e)))

    return record


@dataclass
class LineSessionResult:
    session: Any  # rplat.station.loop.SessionResult
    cycles: int
    ended: str | None
    log: list[dict[str, Any]]
    raised_ns: list[int] = field(default_factory=list)  # simulated line: when it raised each cycle start
    line_error: str | None = None

    def signal_to_motion_ms(self) -> list[float]:
        """Per cycle: from the line raising cycle start (simulated line) to System 0's motion start."""
        motions = [e["t_motion_ns"] for e in self.log if e["kind"] == "motion_started" and e.get("t_motion_ns")]
        return [(m - r) / 1e6 for r, m in zip(self.raised_ns, motions)]

    def to_dict(self) -> dict[str, Any]:
        return {"session": self.session.to_dict() if self.session is not None else None, "cycles": self.cycles,
                "ended": self.ended, "line_error": self.line_error, "log": self.log,
                "signal_to_motion_ms": self.signal_to_motion_ms()}


def run_line_session(platform: Any, wiring: Any, line: Any, *, cycles: int, workspace_id: str, wait_s: float,
                     allow_fakes: bool, simulate: bool = False, policy_name: str | None = "scripted",
                     checkpoint_id: str | None = None, episode_s: float = 12.0, seed: int = 0,
                     poll_s: float = 0.001) -> LineSessionResult:
    """Run a simulated station on the line for up to ``cycles`` cycles: one episode per cycle start, done after
    each. ``line`` is a line I/O adapter, not yet connected; it is connected here and disconnected at the end.
    ``simulate``: drive the line's side from this process too (``SimulatedLine``; needs ``inject``).

    The changeover gate runs before anything is set up, again at every cycle start, and again right before System 0
    arms for each cycle's episode, with the line's start, under the index lock (``LineCycle.arming``). The line log
    is stored on every path out, a raise included."""
    from rplat.data.index import Index
    from rplat.fleet import changeover
    from rplat.station import snapshot as snap
    from rplat.station.loop import run_sim_session

    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
        raise ValueError("cycles must be a whole number >= 1")
    meta = platform.meta
    station = snap.ensure_station(meta, wiring.station, workspace_id, Index(platform.home / "index").locked())

    def gate(task_id: str | None) -> list[str]:
        return changeover.gate_problems(meta, workspace_id, station.id, task_id)

    co = changeover.current(meta, workspace_id, station.id)
    if co is not None and co.state != "finished":  # before anything moves or is made; the task is checked per cycle
        raise changeover.ChangeoverRefused("; ".join(gate(co.to_task_id)))
    line.connect()
    sim: SimulatedLine | None = None
    cycle: LineCycle | None = None
    r: Any = None
    out: BaseException | None = None  # what ended the run, when it raised
    unstored: str | None = None
    try:
        cycle = LineCycle(line, wait_s, gate=gate, record=meta_recorder(meta, workspace_id, station.id),
                          poll_s=poll_s,
                          lock=lambda most_s: Index(platform.home / "index", lock_timeout_s=most_s).locked())
        if simulate:
            sim = SimulatedLine(line, cycles, ready=cycle.ready, timeout_s=max(wait_s, episode_s * 4)).start()
        r = run_sim_session(platform, wiring, episodes=cycles, workspace_id=workspace_id, policy_name=policy_name,
                            checkpoint_id=checkpoint_id, seed=seed, episode_s=episode_s, allow_fakes=allow_fakes,
                            line_cycle=cycle, index_wait_s=STOPPED_INDEX_WAIT_S)
    except BaseException as e:
        out = e
        raise
    finally:
        try:
            if sim is not None:
                sim.stop()
        finally:
            try:
                line.disconnect()
            finally:
                # every path out (a Ctrl-C or SIGTERM, a failed index, a failed disconnect) stores the line log: the
                # session it belongs to is sealed and indexed whatever raised
                if cycle is not None:
                    unstored = cycle.close(_why(out) if out is not None else r.stopped if r is not None else None,
                                           interrupted=out is not None)
                    if unstored and out is not None:
                        out.add_note(unstored)
    ended = cycle.ended  # the try returned: the cycle was made
    if unstored:
        ended = f"{ended + '; ' if ended else ''}{unstored}"
    return LineSessionResult(r, cycle.cycles, ended, cycle.log, list(sim.raised) if sim else [],
                             sim.error if sim else None)


def _why(e: BaseException) -> str:
    """What ended a run that raised, for the line log: a Ctrl-C or SIGTERM by name (``SessionInterrupted`` carries
    the run's result and was raised from the interrupt), anything else by its type and message."""
    cause = e.__cause__ if isinstance(e, KeyboardInterrupt) and e.__cause__ is not None else e
    if isinstance(cause, KeyboardInterrupt):
        return f"interrupted: {type(cause).__name__}{': ' + str(cause) if str(cause) else ''}"
    return f"{type(e).__name__}: {e}"
