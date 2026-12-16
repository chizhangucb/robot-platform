"""A station that waits for the line: cycle start in, an episode, done out, through the line I/O slot.

The handshake, from the station's side (``LineCycle``):

1. Wait for a rising edge of ``cycle_start``: it must read False, then True. A level already True when the station
   starts waiting (left over from before, or never dropped after the last done) is not a start. With
   ``part_present`` declared, it must read True at the edge, or that start is refused and logged, and the station
   waits for the next one.
2. Right at the edge, the changeover gate (``rplat.fleet.changeover.gate_problems``) for this station and the
   session's task: an open, skipped or cancelled changeover, or a changeover to another task, ends the session
   with the reason, before anything moves.
3. The episode runs (``rplat.station.loop``). Once System 0 has armed, ``done`` is cleared (False). After the last
   tick, still armed, ``done`` is raised (True) and ``count``, if declared, goes up by one. Every write goes through
   System 0 (``line_output``): a real line needs a start token like the arm, and a failed write holds the station.
4. An episode that does not finish (a stop, a fault) raises no done: System 0 is held and writes nothing more. The
   line's own timeout sees it.

No cycle start within ``wait_s`` ends the session (``ended``). Every signal seen or written is logged with the
station's monotonic time and the wall time (``log``) and stored as a ``line_signal`` meta event on the station.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from rplat.safety.system0 import SafetyError

REQUIRED = {"cycle_start": ("in", "bool"), "done": ("out", "bool")}
OPTIONAL = {"part_present": ("in", "bool"), "count": ("out", "int")}
SIGNAL_EVENT = "line_signal"
CYCLE_EVENT = "line_cycle"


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
    log: list[dict[str, Any]] = field(default_factory=list)
    ended: str | None = None  # why the station stopped waiting for the line, if it did
    cycles: int = 0  # cycle starts answered
    s0: Any = None
    task_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.wait_s, bool) or not isinstance(self.wait_s, (int, float)) or not 0 < self.wait_s < 1e6:
            raise ValueError(f"wait_s must be a positive number of seconds, got {self.wait_s!r}")
        if isinstance(self.poll_s, bool) or not isinstance(self.poll_s, (int, float)) or not 0 < self.poll_s <= 1:
            raise ValueError(f"poll_s must be more than 0 and at most 1 s, got {self.poll_s!r}")
        self.specs = check_line(self.line)
        self._low_seen = False  # cycle_start read False since the last answered start
        self._seen_ns: int | None = None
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
        why): no start within ``wait_s``, a line read that fails, or the changeover gate."""
        if self.s0 is None:
            raise LineRefused("bind first: the station does not know its System 0 and task")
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
                try:
                    why = self.gate(self.task_id)
                except Exception as e:  # noqa: BLE001 (a gate that cannot be read is closed)
                    why = [f"the changeover record cannot be read: {type(e).__name__}: {e}"]
                if why:
                    return self._end("changeover gate: " + "; ".join(why))
                self.cycles += 1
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

    @staticmethod
    def _not_int(n: Any) -> None:
        raise TypeError(f"count read {n!r}, not a whole number")

    def _end(self, why: str) -> bool:
        self.ready.clear()
        self.ended = why
        self._log("ended", why=why)
        return False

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
        """System 0 has armed for the episode: clear done, through System 0. Logs motion start's time too."""
        motion = next((e for e in reversed(getattr(self.s0, "events", [])) if e.get("type") == "motion_started"),
                      None)
        t_motion = motion.get("t_ns") if motion else None
        self._log("motion_started", t_motion_ns=t_motion, signal_to_motion_ms=(
            (t_motion - self._seen_ns) / 1e6 if isinstance(t_motion, int) and self._seen_ns is not None else None))
        self._guard("line output done", self.s0.line_output, "done", False)
        self._log("signal", signal="done", value=False)

    def finished(self) -> None:
        """The episode's last tick went out, System 0 still armed: raise done (and count up), through System 0."""
        if "count" in self.specs:
            n = self._guard("reading count", self.line.read, "count")
            if type(n) is not int:
                self._guard("reading count", self._not_int, n)
            self._guard("line output count", self.s0.line_output, "count", n + 1)
            self._log("signal", signal="count", value=n + 1)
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

    The changeover gate runs before anything is set up and again at every cycle start."""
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
    try:
        cycle = LineCycle(line, wait_s, gate=gate, record=meta_recorder(meta, workspace_id, station.id),
                          poll_s=poll_s)
        if simulate:
            sim = SimulatedLine(line, cycles, ready=cycle.ready, timeout_s=max(wait_s, episode_s * 4)).start()
        r = run_sim_session(platform, wiring, episodes=cycles, workspace_id=workspace_id, policy_name=policy_name,
                            checkpoint_id=checkpoint_id, seed=seed, episode_s=episode_s, allow_fakes=allow_fakes,
                            line_cycle=cycle)
    finally:
        if sim is not None:
            sim.stop()
        line.disconnect()
    ended = cycle.ended
    try:
        cycle.flush()
    except Exception as e:  # noqa: BLE001 (said, never dropped: the session itself is sealed and indexed)
        ended = f"{ended + '; ' if ended else ''}storing the line log failed: {type(e).__name__}: {e}"
    return LineSessionResult(r, cycle.cycles, ended, cycle.log, list(sim.raised) if sim else [],
                             sim.error if sim else None)
