"""System 0: the one write boundary between every action and the motors of a station."""
from __future__ import annotations

import contextlib
import itertools
import math
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from rplat import stop_signals
from rplat.safety.latch import TRIP, StopLatch
from rplat.safety.limits import SafetyLimits
from rplat.safety.stations import station_parts
from rplat.safety.tokens import SPENT, token_problems
from rplat.safety.watchdog import Watchdog
from rplat.slots import FakeDeviceRefused, Identity, LineIO, Robot, Teleop, is_fake


class SafetyError(RuntimeError):
    """System 0 refused."""


class SafetyPartMissing(SafetyError):
    """A safety part is missing, so System 0 will not run at all."""


class StopLatched(SafetyError):
    """The stop latch is set: nothing moves until a person clears it and motion starts again."""


class NotStarted(SafetyError):
    """No motion was started through the motion gate, or a stop ended it."""


class GateRefused(SafetyError):
    """The motion gate did not pass. ``reasons`` says every check that failed."""

    def __init__(self, reasons: list[str]):
        super().__init__("motion gate refused: " + "; ".join(reasons))
        self.reasons = reasons


class NotAtSafePose(SafetyError):
    """Torque stays on: the arm is not at a verified safe pose."""


#: why a command was changed on its way to the arm, in the order the limits run
CLAMPS = ("joint", "step", "speed", "workspace")

#: torque goes off only on a pose read this recently (``Observation.t``, seconds on the station monotonic clock)
MAX_POSE_AGE_S = 0.25

#: the most joint limit slack a simulated arm may state (``JOINT_LIMIT_SLACK``, joint units); more is refused
MAX_SIM_LIMIT_SLACK = 0.02
#: how long a stop event's listener waits for another thread's arm write to finish with its flight record (held for a
#: few lines, never across I/O): past it the event says undetermined, never a guess, and the listener never hangs
FLIGHT_WAIT_S = 2.0


@dataclass(frozen=True, slots=True)
class Step:
    """One control step: what was asked (commanded) and what was written to the arm (applied). The caller's own
    copies: changing them changes nothing in System 0 or at the arm."""

    commanded: np.ndarray
    applied: np.ndarray
    clamped: tuple[str, ...]  # words from CLAMPS, empty when applied equals commanded
    t_ns: int  # when the write to the arm returned (monotonic ns); the next command's speed limit counts from here
    stale: bool = False  # the deadline had passed at the write: the last applied pose was written, not the target


#: the only clocks a station with a real device runs on; captured at import so a patched ``time`` cannot stand in
_MONOTONIC_NS = time.monotonic_ns
_WALL_NS = time.time_ns  # decides start token expiry


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _holds_bool(x: Any) -> bool:
    """A True or False (Python or numpy) among a caller's numbers: ``np.asarray([True, 0.5])`` reads True as 1.0,
    so a bool is refused by name, never turned into a number."""
    if isinstance(x, np.ndarray):
        return x.dtype.kind == "b"
    try:
        return any(isinstance(v, (bool, np.bool_)) or (isinstance(v, np.ndarray) and v.dtype.kind == "b") for v in x)
    except TypeError:
        return False


#: every System 0 alive in this process by its serial, held weakly (a dead one is dropped by key as a new one is made).
#: Read with ``dict.copy()``, one C call under the interpreter lock: a System 0 made or dropped on another thread
#: meanwhile can neither raise nor be missed (iterating a ``WeakSet`` raised when one was made mid-walk)
_ALL: dict[int, weakref.ref[System0]] = {}
_SERIAL = itertools.count(1)
#: held to arm a System 0, and by ``run_if_none_armed`` for its whole call: no System 0 arms while that runs
_ARMING = threading.Lock()
_NOT_HELD = contextlib.nullcontext()  # ``command`` off the main thread or with no stop handler in place


def run_if_none_armed(fn: Callable[[], None]) -> bool:
    """Run ``fn`` only if no System 0 in this process is armed, and keep every one from arming until it returns.
    False (``fn`` not run) if one is armed. For work that holds the interpreter lock for long (a full garbage
    collection): the stop thread cannot latch meanwhile, so it must never run while anything can move."""
    with _ARMING:
        for ref in _ALL.copy().values():
            s = ref()
            if s is not None and s._armed:
                return False
        fn()
        return True


def grant_sim_slack(s0: "System0", rig: Sequence[object]) -> float:
    """Let ``s0`` adopt a baseline up to its simulated arm's stated ``JOINT_LIMIT_SLACK`` past a joint limit, only
    when every device on the station is a fake: the robot, teleop and line ``s0`` writes to, and ``rig``, every other
    device the caller has attached (sensors, a teleop device System 0 does not write to). Anything else (a real
    device, ``rig`` not a list or tuple, a None in it) leaves the slack 0. Only before motion starts. Returns the
    slack now in force. ``real`` (start tokens, clocks) is never changed by it.

    Each device is asked with the device itself (``is_fake``): its class must say ``FAKE`` and, for a hardware
    adapter's fake, it must run on its fake backend right now. A device that says ``FAKE`` and is not on its fake
    backend is refused by name (``SafetyError``, slack left 0). The rig is kept, and every later baseline asks
    every device again (``_slack_now``): a backend swapped after this call takes the slack away.

    A station path that builds System 0 calls this with its whole rig; one that does not gets no slack."""
    with s0._lock:
        if s0._armed:
            raise SafetyError("the joint limit slack is set before motion starts, never during it")
        s0.rig_fake, s0.limit_slack, s0._rig = False, 0.0, ()
        own = [d for d in (s0.robot, s0.teleop, s0.line) if d is not None]
        if not isinstance(rig, (list, tuple)):
            return 0.0
        try:
            whole = all(d is not None and is_fake(d) for d in (*own, *rig))
        except FakeDeviceRefused as e:
            raise SafetyError(f"no joint limit slack: {e}") from None
        s0._rig = tuple(rig)
        s0.rig_fake = whole
        s0.limit_slack = s0._stated_slack if whole and not s0.real else 0.0
        return s0.limit_slack


class System0:
    """The only object that writes to a station's motors: robot, leader arm and line outputs.

    Parts, all required: limits with a watchdog, forward kinematics when a workspace limit is set, a force reading
    when a force limit is set, and for a station with any real (non-fake) device its station id, workspace id and
    the real clocks (a custom ``clock_ns`` or ``wall_ns`` is for fakes and sim time only).
    A station's stop latch and start token ledger come from ``station_parts(station_id)``, so every System 0 at
    one station shares them. Without a station id (fakes only) the latch is this object's own.
    A simulated arm's joint limit slack is 0 until ``grant_sim_slack`` is given every other device on the station
    and finds the whole rig fake (``rig_fake``). That never changes ``real``, which is about the devices System 0
    writes to (start tokens, clocks).
    Fake or real is asked of each device itself (``rplat.slots.is_fake``), at build and again at every motion gate
    and every baseline: a device that says ``FAKE`` and is not on its fake backend is refused by name, and a device
    that was a fake at build and is not one now refuses the gate until System 0 is built again.

    Use: ``start(token)`` runs the motion gate, then ``command(target)`` per control step returns a ``Step``.
    ``running(token)`` does both and holds on any exception. Hold means: latch set, torque stays on, nothing
    more is sent. Torque goes off only at the verified safe pose (``torque_off``).
    """

    def __init__(self, robot: Robot, limits: SafetyLimits, *, station_id: str | None = None,
                 workspace_id: str | None = None, session_id: str | None = None,
                 teleop: Teleop | None = None, line: LineIO | None = None,
                 fk: Callable[[np.ndarray], Sequence[float]] | None = None,
                 force: Callable[[], float] | None = None,
                 clock_ns: Callable[[], int] = _MONOTONIC_NS, wall_ns: Callable[[], int] = _WALL_NS,
                 on_event: Callable[[dict[str, Any]], None] | None = None):
        missing = []
        if not isinstance(robot, Robot):
            missing.append("robot")
        if not isinstance(limits, SafetyLimits):
            missing.append("safety limits (with the watchdog)")
        if teleop is not None and not isinstance(teleop, Teleop) or line is not None and not isinstance(line, LineIO):
            missing.append("teleop and line I/O must be slot adapters")
        if isinstance(limits, SafetyLimits):
            if limits.workspace is not None and fk is None:
                missing.append("forward kinematics for the workspace limit")
            if limits.max_force is not None and force is None:
                missing.append("force reading for the force limit")
        devices = [d for d in (robot, teleop, line) if d is not None]
        refused: list[str] = []

        def fake(d: object) -> bool:
            try:
                return is_fake(d)
            except FakeDeviceRefused as e:  # never read as real or fake: refused, by name
                refused.append(str(e))
                return False

        fakes = [fake(d) for d in devices]
        if refused:
            missing.append("devices that are what they say (" + "; ".join(refused) + ")")
        self.real = not all(fakes)
        if self.real and not station_id:
            missing.append("station id to check start tokens (a real device is attached)")
        if self.real and not workspace_id:
            missing.append("workspace id to check start tokens (a real device is attached)")
        if self.real and clock_ns is not _MONOTONIC_NS:
            # the watchdog, the speed limit and the stop latch count real time on a real station (ADR 0010)
            missing.append("the monotonic clock (a real device is attached: a custom clock_ns is for fakes only)")
        if self.real and wall_ns is not _WALL_NS:
            # start token expiry is read on this clock: a fake one would let an expired token start a real arm
            missing.append("the wall clock (a real device is attached: a custom wall_ns is for fakes only)")
        stated = 0.0
        robot_fake = bool(devices) and devices[0] is robot and fakes[0]
        if isinstance(robot, Robot) and robot_fake:
            stated = getattr(type(robot), "JOINT_LIMIT_SLACK", 0.0)
            if isinstance(stated, bool) or not isinstance(stated, (int, float)) or not (
                    math.isfinite(stated) and 0 <= stated <= MAX_SIM_LIMIT_SLACK):
                missing.append(f"a joint limit slack in [0, {MAX_SIM_LIMIT_SLACK}] (the simulated arm states "
                               f"{stated!r})")
        if missing:
            raise SafetyPartMissing("System 0 will not run without: " + ", ".join(missing))
        limits.check_within(robot.equipment())

        self.events: list[dict[str, Any]] = []
        self._user_event = on_event or (lambda e: None)
        self._serial = next(_SERIAL)
        if station_id:
            parts = station_parts(station_id)
            self.latch = parts.latch
        else:
            self.latch = StopLatch(clock_ns=clock_ns)
        self.ledger = SPENT  # spent tokens, process wide: no System 0, station or forget_station can drop one
        self.latch.subscribe(self._event)
        stop_signals.on_stop_signal(self._stop_signal)  # a stop signal latches at once, even mid write
        stop_signals.on_scope_end(self._scope_ended)  # and so does the end of the stop scope it armed under
        self.robot, self.teleop, self.line = robot, teleop, line
        self.limits = limits
        self.station_id, self.workspace_id, self.session_id = station_id, workspace_id, session_id
        # a reader with no limit to check against is not used
        self._fk = fk if limits.workspace is not None else None
        self._force = force if limits.max_force is not None else None
        self._clock_ns, self._wall_ns = clock_ns, wall_ns
        self._lock = threading.Lock()
        self._watchdog = Watchdog(limits.watchdog_s, self._watchdog_trip, clock_ns)

        self._lo = _frozen(np.asarray(limits.lo, dtype=float))
        self._hi = _frozen(np.asarray(limits.hi, dtype=float))
        self._max_step = _frozen(np.asarray(limits.max_step, dtype=float))
        self._max_speed = _frozen(np.asarray(limits.max_speed, dtype=float))
        #: the slack a fake arm's class states (``JOINT_LIMIT_SLACK``), checked above; 0 for any other arm
        self._stated_slack = float(stated) if robot_fake else 0.0
        #: every device on the station is a fake: set only by ``grant_sim_slack``, from the whole rig
        self.rig_fake = False
        #: how far past a joint limit the arm may read and still be adopted as a baseline (``_read_pose``): 0 until
        #: ``grant_sim_slack`` finds every device on the station fake. Commands are never given it
        self.limit_slack = 0.0
        self._rig: tuple[object, ...] = ()  # the other devices ``grant_sim_slack`` was given, asked again each time
        self._shape = (len(limits.joint_order),)
        if limits.workspace is not None:
            self._ws_lo = np.asarray(limits.workspace[0], dtype=float)
            self._ws_hi = np.asarray(limits.workspace[1], dtype=float)
        self._leader: np.ndarray | None = None  # leader joint -> index in joint_order
        if teleop is not None and teleop.has("leader_sync"):
            names = list(teleop.action_spec().names)
            order = list(limits.joint_order)
            unknown = [n for n in names if n not in order]
            if unknown:
                raise SafetyPartMissing(f"System 0 will not run without limits for leader joints {unknown}")
            self._leader = _frozen(np.asarray([order.index(n) for n in names], dtype=int))
        self._leader_prev: np.ndarray | None = None
        self._leader_prev_ns = 0
        #: one leader call at a time (``sync_leader``, ``leader_torque``); its I/O runs under this lock, never under
        #: ``_lock``, which ``hold`` takes. Taken before ``_lock``, never after it
        self._leader_lock = threading.Lock()
        self._leader_gen = 0  # bumped whenever ``_leader_prev`` is dropped: a sync in flight then never restores it
        #: the run: bumped whenever motion arms or ends (start, stop, hold). A leader call keeps the run it passed its
        #: gate in and writes nothing once it moved (``_leader_check``)
        self._run = 0

        self._armed = False
        self._trips_at_start = self.latch.trips
        self._held_trips = -1
        #: a hold's record: the check that this stop is not recorded yet and the record, as one step. A hold that
        #: could not take ``_lock`` records without it while the lock holder may record the same stop. Re-entrant: a
        #: hold from a signal handler that runs inside a record on the same thread never waits on itself
        self._record_lock = threading.RLock()
        self._recording = False  # a record is running (read and set only under ``_record_lock``)
        self._prev = _frozen(np.zeros(self._shape))
        self._prev_ns = 0
        self.holds: list[dict[str, Any]] = []
        self.counts = {"commands": 0, "stale": 0, **{c: 0 for c in CLAMPS}}
        #: arm writes started (``robot.act`` called), whether they returned or not: what a recording of this System
        #: 0's commands must hold an applied action for, one each (``rplat.station.loop``)
        self.arm_writes = 0
        #: the number of the stop handler this System 0 armed under (``stop_signals.cover``), None when it armed with
        #: none in place. While it is armed, the end of that handler's scope latches it (``_scope_ended``). Read
        #: only: the control loop checks an episode off the main thread armed under one
        self.stop_scope: int | None = None
        # The write in flight, decided by the write itself (ADR 0007). ``_open``: (number, trips it passed its final
        # gate at) from that gate until ``robot.act`` returns or raises. ``_flown``: (gate trips, end trips, number)
        # of each write the latch was set during, listed as it ends, before ``_open`` is cleared. Both change and
        # are read only under ``_flight_lock``, never held across I/O and never taken on the latch path. A stop
        # signal's listeners read it from the main thread's handler, so it is re-entrant and a reader waits for it
        # at most ``FLIGHT_WAIT_S`` (CHI-1162): a handler that ran inside a holder on its own thread never waits on
        # itself. ``_flight_busy``: a write is changing the record (its gate decision or its end), set and cleared
        # under the lock; a reader that finds it set holds the lock on that same thread and cannot decide yet
        self._flight_lock = threading.RLock()
        self._flight_busy = False
        self._open: tuple[int, int] | None = None
        self._flown: deque[tuple[int, int, int]] = deque(maxlen=16)
        for k, ref in _ALL.copy().items():  # drop the dead by key: one made meanwhile on another thread stays
            if ref() is None:
                _ALL.pop(k, None)
        _ALL[self._serial] = weakref.ref(self)

    # ------------------------------------------------------------ state

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def latched(self) -> bool:
        return self.latch.is_set

    def _event(self, e: dict[str, Any]) -> None:
        if e.get("type") == "stop_latch_set":  # whoever set it: this System 0's own write in flight at that set
            trip = e.get(TRIP)
            e = {k: v for k, v in e.items() if k != TRIP}
            try:
                e["write_in_flight"] = self._flight_at(trip)
            except Exception as err:  # noqa: BLE001 (the file says so: a recording problem, never a guess)
                e["write_in_flight"] = {"undetermined": f"{type(err).__name__}: {err}"}
        self.events.append(e)
        self._user_event(e)

    def _flight_at(self, trip: Any) -> dict[str, int] | None:
        """The arm write of this System 0 in flight when the latch was set with trip number ``trip``: one that passed
        its final gate before that set (at fewer trips) and had not returned by then. The write's own record, under
        its lock: open, or listed as it ended with a set during it.

        Never waits on itself or for long (CHI-1162): the lock is re-entrant, so a stop signal's handler that runs
        this inside a reader on the same thread reads the record as it is (a reader changes nothing); one that runs
        it inside a write's change to the record on the same thread cannot know yet whether that write goes out,
        and raises (the event then says undetermined, never a guess); another thread's write is waited for at most
        ``FLIGHT_WAIT_S``. ``command`` holds stop signals on the main thread, so its handler's listeners run after
        the call, never inside it."""
        if not isinstance(trip, int) or isinstance(trip, bool):
            raise ValueError(f"the stop event carries no trip number ({trip!r})")
        if not self._flight_lock.acquire(timeout=FLIGHT_WAIT_S):
            raise TimeoutError(f"an arm write kept its flight record locked for over {FLIGHT_WAIT_S} s")
        try:
            if self._flight_busy:  # held by this very thread, mid change: a handler ran inside the write gate
                raise RuntimeError("the stop came in while this thread was deciding an arm write: whether it went "
                                   "out is not known yet")
            o = self._open
            if o is not None and o[1] < trip:
                return {"arm_write": o[0]}
            for gate, end, n in reversed(self._flown):
                if gate < trip <= end:
                    return {"arm_write": n}
        finally:
            self._flight_lock.release()
        return None

    def _stop_signal(self, name: str) -> Callable[[], None] | None:
        """A stop signal (Ctrl-C, SIGTERM): set the latch now, from the stop thread or the main thread's handler,
        whatever the control thread is doing. Only the flag: the listeners (the session file's ``stop_latch`` event)
        are told once the write it came in is done."""
        return self.latch._trip(f"operator stop: {name}", "signal").tell

    def _scope_ended(self, gen: int) -> Callable[[], None] | None:
        """The stop scope numbered ``gen`` is ending: if this System 0 armed under it and is armed, set the latch now,
        as a stop signal would (only the flag; the listeners are told after). Plain reads, no lock, no I/O."""
        if self._armed and self.stop_scope == gen:
            return self.latch._trip("the stop scope this System 0 armed under ended while it was armed: no stop "
                                    "signal could reach it", "stop_scope").tell
        return None

    def _set_latch(self, reason: str) -> None:
        tell = self.latch._trip(reason, "system0").tell
        if tell is not None:
            tell()

    # ------------------------------------------------------------ motion gate

    def _read_pose(self) -> tuple[np.ndarray | None, list[str]]:
        """The arm's joints, and why System 0 cannot adopt them as its baseline ([] when it can): readable, inside
        the joint limits, and inside the workspace when one is set. Every baseline (start, after torque on, after a
        scene reset) comes from here, so the workspace fallback "keep the last pose" never keeps an outside pose.

        A simulated arm (every device on the station fake, ``rig_fake``) may read up to ``limit_slack`` past a joint
        limit and still pass: its physics settles a hair past a hard stop when an episode ends with a joint commanded
        to its limit (sim6 and sim7: a few mrad), and the next episode's motion gate must not refuse it for that. The
        slack is the arm's own stated ``JOINT_LIMIT_SLACK``, at most ``MAX_SIM_LIMIT_SLACK``; with any real device it
        is 0, so a real arm's limits are never loosened. The baseline is the pose clipped onto the limits (the stop
        the joint rests against), so the step and speed limits count from a pose inside them and the final clip never
        adds motion past ``max_speed``; nothing is ever sent past a limit, a stale hold included.

        The baseline itself passes every pose check the gate makes, on that exact pose: inside the joint limits with
        no slack, and inside the workspace. Clipping can move a pose out of the workspace (the workspace fallback
        then keeps it and sends it), so a clipped baseline outside it is refused by name, as is the reading."""
        try:
            q = np.array(self.robot.observe().joints, dtype=float)
        except Exception as e:  # noqa: BLE001 (any failure to read the arm keeps it still)
            return None, [f"cannot read the arm: {type(e).__name__}: {e}"]
        if q.shape != self._shape or not np.all(np.isfinite(q)):
            return None, [f"arm reads {q.shape} values or NaN or infinity, limits need {self._shape}"]
        limit_slack = self._slack_now()
        past = np.maximum(self._lo - q, q - self._hi)
        if np.any(past > limit_slack):
            bad = [n for n, p in zip(self.limits.joint_order, past) if p > limit_slack]
            slack = f" (more than the simulated arm's slack {limit_slack})" if limit_slack else ""
            return None, [f"arm is outside its joint limits at {bad}{slack}: a person moves it back first"]
        base = np.minimum(np.maximum(q, self._lo), self._hi)  # the pose adopted; equal to q with no slack
        if not (np.all(np.isfinite(base)) and np.all(base >= self._lo) and np.all(base <= self._hi)):
            return None, ["the baseline (the reading clipped onto the joint limits) is not inside them"]
        if self._fk is not None:
            checks = [(q, "arm is outside the workspace: a person moves it back first")]
            if np.any(base != q):
                checks.append((base, "the baseline System 0 would adopt (the reading clipped onto the joint limits) "
                                     "is outside the workspace: a person moves the arm back first"))
            for pose, why in checks:
                try:
                    inside = self._in_workspace(pose)
                except Exception as e:  # noqa: BLE001
                    return None, [f"forward kinematics failed: {type(e).__name__}: {e}"]
                if not inside:
                    return None, [why]
        return _frozen(base), []

    def _devices(self) -> list[object]:
        return [d for d in (self.robot, self.teleop, self.line) if d is not None]

    def _devices_now(self) -> tuple[bool, list[str]]:
        """(any device System 0 writes to is real now, why its devices are not what they were at build), each device
        asked now (``is_fake`` with the device): a backend or class swapped since build is seen here."""
        problems, real = [], False
        for d in self._devices():
            try:
                real |= not is_fake(d)
            except FakeDeviceRefused as e:
                problems.append(str(e))
                real = True
        if real and not self.real:
            problems.append("a device that was a fake when System 0 was built is not one now: build System 0 again "
                            "(a real device needs a station, a workspace, the real clocks and a start token)")
        return real, problems

    def _slack_now(self) -> float:
        """The joint limit slack in force now: ``limit_slack`` only while every device on the station, System 0's own
        and the rig ``grant_sim_slack`` was given, is still a fake when asked now; else 0."""
        if not self.limit_slack:
            return 0.0
        try:
            whole = all(is_fake(d) for d in (*self._devices(), *self._rig))
        except FakeDeviceRefused:
            whole = False
        return self.limit_slack if whole and not self.real else 0.0

    def gate_problems(self, token: object = None) -> list[str]:
        """Every reason motion cannot start now; [] when the gate passes. Changes nothing, spends nothing."""
        out = []
        real, why = self._devices_now()
        real = real or self.real
        out += why
        if self.latch.is_set:
            out.append(f"stop latch is set ({self.latch.reason})")
        if self._armed:
            out.append("motion is already started")
        if self._watchdog.alive:
            out.append("watchdog from an earlier start is still running")
        out += self._read_pose()[1]
        if self._force is not None:
            try:
                f = float(self._force())
                if not (math.isfinite(f) and abs(f) <= self.limits.max_force):  # magnitude: a push and a pull both count
                    out.append(f"force {f} N is over the limit {self.limits.max_force} N")
            except Exception as e:  # noqa: BLE001
                out.append(f"cannot read force: {type(e).__name__}: {e}")
        if real and token is None:
            out.append("a real device needs a start token from a person at the station (ADR 0005)")
        if real:
            # a token spent here must be seen as spent by every process of this station: its own store, not
            # memory and not another platform's database
            out += self.ledger.store_problems(self.station_id)
        if token is not None:
            out += token_problems(token, station_id=self.station_id, now_ns=self._wall_ns(), ledger=self.ledger,
                                  workspace_id=self.workspace_id, session_id=self.session_id)
        return out

    def start(self, token: object = None) -> None:
        """Run the motion gate. On pass, spend the token, turn torque on and arm the watchdog.

        A stop that lands at any point during start (set from another thread, a button, a hold, which never waits
        for the lock) cancels it: start raises StopLatched and nothing is armed; one before the torque write
        writes nothing. Anything failing after the token
        is spent (a bus error, an event listener) holds and re-raises.
        """
        with self._lock:
            trips = self.latch.trips  # before every check: a stop from here on cancels this start
            problems = self.gate_problems(token)
            if problems:
                raise GateRefused(problems)
            if token is not None and not self.ledger.consume(token.id, token.expires_at_ns, self._wall_ns()):
                raise GateRefused(["start token was already used"])
            try:
                real, why = self._devices_now()  # again, right before the first write: the gate's checks ran code
                if why or (real and token is None):
                    raise GateRefused(why or ["a real device needs a start token from a person at the station"])
                torque = self.robot.has("torque_control")  # before the last check: nothing but the write after it
                if self._stopped_since(trips):  # a stop since the gate (a hold no longer waits for this lock)
                    raise StopLatched(f"stop during start: {self.latch.last_reason}; nothing written")
                if torque:
                    self.robot.set_torque(True)
                q, problems = self._read_pose()  # again, after torque on: the arm may have settled
                if problems:
                    raise GateRefused(problems)
                now = self._clock_ns()
                self._prev, self._prev_ns = q, now
                self._leader_prev = None
                self._leader_gen += 1
                self._run += 1
                self._trips_at_start = trips
                with _ARMING:  # never while ``run_if_none_armed`` runs
                    # the stop handler it arms under, then armed, then that handler still in place: a scope ending
                    # meanwhile either sees it armed and latches it, or is seen here (``stop_signals``)
                    self.stop_scope = gen = stop_signals.cover()
                    self._armed = True
                    lost = gen is not None and not stop_signals.covered(gen)
                if lost:  # the scope ended, or a stop signal came in under it (``stop_signals.covered``)
                    self._set_latch("the stop scope ended, or a stop signal came in under it, as motion started: "
                                    "nothing arms under it")
                self._watchdog.arm(now)
                self._event({"type": "motion_started", "token": getattr(token, "id", None), "t_ns": now})
            except BaseException as e:
                self._hold(f"start failed: {type(e).__name__}: {e}")
                raise
            if self._stopped_since(trips):
                self._end_start(self.latch.last_reason)
                raise StopLatched(f"stop during start: {self.latch.last_reason}")

    def stop(self) -> None:
        """Normal end of motion. Torque stays on; the arm keeps its last applied pose."""
        with self._lock:
            if self._armed:
                self._armed = False
                self._run += 1
                self._watchdog.disarm()
                self._event({"type": "motion_stopped", "t_ns": self._clock_ns()})

    @contextlib.contextmanager
    def running(self, token: object = None) -> Iterator["System0"]:
        """Start, yield, stop. Any exception, Ctrl-C included, holds: latch set, torque on, nothing sent.
        A start that fails after spending its token has already held."""
        self.start(token)
        try:
            yield self
        except BaseException as e:
            self.hold(f"abnormal exit: {type(e).__name__}: {e}")
            raise
        self.stop()

    # ------------------------------------------------------------ hold and latch

    def hold(self, reason: str) -> None:
        """Stop sending, keep torque on, set the latch. Safe from any thread, any number of times.

        The latch is set first, lock free and with no I/O, as a stop signal sets it (``_stop_signal``): a caller
        commanding back to back holds the command lock almost all the time, and a stop that waited for it waited
        up to a quarter of the watchdog time while thousands of writes went out (CHI-1130). Every write checks the
        latch's trip count at its final gate, so none starts after this set. The listeners (the session file's
        ``stop_latch`` event) are told next, still before the lock, so the event is in the file as soon as it can be.
        Then the lock, to end the start, even if a listener raised (an interrupt while the event is written); if the
        lock stays busy (a write or a start stuck in bus I/O, or commands still coming), the watchdog is stopped
        lock free and the lock holder ends the start itself when it next checks the latch.

        It ends only a start from before the set it belongs to (``StopLatch._trip``): if a person cleared the latch
        and started again while this hold's listeners ran (a slow session file write), or while it was still on its
        way to the latch (it joins the set that person cleared), that new start is not this hold's to end."""
        mine = None
        try:  # an interrupt as the latch is set still ends the start below
            trip = self.latch._trip(reason, "system0")
            mine = trip.number  # the set it belongs to (made or joined): a start at or past it came after that set
            if trip.tell is not None:
                trip.tell()
        finally:
            if mine is None:  # interrupted before the latch said which set: the latest, which is at or past this hold's
                mine = self.latch.trips
            if self._lock.acquire(timeout=max(self.limits.watchdog_s / 4, 0.01)):
                try:
                    if self._trips_at_start < mine:
                        self._end_start(reason)
                finally:
                    self._lock.release()
            else:  # without the lock: a person may clear and start again meanwhile, and that run is not this hold's
                stop_watchdog = self._watchdog.stopper()  # first: a start after this arms a watchdog it never stops
                if self._trips_at_start < mine:  # start sets its count before it arms its watchdog
                    stop_watchdog()
                    if self._armed and self._trips_at_start < mine:  # a run armed since reads a count past mine
                        self._record_hold(reason)

    def _hold(self, reason: str) -> None:
        """``hold`` for a caller that holds the lock: the latch, the listeners, then the end of the start, which
        runs even if a listener raised (an interrupt while the event is written), so the start never stays armed."""
        try:
            tell = self.latch._trip(reason, "system0").tell
            if tell is not None:
                tell()
        finally:
            self._end_start(reason)

    def _end_start(self, reason: str) -> None:
        """Stop sending without touching torque. Records a hold when motion was started. Caller holds the lock."""
        was_armed = self._armed
        self._armed = False
        self._run += 1
        self._leader_prev = None
        self._leader_gen += 1
        self._watchdog.disarm()
        if was_armed:
            self._record_hold(reason)

    def _record_hold(self, reason: str) -> None:
        with self._record_lock:
            if self._recording:
                return  # re-entered on this thread (a signal handler's hold): the record running below is this stop's
            self._recording = True
            try:
                trips = self.latch.trips
                if trips == self._held_trips:
                    return  # this stop is recorded already
                self._held_trips = trips
                now = self._clock_ns()
                self.holds.append({"reason": reason, "t_ns": now, "last_command_ns": self._prev_ns,
                                   "silence_s": (now - self._prev_ns) / 1e9, "torque": "on"})
            finally:
                self._recording = False

    def _watchdog_trip(self, silence_s: float) -> None:
        if math.isnan(silence_s):
            self.hold("watchdog failed: its own check raised")
        else:
            self.hold(f"watchdog: no command for {silence_s:.3f} s (limit {self.limits.watchdog_s} s)")

    def clear_latch(self, by: Identity) -> None:
        """A person clears the latch. Motion needs a new start (and for a real station a new token) after."""
        self.latch.clear(by)

    def _stopped_since(self, trips: int) -> bool:
        """Whether the latch was set since its count read ``trips``, or is set now: the count first, then the flag,
        so a set between the two reads is seen by the second. One store sets both (``StopLatch``); every gate reads
        both anyway, so no gate passes while the latch is set, whatever the count says."""
        return self.latch.trips != trips or self.latch.is_set

    def _refuse(self) -> None:
        """Raise why nothing may be written now. A latch set since start ends the start, even if cleared since."""
        if self._armed and self._stopped_since(self._trips_at_start):
            self._end_start(self.latch.last_reason)
        if self.latch.is_set:
            raise StopLatched(self.latch.reason)
        raise NotStarted("start motion through the motion gate first")

    # ------------------------------------------------------------ the write path

    def _in_workspace(self, q: np.ndarray) -> bool:
        p = np.asarray(self._fk(q), dtype=float)
        return p.shape == (3,) and bool(np.isfinite(p).all()) and not ((p < self._ws_lo).any() or (p > self._ws_hi).any())

    def _write_gate(self, now: int) -> None:
        """The one check before every write, on every path (arm, scene reset, leader, line), with the lock held.
        Runs at entry and again right before the write, after any slow callback.

        Refuses when the latch tripped since start or motion is not started; holds when the watchdog thread is not
        running or when the last arm command is older than the watchdog time, even if the thread has not woken yet.
        On a fake rig it also holds when a device is not the fake it was at build (``is_fake`` asked now).
        """
        if self._stopped_since(self._trips_at_start) or not self._armed:
            self._refuse()
        self._device_gate()
        if not self._watchdog.alive:
            self._hold("watchdog is not running")
            raise StopLatched(self.latch.reason)
        if self._watchdog.expired(now):  # the watchdog thread's own rule (at or past the timeout)
            silence = now - self._watchdog.last_ns
            self._hold(f"watchdog: no command for {silence / 1e9:.3f} s (limit {self.limits.watchdog_s} s)")
            raise StopLatched(self.latch.reason)

    def _device_gate(self) -> None:
        """On a fake rig every write asks its devices again, so a swap since the gate is caught here: it holds and
        raises. Caller holds the lock."""
        if not self.real:
            real, why = self._devices_now()
            if real or why:
                reason = "a device is not the fake it was at build: " + "; ".join(why or ["it is real now"])
                self._hold(reason)
                raise StopLatched(reason)  # by name, even when the hold joined a latch already set

    def _final_gate(self) -> None:
        """The latch, read again as the last step before a scene reset or a line write (the arm's write has its own,
        ``command``): a hold sets the latch without waiting for the lock, so a stop since ``_write_gate`` refuses
        here and nothing is written. Caller holds the lock."""
        if self._stopped_since(self._trips_at_start):
            self._refuse()

    def _end_if_stopped(self) -> None:
        """After a write: a latch set while it ran ends the start now, as ``command`` does, so a hold that could not
        take the lock never leaves System 0 armed behind a call that returned. Caller holds the lock."""
        if self._armed and self._stopped_since(self._trips_at_start):
            self._end_start(self.latch.last_reason)

    def _as_target(self, target: Any) -> np.ndarray:
        try:
            arr = np.asarray(target)
        except (TypeError, ValueError) as e:
            arr, why = None, f"command is not a vector of numbers: {e}"
        else:
            why = ""
            if arr.dtype.kind not in "iuf" or arr.shape != self._shape:
                why = f"command is {arr.dtype} {arr.shape}, limits need numbers {self._shape}"
            elif _holds_bool(target):
                why = "command holds True or False, not a number"
            elif not np.isfinite(arr).all():
                why = "command holds NaN or infinity"
        if why:
            self._hold(why)
            raise ValueError(why)
        return arr.astype(float)  # always a copy: the caller's array is never ours

    def command(self, target: Sequence[float], *, deadline_ns: int | None = None) -> Step:
        """Check one target against every limit and write the result to the arm.

        ``deadline_ns`` (System 0's clock, like ``Step.t_ns``): the last moment the target may go out. The clock is
        read again as the very last step before the write, after every check; at or past the deadline the target is
        refused and the last applied pose is written instead (a hold that keeps the watchdog fed), returned with
        ``stale`` set. Without it, nothing changes (API version 1 behaviour).

        In order: joint limits clamp, the step limit and the speed limit clamp toward the last applied command, a
        target outside the workspace keeps the last applied pose, then a final clip to the joint limits. A wrong
        shape, non-numbers, NaN or infinity, a failing forward kinematics or force read, a force over the limit
        or a failed write holds and raises. The robot gets its own copy, System 0 keeps a read-only one, and the
        returned ``Step`` holds the caller's own copies.

        On the main thread with a stop handler in place the call is held (``stop_signals.held``): a stop signal
        during it latches at once, as anywhere, and its follow-ups (the listeners, which read this write's flight
        record) and its interrupt run once the call is done, never inside it, where the handler would wait on the
        record this thread holds (CHI-1162). The arm write and the force read are device calls
        (``stop_signals.device_call``): one that does not answer is cut short by the interrupt
        ``stop_signals.CUT_SHORT_S`` after the signal, or at once on a second stop signal, so a stuck bus never
        keeps a Ctrl-C from ending the run; the write is then listed as in flight at that stop, and the listeners
        still run only as the call unwinds.
        """
        hold = stop_signals.handler_here()
        with stop_signals.held() if hold else _NOT_HELD, self._lock:
            now = self._clock_ns()
            self._write_gate(now)
            cmd = self._as_target(target)
            if deadline_ns is not None and (isinstance(deadline_ns, (bool, np.bool_))
                                            or not isinstance(deadline_ns, (int, np.integer))):
                why = f"deadline_ns is {deadline_ns!r}, not a whole number of ns"
                self._hold(why)
                raise ValueError(why)
            deadline_ns = None if deadline_ns is None else int(deadline_ns)  # a numpy whole number, read exactly
            lo, hi, prev = self._lo, self._hi, self._prev
            clamped = []
            a = np.minimum(np.maximum(cmd, lo), hi)
            if (a != cmd).any():
                clamped.append("joint")
            d = a - prev
            ms = self._max_step
            dc = np.minimum(np.maximum(d, -ms), ms)
            if (dc != d).any():
                clamped.append("step")
                d = dc
            dt = (now - self._prev_ns) * 1e-9
            sp = self._max_speed * (dt if dt > 0 else 0.0)
            dc = np.minimum(np.maximum(d, -sp), sp)
            if (dc != d).any():
                clamped.append("speed")
                d = dc
            if clamped and clamped[-1] != "joint":
                a = prev + d
            if self._fk is not None:
                try:
                    ok = self._in_workspace(a)
                except Exception as e:  # noqa: BLE001
                    self._hold(f"forward kinematics failed: {type(e).__name__}: {e}")
                    raise StopLatched(self.latch.reason) from e
                if not ok:
                    clamped.append("workspace")
                    a = prev
            a = np.minimum(np.maximum(a, lo), hi)  # final clip: nothing past a joint limit, whatever came before
            if not np.isfinite(a).all():
                self._hold("applied action is not finite")
                raise StopLatched(self.latch.reason)
            if self._force is not None:
                try:
                    with stop_signals.device_call() if hold else _NOT_HELD:  # a held stop may cut a stuck read short
                        f = float(self._force())
                except Exception as e:  # noqa: BLE001
                    self._hold(f"cannot read force: {type(e).__name__}: {e}")
                    raise StopLatched(self.latch.reason) from e
                if not (math.isfinite(f) and abs(f) <= self.limits.max_force):  # magnitude: a push and a pull both count
                    self._hold(f"force {f} N is over the limit {self.limits.max_force} N")
                    raise StopLatched(self.latch.reason)
            _frozen(a)
            t_write = self._clock_ns()
            self._write_gate(t_write)  # again: a stop or a watchdog trip during fk or force wins
            stale = deadline_ns is not None and t_write >= deadline_ns  # nothing after this read but the write
            if stale:
                a, clamped = _frozen(prev.copy()), []
            n = self.arm_writes + 1
            gate = -1
            try:  # from the final gate on, however the write ends (an interrupt included) it stops being open
                # A held stop may cut a stuck bus short (``device_call``). Entered before the gate, so from the gate
                # to the write there is no more code than without it: a stop that latches as the gate passes finds
                # the write already on its way no more often. A cut before the write starts names it in flight
                # anyway (it never went out: the safe side), and never lands in ``_refuse``.
                with stop_signals.device_call() if hold else _NOT_HELD:
                    with self._flight_lock:  # the final gate on the latch, and this write marked open, as one step
                        try:
                            self._flight_busy = True  # inside the try: an interrupt right after it never leaves it set
                            gate = self.latch.trips
                            passed = gate == self._trips_at_start and not self.latch.is_set  # the count, then the flag
                            if passed:
                                self._open = (n, gate)
                        finally:
                            self._flight_busy = False
                    if passed:
                        self.arm_writes = n  # before the call: a write that raises part way may still have reached it
                        try:
                            self.robot.act(a.copy())  # the robot's own copy: converting it in place changes nothing
                        except BaseException as e:
                            self._hold(f"write failed: {type(e).__name__}: {e}")
                            raise
                if not passed:
                    self._refuse()  # a stop since the gate above: nothing goes out, nothing is named
            finally:
                with self._flight_lock:  # a set during the write is listed before the write stops being open
                    try:
                        self._flight_busy = True
                        if self._open is not None:  # this write passed its gate
                            end = self.latch.trips
                            if end != gate:
                                self._flown.append((gate, end, n))
                    finally:
                        self._open = None
                        self._flight_busy = False
            self._prev = a
            # Speed for the next command counts from when this write returned, never earlier: the robot took it
            # somewhere inside the call, so the real gap between two receipts is never shorter than the next dt.
            # Time in fk, force or a slow bus write is never speed budget.
            done = self._clock_ns()
            self._prev_ns = done
            # the watchdog counts from when the write started, and a write that returned past the timeout never
            # feeds it: the watchdog had expired before this command reached the arm, so it latches instead
            if not self._watchdog.feed(t_write, done):
                self._hold(f"watchdog: the write returned {(done - t_write) / 1e9:.3f} s after it started, past "
                           f"the watchdog time {self.limits.watchdog_s} s")
                raise StopLatched(self.latch.reason)
            if self._stopped_since(self._trips_at_start):
                self._end_start(self.latch.last_reason)  # a stop landed during the write: no write after it
            c = self.counts
            c["commands"] += 1
            c["stale"] += stale
            for k in clamped:
                c[k] += 1
            return Step(cmd, a.copy(), tuple(clamped), done, stale)

    # ------------------------------------------------------------ scene reset, leader arm and line outputs

    def scene_reset(self, initial_condition: Any = None) -> None:
        """Reset a simulated or replayed scene (the robot's ``reset_scene``). Never on a real arm: a real arm moves by command or by a person."""
        try:
            fake = is_fake(self.robot)
        except FakeDeviceRefused as e:
            raise SafetyError(f"no scene reset: {e}") from None
        if not fake:
            raise SafetyError("a real arm is not reset by teleport; move it with commands or by hand")
        with self._lock:
            self._write_gate(self._clock_ns())
            self._final_gate()
            try:
                self.robot.reset_scene(initial_condition)
                q, problems = self._read_pose()
            except BaseException as e:
                self._hold(f"reset failed: {type(e).__name__}: {e}")
                raise
            if problems:
                self._hold("after reset: " + "; ".join(problems))
                raise StopLatched(self.latch.reason)
            self._prev, self._prev_ns = q, self._clock_ns()
            self._end_if_stopped()

    def leader_torque(self, on: bool) -> None:
        """Power the leader arm on or off (takeover). ``on`` is exactly True or False: anything else (``"off"``, 0, a
        numpy bool) is refused before the gate and writes nothing. The leader write runs outside the lock ``hold``
        takes (``_leader_io``): a stalled leader never delays a stop.

        Off has the arm's latch and start rules: refused while latched or not started, and a stop, or a stop and a
        new start, after the gate refuses it (``_leader_check``).

        On is the safe direction and is taken while latched and while not started too (ADR 0022): a person who
        holds a leader with its torque off may let go once the run ends, and a leader with no hand and no torque
        falls. Torque on holds the leader where it is (the adapter sets each goal to the present pose first), so it
        moves nothing. During a run the write gate still runs first and its holds stand (a dead or expired
        watchdog); only its refusal no longer stops the on write. A device that is not the fake it was at build
        still refuses it. A failed write, on or off, holds, as any failed leader write does, and is always recorded
        as a ``leader_torque_failed`` event naming ``on``: a hold that joins a latch already set (one set before the
        call, or by a stop that lands as it fails) records nothing new."""
        if type(on) is not bool:
            raise ValueError(f"leader torque is True or False, got {on!r}: refused, nothing written")
        with self._leader_lock:
            with self._lock:
                try:
                    self._write_gate(self._clock_ns())
                except (StopLatched, NotStarted):
                    if not on:
                        raise
                    self._device_gate()  # on, outside a run: still never to a device swapped since build
                if self.teleop is None:
                    raise SafetyError("no teleop device is attached to System 0")
                self._leader_prev = None  # read the leader again before the next sync: a person may have moved it
                self._leader_gen += 1
                run = (self._run, self._trips_at_start)
            failed = {"type": "leader_torque_failed", "on": on}
            # on: no ``_leader_check``, a stop since the gate never keeps the leader limp
            self._leader_io(run, f"leader torque {'on' if on else 'off'}", "leader torque failed",
                            self.teleop.torque_leader, on, check=not on, failed=failed)

    def sync_leader(self, values: Sequence[float]) -> tuple[float, ...]:
        """Move the leader toward ``values`` (its action spec order) under the arm's joint, step and speed limits.
        Call it every control step until it arrives. Returns what was sent.

        The gate, the checks and the limits run under the lock, with no I/O; the leader read (the first sync after
        a start or a torque change) and the write run outside it (``_leader_io``), so a stalled leader never delays
        a hold or a stop. The call keeps the run it passed its gate in: a stop, or a stop and a new start, before the
        read or the write, or while the read is out, refuses it and nothing of it is written (``_leader_check``)."""
        with self._leader_lock:
            with self._lock:
                now = self._clock_ns()
                self._write_gate(now)
                if self.teleop is None or self._leader is None:
                    raise SafetyError("no leader arm with leader_sync is attached to System 0")
                idx = self._leader
                lo, hi = self._lo[idx], self._hi[idx]
                try:
                    t = np.asarray(values)
                    ok = (t.dtype.kind in "iuf" and t.shape == idx.shape and bool(np.isfinite(t).all())
                          and not _holds_bool(values))
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    raise ValueError(f"leader sync takes {len(idx)} finite numbers")
                prev, prev_ns, gen = self._leader_prev, self._leader_prev_ns, self._leader_gen
                run = (self._run, self._trips_at_start)
            if prev is None:
                p = self._leader_io(run, "leader read", "cannot read the leader",
                                    lambda: np.asarray(self.teleop.read().values, dtype=float))
                self._leader_check(run, "leader read")  # before any of it is used: it may be from a run that ended
                if p.shape != idx.shape or not np.isfinite(p).all():
                    self.hold("leader reads the wrong shape or NaN or infinity")
                    raise StopLatched(self.latch.reason)
                if np.any(p < lo) or np.any(p > hi):
                    # limits count from where the leader really is; never jump it to a boundary
                    raise SafetyError("leader is outside the arm's joint limits: a person moves it back first")
                prev, prev_ns = _frozen(p), now
            a = np.minimum(np.maximum(t.astype(float), lo), hi)
            ms = self._max_step[idx]
            d = np.minimum(np.maximum(a - prev, -ms), ms)
            dt = (now - prev_ns) * 1e-9
            sp = self._max_speed[idx] * (dt if dt > 0 else 0.0)
            d = np.minimum(np.maximum(d, -sp), sp)
            a = np.minimum(np.maximum(prev + d, lo), hi)
            sent = tuple(float(v) for v in a)
            with self._lock:
                self._write_gate(self._clock_ns())  # again, after the leader read
            self._leader_io(run, "leader sync", "leader sync failed", self.teleop.sync_to, sent)
            with self._lock:  # after the write returned; a stop, start or torque change meanwhile reads it again
                if (self._leader_gen == gen and (self._run, self.latch.trips) == run and not self.latch.is_set
                        and self._armed):
                    self._leader_prev, self._leader_prev_ns = _frozen(a), self._clock_ns()
            return sent

    def _leader_io(self, run: tuple[int, int], what: str, why: str, io: Callable[..., Any], *args: Any,
                   check: bool = True, failed: dict[str, Any] | None = None) -> Any:
        """One leader read or write, under ``_leader_lock`` (one leader call at a time) and never under ``_lock``:
        ``hold`` takes that lock, so a leader stuck in its I/O would delay every stop. With ``check``, a stop since
        the gate refuses it before it starts (``_leader_check``); a stop after that check finds it in flight, as for
        the arm's write. Any failure holds the whole station, the arm too, and then, with ``failed``, emits that
        event with the reason: recorded by name even when the hold joins a latch already set. Caller holds
        ``_leader_lock`` and not ``_lock``."""
        if check:
            self._leader_check(run, what)
        try:
            return io(*args)
        except BaseException as e:
            reason = f"{why}: {type(e).__name__}: {e}"
            try:
                self.hold(reason)
            finally:
                if failed is not None:
                    try:
                        self._event({**failed, "reason": reason, "t_ns": self._clock_ns()})
                    except Exception:  # noqa: BLE001 (a listener's error never hides the write's)
                        pass
            raise

    def _leader_check(self, run: tuple[int, int], what: str) -> None:
        """Refuse a leader call whose run ended: ``run`` is (run, latch trips) as its gate passed. A latch set since
        (even if cleared and motion started again) raises ``StopLatched`` naming that stop; a stop (and maybe a new
        start) raises ``NotStarted``. Either way nothing of the call is written. Lock free reads (one store sets the
        latch's count and flag; the run moves only under ``_lock``); ``_lock`` only to end a start a latch ended.
        Caller holds ``_leader_lock`` and not ``_lock``."""
        gen, trips = run
        if self._stopped_since(trips):
            with self._lock:
                if self._armed and self._stopped_since(self._trips_at_start):
                    self._end_start(self.latch.last_reason)
            raise StopLatched(f"{what} refused: the stop latch was set since this leader call began "
                              f"({self.latch.last_reason}); nothing was written")
        if self._run != gen or not self._armed:
            again = " and started again" if self._armed else ""
            raise NotStarted(f"{what} refused: motion was stopped{again} since this leader call began; nothing "
                             "was written")

    def line_output(self, signal: str, value: Any) -> None:
        """Set a line output (conveyor, clamp, gripper). Same latch and start rules as the arm."""
        with self._lock:
            self._write_gate(self._clock_ns())
            if self.line is None:
                raise SafetyError("no line I/O is attached to System 0")
            self._final_gate()
            self._aux_write(f"line output {signal!r}", self.line.write_output, signal, value)
            self._end_if_stopped()

    def _aux_write(self, what: str, write: Callable[..., None], *args: Any) -> None:
        """A leader or line write. Any failure holds the whole station: the arm stops too. A refused value
        (wrong type, unknown signal, input not output) is the caller's mistake and holds as well."""
        try:
            write(*args)
        except BaseException as e:
            self._hold(f"{what} failed: {type(e).__name__}: {e}")
            raise

    # ------------------------------------------------------------ torque off

    def torque_off(self) -> None:
        """Turn arm torque off, only when motion is stopped and a fresh pose reads at the safe pose."""
        with self._lock:
            if self._armed:
                raise SafetyError("stop motion before turning torque off")
            if self.limits.safe_pose is None:
                raise NotAtSafePose("no safe pose is set: torque stays on")
            obs = self.robot.observe()
            age = self._clock_ns() / 1e9 - float(obs.t)
            if not (math.isfinite(age) and abs(age) <= MAX_POSE_AGE_S):
                raise NotAtSafePose(f"pose reading is {age:.3f} s old, more than {MAX_POSE_AGE_S} s: torque stays on")
            q = np.asarray(obs.joints, dtype=float)
            safe = np.asarray(self.limits.safe_pose, dtype=float)
            if q.shape != safe.shape or not np.all(np.isfinite(q)) or np.any(np.abs(q - safe) > self.limits.safe_pose_tol):
                raise NotAtSafePose(f"arm reads {np.round(q, 3).tolist()}, safe pose is {safe.tolist()} "
                                    f"within {self.limits.safe_pose_tol}: torque stays on")
            self.robot.set_torque(False)
            self._event({"type": "torque_off", "pose": q.tolist(), "t_ns": self._clock_ns()})
