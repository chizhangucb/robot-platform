"""System 0: the one write boundary between every action and the motors of a station."""
from __future__ import annotations

import contextlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from rplat.safety.latch import StopLatch
from rplat.safety.limits import SafetyLimits
from rplat.safety.tokens import LEDGER, TokenLedger, token_problems
from rplat.safety.watchdog import Watchdog
from rplat.slots import Identity, LineIO, Robot, Teleop, is_fake


class SafetyError(RuntimeError):
    """System 0 refused."""


class SafetyPartMissing(SafetyError):
    """A safety part is missing, so System 0 will not run at all."""


class StopLatched(SafetyError):
    """The stop latch is set: nothing moves until a person clears it and motion starts again."""


class NotStarted(SafetyError):
    """No motion was started through the motion gate."""


class GateRefused(SafetyError):
    """The motion gate did not pass. ``reasons`` says every check that failed."""

    def __init__(self, reasons: list[str]):
        super().__init__("motion gate refused: " + "; ".join(reasons))
        self.reasons = reasons


class NotAtSafePose(SafetyError):
    """Torque stays on: the arm is not at a verified safe pose."""


#: why a command was changed on its way to the arm
CLAMPS = ("joint", "step", "speed", "workspace")


@dataclass(frozen=True, slots=True)
class Step:
    """One control step: what was asked (commanded) and what was written to the arm (applied)."""

    commanded: np.ndarray
    applied: np.ndarray
    clamped: tuple[str, ...]  # words from CLAMPS, empty when applied equals commanded
    t_ns: int  # when System 0 took the command (monotonic)


_DEFAULT: Any = object()


class System0:
    """The only object that writes to a station's motors: robot, leader arm and line outputs.

    Parts, all required: limits with a watchdog, a stop latch, a start token ledger, and for a station with any
    real (non-fake) device a station id to check start tokens against. Passing None for a part, a workspace limit
    with no forward kinematics, or a force limit with no force reading refuses construction.

    Use: ``start(token)`` runs the motion gate, then ``command(target)`` per control step returns a ``Step``.
    ``running(token)`` does both and holds on any exception. Hold means: latch set, torque stays on, nothing
    more is sent. Torque goes off only at the verified safe pose (``torque_off``).
    """

    def __init__(self, robot: Robot, limits: SafetyLimits, *, station_id: str | None = None,
                 workspace_id: str | None = None, session_id: str | None = None,
                 teleop: Teleop | None = None, line: LineIO | None = None,
                 fk: Callable[[np.ndarray], Sequence[float]] | None = None,
                 force: Callable[[], float] | None = None,
                 latch: StopLatch | None = _DEFAULT, ledger: TokenLedger | None = _DEFAULT,
                 clock_ns: Callable[[], int] = time.monotonic_ns, wall_ns: Callable[[], int] = time.time_ns,
                 on_event: Callable[[dict[str, Any]], None] | None = None):
        missing = []
        if not isinstance(robot, Robot):
            missing.append("robot")
        if not isinstance(limits, SafetyLimits):
            missing.append("safety limits (with the watchdog)")
        if not (latch is _DEFAULT or isinstance(latch, StopLatch)):
            missing.append("stop latch")
        if not (ledger is _DEFAULT or isinstance(ledger, TokenLedger)):
            missing.append("start token ledger")
        if teleop is not None and not isinstance(teleop, Teleop) or line is not None and not isinstance(line, LineIO):
            missing.append("teleop and line I/O must be slot adapters")
        if isinstance(limits, SafetyLimits):
            if limits.workspace is not None and fk is None:
                missing.append("forward kinematics for the workspace limit")
            if limits.max_force is not None and force is None:
                missing.append("force reading for the force limit")
        devices = [d for d in (robot, teleop, line) if d is not None]
        self.real = any(not is_fake(type(d)) for d in devices)
        if self.real and not station_id:
            missing.append("station id to check start tokens (a real device is attached)")
        if missing:
            raise SafetyPartMissing("System 0 will not run without: " + ", ".join(missing))
        limits.check_within(robot.equipment())

        self.events: list[dict[str, Any]] = []
        self._user_event = on_event or (lambda e: None)
        self.latch = StopLatch(on_event=self._event, clock_ns=clock_ns) if latch is _DEFAULT else latch
        self.ledger = LEDGER if ledger is _DEFAULT else ledger
        self.robot, self.teleop, self.line = robot, teleop, line
        self.limits = limits
        self.station_id, self.workspace_id, self.session_id = station_id, workspace_id, session_id
        # a reader with no limit to check against is not used
        self._fk = fk if limits.workspace is not None else None
        self._force = force if limits.max_force is not None else None
        self._clock_ns, self._wall_ns = clock_ns, wall_ns
        self._lock = threading.Lock()
        self._watchdog = Watchdog(limits.watchdog_s, self._watchdog_trip, clock_ns)

        self._lo = np.asarray(limits.lo, dtype=float)
        self._hi = np.asarray(limits.hi, dtype=float)
        self._max_step = np.asarray(limits.max_step, dtype=float)
        self._max_speed = np.asarray(limits.max_speed, dtype=float)
        self._shape = (len(limits.joint_order),)
        if limits.workspace is not None:
            self._ws_lo = np.asarray(limits.workspace[0], dtype=float)
            self._ws_hi = np.asarray(limits.workspace[1], dtype=float)
        self._leader_index: list[int] | None = None
        if teleop is not None and teleop.has("leader_sync"):
            names = list(teleop.action_spec().names)
            order = list(limits.joint_order)
            unknown = [n for n in names if n not in order]
            if unknown:
                raise SafetyPartMissing(f"System 0 will not run without limits for leader joints {unknown}")
            self._leader_index = [order.index(n) for n in names]

        self._armed = False
        self._trips_at_start = self.latch.trips
        self._prev = np.zeros(self._shape)
        self._prev_ns = 0
        self.holds: list[dict[str, Any]] = []
        self.counts = {"commands": 0, **{c: 0 for c in CLAMPS}}

    # ------------------------------------------------------------ state

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def latched(self) -> bool:
        return self.latch.is_set

    def _event(self, e: dict[str, Any]) -> None:
        self.events.append(e)
        self._user_event(e)

    # ------------------------------------------------------------ motion gate

    def gate_problems(self, token: object = None) -> list[str]:
        """Every reason motion cannot start now; [] when the gate passes. Changes nothing, spends nothing."""
        out = []
        if self.latch.is_set:
            out.append(f"stop latch is set ({self.latch.reason})")
        if self._armed:
            out.append("motion is already started")
        if self._watchdog.alive:
            out.append("watchdog from an earlier start is still running")
        try:
            q = np.asarray(self.robot.observe().joints, dtype=float)
        except Exception as e:  # noqa: BLE001 (any failure to read the arm keeps it still)
            out.append(f"cannot read the arm: {type(e).__name__}: {e}")
        else:
            if q.shape != self._shape or not np.all(np.isfinite(q)):
                out.append(f"arm reads {q.shape} values with NaN or infinity, limits need {self._shape}")
            elif np.any(q < self._lo) or np.any(q > self._hi):
                bad = [n for n, v, lo, hi in zip(self.limits.joint_order, q, self._lo, self._hi) if not lo <= v <= hi]
                out.append(f"arm is outside its joint limits at {bad}: a person moves it back first")
        if self._force is not None:
            try:
                f = float(self._force())
                if not (math.isfinite(f) and f <= self.limits.max_force):
                    out.append(f"force {f} N is over the limit {self.limits.max_force} N")
            except Exception as e:  # noqa: BLE001
                out.append(f"cannot read force: {type(e).__name__}: {e}")
        if self.real and token is None:
            out.append("a real device needs a start token from a person at the station (ADR 0005)")
        if token is not None:
            out += token_problems(token, station_id=self.station_id, now_ns=self._wall_ns(), ledger=self.ledger,
                                  workspace_id=self.workspace_id, session_id=self.session_id)
        return out

    def start(self, token: object = None) -> None:
        """Run the motion gate. On pass, spend the token, turn torque on and arm the watchdog."""
        with self._lock:
            problems = self.gate_problems(token)
            if problems:
                raise GateRefused(problems)
            if token is not None and not self.ledger.consume(token.id):
                raise GateRefused(["start token was already used"])
            if self.robot.has("torque_control"):
                self.robot.set_torque(True)
            now = self._clock_ns()
            self._prev = np.asarray(self.robot.observe().joints, dtype=float).copy()
            self._prev_ns = now
            self._trips_at_start = self.latch.trips
            self._armed = True
            self._watchdog.arm(now)
            self._event({"type": "motion_started", "token": getattr(token, "id", None), "t_ns": now})

    def stop(self) -> None:
        """Normal end of motion. Torque stays on; the arm keeps its last applied pose."""
        with self._lock:
            if self._armed:
                self._armed = False
                self._watchdog.disarm()
                self._event({"type": "motion_stopped", "t_ns": self._clock_ns()})

    @contextlib.contextmanager
    def running(self, token: object = None) -> Iterator["System0"]:
        """Start, yield, stop. Any exception, Ctrl-C included, holds: latch set, torque on, nothing sent."""
        self.start(token)
        try:
            yield self
        except BaseException as e:
            self.hold(f"abnormal exit: {type(e).__name__}: {e}")
            raise
        self.stop()

    # ------------------------------------------------------------ hold and latch

    def hold(self, reason: str) -> None:
        """Stop sending, keep torque on, set the latch. Safe to call from any thread, any number of times."""
        got = self._lock.acquire(timeout=max(self.limits.watchdog_s / 4, 0.01))
        try:
            self._hold(reason)
        finally:
            if got:
                self._lock.release()

    def _hold(self, reason: str) -> None:
        self.latch.set(reason)
        self._end_start(reason)

    def _end_start(self, reason: str) -> None:
        """Stop sending without touching torque. Records a hold when motion was started."""
        was_armed = self._armed
        self._armed = False
        self._watchdog.disarm()
        if was_armed:
            now = self._clock_ns()
            self.holds.append({"reason": reason, "t_ns": now, "last_command_ns": self._prev_ns,
                               "silence_s": (now - self._prev_ns) / 1e9, "torque": "on"})

    def _watchdog_trip(self, silence_s: float) -> None:
        self.hold(f"watchdog: no command for {silence_s:.3f} s (limit {self.limits.watchdog_s} s)")

    def clear_latch(self, by: Identity) -> None:
        """A person clears the latch. Motion needs a new start (and for a real station a new token) after."""
        self.latch.clear(by)

    # ------------------------------------------------------------ the write path

    def command(self, target: Sequence[float]) -> Step:
        """Check one target against every limit and write the result to the arm.

        Joint limits clamp, step and speed limits clamp toward the last applied command, a target outside the
        workspace holds the last applied pose. A wrong length, NaN or infinity, a force over the limit or a
        failed write holds and raises. Returns what was commanded and what was applied.
        """
        now = self._clock_ns()
        with self._lock:
            if self.latch.trips != self._trips_at_start or not self._armed:
                self._refuse()
            if not self._watchdog.alive:
                self._hold("watchdog is not running")
                raise StopLatched(self.latch.reason)
            try:
                cmd = np.array(target, dtype=float)
            except (TypeError, ValueError) as e:
                self._hold(f"command is not numbers: {e}")
                raise ValueError(f"command is not numbers: {e}") from None
            if cmd.shape != self._shape or not np.isfinite(cmd).all():
                self._hold(f"command has shape {cmd.shape} or NaN or infinity, limits need {self._shape}")
                raise ValueError(self.latch.reason)
            clamped = []
            a = np.minimum(np.maximum(cmd, self._lo), self._hi)
            if (a != cmd).any():
                clamped.append("joint")
            prev = self._prev
            speed = self._max_speed * ((now - self._prev_ns) * 1e-9)
            lim = np.minimum(self._max_step, speed)
            d = a - prev
            dc = np.minimum(np.maximum(d, -lim), lim)
            cut = dc != d
            if cut.any():
                clamped.append("speed" if (speed < self._max_step)[cut].any() else "step")
                a = prev + dc
            if self._fk is not None:
                p = np.asarray(self._fk(a), dtype=float)
                if p.shape != (3,) or not np.isfinite(p).all() or (p < self._ws_lo).any() or (p > self._ws_hi).any():
                    clamped.append("workspace")
                    a = prev.copy()
            if self._force is not None:
                try:
                    f = float(self._force())
                except Exception as e:  # noqa: BLE001
                    self._hold(f"cannot read force: {type(e).__name__}: {e}")
                    raise StopLatched(self.latch.reason) from e
                if not (math.isfinite(f) and f <= self.limits.max_force):
                    self._hold(f"force {f} N is over the limit {self.limits.max_force} N")
                    raise StopLatched(self.latch.reason)
            try:
                self.robot.act(a)
            except BaseException as e:
                self._hold(f"write failed: {type(e).__name__}: {e}")
                raise
            self._prev = a
            self._prev_ns = now
            self._watchdog.last_ns = now
            c = self.counts
            c["commands"] += 1
            for k in clamped:
                c[k] += 1
            return Step(cmd, a, tuple(clamped), now)

    # ------------------------------------------------------------ leader arm and line outputs

    def _may_write(self) -> None:
        if self.latch.trips != self._trips_at_start or not self._armed:
            self._refuse()

    def _refuse(self) -> None:
        """Raise why nothing may be written now. A latch set since start ends the start, even if cleared since."""
        if self._armed and self.latch.trips != self._trips_at_start:
            self._end_start(self.latch.last_reason)
        if self.latch.is_set:
            raise StopLatched(self.latch.reason)
        raise NotStarted("start motion through the motion gate first")

    def leader_torque(self, on: bool) -> None:
        """Power the leader arm on or off (takeover). Same latch and start rules as the arm."""
        with self._lock:
            self._may_write()
            if self.teleop is None:
                raise SafetyError("no teleop device is attached to System 0")
            self.teleop.torque_leader(bool(on))

    def sync_leader(self, values: Sequence[float]) -> tuple[float, ...]:
        """Drive the leader to ``values`` (in its action spec order), clamped to the arm's joint limits.
        Returns what was sent."""
        with self._lock:
            self._may_write()
            if self.teleop is None or self._leader_index is None:
                raise SafetyError("no leader arm with leader_sync is attached to System 0")
            vals = [float(v) for v in values]
            if len(vals) != len(self._leader_index) or not all(math.isfinite(v) for v in vals):
                raise ValueError(f"leader sync takes {len(self._leader_index)} finite values")
            lo, hi = self.limits.lo, self.limits.hi
            sent = tuple(min(max(v, lo[i]), hi[i]) for v, i in zip(vals, self._leader_index))
            self.teleop.sync_to(sent)
            return sent

    def line_output(self, signal: str, value: Any) -> None:
        """Set a line output (conveyor, clamp, gripper). Same latch and start rules as the arm."""
        with self._lock:
            self._may_write()
            if self.line is None:
                raise SafetyError("no line I/O is attached to System 0")
            self.line.write_output(signal, value)

    # ------------------------------------------------------------ torque off

    def torque_off(self) -> None:
        """Turn arm torque off, only when motion is stopped and the arm reads at the safe pose."""
        with self._lock:
            if self._armed:
                raise SafetyError("stop motion before turning torque off")
            if self.limits.safe_pose is None:
                raise NotAtSafePose("no safe pose is set: torque stays on")
            q = np.asarray(self.robot.observe().joints, dtype=float)
            safe = np.asarray(self.limits.safe_pose, dtype=float)
            if q.shape != safe.shape or not np.all(np.isfinite(q)) or np.any(np.abs(q - safe) > self.limits.safe_pose_tol):
                raise NotAtSafePose(f"arm reads {np.round(q, 3).tolist()}, safe pose is {safe.tolist()} "
                                    f"within {self.limits.safe_pose_tol}: torque stays on")
            self.robot.set_torque(False)
            self._event({"type": "torque_off", "pose": q.tolist(), "t_ns": self._clock_ns()})
