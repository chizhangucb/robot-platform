"""System 0: the classical safety layer. Platform-owned, never learned.

Every command to a robot goes through ``SafeRobot.act``. It enforces, in order:

1. e-stop latch: once tripped, nothing moves until a human resets it.
2. watchdog: if the command stream stalls past ``watchdog_s``, the arm holds and an
   event is raised; a policy that hangs cannot leave the arm mid-motion.
3. joint limits: each target clamped to [lo, hi].
4. step limit: each target moves at most ``max_step`` from the current position
   (how far one command may move the arm; Aftershock v1 had none).
5. velocity limit: step / dt capped at ``max_vel``.
6. workspace check: an optional forward-kinematics callback; out-of-box targets hold.

Software enforcement runs at the control rate. A hardwired e-stop that cuts motor
power is still required on real stations; ``estop()`` here is the software latch.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from rplat.slots import Observation, Robot


@dataclass
class SafetyLimits:
    joint_lo: list[float]
    joint_hi: list[float]
    max_step: float = 0.15          # rad per command
    max_vel: float = 3.0            # rad/s
    watchdog_s: float = 0.5
    workspace: dict[str, list[float]] | None = None   # {"lo":[x,y,z], "hi":[x,y,z]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SafetyLimits":
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class SafetyReport:
    clamped_joint: int = 0
    clamped_step: int = 0
    clamped_vel: int = 0
    workspace_holds: int = 0
    watchdog_trips: int = 0
    estops: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)


class EStopped(RuntimeError):
    pass


class SafeRobot:
    """Wraps any Robot adapter. Policies and teleop only ever see this object."""

    def __init__(self, robot: Robot, limits: SafetyLimits,
                 fk: Callable[[np.ndarray], np.ndarray] | None = None,
                 on_event: Callable[[dict[str, Any]], None] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.robot = robot
        self.limits = limits
        self.fk = fk
        self.on_event = on_event or (lambda e: None)
        self.clock = clock
        self.report = SafetyReport()
        self._estopped = False
        self._estop_reason = ""
        self._last_cmd_t: float | None = None
        self._last_q: np.ndarray | None = None
        self._lock = threading.Lock()
        self.lo = np.asarray(limits.joint_lo, dtype=float)
        self.hi = np.asarray(limits.joint_hi, dtype=float)

    # -- passthroughs
    def observe(self) -> Observation:
        obs = self.robot.observe()
        self._last_q = np.asarray(obs.joints, dtype=float)
        return obs

    @property
    def estopped(self) -> bool:
        return self._estopped

    def estop(self, reason: str = "manual") -> None:
        with self._lock:
            if not self._estopped:
                self._estopped = True
                self._estop_reason = reason
                self.report.estops += 1
                self._emit("estop", "critical", reason=reason)

    def reset_estop(self, by: str) -> None:
        with self._lock:
            self._estopped = False
            self._emit("estop_reset", "warn", by=by)
            self._last_cmd_t = None

    def _emit(self, typ: str, sev: str, **data: Any) -> None:
        e = {"type": typ, "severity": sev, "t": self.clock(), **data}
        self.report.events.append(e)
        self.on_event(e)

    def check_watchdog(self) -> bool:
        """Call from the control loop each tick. Returns True if tripped (arm held)."""
        if self._last_cmd_t is None:
            return False
        if self.clock() - self._last_cmd_t > self.limits.watchdog_s:
            self.report.watchdog_trips += 1
            self._emit("watchdog", "error", stalled_s=self.clock() - self._last_cmd_t)
            self._hold()
            self._last_cmd_t = None
            return True
        return False

    def _hold(self) -> None:
        if self._last_q is not None:
            self.robot.act(self._last_q.copy())

    def filter(self, target: np.ndarray, current: np.ndarray, dt: float) -> np.ndarray:
        """Pure function of the limits: the command that will actually be sent."""
        t = np.asarray(target, dtype=float).copy()
        cur = np.asarray(current, dtype=float)
        c = np.clip(t, self.lo, self.hi)
        if np.any(c != t):
            self.report.clamped_joint += 1
        t = c
        step = t - cur
        vel_lim = self.limits.max_vel * dt if dt > 0 else float("inf")
        lim = min(self.limits.max_step, vel_lim)
        if np.any(np.abs(step) > lim):
            if vel_lim < self.limits.max_step:
                self.report.clamped_vel += 1
            else:
                self.report.clamped_step += 1
            step = np.clip(step, -lim, lim)
        t = cur + step
        if self.fk is not None and self.limits.workspace:
            p = np.asarray(self.fk(t), dtype=float)
            lo = np.asarray(self.limits.workspace["lo"]); hi = np.asarray(self.limits.workspace["hi"])
            if np.any(p < lo) or np.any(p > hi):
                self.report.workspace_holds += 1
                self._emit("workspace_hold", "warn", pos=p.tolist())
                return cur.copy()
        return t

    def act(self, target: np.ndarray, dt: float | None = None) -> np.ndarray:
        if self._estopped:
            raise EStopped(self._estop_reason)
        nowt = self.clock()
        if dt is None:
            dt = 0.0 if self._last_cmd_t is None else nowt - self._last_cmd_t
        if self._last_q is None:
            self.observe()
        assert self._last_q is not None
        cmd = self.filter(target, self._last_q, dt)
        self.robot.act(cmd)
        self._last_q = cmd
        self._last_cmd_t = nowt
        return cmd

    # leader helpers go through the same object so rescue code never bypasses safety
    def torque_leader(self, on: bool) -> None:
        self.robot.torque_leader(on)

    def drive_leader(self, target: np.ndarray) -> None:
        self.robot.drive_leader(np.clip(np.asarray(target, float), self.lo, self.hi))
