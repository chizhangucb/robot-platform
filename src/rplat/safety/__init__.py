"""System 0: the platform's own safety layer, and the one write boundary to a station's motors.

Every write to a motor goes through ``System0``: the arm (``command``), the leader arm (``leader_torque``,
``sync_leader``) and line outputs (``line_output``). The slot methods marked ``@motor_write`` are referenced only
inside this package; ``tests/rules`` fails on any other reference. Conformance writes to fakes go through
``rplat.safety.conformance``, which refuses anything that is not a fake.

What System 0 enforces:

- Parts: limits with a mandatory watchdog, a stop latch, a start token ledger, and for a real station a station
  id. Any part missing refuses construction (``SafetyPartMissing``).
- Motion gate (``start``): latch clear, arm readable and inside its limits, force under its limit, and for any
  real device a valid start token: right station, not expired, short lived, never used before (ADR 0005).
- Per command: joint limits, step limit, speed limit (real time between commands), workspace limit through
  forward kinematics, optional force limit. Returns the commanded and the applied action.
- Watchdog: its own thread. No command for ``watchdog_s`` while started means hold.
- Hold, on the watchdog, an abnormal exit from ``running()``, a bad command or a failed write: the latch is set,
  torque stays on, nothing more is sent. Only a person clears the latch, and motion needs a new start after.
- Torque off only when stopped and the arm reads at the configured safe pose.

Software enforcement runs at the control rate. A hardwired stop that cuts motor power is still required on real
stations. Out of scope: Python internals (``object.__setattr__``, private attributes, ``getattr`` with a name in
a variable); System 0 guards against mistakes and untrusted model output, not against hostile code in-process.
"""
from __future__ import annotations

from rplat.safety.latch import StopLatch
from rplat.safety.limits import MAX_WATCHDOG_S, SafetyLimits
from rplat.safety.system0 import (
    CLAMPS,
    GateRefused,
    NotAtSafePose,
    NotStarted,
    SafetyError,
    SafetyPartMissing,
    Step,
    StopLatched,
    System0,
)
from rplat.safety.tokens import LEDGER, MAX_TOKEN_LIFETIME_NS, TokenLedger, token_problems

__all__ = [
    "CLAMPS", "GateRefused", "LEDGER", "MAX_TOKEN_LIFETIME_NS", "MAX_WATCHDOG_S", "NotAtSafePose", "NotStarted",
    "SafetyError", "SafetyLimits", "SafetyPartMissing", "Step", "StopLatch", "StopLatched", "System0",
    "TokenLedger", "token_problems",
]
