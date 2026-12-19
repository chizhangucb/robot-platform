"""System 0: the platform's own safety layer, and the one write boundary to a station's motors.

Every write to a motor goes through ``System0``: the arm (``command``), the leader arm (``leader_torque``,
``sync_leader``) and line outputs (``line_output``). The slot methods marked ``@motor_write`` are referenced only
inside this package; ``tests/rules`` fails on any other reference. Conformance writes to fakes go through
``rplat.safety.conformance``, which refuses anything that is not a fake.

What System 0 enforces:

- Parts: limits with a mandatory watchdog, fk for a workspace limit, a force reading for a force limit, and for
  a real station its station id and workspace id. Any part missing refuses construction (``SafetyPartMissing``).
  One stop latch per station (``station_parts``), shared by every System 0 there. Spent start tokens are kept
  process wide (``SPENT``) until they expire, apart from the station registry.
- Motion gate (``start``): latch clear, arm readable and inside its limits, force under its limit, and for any
  real device a valid start token: right station, not expired, short lived, never used before (ADR 0005), and
  spent tokens kept in the station's own store (``SPENT`` bound to the store the station named with
  ``SPENT.own_store``), so no other process of that station can replay one.
- Per command, in order: joint limits, step limit, speed limit (real time between commands, never negative),
  workspace limit through forward kinematics, a final clip to the joint limits, optional force limit. The robot
  gets its own copy, System 0 keeps read-only ones, and the returned ``Step`` holds the caller's own copies.
  Speed counts from when the previous write returned, so the real gap between two writes reaching the robot is
  never shorter than the time the limit allows for. The leader arm gets the same joint, step and speed limits.
- Watchdog: its own thread. No command for ``watchdog_s`` while started means hold.
- Hold, on the watchdog, an abnormal exit from ``running()``, a bad command or a failed write: the latch is set,
  torque stays on, nothing more is sent. Only a person clears the latch, and motion needs a new start after.
- A stop set at any moment after ``start`` begins (any thread) cancels the start or ends the run; no write
  begins after it but leader torque on, which holds a leader in place and is taken latched or not started, so a
  leader a person let go of never falls (ADR 0022). Leader torque off keeps the latch and start rules.
- Torque off only when stopped and a fresh pose reading (``Observation.t``) is at the configured safe pose.
- ``scene_reset`` only on fakes (sim, replay): a real arm is never teleported.

Software enforcement runs at the control rate. A hardwired stop that cuts motor power is still required on real
stations. Out of scope: Python internals (``object.__setattr__``, private attributes, ``getattr`` with a name in
a variable); System 0 guards against mistakes and untrusted model output, not against hostile code in-process.
"""
from __future__ import annotations

from rplat.safety.latch import StopLatch
from rplat.safety.limits import MAX_WATCHDOG_S, SafetyLimits
from rplat.safety.stations import StationParts, forget_station, reset_stations, station_latch, station_parts
from rplat.safety.system0 import (
    CLAMPS,
    MAX_POSE_AGE_S,
    GateRefused,
    NotAtSafePose,
    NotStarted,
    SafetyError,
    SafetyPartMissing,
    Step,
    StopLatched,
    System0,
)
from rplat.safety.tokens import MAX_TOKEN_LIFETIME_NS, SPENT, TokenLedger, token_problems

#: frozen by ADR 0010: a change to System 0's write API, ``Step``, ``SafetyLimits``, the station registry or the
#: fixed bounds needs a new ADR and a bump here (``tests/rules/test_contract_freeze.py`` checks it).
#: 2 (ADR 0014): ``command(..., deadline_ns=)`` and ``Step.stale``.
#: 3 (ADR 0022): ``leader_torque(True)`` is taken while latched or not started; no shape change.
SYSTEM0_API_VERSION = 3

__all__ = [
    "CLAMPS", "GateRefused", "MAX_POSE_AGE_S", "MAX_TOKEN_LIFETIME_NS", "MAX_WATCHDOG_S", "NotAtSafePose",
    "NotStarted", "SafetyError", "SafetyLimits", "SafetyPartMissing", "SPENT", "StationParts", "Step", "StopLatch", "forget_station", "reset_stations",
    "StopLatched", "System0", "TokenLedger", "station_latch", "station_parts", "token_problems",
    "SYSTEM0_API_VERSION",
]
