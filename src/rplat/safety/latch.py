"""The stop latch: a stop that stays stopped until a person clears it."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

from rplat.slots import Identity


class StopLatch:
    """Set by anything (System 0, the watchdog, a monitor, a button). Cleared only by a person.

    Setting is lock free on purpose: the watchdog must be able to set it even while a write is stuck. The first
    reason is kept until a person clears it. One latch may be shared by every System 0 at a station.
    ``trips`` counts every set, so System 0 sees a latch that was set and cleared again since it started.
    """

    def __init__(self, on_event: Callable[[dict[str, Any]], None] | None = None,
                 clock_ns: Callable[[], int] = time.monotonic_ns):
        self._set = False
        self._reason = ""
        self.last_reason = ""  # kept after a clear
        self.trips = 0
        self._on_event = on_event or (lambda e: None)
        self._clock_ns = clock_ns
        self._clear_lock = threading.Lock()

    @property
    def is_set(self) -> bool:
        return self._set

    @property
    def reason(self) -> str:
        return self._reason

    def set(self, reason: str, by: str = "system0") -> None:
        if self._set:
            return
        self._reason = self.last_reason = reason or "stop"
        self.trips += 1  # before _set: System 0 checks trips alone on the write path
        self._set = True
        self._on_event({"type": "stop_latch_set", "reason": self._reason, "by": by, "t_ns": self._clock_ns()})

    def clear(self, by: Identity) -> None:
        """A person clears the latch. Motion still needs a new start through the motion gate afterwards."""
        if not isinstance(by, Identity) or by.kind != "person":
            raise PermissionError("only a person clears the stop latch")
        with self._clear_lock:
            if not self._set:
                return
            reason, self._reason = self._reason, ""
            self._set = False
        self._on_event({"type": "stop_latch_cleared", "reason": reason, "by": by.subject, "t_ns": self._clock_ns()})
