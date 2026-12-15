"""The stop latch: a stop that stays stopped until a person clears it."""
from __future__ import annotations

import threading
import time
import weakref
from typing import Any, Callable

from rplat.slots import Identity


class StopLatch:
    """Set by anything (System 0, the watchdog, a monitor, a button). Cleared only by a person.

    Setting is lock free on purpose: the watchdog must be able to set it even while a write is stuck, and setting
    never raises (a failing listener is recorded in ``listener_errors``). The first reason is kept until a person
    clears it. ``trips`` counts every set, so System 0 sees a latch that was set, even if cleared again since.
    """

    def __init__(self, clock_ns: Callable[[], int] = time.monotonic_ns):
        self._set = False
        self._reason = ""
        self.last_reason = ""  # kept after a clear
        self.trips = 0
        self._clock_ns = clock_ns
        self._listeners: list[Any] = []
        self.listener_errors: list[str] = []
        self._clear_lock = threading.Lock()

    @property
    def is_set(self) -> bool:
        return self._set

    @property
    def reason(self) -> str:
        return self._reason

    def subscribe(self, fn: Callable[[dict[str, Any]], None]) -> None:
        """Call ``fn`` on set and clear. Bound methods are held weakly, so a dead System 0 drops off."""
        self._listeners.append(weakref.WeakMethod(fn) if hasattr(fn, "__self__") else (lambda f=fn: f))

    def _emit(self, e: dict[str, Any]) -> None:
        for ref in list(self._listeners):
            fn = ref()
            if fn is None:
                continue
            try:
                fn(e)
            except Exception as err:  # noqa: BLE001 (a stop must never fail because a logger did)
                self.listener_errors.append(f"{type(err).__name__}: {err}")

    def set(self, reason: str, by: str = "system0") -> None:
        tell = self._trip(reason, by)
        if tell is not None:
            tell()

    def _trip(self, reason: str, by: str) -> Callable[[], None] | None:
        """Set the latch and return the call that tells the listeners (None if it was set already). A signal
        handler sets the latch this way and tells the listeners only once the write it interrupted is done
        (``rplat.stop_signals``): a listener may write to that same file."""
        if self._set:
            return None
        self._reason = self.last_reason = reason or "stop"
        self.trips += 1  # before _set: System 0 checks trips alone on the write path
        self._set = True
        e = {"type": "stop_latch_set", "reason": self._reason, "by": by, "t_ns": self._clock_ns()}
        return lambda: self._emit(e)

    def clear(self, by: Identity) -> None:
        """A person clears the latch. Motion still needs a new start through the motion gate afterwards."""
        if not isinstance(by, Identity) or by.kind != "person":
            raise PermissionError("only a person clears the stop latch")
        with self._clear_lock:
            if not self._set:
                return
            reason, self._reason = self._reason, ""
            self._set = False
        self._emit({"type": "stop_latch_cleared", "reason": reason, "by": by.subject, "t_ns": self._clock_ns()})
