"""The stop latch: a stop that stays stopped until a person clears it."""
from __future__ import annotations

import threading
import time
import weakref
from typing import Any, Callable

from rplat.slots import Identity

#: the key of a ``stop_latch_set`` event that carries its set's trip number: ``trips`` as the latch became set, the
#: same whichever of two setters at once counts first (the count when last cleared, plus one). For System 0 to name
#: its own write in flight (``System0._event``), which strips it before the event is recorded
TRIP = "_trip"


class StopLatch:
    """Set by anything (System 0, the watchdog, a monitor, a button). Cleared only by a person.

    Setting is lock free on purpose: the watchdog must be able to set it even while a write is stuck, and setting
    never raises (a failing listener is recorded in ``listener_errors``). The first reason is kept until a person
    clears it. ``trips`` counts every set, so System 0 sees a latch that was set, even if cleared again since.
    Two threads may set it at once (the stop signal thread, the watchdog, the control thread): both return with it
    set, and only the first tells the listeners (one ``stop_latch_set`` event per set).

    The count and the flag are one value: the latch is set while ``trips`` is past its count at the last clear, so
    the one store that counts a set is the one that sets it, and the one store that clears it is the clear (CHI-1130).
    No reader ever sees a new count with the flag down, or the flag up with the old count: a start that reads the
    count and then the flag, and a write gate that compares the count, both see a set the moment it exists.
    """

    def __init__(self, clock_ns: Callable[[], int] = time.monotonic_ns):
        self._reason = ""
        self.last_reason = ""  # kept after a clear
        self.trips = 0
        self._cleared_at = 0  # ``trips`` when last cleared: set while ``trips`` is past it; this set's number is one more
        self._clock_ns = clock_ns
        self._listeners: list[Any] = []
        self.listener_errors: list[str] = []
        self._clear_lock = threading.Lock()
        self._claims: list[object] = []  # who set it since the last clear: the first one tells the listeners
        #: the numbers of sets whose listeners are not told yet: added before the set, dropped once its event went to
        #: every listener. One never told (an interrupt as its event was built, a follow-up that never ran) stays,
        #: so a recording never says it is whole without its stop event (``_untold_since``)
        self._untold: set[int] = set()

    @property
    def is_set(self) -> bool:
        return self.trips != self._cleared_at  # one value: counted is set (see the class)

    @property
    def reason(self) -> str:
        return self._reason or ("stop" if self.is_set else "")  # a second setter may return before the first named it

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

    def _trip(self, reason: str, by: str, detail: Callable[[], dict[str, Any]] | None = None
              ) -> Callable[[], None] | None:
        """Set the latch and return the call that tells the listeners (None if it was set already, or another thread
        is setting it right now and tells them). A signal handler sets the latch this way and tells the listeners
        only once the write it interrupted is done (``rplat.stop_signals``): a listener may write to that same file.
        ``detail()`` is read once the latch is set and added to the event (System 0: the write in flight)."""
        if self.is_set:
            return None
        number = self._cleared_at + 1
        self._untold.add(number)  # before the set: from the moment it is set, its event is owed until it is told
        claims = self._claims  # one list call decides who is first, whatever thread runs meanwhile
        me = object()
        claims.append(me)
        first = claims[0] is me
        if first:
            self._reason = self.last_reason = reason or "stop"
        self.trips += 1  # the set: one store counts it and sets the flag (``is_set``), so no gate sees one without the other
        if not first:
            return None
        e = {"type": "stop_latch_set", "reason": self._reason, "by": by, "t_ns": self._clock_ns(),
             TRIP: number}
        if detail is not None:
            try:
                e.update(detail())
            except Exception as err:  # noqa: BLE001 (a stop never fails because its detail did)
                self.listener_errors.append(f"latch detail: {type(err).__name__}: {err}")

        def tell() -> None:
            self._emit(e)
            self._untold.discard(number)  # only once every listener returned: an interrupt in one leaves it owed

        return tell

    def _untold_since(self, trips: int) -> list[int]:
        """The sets counted after ``trips`` whose listeners are not told yet (sorted): a set whose follow-up has not
        run yet, or never will (an interrupt as its event was built). A recording that began at ``trips`` is not
        whole while any is listed. One copy of the set: safe from any thread."""
        return sorted(n for n in self._untold.copy() if n > trips)

    def clear(self, by: Identity) -> None:
        """A person clears the latch. Motion still needs a new start through the motion gate afterwards."""
        if not isinstance(by, Identity) or by.kind != "person":
            raise PermissionError("only a person clears the stop latch")
        with self._clear_lock:
            if not self.is_set:
                return
            reason, self._reason = self._reason, ""
            self._cleared_at = self.trips  # the clear: one store (``is_set``); the next set's number counts from here
            self._claims = []  # a set that lands between these two finds the old list: latched, no event (safe)
        self._emit({"type": "stop_latch_cleared", "reason": reason, "by": by.subject, "t_ns": self._clock_ns()})
