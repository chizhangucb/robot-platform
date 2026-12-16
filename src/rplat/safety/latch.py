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
    """

    def __init__(self, clock_ns: Callable[[], int] = time.monotonic_ns):
        self._set = False
        self._reason = ""
        self.last_reason = ""  # kept after a clear
        self.trips = 0
        self._cleared_at = 0  # ``trips`` when last cleared: this set's trip number is one more
        self._clock_ns = clock_ns
        self._listeners: list[Any] = []
        self.listener_errors: list[str] = []
        self._clear_lock = threading.Lock()
        self._claims: list[object] = []  # who set it since the last clear: the first one tells the listeners
        #: the call that tells the listeners of the latest set, until it has run (``_tell_now``)
        self._pending: _Tell | None = None

    @property
    def is_set(self) -> bool:
        return self._set

    @property
    def reason(self) -> str:
        return self._reason or ("stop" if self._set else "")  # a second setter may return before the first named it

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
        if self._set:
            return None
        claims = self._claims  # one list call decides who is first, whatever thread runs meanwhile
        me = object()
        claims.append(me)
        first = claims[0] is me
        if first:
            self._reason = self.last_reason = reason or "stop"
        self.trips += 1  # before _set: System 0 checks trips alone on the write path
        self._set = True
        if not first:
            return None
        e = {"type": "stop_latch_set", "reason": self._reason, "by": by, "t_ns": self._clock_ns(),
             TRIP: self._cleared_at + 1}
        if detail is not None:
            try:
                e.update(detail())
            except Exception as err:  # noqa: BLE001 (a stop never fails because its detail did)
                self.listener_errors.append(f"latch detail: {type(err).__name__}: {err}")
        tell = self._pending = _Tell(self._emit, e)
        return tell

    def _tell_now(self) -> None:
        """Tell the listeners of the latest set now, on this thread, if no one has yet; if another thread is telling
        them, wait until it is done. For code that must find the ``stop_latch_set`` event recorded before it goes on
        (a session about to be sealed, on a thread no stop signal's follow-ups reach). Never raises."""
        tell = self._pending
        if tell is not None:
            tell()

    def clear(self, by: Identity) -> None:
        """A person clears the latch. Motion still needs a new start through the motion gate afterwards."""
        if not isinstance(by, Identity) or by.kind != "person":
            raise PermissionError("only a person clears the stop latch")
        with self._clear_lock:
            if not self._set:
                return
            reason, self._reason = self._reason, ""
            self._cleared_at = self.trips  # before it reads clear: the next set's number counts from here
            self._set = False
            self._claims = []  # a set that lands between these two finds the old list: latched, no event (safe)
        self._emit({"type": "stop_latch_cleared", "reason": reason, "by": by.subject, "t_ns": self._clock_ns()})


class _Tell:
    """Tells the listeners of one set, once, whichever thread runs it first: the stop signal's follow-ups on the
    main thread, or the thread that ends the session (``StopLatch._tell_now``). A second caller waits until the first
    is done, so it returns only once the event has been told. Re-entrant: a listener that runs it again on the same
    thread returns at once."""

    def __init__(self, emit: Callable[[dict[str, Any]], None], e: dict[str, Any]):
        self._emit, self._e = emit, e
        self._lock = threading.RLock()
        self.started = False

    def __call__(self) -> None:
        with self._lock:
            if self.started:
                return
            self.started = True
            self._emit(self._e)
