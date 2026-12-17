"""The stop latch: a stop that stays stopped until a person clears it."""
from __future__ import annotations

import threading
import time
import weakref
from typing import Any, Callable, NamedTuple

from rplat.slots import Identity

#: the key of a ``stop_latch_set`` event that carries its set's number: ``trips`` once the latch is set by it (the
#: count when last cleared, plus one). For System 0 to name its own write in flight (``System0._event``), which strips
#: it before the event is recorded
TRIP = "_trip"


class _Set:
    """One set of the latch: who set it first and why. Its own object, so ``setdefault`` tells who claimed it."""

    __slots__ = ("reason", "by")

    def __init__(self, reason: str, by: str):
        self.reason, self.by = reason, by


class Trip(NamedTuple):
    """What a call to set the latch did: the number of the set it belongs to, and the call that tells the listeners
    (None unless this call made that set)."""

    number: int
    tell: Callable[[], None] | None


class StopLatch:
    """Set by anything (System 0, the watchdog, a monitor, a button). Cleared only by a person.

    Setting is lock free on purpose: the watchdog must be able to set it even while a write is stuck, a signal handler
    sets it on the main thread whatever that thread was doing (a lock there could be held by the code it interrupted),
    and setting never raises (a failing listener is recorded in ``listener_errors``). Two threads may set it at once
    (the stop signal thread, the watchdog, the control thread): both return with it set, and only the first tells the
    listeners (one ``stop_latch_set`` event per set).

    Each set has a number: the count at the last clear, plus one. A call to set it reads that number once, as it
    begins, and claims the set in one atomic step (``dict.setdefault``), which is also the one store that sets the
    latch: ``trips`` (the number of sets so far) moves past the count at the last clear, so the flag and the count are
    one value and no reader sees one without the other (CHI-1130). Whoever finds the set claimed already changes
    nothing: another setter got there first, or (a call that began before a person cleared the latch) the set it
    belongs to was made and cleared since. A clear covers every call that began before it; nothing such a call does
    afterwards sets the latch again, counts, or makes a stop event owed (round 2).

    Every set made is owed its listeners until they are told: ``_untold_since`` lists the sets with no event yet, read
    from the sets themselves and the ones told, so no late or stale call can add or drop an entry for a set it did not
    make. A set never told (an interrupt as its event was built) stays listed, and a recording that began before it is
    never marked whole (``rplat.station.loop``). One small object per set, and every set needs a person to clear it.
    """

    def __init__(self, clock_ns: Callable[[], int] = time.monotonic_ns):
        self._clock_ns = clock_ns
        self._listeners: list[Any] = []
        self.listener_errors: list[str] = []
        self._clear_lock = threading.Lock()
        #: every set by number, 1 to ``trips`` with no gap: a number is claimed once, and the next one only after a
        #: clear. Only ``setdefault`` adds to it (the set); nothing removes from it
        self._sets: dict[int, _Set] = {}
        self._cleared_at = 0  # ``trips`` when last cleared: set while ``trips`` is past it; the next set's number is one more
        self._told: set[int] = set()  # the sets whose event went to every listener (each added by its own set's tell)
        #: each set's teller (``_Tell``) by number, until it has told: ``_tell_now`` runs the latest one's here. Keyed
        #: by set, so a teller stored late never stands in for a newer set's
        self._tells: dict[int, _Tell] = {}

    def __getattr__(self, name: str) -> Any:
        """``trips`` (every set so far, cleared or not: a gate that read it sees a set since, even if cleared again)
        and ``last_reason`` (the latest set's, kept after a clear) read as the plain attributes they have always
        been (the frozen System 0 surface, ADR 0010), but are read from the sets, so only a claim changes them."""
        sets = self.__dict__.get("_sets")
        if sets is not None:
            if name == "trips":
                return len(sets)
            if name == "last_reason":
                n = len(sets)
                return sets[n].reason if n else ""
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def is_set(self) -> bool:
        return len(self._sets) != self._cleared_at  # one value: counted is set (see the class)

    @property
    def reason(self) -> str:
        n = len(self._sets)
        return self._sets[n].reason if n != self._cleared_at else ""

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
        tell = self._trip(reason, by).tell
        if tell is not None:
            tell()

    def _trip(self, reason: str, by: str, detail: Callable[[], dict[str, Any]] | None = None) -> Trip:
        """Set the latch, or join the set it is in, and say which (``Trip``). Its ``tell`` runs the listeners, None
        unless this call made the set. A signal handler sets the latch this way and tells the listeners only once
        the write it interrupted is done (``rplat.stop_signals``): a listener may write to that same file.
        ``detail()`` is read once the latch is set and added to the event (System 0: the write in flight).

        No lock: a handler that interrupts this call on its own thread runs its own call to the end, and the
        interrupted one then finds the set claimed. Every line before the claim reads only; every line after it
        touches only this set's own event."""
        n = self._cleared_at + 1  # the set this call belongs to, read once: a clear after this covers it
        me = _Set(reason or "stop", by)
        if self._sets.setdefault(n, me) is not me:  # the claim and the set, one atomic step
            return Trip(n, None)  # set n exists: another setter's, or one a person cleared since. Nothing changes
        e = {"type": "stop_latch_set", "reason": me.reason, "by": by, "t_ns": self._clock_ns(), TRIP: n}
        if detail is not None:
            try:
                e.update(detail())
            except Exception as err:  # noqa: BLE001 (a stop never fails because its detail did)
                self.listener_errors.append(f"latch detail: {type(err).__name__}: {err}")

        def told() -> None:
            self._emit(e)
            self._told.add(n)  # only once every listener returned: an interrupt in one leaves it owed
            self._tells.pop(n, None)

        tell = self._tells[n] = _Tell(told)
        return Trip(n, tell)

    def _tell_now(self) -> None:
        """Tell the listeners of the latest set now, on this thread, if no one has started to. For code that must find
        the ``stop_latch_set`` event recorded before it goes on (a session about to be sealed, on a thread no stop
        signal's follow-ups reach). Never waits for another thread that is telling them: a caller that needs the
        event waits for it, bounded, through ``_untold_since``. Never raises."""
        tell = self._tells.get(len(self._sets))
        if tell is not None:
            tell()

    def _untold_since(self, trips: int) -> list[int]:
        """The sets numbered after ``trips`` whose listeners are not told yet (sorted): a set whose follow-up has not
        run yet, or never will (an interrupt as its event was built). A recording that began at ``trips`` is not
        whole while any is listed. Reads only (the count, then each number): safe from any thread."""
        return [n for n in range(max(trips, 0) + 1, len(self._sets) + 1) if n not in self._told]  # sets are 1 up

    def clear(self, by: Identity) -> None:
        """A person clears the latch. Motion still needs a new start through the motion gate afterwards."""
        if not isinstance(by, Identity) or by.kind != "person":
            raise PermissionError("only a person clears the stop latch")
        with self._clear_lock:
            n = len(self._sets)  # no set can be made while it is set: the next number is free only after this clear
            if n == self._cleared_at:
                return
            self._cleared_at = n  # the clear: one store (``is_set``); the next set is numbered n + 1
        self._emit({"type": "stop_latch_cleared", "reason": self._sets[n].reason, "by": by.subject,
                    "t_ns": self._clock_ns()})


class _Tell:
    """Tells the listeners of one set, once, whichever thread runs it first: the stop signal's follow-ups on the
    main thread, the thread that set it (a hold), or the thread that ends the session (``StopLatch._tell_now``). A
    caller that finds another thread telling returns at once (a listener may be slow: a caller that needs the event
    waits for it, bounded, through ``StopLatch._untold_since``). Re-entrant: a listener that runs it again on the same
    thread returns at once. If telling raises (an interrupt in a listener) it is not run again: the set stays owed."""

    def __init__(self, told: Callable[[], None]):
        self._told = told
        self._lock = threading.RLock()
        self.started = False

    def __call__(self) -> None:
        if not self._lock.acquire(blocking=False):
            return
        try:
            if self.started:
                return
            self.started = True
            self._told()
        finally:
            self._lock.release()
