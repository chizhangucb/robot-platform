"""The watchdog: its own thread, so a hung control loop cannot also hang the check on it."""
from __future__ import annotations

import threading
import time
from typing import Callable


class Watchdog:
    """Trips once when no command has arrived for ``timeout_s`` while armed, then calls ``on_trip(silence_s)``.

    System 0 feeds it on every command through ``feed``, never by writing ``last_ns``. One rule decides expiry
    everywhere (``expired``: silence at or past the timeout), for the thread, for System 0's write gate and for a
    feed, and the thread's decision and a feed's check-then-stamp run under one lock: once the watchdog has expired,
    nothing revives it. The thread sleeps until the deadline, never longer than a tenth of the timeout, and checks
    again on waking.
    """

    def __init__(self, timeout_s: float, on_trip: Callable[[float], None],
                 clock_ns: Callable[[], int] = time.monotonic_ns):
        if not (timeout_s and timeout_s > 0):
            raise ValueError("the watchdog is mandatory: timeout_s must be > 0")
        self.timeout_ns = int(timeout_s * 1e9)
        self.last_ns = 0
        self.tripped = False
        self._on_trip = on_trip
        self._clock_ns = clock_ns
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()  # the thread's trip decision and a feed's check-then-stamp

    def expired(self, now_ns: int) -> bool:
        """The one expiry rule: no command for the timeout or longer, or the thread already tripped."""
        return self.tripped or now_ns - self.last_ns >= self.timeout_ns

    def feed(self, write_started_ns: int, now_ns: int) -> bool:
        """A command was written: it started at ``write_started_ns`` and returned by ``now_ns``. Stamps the start,
        unless the watchdog expired by ``now_ns`` (a slow write past the timeout), in which case it trips instead
        and returns False: the caller holds. Never stamps over an expiry."""
        with self._lock:
            if self.expired(now_ns):
                self.tripped = True
                self._stop.set()
                return False
            self.last_ns = write_started_ns
            return True

    @property
    def alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._stop.is_set()

    def arm(self, now_ns: int) -> None:
        if self.alive:
            raise RuntimeError("watchdog is already armed")
        with self._lock:
            self.last_ns = now_ns
            self.tripped = False
            self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), name="system0-watchdog", daemon=True)
        self._thread.start()

    def disarm(self) -> None:
        """Stop checking. Never waits for the thread: System 0 may call this while holding its lock, and the
        thread only ever sees its own stop event, so a new ``arm`` never revives an old thread."""
        self._stop.set()

    def stopper(self) -> Callable[[], None]:
        """The call that stops the run armed now, and only that one: a later ``arm`` makes a new stop event this
        never sets. For a caller deciding without System 0's lock whether to stop the watchdog (a timed-out hold):
        take it before reading which run is armed, so a run armed after the read is never stopped by it."""
        return self._stop.set

    def _run(self, stop: threading.Event) -> None:
        from rplat import stop_signals

        stop_signals.off_this_thread()  # a stop signal goes to the stop thread
        cap = self.timeout_ns / 10 / 1e9
        try:
            while not stop.is_set():
                now = self._clock_ns()  # outside the lock: a slow clock never blocks a feed
                with self._lock:
                    silence = now - self.last_ns
                    trip = self.expired(now) and not stop.is_set()
                    if trip:
                        self.tripped = True
                        stop.set()
                if trip:
                    self._on_trip(silence / 1e9)
                    return
                stop.wait(max(min((self.timeout_ns - silence) / 1e9, cap), 0.0005))
        except BaseException:  # noqa: BLE001 (a thread that ends here has already tripped)
            if not stop.is_set():  # the check itself failed: that is a trip too, never a silent exit
                self.tripped = True
                stop.set()
                self._on_trip(float("nan"))
