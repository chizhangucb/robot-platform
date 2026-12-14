"""The watchdog: its own thread, so a hung control loop cannot also hang the check on it."""
from __future__ import annotations

import threading
import time
from typing import Callable


class Watchdog:
    """Trips once when no command has arrived for ``timeout_s`` while armed, then calls ``on_trip(silence_s)``.

    System 0 writes ``last_ns`` on every command (a plain store, the cheapest feed there is). The thread sleeps
    until the deadline, never longer than a tenth of the timeout, and checks again on waking.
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

    @property
    def alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._stop.is_set()

    def arm(self, now_ns: int) -> None:
        if self.alive:
            raise RuntimeError("watchdog is already armed")
        self.last_ns = now_ns
        self.tripped = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), name="system0-watchdog", daemon=True)
        self._thread.start()

    def disarm(self) -> None:
        """Stop checking. Never waits for the thread: System 0 may call this while holding its lock, and the
        thread only ever sees its own stop event, so a new ``arm`` never revives an old thread."""
        self._stop.set()

    def _run(self, stop: threading.Event) -> None:
        cap = self.timeout_ns / 10 / 1e9
        try:
            while not stop.is_set():
                silence = self._clock_ns() - self.last_ns
                if silence >= self.timeout_ns:
                    self.tripped = True
                    stop.set()
                    self._on_trip(silence / 1e9)
                    return
                stop.wait(max(min((self.timeout_ns - silence) / 1e9, cap), 0.0005))
        except BaseException:  # noqa: BLE001 (a thread that ends here has already tripped)
            if not stop.is_set():  # the check itself failed: that is a trip too, never a silent exit
                self.tripped = True
                stop.set()
                self._on_trip(float("nan"))
