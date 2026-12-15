"""Stop signals during a write that must not be cut short. A stop is never deferred; only its exception is.

``held()`` wraps a block that must run to its end (a session write, a tick's records). While it runs, a stop signal
(SIGINT, SIGTERM, SIGHUP, SIGQUIT) runs every stop hook at once, from the handler: System 0 registers one per
instance, and it sets that System 0's stop latch, so no motor write starts after the signal even while the block is
stuck in I/O. Only the signal's own effect waits until the block is done: then the handler that was there before
runs (``KeyboardInterrupt`` for a Ctrl-C), or the default action. A hook sets a flag and nothing more; anything slow
or that writes (the latch's listeners, which record the stop in the session file the block may be writing) runs
after the block, before the signal's own effect.

Signals only reach the main thread, so elsewhere ``held`` changes nothing. Blocks nest: only the outermost one
installs handlers (``holding``), and the signal's effect waits for it. A signal that was ignored (``SIG_IGN``, as under
``nohup``) stays ignored, and one whose handler was not set from Python is left alone (it cannot be put back).
"""
from __future__ import annotations

import contextlib
import signal
import threading
import weakref
from collections.abc import Callable, Iterator
from typing import Any

#: the signals that mean stop: each one held this way latches at once
STOP_SIGNALS: tuple[signal.Signals, ...] = tuple(
    getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT") if hasattr(signal, n))

#: a hook takes the signal's name and returns what to run once the block is done (or None)
Hook = Callable[[str], "Callable[[], None] | None"]

_hooks: list[Any] = []  # weak refs to bound methods, plain functions in a lambda
#: what a hook or a follow-up raised: a stop must never fail because a hook did
errors: list[str] = []


def on_stop_signal(fn: Hook) -> None:
    """Run ``fn(signal name)`` at once when a stop signal comes during a held block. Bound methods are held weakly,
    so a dead System 0 drops off."""
    _hooks[:] = [r for r in _hooks if r() is not None]
    _hooks.append(weakref.WeakMethod(fn) if hasattr(fn, "__self__") else (lambda f=fn: f))


def _stop_now(name: str) -> list[Callable[[], None]]:
    later = []
    for ref in list(_hooks):
        fn = ref()
        if fn is None:
            continue
        try:
            after = fn(name)
        except Exception as e:  # noqa: BLE001 (one hook failing must not keep the next latch from being set)
            errors.append(f"stop hook: {type(e).__name__}: {e}")
            continue
        if after is not None:
            later.append(after)
    return later


def holding() -> bool:
    """True while a held block runs on the main thread (one of its handlers is in place)."""
    return any(getattr(signal.getsignal(s), "_rplat_hold", False) for s in STOP_SIGNALS)


@contextlib.contextmanager
def held() -> Iterator[None]:
    """Run the block to its end: a stop signal during it runs the stop hooks at once and its own effect after."""
    if threading.current_thread() is not threading.main_thread() or holding():
        yield  # not the main thread (no signal comes here), or inside a held block already (that one holds)
        return
    came: list[int] = []
    later: list[Callable[[], None]] = []
    old: dict[int, Any] = {}

    def handler(signum: int, frame: Any) -> None:
        later.extend(_stop_now(signal.Signals(signum).name))
        if signum not in came:
            came.append(signum)

    handler._rplat_hold = True  # type: ignore[attr-defined]  (how a nested block knows; no counter to go stale)
    try:
        try:
            for s in STOP_SIGNALS:  # SIGINT first, so it is put back last
                prev = signal.getsignal(s)
                if prev is None or prev == signal.SIG_IGN:
                    continue
                old[s] = prev  # before the install: whatever lands from here on, it is put back
                signal.signal(s, handler)
            yield
        finally:
            _put_back(old)
    finally:
        _after(later, came, old)


def _put_back(old: dict[int, Any]) -> None:
    """Put every handler back, whatever runs meanwhile. ``signal.signal`` first runs a signal still on its way, and
    that one's handler may raise (SIGINT's, once it is back): the rest are put back all the same and the first
    exception is raised after. SIGINT goes back last, so until then a Ctrl-C still finds the holding handler.
    (Blocking the signals instead does not work: a signal sent to the process goes to a thread that does not block
    it.)"""
    first: BaseException | None = None
    for s, prev in reversed(list(old.items())):
        for _ in range(3):
            try:
                signal.signal(s, prev)
                break
            except BaseException as e:  # noqa: BLE001 (a pending signal's handler ran first; put this one back anyway)
                first = first or e
    if first is not None:
        raise first


def _after(later: list[Callable[[], None]], came: list[int], old: dict[int, Any]) -> None:
    """Once the block is done: the hooks' follow-ups, then each signal's own effect, in the order they came."""
    for fn in later:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            errors.append(f"stop follow-up: {type(e).__name__}: {e}")
    first: BaseException | None = None
    for s in came:
        prev = old[s]
        if callable(prev):
            try:
                prev(s, None)
            except BaseException as e:  # noqa: BLE001 (every signal gets its effect; the first exception is raised)
                first = first or e
        else:  # SIG_DFL, put back above: the default action (for SIGTERM, the process ends here as it would have)
            signal.raise_signal(s)
    if first is not None:
        raise first
