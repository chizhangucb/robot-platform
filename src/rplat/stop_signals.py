"""Stop signals: a stop latches first, in the handler itself, before anything else runs.

A stop signal (SIGINT, SIGTERM, SIGHUP, SIGQUIT) that reaches our handler runs every stop hook at once, as the
handler's first step: System 0 registers one per instance, and it sets that System 0's stop latch. A hook sets a flag
and nothing more: no I/O, no lock that recording code can hold. Everything else (the hooks' follow-ups, such as the
latch's listeners that record the stop in the session file, and the signal's own effect, ``KeyboardInterrupt`` for a
Ctrl-C) runs after the latch.

Two scopes put the handler in place, both on the main thread only (signals only reach it; elsewhere both change
nothing):

- ``watching()``: the handler is in place for the whole scope. The loop wraps each episode in it, from before System
  0 arms until after it disarms, so there is no armed instant without it. Outside a held block a signal's follow-ups
  and effect run at once, right after the latch.
- ``held()`` wraps a block that must run to its end (a session write, a tick from its command to its records). A
  signal during it latches at once the same way; its follow-ups and effect wait until the outermost held block is
  done. Outside ``watching`` it puts the handler in place for the block and back after.

A signal that was ignored (``SIG_IGN``, as under ``nohup``) stays ignored, and one whose handler was not set from
Python is left alone (it cannot be put back). A signal whose previous handler is ``SIG_DFL`` gets the default action
(for SIGTERM the process ends) once the held block is done.
"""
from __future__ import annotations

import signal
import threading
import weakref
from collections.abc import Callable
from typing import Any

#: the signals that mean stop: each one latches at once
STOP_SIGNALS: tuple[signal.Signals, ...] = tuple(
    getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT") if hasattr(signal, n))

#: a hook takes the signal's name and returns what to run once the block is done (or None)
Hook = Callable[[str], "Callable[[], None] | None"]

_hooks: list[Any] = []  # weak refs to bound methods, plain functions in a lambda
#: what a hook or a follow-up raised: a stop must never fail because a hook did
errors: list[str] = []


def on_stop_signal(fn: Hook) -> None:
    """Run ``fn(signal name)`` at once when a stop signal comes while the handler is in place. Bound methods are held
    weakly, so a dead System 0 drops off."""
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


class _State:
    """The main thread's handler state. Every change a signal could interleave with is one list call or one store."""

    def __init__(self) -> None:
        self.installed = False
        self.old: dict[int, Any] = {}  # signal -> the handler to put back
        self.blocks: list[object] = []  # open held blocks; while any is open a signal's effect waits
        self.busy = False  # putting handlers in place or back: a signal's effect waits
        self.draining = False
        self.came: list[tuple[int, Any]] = []  # (signal, its previous handler), in the order they came
        self.later: list[Callable[[], None]] = []  # the hooks' follow-ups


_st = _State()


def _main() -> bool:
    return threading.current_thread() is threading.main_thread()


def holding() -> bool:
    """True while a held block runs on the main thread."""
    return _main() and bool(_st.blocks)


def _handler(signum: int, frame: Any) -> None:
    _st.later.extend(_stop_now(signal.Signals(signum).name))  # first, before anything else: the latch
    if all(s != signum for s, _ in _st.came):
        _st.came.append((signum, _st.old.get(signum, _default(signum))))
    if _st.blocks or _st.busy or _st.draining or _entering(frame):
        return  # a held block, or this module's own bookkeeping: the effect runs once it is done
    _drain()


def _entering(frame: Any) -> bool:
    """Whether the signal came while a scope was being entered (the frame it interrupted, or one that frame runs
    for, such as a tracer's)."""
    while frame is not None:
        if frame.f_code in _WAIT_IN:
            return True
        frame = frame.f_back
    return False


_handler._rplat_hold = True  # type: ignore[attr-defined]


def _default(signum: int) -> Any:
    return signal.default_int_handler if signum == signal.SIGINT else signal.SIG_DFL


def _drain() -> None:
    """The follow-ups, then each signal's own effect, in the order they came. Each one runs once (taken off its list
    before it runs); a signal that comes meanwhile is picked up before this returns."""
    first: BaseException | None = None
    while True:
        _st.draining = True
        try:
            while _st.later:
                try:
                    fn = _st.later.pop(0)
                except IndexError:
                    break
                try:
                    fn()
                except Exception as e:  # noqa: BLE001
                    errors.append(f"stop follow-up: {type(e).__name__}: {e}")
            while _st.came:
                try:
                    s, prev = _st.came.pop(0)
                except IndexError:
                    break
                try:
                    if callable(prev):
                        prev(s, None)
                    else:  # SIG_DFL: the default action (for SIGTERM the process ends here, as it would have)
                        signal.signal(s, signal.SIG_DFL)
                        signal.raise_signal(s)
                except BaseException as e:  # noqa: BLE001 (every signal gets its effect; the first exception is raised)
                    first = first or e
        finally:
            _st.draining = False
        if not (_st.later or _st.came):
            break
    if first is not None:
        raise first


def _install() -> bool:
    """Put the handler in place for every stop signal. False if it already is (an outer scope did). Nothing can be
    open without the handler, so a block or signal left listed by an interrupted scope is dropped (its effect was
    the interrupt that cut that scope short)."""
    if _st.installed:
        return False
    if not _st.draining:  # a follow-up that writes puts it back in place mid drain: what came is still to run
        _st.blocks.clear()
        _st.came.clear()
    try:  # until SIGINT's is in place the old handler may raise at any line: everything done is undone
        for s in STOP_SIGNALS:  # SIGINT first, so it is put back last
            prev = signal.getsignal(s)
            if prev is None or prev == signal.SIG_IGN or getattr(prev, "_rplat_hold", False):
                continue
            _st.old[s] = prev  # before the install: whatever lands from here on, it is put back
            signal.signal(s, _handler)
        _st.installed = True  # last: never marked in place while it is not
    except BaseException:
        _uninstall()
        raise
    return True


def _uninstall() -> None:
    """Marked not in place first, then put back: once SIGINT's old handler is back it may raise at any line, and
    the state must already say so (else the next scope would trust a handler that is gone). The previous handlers
    stay listed until all are back."""
    _st.installed = False
    try:
        _put_back(dict(_st.old))  # until each is back, a signal still finds our handler and its previous one here
    finally:
        _st.old.clear()


def _put_back(old: dict[int, Any]) -> None:
    """Put every handler back, whatever runs meanwhile. ``signal.signal`` first runs a signal still on its way, and
    that one's handler may raise (SIGINT's, once it is back): the rest are put back all the same and the first
    exception is raised after. SIGINT goes back last, so until then a Ctrl-C still finds our handler."""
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


class held:
    """Run the block to its end: a stop signal during it latches at once, its follow-ups and effect come after."""

    def __enter__(self) -> held:
        self._tok: object | None = None
        self._mine = False
        if not _main():
            return self
        try:
            _st.busy = True  # a signal before this store: nothing is done yet, it is raised before the block
            self._mine = _install()
            self._tok = tok = object()
            _st.blocks.append(tok)
        finally:
            _st.busy = False
        return self

    def __exit__(self, *exc: Any) -> bool:
        tok = self._tok
        if tok is None:
            return False
        try:
            _st.busy = True
            try:
                _st.blocks.remove(tok)
            except ValueError:
                pass
            if self._mine:
                _uninstall()
        finally:
            _st.busy = False
        if not (_st.blocks or _st.draining) and (_st.later or _st.came):
            _drain()  # not from inside a drain (a follow-up that writes): that one picks them up
        return False


class watching:
    """The handler in place for the whole scope: a stop signal latches first, then its effect runs at once (or once
    the held block it came in is done)."""

    def __enter__(self) -> watching:
        self._mine = False
        if not _main():
            return self
        try:
            _st.busy = True
            self._mine = _install()
        finally:
            _st.busy = False
        return self  # a signal from here to the body waits (``_WAIT_IN``): it is drained by the next block or signal

    def __exit__(self, *exc: Any) -> bool:
        if not self._mine:
            return False
        try:
            _st.busy = True
            _uninstall()
        finally:
            _st.busy = False
        if not (_st.blocks or _st.draining) and (_st.later or _st.came):
            _drain()  # not from inside a drain (a follow-up that writes): that one picks them up
        return False


#: a signal landing in these waits: raising there would leave the handler in place for good. An ``__exit__``
#: drains what came before it returns; a signal on its very last line waits for the next drain (the next held
#: block's end, the next signal, or the end of ``watching``)
_WAIT_IN = frozenset({watching.__enter__.__code__, watching.__exit__.__code__, held.__enter__.__code__,
                      held.__exit__.__code__})
