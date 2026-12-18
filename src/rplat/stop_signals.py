"""Stop signals: a stop latches first, before anything else runs, whatever the control thread is doing.

A stop signal (SIGINT, SIGTERM, SIGHUP, SIGQUIT) runs every stop hook at once: System 0 registers one per instance,
and it sets that System 0's stop latch. A hook sets a flag and nothing more: no I/O, no lock that recording code can
hold. Everything else (the hooks' follow-ups, such as the latch's listeners that record the stop in the session
file, and the signal's own effect, ``KeyboardInterrupt`` for a Ctrl-C) runs after the latch, on the main thread.

Who runs the hooks. A Python signal handler runs only on the main thread, between bytecodes, so a main thread inside
a system call the kernel will not cut short (a disk write, a lock wait in C) runs it only once that call returns:
a chunk write measured 21 to 238 ms under disk load. So while a scope is open the main thread blocks the stop
signals, and a stop thread of this module takes them. The kernel gives a signal to a thread that does not block it;
Python's C-level handler, run on that thread, writes the signal's number to the wakeup fd; the stop thread, waiting
on that fd, runs the hooks at once. It needs the interpreter lock for that, which a thread in a system call, a lock
wait or a C call that releases it has let go of, and which pure Python code hands over within the switch interval.
The main thread's handler still runs, at its next bytecode: it latches too if the stop thread has not yet (one of
the two does it, one at a time), then runs the follow-ups and the effect. The limit: a C call that holds the
interpreter lock throughout delays both until it returns; nothing written in Python can run meanwhile. A full garbage
collection is one: the control loop freezes the heap for each episode, so one inside it is short. Threads
started inside a scope inherit the blocked signals, and the threads rplat starts block them on themselves
(``off_this_thread``), so the kernel hands a signal straight to the stop thread. A process started inside a scope
inherits the blocked signals too. The one process on the station path, sim6's camera worker
(``rplat.adapters.sensors.sim``), starts in a process group of its own with its signal mask cleared and the stop and
terminal signals ignored: its parent ends it, and nothing it does is on the stop path.

Two scopes put the handler in place, both on the main thread only (elsewhere both change nothing). Code off the
main thread cannot put it in place: it asks ``stop_path()`` whether a main thread scope has, with the stop thread
taking the signals, and an episode there does not arm without one (``rplat.station.loop``). Code that drives System
0 outside the control loop (a proof, a sim rollout) arms it the same way, through ``armed()``.

A scope never ends under an armed System 0 that relies on it. Each time the handler is put in place it gets a new
number (``cover``); a System 0 that arms while it is in place keeps that number. Ending the scope first marks the
handler not in place, then runs every scope-end hook (``on_scope_end``): each System 0 armed under that number sets
its latch, as a stop signal would (a flag, no I/O, no lock), and only then are the handlers put back. A System 0
arming meanwhile checks the number is still in place right after it arms, and latches itself if not
(``covered``): one of the two always sees the other, so there is no instant where a System 0 that armed under the
handler is armed with no stop path. The latches' follow-ups (the stop events) run after, like a signal's.

A stop that came in under a number ends arming under it. A stop signal latches only the System 0s that exist as its
hooks are walked; one made after (an episode thread building its rig while the main thread waits with the signals
blocked) would otherwise arm under the same handler. So the latch path first stores the handler's number as stopped
(one store, no lock, no I/O), then walks the hooks; ``covered`` is False for a stopped number, so a System 0 arming
under it latches itself (the same check as above: it armed before the store and the walk latches it, or after and it
sees the store), and ``stop_path`` names why, so an episode off the main thread refuses before it arms. A new scope
gets a new number and arms as before.

- ``watching()``: the handler is in place for the whole scope. The loop wraps each episode in it, from before System
  0 arms until after it disarms, so there is no armed instant without it. Outside a held block a signal's follow-ups
  and effect run at once, right after the latch. SIGTERM and SIGHUP at their default action raise ``Terminated``
  there, as under ``as_interrupt``: an armed run ends like a Ctrl-C (latched, then sealed), never killed part way.
- ``held()`` wraps a block that must run to its end (a session write, a tick from its command to its records). A
  signal during it latches at once the same way; its follow-ups and effect wait until the outermost held block is
  done. Outside ``watching`` it puts the handler in place for the block and back after.
- ``device_call()`` wraps a call out to a device inside a held block (System 0's arm write and force read). A held
  signal's effect (the interrupt) may cut it short: ``CUT_SHORT_S`` after the signal came, or at once when a second
  stop signal comes, so a device that never answers never keeps a Ctrl-C from ending the run (CHI-1162). Only the
  effect lands there: the follow-ups still wait for the held blocks to unwind, so a listener never runs inside the
  code it interrupted. The stop thread wakes the main thread for it (``_cut_short``). The effect counts as delivered
  only once its exception is seen leaving the outermost open device call: one Python drops (raised inside a
  finalizer, a weakref or gc callback, or a device call inside one) is raised again at the next cut check, or as
  that call returns, and never twice to the caller. One the device code is handling (an ``except`` that caught
  it, a ``finally`` it runs) is left alone for ``CLEANUP_S``, then raised again. A further stop signal raises it at
  once: the second Ctrl-C always gets out. A stop signal whose effect a cut raised is that signal's effect until
  the held blocks are done: the same signal again, or the stop thread's wake, runs it no second time.

A signal that was ignored (``SIG_IGN``, as under ``nohup``) stays ignored, and one whose handler was not set from
Python is left alone (it cannot be put back). Outside ``watching`` (a held block on its own) a signal whose previous
handler is ``SIG_DFL`` gets the default action (for SIGTERM the process ends) once the held block is done.
``as_interrupt`` turns SIGTERM and SIGHUP into an interrupt like Ctrl-C (``Terminated``) for a command that wants
every stop to end its run cleanly, between its armed scopes too.
"""
from __future__ import annotations

import contextlib
import _thread
import functools
import itertools
import os
import select
import signal
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from typing import Any

#: the signals that mean stop: each one latches at once
STOP_SIGNALS: tuple[signal.Signals, ...] = tuple(
    getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT") if hasattr(signal, n))
_STOP_NUMS = frozenset(int(s) for s in STOP_SIGNALS)
#: the stop signals whose default action ends the process and that ``as_interrupt`` and ``watching`` raise as
#: ``Terminated`` instead (SIGQUIT keeps its own default action)
_TERMINATE = frozenset(int(getattr(signal, n)) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n))
#: while a scope is open, a thread holding the interpreter lock gives it up after at most this long when another
#: wants it (Python's default is 5 ms), so the stop thread waits at most about this for it behind pure Python code
#: on any thread. The control loop runs its episodes at this interval already (``rplat.station.loop``)
SWITCH_INTERVAL_S = 0.0005
#: how long a held stop signal's effect waits for a device call (``device_call``) before it cuts it short: five
#: times a real bus's own timeout (the SO-101's is 50 ms), so a write that answers is never cut, and short enough
#: that a Ctrl-C still feels immediate
CUT_SHORT_S = 0.25
#: while a cut is owed, the stop thread wakes the main thread again this often (it may have been somewhere a cut
#: cannot land, such as a device call's own entry)
CUT_RETRY_S = 0.05
#: how long a cut's interrupt that the device code is handling (an ``except`` that caught it, or a ``finally`` or
#: ``__exit__`` it runs on its way out) is left alone before it is raised again: a cleanup gets as long as the write
#: itself did, and device code that caught it and carries on (a retry) is cut again then. A further stop signal
#: raises it at once
CLEANUP_S = 0.25
#: the byte the main thread writes to the stop thread's pipe to say a held signal's clock started (no signal has it)
_POKE = 255

#: a hook takes the signal's name and returns what to run once the block is done (or None)
Hook = Callable[[str], "Callable[[], None] | None"]

#: the hooks by a serial: weak refs to bound methods (a dead one reads None and is dropped by key on a later
#: registration, never by a callback the collector runs at any line), plain functions in a lambda. Read with
#: ``dict.copy()``, one C call under the interpreter lock: a hook added or dropped on another thread meanwhile can
#: neither raise nor be missed (a list pruned and put back could lose one added between the two; iterating a
#: ``WeakSet`` raises if it changes size)
_hooks: dict[int, Any] = {}
#: what ``on_scope_end`` registered, the same way
_scope_hooks: dict[int, Any] = {}
_serial = itertools.count(1)
#: what a hook or a follow-up raised: a stop must never fail because a hook did
errors: list[str] = []


def _register(reg: dict[int, Any], fn: Callable[..., Any]) -> None:
    for k, ref in reg.copy().items():  # drop the dead by key: an entry added meanwhile is never touched
        if ref() is None:
            reg.pop(k, None)
    reg[next(_serial)] = weakref.WeakMethod(fn) if hasattr(fn, "__self__") else (lambda f=fn: f)


def on_stop_signal(fn: Hook) -> None:
    """Run ``fn(signal name)`` at once when a stop signal comes while the handler is in place. Bound methods are held
    weakly, so a dead System 0 drops off. ``fn`` may run twice for one signal, from the stop thread and from the
    main thread's handler, whichever comes first latching: it must do its work once, as setting a latch does (the
    second set finds it set and returns no follow-up)."""
    _register(_hooks, fn)


def on_scope_end(fn: Callable[[int], "Callable[[], None] | None"]) -> None:
    """Run ``fn(number)`` when the handler numbered ``number`` (``cover``) is about to be put back, after it is marked
    not in place and before any handler goes back. Like a stop hook: a flag, no I/O, no lock; it returns what to run
    after (or None). Held weakly like ``on_stop_signal``."""
    _register(_scope_hooks, fn)


def cover() -> int | None:
    """The number of the handler in place now (a new one each time a scope puts it in place), or None when none is.
    Plain reads, from any thread."""
    n = _st.gen
    return n if _st.installed else None


def covered(n: int) -> bool:
    """Whether the handler numbered ``n`` is still in place and no stop signal has come in under it: once one has,
    nothing arms under ``n`` (a new scope, a new number, arms again)."""
    return _st.installed and _st.gen == n and _st.stopped != n


#: (thread id, token) of every latch running now. The stop thread and the main thread's handler may latch at the
#: same time, and neither waits for the other to set the latch (a lock here once made the main thread's latch wait
#: for a stop thread the OS had paused). Only then does the main thread wait for the other's follow-ups to be listed,
#: so the follow-up that tells the listeners is never left behind.
_latchers: list[tuple[int, object]] = []
_latched = threading.Condition(threading.RLock())  # re-entrant: a second signal's handler may run inside the first's
#: how long the main thread's handler waits for the stop thread's follow-ups (it takes microseconds)
FOLLOW_UPS_S = 1.0


def _latch_all(name: str) -> None:
    # one store, before the hooks are walked: a System 0 made after the walk sees it when it arms and latches itself
    # (``covered``), and an episode off the main thread refuses before it arms (``stop_path``)
    _st.stopped = _st.gen
    me = (threading.get_ident(), object())
    _latchers.append(me)  # one list call each: no lock before the latch
    later: list[Callable[[], None]] = []
    try:
        later = _stop_now(name)
    finally:
        _st.later.extend(later)  # listed before this latch counts as done
        _latchers.remove(me)
        with _latched:
            _latched.notify_all()
    main = threading.main_thread().ident
    if me[0] == main and any(t != main for t, _ in _latchers):
        with _latched:
            if not _latched.wait_for(lambda: all(t == main for t, _ in _latchers), timeout=FOLLOW_UPS_S):
                errors.append(f"the stop thread's follow-ups were not listed within {FOLLOW_UPS_S} s")


def _stop_now(name: str) -> list[Callable[[], None]]:
    later = []
    for ref in _hooks.copy().values():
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
        #: when the first signal now waiting in ``came`` was held (``time.monotonic_ns``), stamped as it is held
        #: (meaningful only while ``came`` is not empty): a device call is cut short ``CUT_SHORT_S`` after it
        self.held_ns = 0
        #: another stop signal came while one was held: a device call is cut short at once
        self.urgent = False
        #: the effect a cut raised inside a device call (``_cut``) not yet seen leaving it: (the exception, its
        #: signal, the outermost open device call's token). Owed until that call's exit sees it pass (an inner
        #: call's exit does not count: code around it may still drop or catch it): raised again at the next cut
        #: check if it was dropped (a finalizer, a weakref or gc callback) or caught, or as that call returns
        self.out: tuple[BaseException, int, object] | None = None
        #: when the owed effect was last raised (``time.monotonic_ns``): handled by the device code (``_propagating``)
        #: it is left alone for ``CLEANUP_S`` from then. None: a further stop signal came, raise it at the next chance
        #: (never a time: the monotonic clock may read less than ``CLEANUP_S``, as on a machine just booted)
        self.out_ns: int | None = None
        #: the signals whose effect a cut raised while the held blocks open now were open: the same signal again
        #: (or the stop thread's wake for it) lists nothing until they are done, so its effect never runs twice
        self.cut: list[int] = []
        #: the signal the stop thread last woke the main thread's handler with to cut (``_cut_short``), until a
        #: handler run takes it (0: none). Such a run lists no effect: it is a wake, not a stop signal
        self.asked = 0
        self.mask: Any = None  # the main thread's signal mask before the scope blocked the stop signals
        self.wake: int | None = None  # the wakeup fd before the scope pointed it at the stop thread
        self.switch: tuple[float, float] | None = None  # (the switch interval before the scope, the one it set)
        self.gen = 0  # the handler's number: one more each time it is put in place (``cover``)
        self.stopped = 0  # the number a stop signal last came in under: nothing arms under it (``covered``)
        #: a ``watching`` scope is open: SIGTERM and SIGHUP at their default action stop like a Ctrl-C (``Terminated``)
        self.terminate = False
        #: the ``Terminated`` a converted SIGTERM or SIGHUP raised, and whether Python dropped it ("Exception
        #: ignored": its handler ran inside a ``__del__`` or a weakref callback, rplat's own hooks among them)
        self.term_exc: BaseException | None = None
        self.term_lost = False
        self.unraisable: Callable[[Any], Any] = sys.unraisablehook  # the hook ``watching`` put back


_st = _State()


class _Taker:
    """The stop thread, one per process: it waits on its pipe, Python's wakeup fd while a scope is open."""

    def __init__(self) -> None:
        self.pid = -1
        self.thread: threading.Thread | None = None
        self.w = -1  # the pipe's write end: the wakeup fd while a scope is open
        self.forward = -1  # the wakeup fd the scope replaced: every byte is passed on to it
        self.cv = threading.Condition()
        self.asked = 0  # flushes the main thread asked for (a 0 byte each: no signal has number 0)
        self.done = 0  # flushes the stop thread has answered, every signal byte before each one latched
        self.cut_ns = 0  # when this thread last woke the main thread to cut a device call short (``_cut_short``)


_taker = _Taker()
#: how long a scope's end waits for the stop thread to latch a signal it was already given (it takes microseconds)
FLUSH_S = 0.1


def _take(r: int) -> None:
    """The stop thread: every stop signal's number that the C-level handler writes, latched at once."""
    with contextlib.suppress(Exception):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)  # it is the thread meant to take them
    while True:
        wait = _cut_wait()
        if wait is not None:  # a stop signal is held: wake when a device call it waits on is owed a cut
            try:
                ready = select.select([r], [], [], wait)[0]
            except (OSError, ValueError):
                return
            if not ready:
                try:
                    _cut_short()
                except Exception as e:  # noqa: BLE001 (the thread must outlive any hook)
                    errors.append(f"stop thread: {type(e).__name__}: {e}")
                continue
        try:
            got = os.read(r, 512)
        except OSError:
            return
        if not got:
            return
        flushes = 0
        while got:
            for b in got:
                if b == 0:
                    flushes += 1
                    continue
                if b == _POKE:  # the main thread held a signal: the wait above is worked out again
                    continue
                fwd = _taker.forward
                if fwd >= 0:
                    with contextlib.suppress(OSError):
                        os.write(fwd, bytes((b,)))
                if b in _STOP_NUMS:
                    try:
                        _latch_all(signal.Signals(b).name)
                    except Exception as e:  # noqa: BLE001 (the thread must outlive any hook)
                        errors.append(f"stop thread: {type(e).__name__}: {e}")
            # a signal this thread was given runs its C handler as the read returns: its byte is in the pipe now
            got = os.read(r, 512) if flushes and select.select([r], [], [], 0)[0] else b""
        if flushes:
            with _taker.cv:
                _taker.done += flushes
                _taker.cv.notify_all()


def _cut_wait() -> float | None:
    """How long the stop thread may wait on its pipe before it wakes the main thread to cut a device call short
    (``_cut_short``): None while no stop signal is held and no cut's effect is owed. Plain reads."""
    if not (_st.came or _st.out is not None):
        return None
    now = time.monotonic_ns()
    at = now if _st.urgent else _st.held_ns + int(CUT_SHORT_S * 1e9)
    at = max(at, _taker.cut_ns + int(CUT_RETRY_S * 1e9))  # one wake per CUT_RETRY_S at most
    return max(0.0, (at - now) / 1e9)


def _cut_short() -> None:
    """The stop thread, once a held signal is owed a cut: if the main thread is in a device call, run the main
    thread's handler again (``_thread.interrupt_main``, the signal it holds, or the one whose cut's effect is still
    owed), which cuts the call short where it can (``_may_cut``). Under ``_cut_lock``, which a device call takes to
    end: no handler run is asked for once the call has ended.

    The handler runs later, at the main thread's next bytecode, and the main thread may cut or drain meanwhile (a
    second stop signal), so the run may find nothing left to do. It never lists the signal again, so its effect
    never runs a second time: the run takes the wake (``asked``) and lists nothing, and a signal whose effect a cut
    already raised lists nothing until the held blocks are done (``cut``)."""
    with _cut_lock:
        _taker.cut_ns = time.monotonic_ns()
        if _st.draining or not any(type(t) is _IO for t in _st.blocks.copy()):
            return
        came, o = _st.came.copy(), _st.out
        if came:
            signum = came[0][0]
        elif o is not None:
            signum = o[1]
        else:  # drained meanwhile
            return
        _st.asked = signum  # before the wake: the run it causes takes it
        _thread.interrupt_main(signum)  # also a byte in this thread's pipe: latching again changes nothing


def _poke() -> None:
    """Tell the stop thread a signal is held now, so it works out when a device call is owed a cut. One write to its
    pipe (no lock): safe in a signal handler. Never raises."""
    if _taker.pid == os.getpid() and _taker.w >= 0:
        with contextlib.suppress(OSError):
            os.write(_taker.w, bytes((_POKE,)))


def _flush_taker() -> None:
    """Wait until the stop thread has latched every signal it was already given (a scope's end: after it, a signal
    it is late with would meet the handler put back)."""
    t = _taker.thread
    if t is None or _taker.pid != os.getpid() or not t.is_alive():
        return
    with _taker.cv:
        _taker.asked += 1
        n = _taker.asked
    try:
        os.write(_taker.w, b"\0")
    except OSError:
        return
    with _taker.cv:
        if not _taker.cv.wait_for(lambda: _taker.done >= n, timeout=FLUSH_S):
            errors.append(f"stop thread did not answer within {FLUSH_S} s")


def off_this_thread() -> None:
    """Block the stop signals on the calling thread: a thread rplat starts calls it first, so the kernel never gives
    a stop signal to a thread that may be busy, and the stop thread takes it at once. Never raises."""
    with contextlib.suppress(Exception):
        signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)


def _taker_running() -> bool:
    """Start the stop thread in this process if it is not running. False if it cannot run (then the main thread's
    handler alone latches, as it would without one)."""
    t = _taker.thread
    if t is not None and _taker.pid == os.getpid() and t.is_alive():
        return True
    try:
        r, w = os.pipe()
        os.set_blocking(w, False)
        th = threading.Thread(target=_take, args=(r,), name="rplat-stop-signals", daemon=True)
        th.start()
    except Exception as e:  # noqa: BLE001
        errors.append(f"stop thread did not start: {type(e).__name__}: {e}")
        return False
    _taker.pid, _taker.thread, _taker.w = os.getpid(), th, w
    return True


def _hand_to_taker() -> None:
    """Point the wakeup fd at the stop thread, then block the stop signals on this (the main) thread: from here a
    signal goes to a thread that is free to take it, never to a main thread stuck in a call."""
    if not _taker_running():
        return
    prev = signal.set_wakeup_fd(_taker.w, warn_on_full_buffer=False)
    _st.wake = prev
    _taker.forward = prev if prev != _taker.w else -1
    was = sys.getswitchinterval()
    _st.switch = (was, min(was, SWITCH_INTERVAL_S))
    sys.setswitchinterval(_st.switch[1])
    _st.mask = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)


def _take_back() -> None:
    """Unblock first (a signal waiting on this thread lands now, on our handler, still in place), let the stop thread
    latch any signal it was already given, then the wakeup fd back. Each step runs even if another raised."""
    mask, wake, switch = _st.mask, _st.wake, _st.switch
    _st.mask = _st.wake = _st.switch = None
    try:
        if mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)  # a signal from here on comes to this thread
            _flush_taker()  # and one the stop thread was given before is latched now, while our handler is in place
    finally:
        if switch is not None and sys.getswitchinterval() == switch[1]:  # unless the scope's code set its own
            sys.setswitchinterval(switch[0])
        if wake is not None:
            _taker.forward = -1
            signal.set_wakeup_fd(wake)


def _main() -> bool:
    return threading.current_thread() is threading.main_thread()


def stop_path() -> str | None:
    """None when a stop signal now latches every System 0 in this process at once, whatever thread it runs on: the
    handler is in place (a scope is open on the main thread) and the stop thread takes the signals. Else why not.
    Plain reads, from any thread."""
    if not _st.installed:
        return ("no stop handler is in place: a stop signal would latch nothing. Off the main thread an episode arms "
                "only inside stop_signals.watching() opened on the main thread")
    if _st.stopped == _st.gen:
        return (f"a stop signal came in under this stop handler (number {_st.gen}): nothing arms under it; a new "
                "stop_signals.watching() scope arms again")
    t = _taker.thread
    if _st.mask is None or t is None or _taker.pid != os.getpid() or not t.is_alive():
        return "the stop thread is not taking the stop signals: a stop signal could wait on a busy main thread"
    return None


def stopped() -> bool:
    """True when a stop signal has come in under the handler in place now: it latched every System 0 armed under it,
    and nothing more arms under it. Plain reads, from any thread."""
    return _st.installed and _st.stopped == _st.gen


def holding() -> bool:
    """True while a held block runs on the main thread."""
    return _main() and bool(_st.blocks)


def _handler(signum: int, frame: Any) -> None:
    again = bool(_st.came) or _st.out is not None  # one is held or owed already: another signal (or a wake)
    _latch_all(signal.Signals(signum).name)  # first, before anything else: the latch (done if the stop thread was first)
    asked = _st.asked == signum  # the stop thread's wake to cut (``_cut_short``): no new signal, nothing listed
    if asked:
        _st.asked = 0
    elif not again:
        _st.held_ns, _st.urgent = time.monotonic_ns(), False  # before it is listed: the stop thread reads both
    if not asked and signum not in _st.cut and all(s != signum for s, _ in _st.came):
        prev = _st.old.get(signum, _default(signum))
        if prev == signal.SIG_DFL and _st.terminate and signum in _TERMINATE:
            prev = _raise_terminated  # under ``watching``: the run ends like a Ctrl-C, never killed mid scope
        _st.came.append((signum, prev))
    if _st.blocks or _st.busy or _st.draining or _entering(frame):
        # a held block, or this module's own bookkeeping: the effect runs once it is done, or cuts a device call
        # short (``device_call``) once it waited CUT_SHORT_S or another stop signal came
        if again and not asked:
            # another stop signal: cut at once, and an owed effect is raised again at the next chance, however the
            # device code is handling it (the second Ctrl-C always gets out, as without a scope)
            _st.urgent, _st.out_ns = True, None
        _poke()
        if _may_cut(frame):
            _cut()
        return
    _drain()


def _may_cut(frame: Any) -> bool:
    """Whether a held signal's effect lands here and now: the main thread is in a device call (the innermost open
    block; not a held block inside it, nor this module's own steps), and the signal waited ``CUT_SHORT_S`` or
    another one came. ``frame`` (the one a handler interrupted) is checked as a drain's would be."""
    b = _st.blocks
    return ((bool(_st.came) or _st.out is not None) and bool(b) and type(b[-1]) is _IO
            and not (_st.busy or _st.draining)
            and (_st.urgent or time.monotonic_ns() - _st.held_ns >= CUT_SHORT_S * 1e9)
            and (frame is None or not _entering(frame)))


def _cut() -> None:
    """The held signals' effects (the interrupt) now, inside a device call. The follow-ups stay listed and run as
    the held blocks unwind (``held.__exit__``), so a listener never runs inside the code the interrupt cut short,
    where it could wait on a lock that code holds (CHI-1162).

    The effect is delivered only once its exception is seen leaving the outermost open device call
    (``device_call.__exit__``); until then it is owed (``out``). Raised where Python drops it (a ``__del__``, a
    weakref or gc callback: "Exception ignored", a device call inside one included), it is raised again here, at the
    next cut check, the same exception, so the caller gets it once. Handled by the device code (an ``except`` that
    caught it, or a ``finally`` or ``__exit__`` it runs on its way out), it is left alone for ``CLEANUP_S``, so a
    cleanup is not cut part way, then raised again: Python cannot tell a cleanup that will pass it on from code that
    caught it and carries on, and neither may keep the run going. A further stop signal raises it at once."""
    o = _st.out
    if o is not None and _due(o[0]):
        _st.out_ns = time.monotonic_ns()
        raise o[0]
    if not _st.came:
        return
    _st.draining = True
    try:
        first, ran = _effects()
    finally:
        _st.draining = False
    _st.cut.extend(ran)  # each ran once: the same signal again lists nothing while the held blocks are open
    if first is None:
        return
    tok = next((t for t in _st.blocks.copy() if type(t) is _IO), None)  # the outermost device call
    if tok is not None:  # owed until seen leaving that call (stamped, then one store)
        _st.out_ns = time.monotonic_ns()
        _st.out = (first[0], first[1], tok)
        _poke()  # the stop thread may have worked its wait out meanwhile (nothing listed, nothing owed: no limit)
    raise first[0]


def _due(e: BaseException) -> bool:
    """Whether the owed effect ``e`` is raised again now: it is not being handled on this thread (dropped, or caught
    and done with), or it has been for ``CLEANUP_S`` since it was last raised, or a further stop signal came."""
    at = _st.out_ns
    return at is None or not _propagating(e) or time.monotonic_ns() - at >= CLEANUP_S * 1e9


def _propagating(e: BaseException) -> bool:
    """Whether ``e`` is being handled on this thread: the exception being handled now (an ``except`` that caught it,
    a ``finally`` or an ``__exit__`` it runs), or one that exception was raised from or during."""
    todo, seen = [sys.exception()], set()
    while todo:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        if x is e:
            return True
        seen.add(id(x))
        todo += (x.__cause__, x.__context__)
    return False


def _left(e: BaseException, exc: BaseException | None) -> bool:
    """Whether the exception ``exc`` leaving a device call delivers the cut's effect ``e``: ``e`` itself, or an
    interrupt raised from or during it (a second stop's). An error the device code raised from it does not."""
    if exc is e:
        return True
    if exc is None or isinstance(exc, Exception):
        return False
    todo, seen = [exc.__cause__, exc.__context__], set()
    while todo:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        if x is e:
            return True
        seen.add(id(x))
        todo += (x.__cause__, x.__context__)
    return False


def _entering(frame: Any) -> bool:
    """Whether the signal came while a scope was being entered (the frame it interrupted, or one that frame runs
    for, such as a tracer's), or inside a trace function (a debugger's, a sweep's). An exception a trace function
    raises lands where no ``with`` can clean up: on a ``with`` statement's last line it skips that ``__exit__``, and
    the handler would stay in place for good. There the effect waits for the next drain, as it does here."""
    tracer = _code(sys.gettrace())
    while frame is not None:
        if frame.f_code in _WAIT_IN:
            return True
        up = frame.f_back
        if frame.f_code is tracer or (up is not None and frame.f_code is _code(up.f_trace)):
            return True
        frame = up
    return False


def _code(fn: Any) -> Any:
    """The code a trace function runs (a function, a bound method or an object with ``__call__``), else None."""
    if fn is None:
        return None
    fn = getattr(fn, "__func__", fn)
    return getattr(fn, "__code__", None) or getattr(getattr(type(fn), "__call__", None), "__code__", None)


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
            raised, _ = _effects()
            first = first or (raised[0] if raised is not None else None)
        finally:
            _st.draining = False
        if not (_st.later or _st.came):
            break
    if first is not None:
        raise first


def _effects() -> tuple[tuple[BaseException, int] | None, list[int]]:
    """Each held signal's own effect, in the order they came, each once (taken off its list before it runs). Returns
    the first exception one raised with its signal, and the signals whose effect ran."""
    first: tuple[BaseException, int] | None = None
    ran: list[int] = []
    while _st.came:
        try:
            s, prev = _st.came.pop(0)
        except IndexError:
            break
        ran.append(s)
        try:
            if callable(prev):
                prev(s, None)
            else:  # SIG_DFL: the default action (for SIGTERM the process ends here, as it would have)
                signal.signal(s, signal.SIG_DFL)
                signal.pthread_sigmask(signal.SIG_UNBLOCK, (s,))  # raised on this thread: not blocked here
                signal.raise_signal(s)
        except BaseException as e:  # noqa: BLE001 (every signal gets its effect; the first exception is raised)
            first = first or (e, s)
    return first, ran


def _install(terminate: bool = False) -> bool:
    """Put the handler in place for every stop signal. False if it already is (an outer scope did). Nothing can be
    open without the handler, so a block or signal left listed by an interrupted scope is dropped (its effect was
    the interrupt that cut that scope short). ``terminate`` (a ``watching`` scope) is set before the first handler
    goes in, so a SIGTERM or SIGHUP on it is never taken for the default action."""
    if _st.installed:
        return False
    if not _st.draining:  # a follow-up that writes puts it back in place mid drain: what came is still to run
        _st.blocks.clear()
        _st.came.clear()
        _st.out, _st.asked = None, 0
        _st.cut.clear()
    _st.terminate = terminate  # likewise no scope is open: a stale value from an interrupted one goes
    # a new number before the first handler goes in: a signal on it from here counts against this number, and no
    # System 0 arms under it until it is marked in place
    _st.gen += 1
    try:  # until SIGINT's is in place the old handler may raise at any line: everything done is undone
        for s in STOP_SIGNALS:  # SIGINT first, so it is put back last
            prev = signal.getsignal(s)
            if prev is None or prev == signal.SIG_IGN or getattr(prev, "_rplat_hold", False):
                continue
            _st.old[s] = prev  # before the install: whatever lands from here on, it is put back
            signal.signal(s, _handler)
        _st.installed = True  # never marked in place while it is not
        if _st.old:
            _hand_to_taker()  # last: a signal before this is the main thread's, on our handler
    except BaseException:
        _uninstall()
        _st.terminate = False
        raise
    return True


def _uninstall() -> None:
    """Marked not in place first, then every System 0 armed under it latched (``_end_scope``), then put back: once
    SIGINT's old handler is back it may raise at any line, and the state must already say so (else the next scope
    would trust a handler that is gone). The previous handlers stay listed until all are back."""
    gen = _st.gen
    _st.installed = False
    try:
        try:
            _end_scope(gen)  # before anything goes back: from here no System 0 that relied on it is armed unlatched
            _take_back()  # first, while our handler is still in place for a signal that waited on this thread
        finally:
            _put_back(dict(_st.old))  # until each is back, a signal still finds our handler and its previous one
    finally:
        _st.old.clear()


def _end_scope(gen: int) -> None:
    """Every scope-end hook, first to last, each one's work a flag; their follow-ups wait for the drain, as a signal's
    do. A hook that raises is listed and the next one still runs."""
    later = []
    for ref in _scope_hooks.copy().values():
        fn = ref()
        if fn is None:
            continue
        try:
            after = fn(gen)
        except Exception as e:  # noqa: BLE001 (one hook failing must not keep the next latch from being set)
            errors.append(f"scope end hook: {type(e).__name__}: {e}")
            continue
        if after is not None:
            later.append(after)
    _st.later.extend(later)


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
            if not _st.blocks:  # the held blocks are done: a signal a cut ran is a new one from here
                _st.cut.clear()
            if self._mine:
                _uninstall()
        finally:
            _st.busy = False
        if not (_st.blocks or _st.draining) and (_st.later or _st.came):
            _drain()  # not from inside a drain (a follow-up that writes): that one picks them up
        elif _may_cut(None):
            _cut()  # a held block inside a device call ended while that call is owed a cut
        return False


class _IO:
    """The token a device call puts on the open blocks (``device_call``)."""

    __slots__ = ()


#: taken by a device call to take its token off (never to put it on), and by the stop thread to check one is open and
#: wake the main thread for a cut as one step (``_cut_short``). Never taken by a signal handler
_cut_lock = threading.Lock()


class device_call:
    """A call out to a device inside a held block, on the main thread (System 0's arm write and force read). A held
    stop signal's effect (the interrupt) may cut it short: ``CUT_SHORT_S`` after the signal came, or at once once
    another stop signal comes, so a device that never answers never keeps a Ctrl-C from ending the run (CHI-1162).
    The latch is set at once as anywhere; only the effect lands inside the call, and the follow-ups (the listeners)
    still run as the held blocks unwind. Elsewhere (off the main thread, outside a held block) it changes nothing.
    A call stuck where Python code cannot run (one system call that never returns, C code that holds the interpreter
    throughout) is cut short only once it returns: the stop signal goes to the stop thread, never into that call."""

    def __enter__(self) -> device_call:
        self._tok: _IO | None = None
        if _st.blocks and _main():
            if ((_st.came or _st.out is not None) and not (_st.busy or _st.draining)
                    and (_st.urgent or time.monotonic_ns() - _st.held_ns >= CUT_SHORT_S * 1e9)):
                _cut()  # owed one already: the call never starts
            # no lock to enter (one append): the stop thread sees the call listed or not, and either is safe
            self._tok = tok = _IO()
            _st.blocks.append(tok)
        return self

    def __exit__(self, *exc: Any) -> bool:
        tok = self._tok
        if tok is not None:
            with _cut_lock:
                with contextlib.suppress(ValueError):
                    _st.blocks.remove(tok)
            o = _st.out
            # only the outermost device call delivers it: past an inner one, code around it (a finalizer Python
            # drops it in, device code that catches it) may still keep it from the caller, so it stays owed
            if o is not None and o[2] is tok:  # a cut's effect raised inside this call: delivered now, once
                _st.out = None
                if o[0] is _st.term_exc:
                    _st.term_lost = False  # dropped once maybe, but delivered: ``watching`` raises it no more
                if not _left(o[0], exc[1]):
                    raise o[0]  # dropped or caught inside the call: it leaves with the call
        return False


def handler_here() -> bool:
    """True when a ``held`` block here would hold a stop signal: this is the main thread and the handler is in place
    (off it a ``held`` block changes nothing; with no handler in place one would put it in place for the block).
    Plain reads."""
    return _st.installed and _main()


def whole(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Run each call of ``fn`` to its end while a stop handler is in place on the main thread (``held``): a stop
    signal latches at once and its interrupt lands after the call returns, never inside it. For a store call whose
    transaction an interrupt cut part way could leave a database lock held for good. Off the main thread, or with
    no handler in place (a Ctrl-C then ends the command), it runs as is."""

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        if handler_here():
            with held():
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    return run


class watching:
    """The handler in place for the whole scope: a stop signal latches first, then its effect runs at once (or once
    the held block it came in is done). In the scope SIGTERM and SIGHUP at their default action end the run like a
    Ctrl-C (``Terminated``, as ``as_interrupt`` does) instead of ending the process: a run armed under it seals its
    file and stops cleanly whether or not its command asked for that."""

    def __enter__(self) -> watching:
        self._mine = self._term = False
        if not _main():
            return self
        try:
            _st.busy = True
            self._mine = self._term = _install(terminate=True)  # set before its handler goes in
            if not _st.terminate:  # under a held block's handler: from here on
                _st.terminate = self._term = True
            if self._term:
                _st.term_exc, _st.term_lost = None, False
                if sys.unraisablehook is not _unraisable:  # never chained to itself (left in by a library)
                    _st.unraisable = sys.unraisablehook
                sys.unraisablehook = _unraisable
        finally:
            _st.busy = False
        return self  # a signal from here to the body waits (``_WAIT_IN``): it is drained by the next block or signal

    def __exit__(self, *exc: Any) -> bool:
        if not (self._mine or self._term):
            return False
        try:
            _st.busy = True
            if self._mine:
                _uninstall()
        finally:
            if self._term:
                _st.terminate = False
                if sys.unraisablehook is _unraisable:
                    sys.unraisablehook = _st.unraisable
            _st.busy = False
        if not (_st.blocks or _st.draining) and (_st.later or _st.came):
            _drain()  # not from inside a drain (a follow-up that writes): that one picks them up
        lost = _st.term_exc if self._term and _st.term_lost else None
        if self._term:
            _st.term_exc, _st.term_lost = None, False
        if lost is not None and not isinstance(exc[1], Terminated):
            raise Terminated(lost.signum)  # its handler ran inside a finalizer and Python dropped it: it ends the run
        return False


#: a signal landing in these waits: raising there would leave the handler in place for good. An ``__exit__``
#: drains what came before it returns; a signal on its very last line waits for the next drain (the next held
#: block's end, the next signal, or the end of ``watching``)
_WAIT_IN = {watching.__enter__.__code__, watching.__exit__.__code__, held.__enter__.__code__,
            held.__exit__.__code__, device_call.__enter__.__code__, device_call.__exit__.__code__}


def wait_in(*functions: Callable[..., Any]) -> None:
    """A stop signal whose handler runs inside one of these functions (a context manager's ``__enter__`` or
    ``__exit__`` that must not be cut in half) latches at once, as everywhere, and its interrupt waits for the next
    drain, as in a scope's own entry and exit."""
    _WAIT_IN.update(fn.__code__ for fn in functions)


class NoStopPath(RuntimeError):
    """Motion off the main thread with no working stop path: a stop signal would not latch its System 0. It does not
    arm, or holds before its first write if System 0 armed with no handler in place."""


@contextlib.contextmanager
def armed(s0: Any, token: object = None, *, what: str = "motion") -> Iterator[Any]:
    """Arm System 0 ``s0`` (``s0.start(token)``) for the block the way the control loop arms an episode
    (``rplat.station.loop``), for code that drives System 0 itself (a proof, a sim rollout):

    - the stop handler is in place from before ``s0`` arms until after it disarms (``watching``), so a stop signal at
      any instant between sets the latch first, and SIGTERM and SIGHUP end the block like a Ctrl-C;
    - off the main thread no scope can put it in place: it arms only while a main thread scope has, with the stop
      thread taking the signals (``stop_path``), else ``NoStopPath`` before anything arms; armed with no handler in
      place (that scope ended between the check and the start) it holds before the block runs;
    - the block ending normally stops ``s0`` (``s0.stop()``) inside the scope; any exception, an interrupt included,
      holds it (latch set, torque on, nothing more sent) and is raised.

    Yields ``s0``. Never across a ``yield`` of a generator: the scope's end would then run wherever the generator is
    closed, perhaps off the main thread."""
    off = not _main()
    with watching():
        why = stop_path() if off else None
        if why is not None:
            raise NoStopPath(f"{what} off the main thread: {why}")
        s0.start(token)  # a start that fails raises: nothing armed (one that fails after arming has held)
        try:
            if off and getattr(s0, "stop_scope", None) is None:
                raise NoStopPath(f"{what} off the main thread: System 0 armed with no stop handler in place")
            yield s0
        except BaseException as e:
            s0.hold(f"abnormal exit: {type(e).__name__}: {e}")
            raise
        s0.stop()


class Terminated(KeyboardInterrupt):
    """SIGTERM or SIGHUP, raised like a Ctrl-C (``as_interrupt``): a run that catches the interrupt seals and indexes
    its session the same way. ``signum`` says which; a command exits ``128 + signum``."""

    def __init__(self, signum: int):
        self.signum = int(signum)
        super().__init__(signal.Signals(self.signum).name)


def _chain(e: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    x: BaseException | None = e
    while x is not None and id(x) not in seen:
        seen.add(id(x))
        yield x
        x = x.__cause__ or x.__context__


def interrupted(e: BaseException) -> bool:
    """Whether ``e`` is an interrupt or was raised from one (a stop that landed inside a native module's init comes
    back as ``ImportError: initialization failed``, raised from the ``KeyboardInterrupt``)."""
    return any(isinstance(x, KeyboardInterrupt) for x in _chain(e))


def exit_code(e: BaseException) -> int:
    """The exit status for a run ended by ``e`` or by what it was raised from: ``128 + signum`` for a ``Terminated``,
    130 (Ctrl-C) for any other interrupt."""
    for x in _chain(e):
        if isinstance(x, Terminated):
            return 128 + x.signum
    return 130


def _raise_terminated(signum: int, frame: Any) -> None:
    """SIGTERM or SIGHUP raised like a Ctrl-C (``as_interrupt``, or at its default action under ``watching``), and
    kept, so a ``watching`` scope can tell if Python dropped it (raised inside a finalizer) and raise it again."""
    _st.term_exc = e = Terminated(signum)
    raise e


_reporting = threading.local()


def _unraisable(u: Any) -> None:
    """``sys.unraisablehook`` while a ``watching`` scope is open: notes a dropped ``Terminated``, then reports as
    the hook it replaced does. A hook that leads back here (a library that chained to it) is reported by Python's
    own, never by a loop."""
    if u.exc_value is not None and u.exc_value is _st.term_exc:
        _st.term_lost = True
    if getattr(_reporting, "on", False):
        sys.__unraisablehook__(u)
        return
    _reporting.on = True
    try:
        _st.unraisable(u)
    finally:
        _reporting.on = False


@contextlib.contextmanager
def as_interrupt() -> Iterator[None]:
    """For the scope (main thread only): SIGTERM and SIGHUP raise ``Terminated`` instead of ending the process, so
    they stop a run like a Ctrl-C (latched first, sealed and indexed after). An ignored one (``nohup``) stays
    ignored, and one with a handler of its own keeps it. Put back after."""
    old: dict[int, Any] = {}
    if _main():
        try:
            for name in ("SIGTERM", "SIGHUP"):
                s = getattr(signal, name, None)
                if s is not None and signal.getsignal(s) == signal.SIG_DFL:
                    old[s] = signal.SIG_DFL
                    signal.signal(s, _raise_terminated)
            yield
        finally:
            _put_back(old)
    else:
        yield
