"""A stop signal's handler path never waits on a lock the interrupted main thread can hold (CHI-1162).

The main thread's handler runs between any two bytecodes of the code it interrupts, so everything a stop signal
runs on that thread (the latch, the cut of a stuck device call, the follow-ups: the latch's listeners, System 0's
event, the control loop's recording of it, the session write; then the interrupt) must never wait on a lock that
thread may hold. A re-entrant lock it holds itself is taken again at once; a plain one waits for good (the hang
CHI-1162 fixed).

The audit runs the real path many times over on one control loop (sim6, its System 0 armed): a signal handled
outside a held block (it drains at once), one held by a held block (its follow-ups drain at the block's end), and
one that cuts a device call short (its interrupt inside the arm write, its follow-ups as the write unwinds), round
after round with the latch cleared by a person in between, so later sets (higher trip numbers) take their own
branches too. Each handler run and each drain is watched two ways:

- every plain lock the process can reach (``gc``: module globals, objects, containers, closures) is held by the
  main thread while it runs, as the interrupted thread could hold it; a watchdog thread notes where the main thread
  waits on one (its stack), then lets every lock go so the run ends. A lock found this way is caught however the
  code reaches it (an attribute, a subscript, a call that returns it, a ``Condition``, ``Semaphore`` or ``Queue``
  over it).
- every lock taken is listed (``sys.monitoring``): a ``with`` statement's context manager worked out from its
  bytecode, and every ``acquire`` or ``__enter__`` call on a lock. A plain one fails the test even if it was made
  after the locks were held; the re-entrant ones prove the audit saw the path.

Round 2 review: the first version only traced, and missed a plain lock entered as ``with LOCKS[0]:``,
``with _lock():``, ``with HOLDER["lock"]:``, one on a branch its single stop never took, and never ran the cut. Each
shape is a test below that fails if the audit misses it.
"""

import dis
import gc
import inspect
import queue
import signal
import sys
import threading

import numpy as np
import pytest
from loop_kit import rig

from rplat import stop_signals
from rplat.safety import System0
from rplat.slots import Identity

LOCK = type(threading.Lock())
RLOCK = type(threading.RLock())
_LOADS = {"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_DEREF", "LOAD_CLOSURE", "LOAD_GLOBAL", "LOAD_NAME"}
_TAKES = {"acquire", "acquire_lock", "__enter__", "_acquire_restore"}
PERSON = Identity(kind="person", subject="usr_audit")
#: how long a watched run may take before the watchdog says it waits: far above the path's few ms on a busy runner
WAIT_S = 5.0
#: a mutant's run waits for good, so the watchdog may say so sooner; its stack proves where
MUTANT_WAIT_S = 1.0
ROUNDS = 9  # three of each path; the sixth set and later take the "later trips" branch

# Locks made when this module is imported, long before any audit, in every shape a module could keep one.
_plain = threading.Lock()
LOCKS = [threading.Lock()]
HOLDER = {"lock": threading.Lock()}
COND = threading.Condition(threading.Lock())
SEM = threading.Semaphore(1)
QUEUE: queue.Queue = queue.Queue()


def _withs(code) -> dict[int, tuple[str, str, tuple[str, ...]] | None]:
    """Each ``with`` in ``code`` by its offset: the name and attribute chain its context manager is loaded from
    (``self._lock`` is ("LOAD_FAST", "self", ("_lock",))), or None for any other expression."""
    ins = list(dis.get_instructions(code))
    out: dict[int, tuple[str, str, tuple[str, ...]] | None] = {}
    for i, x in enumerate(ins):
        if x.opname != "BEFORE_WITH":
            continue
        chain, j = [], i - 1
        while j >= 0 and ins[j].opname == "LOAD_ATTR":
            chain.append(ins[j].argval)
            j -= 1
        out[x.offset] = (
            (ins[j].opname, ins[j].argval, tuple(reversed(chain))) if j >= 0 and ins[j].opname in _LOADS else None
        )
    return out


def _resolve(frame, how) -> object:
    op, name, chain = how
    if op in ("LOAD_GLOBAL", "LOAD_NAME"):
        obj = frame.f_globals.get(name, frame.f_builtins.get(name))
    else:
        obj = frame.f_locals.get(name)
    for a in chain:
        v = inspect.getattr_static(obj, a, None)
        obj = getattr(obj, a, None) if type(v).__name__ == "member_descriptor" else v
    return obj


def _reachable_plain_locks() -> list[object]:
    """Every plain lock reachable from an object the collector tracks (modules' globals, instances, containers,
    closures, functions' defaults), looking inside the tuples and dicts it no longer tracks (one holding only locks
    and strings). A lock is not tracked itself: it is found through what holds it."""
    found: dict[int, object] = {}
    seen: set[int] = set()
    todo = gc.get_objects()
    while todo:
        o = todo.pop()
        for r in gc.get_referents(o):
            t = type(r)
            if t is LOCK:
                found[id(r)] = r
            elif t in (tuple, dict) and id(r) not in seen and not gc.is_tracked(r):
                seen.add(id(r))
                todo.append(r)
    return list(found.values())


class Audit:
    """Watches each run of the handler path (``run``): the main thread holds every plain lock it can reach while the
    run lasts (a wait on one is noted, with the main thread's stack, by a watchdog thread that then lets them all
    go), and every lock the run takes is listed (``sys.monitoring``)."""

    def __init__(self, wait_s: float = WAIT_S) -> None:
        self.wait_s = wait_s
        self.taken: list[tuple[object, str]] = []
        self.waited: list[tuple[str, list[tuple[str, str, int]]]] = []  # (which run, the main thread's stack)
        self.errors: list[str] = []
        self.runs: list[str] = []
        self.held_counts: list[int] = []
        self._codes: dict[object, dict] = {}
        self._depth = 0

    def found(self) -> bool:
        return bool(self.waited or self.plain())

    def plain(self) -> list[str]:
        return [where for lock, where in self.taken if type(lock) is LOCK]

    def where_waited(self) -> list[str]:
        return [f"{what}: " + " < ".join(f"{q} line {n}" for _, q, n in stack[:4]) for what, stack in self.waited]

    def _note(self, lock: object, frame) -> None:
        if isinstance(lock, (LOCK, RLOCK)):
            self.taken.append((lock, f"{frame.f_code.co_qualname} line {frame.f_lineno}"))

    def run(self, fn, what: str):
        if self._depth:  # a drain inside a watched handler run: already watched
            return fn()
        self._depth += 1
        self.runs.append(what)
        try:
            return self._held(lambda: self._traced(fn), what)
        finally:
            self._depth -= 1

    def _held(self, fn, what: str):
        locks = _reachable_plain_locks()  # before anything below makes a lock of its own
        main = threading.get_ident()
        done, mu = threading.Event(), threading.Lock()
        held: list[object] = []

        def let_go() -> None:
            with mu:
                for lock in held:
                    lock.release()  # a plain lock: any thread may release it
                held.clear()

        def watch() -> None:
            if done.wait(self.wait_s):
                return
            f, stack = sys._current_frames().get(main), []  # no lock taken here: plain reads
            while f is not None:
                stack.append((f.f_code.co_filename, f.f_code.co_qualname, f.f_lineno))
                f = f.f_back
            self.waited.append((what, stack))
            let_go()

        t = threading.Thread(target=watch, name="lock-audit-watchdog", daemon=True)
        t.start()  # before any lock is held: starting a thread takes one
        held.extend(lock for lock in locks if lock.acquire(blocking=False))
        self.held_counts.append(len(held))
        try:
            return fn()
        finally:
            done.set()
            let_go()
            t.join()

    def _traced(self, fn):
        mon = sys.monitoring
        tool = next(i for i in range(6) if mon.get_tool(i) is None)
        me = threading.get_ident()

        def on_instruction(code, offset):
            try:
                withs = self._codes.get(code)
                if withs is None:
                    withs = self._codes[code] = _withs(code)
                how = withs.get(offset, ...)
                if how is ...:
                    return mon.DISABLE  # not a ``with``: never asked about again
                if how is not None and threading.get_ident() == me:
                    frame = sys._getframe(1)
                    self._note(_resolve(frame, how), frame)
            except Exception as e:  # noqa: BLE001 (never into the code under audit)
                self.errors.append(f"{type(e).__name__}: {e}")
            return None

        def on_call(code, offset, fn, arg0):
            try:
                if threading.get_ident() == me and getattr(fn, "__name__", "") in _TAKES:
                    frame = sys._getframe(1)
                    owner = getattr(fn, "__self__", None)
                    self._note(owner if isinstance(owner, (LOCK, RLOCK)) else arg0, frame)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"{type(e).__name__}: {e}")

        mon.use_tool_id(tool, "lock audit")
        try:
            mon.register_callback(tool, mon.events.INSTRUCTION, on_instruction)
            mon.register_callback(tool, mon.events.CALL, on_call)
            mon.set_events(tool, mon.events.INSTRUCTION | mon.events.CALL)
            return fn()
        finally:
            mon.set_events(tool, 0)
            mon.register_callback(tool, mon.events.INSTRUCTION, None)
            mon.register_callback(tool, mon.events.CALL, None)
            mon.restart_events()
            mon.free_tool_id(tool)


def _handler_path(tmp_path, monkeypatch, audit: Audit, rounds: int = ROUNDS, stop_at_first: bool = False):
    """``rounds`` stops on one control loop's System 0, the latch cleared by a person after each: by turns a SIGINT
    handled outside a held block (``drain``), inside one (``held``: its follow-ups drain at the block's end) and
    inside the arm write's device call, cutting it short (``cut``: the interrupt inside the write, the follow-ups
    as it unwinds). Every handler run and every drain is watched by ``audit``. Returns the rig and the paths run.

    A stop signal latches every System 0 alive in the process: an earlier test's rig, if still about, would run its
    own listeners on this path. Collected first, so what the audit finds is this rig's."""
    gc.collect()
    r = rig(tmp_path)
    q = np.asarray(r.robot.observe().joints, dtype=float)
    drain = stop_signals._drain
    monkeypatch.setattr(stop_signals, "_drain", lambda: audit.run(drain, "drain"))
    monkeypatch.setattr(stop_signals, "CUT_SHORT_S", 0.0)  # a signal held in a device call cuts it at once
    ready = r.robot._need_ready  # sim6's arm write checks it is ready first: inside the write's device call
    cut = {"now": False, "landed": 0}

    def in_the_write():  # the signal's handler runs right here, as the write begins
        b = stop_signals._st.blocks
        if cut["now"] and b and type(b[-1]).__name__ == "_IO":
            cut["now"] = False
            here = sys._getframe()
            cut["landed"] += 1
            audit.run(lambda: stop_signals._handler(signal.SIGINT, here), "cut")
        return ready()

    monkeypatch.setattr(r.robot, "_need_ready", in_the_write)
    ran = []
    for i in range(rounds):
        kind = ("drain", "held", "cut")[i % 3]
        with pytest.raises(KeyboardInterrupt):
            with stop_signals.armed(r.s0):
                r.s0.command(q)
                here = sys._getframe()
                if kind == "drain":
                    audit.run(lambda: stop_signals._handler(signal.SIGINT, here), "handler")
                elif kind == "held":
                    with stop_signals.held():
                        audit.run(lambda: stop_signals._handler(signal.SIGINT, here), "handler")
                else:
                    cut["now"] = True
                    r.s0.command(q)
        ran.append(kind)
        assert r.s0.latched and not r.s0.armed
        r.s0.latch.clear(PERSON)
        if stop_at_first and audit.found():
            break
    return r, ran, cut["landed"]


def test_a_stop_signals_handler_path_never_waits_on_a_lock_the_main_thread_can_hold(tmp_path, monkeypatch):
    audit = Audit()
    r, ran, landed = _handler_path(tmp_path, monkeypatch, audit)
    assert audit.errors == []
    assert audit.waited == [], f"the handler path waited on a held lock: {audit.where_waited()}"
    assert audit.plain() == [], "a plain lock on the handler path: the interrupted thread may hold it"
    assert ran == ["drain", "held", "cut"] * 3 and landed == 3, "every path ran, three times each"
    assert {"handler", "drain", "cut"} <= set(audit.runs) and min(audit.held_counts) > 0
    seen = {id(lock) for lock, _ in audit.taken}
    for name, lock in [
        ("System 0's flight record", r.s0._flight_lock),
        ("the loop's guarded writer", r.loop.w._lock),
        ("the session writer", r.writer._lock),
    ]:
        assert id(lock) in seen, f"the audit never saw {name}'s lock: it is not watching the path"
    events = [e for e in r.s0.events if e["type"] == "stop_latch_set"]
    assert len(events) == ROUNDS and r.s0.latch.trips == ROUNDS, "every stop was recorded: the follow-ups ran"
    flights = [e["write_in_flight"] for e in events]
    assert all(set(f) == {"arm_write"} for f in flights[2::3]), f"a cut write is named in flight: {flights}"
    assert [f for i, f in enumerate(flights) if i % 3 != 2] == [None] * 6, flights


# Each shape a plain lock could be taken in on the handler path (round 1 and round 2 reviews' probes). Each wraps
# ``System0._event``, which every stop's follow-ups run, unless it names another place.


def _with_global(event, self, e):
    with _plain:
        return event(self, e)


def _acquire(event, self, e):
    _plain.acquire()
    try:
        return event(self, e)
    finally:
        _plain.release()


def _subscript(event, self, e):
    with LOCKS[0]:
        return event(self, e)


def _lock():
    return LOCKS[0]


def _call(event, self, e):
    with _lock():
        return event(self, e)


def _dict(event, self, e):
    with HOLDER["lock"]:
        return event(self, e)


def _computed(event, self, e):
    key = "lo" + "ck"
    with HOLDER[key]:
        return event(self, e)


def _condition(event, self, e):
    with COND:
        return event(self, e)


def _semaphore(event, self, e):
    with SEM:
        return event(self, e)


def _queue(event, self, e):
    QUEUE.put(e.get("type"))
    QUEUE.get()
    return event(self, e)


def _later_trips(event, self, e):
    if e.get("_trip", 0) > 5:  # a branch only the sixth set and later take
        with HOLDER["lock"]:
            return event(self, e)
    return event(self, e)


def _cut_only(event, self, e):
    if (e.get("_trip", 0) - 1) % 3 == 2:  # only the stops that cut a write short
        with LOCKS[0]:
            return event(self, e)
    return event(self, e)


SHAPES = [
    _with_global,
    _acquire,
    _subscript,
    _call,
    _dict,
    _computed,
    _condition,
    _semaphore,
    _queue,
    _later_trips,
    _cut_only,
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda f: f.__name__.lstrip("_"))
def test_the_audit_finds_a_plain_lock_on_the_follow_up_path(tmp_path, monkeypatch, shape):
    """A plain lock added to the follow-ups in any shape is found, on whatever path and trip it is taken."""
    event = System0._event
    monkeypatch.setattr(System0, "_event", lambda self, e: shape(event, self, e))
    audit = Audit(MUTANT_WAIT_S)
    _handler_path(tmp_path, monkeypatch, audit, stop_at_first=True)
    name = shape.__name__
    assert [w for w in audit.where_waited() if name in w], f"not found: waited on {audit.where_waited()}"


def test_the_audit_finds_a_plain_lock_in_the_latch_itself_on_the_cut_path(tmp_path, monkeypatch):
    """A plain lock in the code the handler runs before anything else (the stop hook that sets the latch), taken only
    while a device call is open: found on the cut path, where the handler runs inside the arm write."""
    hook = System0._stop_signal

    def latch_with_a_plain_lock(self, name):
        if any(type(t).__name__ == "_IO" for t in stop_signals._st.blocks):
            with HOLDER["lock"]:
                return hook(self, name)
        return hook(self, name)

    monkeypatch.setattr(System0, "_stop_signal", latch_with_a_plain_lock)
    audit = Audit(MUTANT_WAIT_S)
    _handler_path(tmp_path, monkeypatch, audit, stop_at_first=True)
    assert [w for w in audit.where_waited() if w.startswith("cut:") and "latch_with_a_plain_lock" in w], (
        audit.where_waited()
    )
