"""Every lock a stop signal's handler path takes is re-entrant (CHI-1162, round 1).

The main thread's handler runs between any two bytecodes of the code it interrupts, so everything it runs (the latch,
the follow-ups: the latch's listeners, System 0's event, the control loop's recording of it, the session write) must
never wait on a lock the interrupted thread may hold. A re-entrant lock it holds itself is taken again at once; a
plain one waits for good (the hang CHI-1162 fixed).

The audit runs the real path (a control loop on sim6, its System 0 armed, the handler run on the main thread) with
every lock it takes seen (``sys.monitoring``): a ``with`` statement's context manager, worked out from its bytecode as
it is entered, and every ``acquire`` or ``__enter__`` call on a lock. A plain lock taken anywhere on the path
fails the test, so a new one added to it is caught (round 1 review: a plain lock added to ``System0._event`` passed
the old check, which only named five locks).
"""
import dis
import inspect
import signal
import sys
import threading

import numpy as np
import pytest
from loop_kit import rig

from rplat import stop_signals
from rplat.safety import System0

LOCK = type(threading.Lock())
RLOCK = type(threading.RLock())
_LOADS = {"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_DEREF", "LOAD_CLOSURE", "LOAD_GLOBAL", "LOAD_NAME"}
_TAKES = {"acquire", "acquire_lock", "__enter__", "_acquire_restore"}
_plain = threading.Lock()  # a module global, as a lock added on the path would be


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
        out[x.offset] = (ins[j].opname, ins[j].argval, tuple(reversed(chain))) if j >= 0 and ins[j].opname in _LOADS \
            else None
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


class LockAudit:
    """Every lock the code run under it takes on this thread, with where (function and line). Through
    ``sys.monitoring``: each instruction (a ``with`` statement's context manager worked out from its bytecode as it is
    entered; every other place is switched off as soon as it is first seen) and each call (``acquire`` or
    ``__enter__`` on a lock)."""

    def __init__(self) -> None:
        self.taken: list[tuple[object, str]] = []
        self.errors: list[str] = []
        self._codes: dict[object, dict] = {}

    def _note(self, lock: object, frame) -> None:
        if isinstance(lock, (LOCK, RLOCK)):
            self.taken.append((lock, f"{frame.f_code.co_qualname} line {frame.f_lineno}"))

    def run(self, fn) -> None:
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
            fn()
        finally:
            mon.set_events(tool, 0)
            mon.register_callback(tool, mon.events.INSTRUCTION, None)
            mon.register_callback(tool, mon.events.CALL, None)
            mon.restart_events()
            mon.free_tool_id(tool)

    def plain(self) -> list[str]:
        return [where for lock, where in self.taken if type(lock) is LOCK]


def _handler_path(tmp_path) -> tuple[LockAudit, object]:
    """A control loop's System 0 armed and one write done, then a SIGINT's handler run on the main thread, as the
    interpreter runs it: the latch, the follow-ups (the stop event into the session file), then the interrupt."""
    r = rig(tmp_path)
    audit = LockAudit()
    q = np.asarray(r.robot.observe().joints, dtype=float)
    with pytest.raises(KeyboardInterrupt):
        with stop_signals.armed(r.s0):
            r.s0.command(q)
            audit.run(lambda: stop_signals._handler(signal.SIGINT, sys._getframe()))
    return audit, r


def test_a_stop_signals_handler_path_takes_no_plain_lock(tmp_path):
    audit, r = _handler_path(tmp_path)
    assert audit.errors == []
    assert audit.plain() == [], "a plain lock on the handler path: the interrupted thread may hold it"
    seen = {id(lock) for lock, _ in audit.taken}
    for name, lock in [("System 0's flight record", r.s0._flight_lock), ("the loop's guarded writer", r.loop.w._lock),
                       ("the session writer", r.writer._lock)]:
        assert id(lock) in seen, f"the audit never saw {name}'s lock: it is not watching the path"
    events = [e for e in r.s0.events if e["type"] == "stop_latch_set"]
    assert [e["write_in_flight"] for e in events] == [None], "the follow-ups ran: the stop event was recorded"


@pytest.mark.parametrize("how", ["with", "acquire"])
def test_the_audit_finds_a_plain_lock_added_to_the_path(tmp_path, monkeypatch, how):
    """The audit is real: a plain lock added to ``System0._event`` (the round 1 review's probe) is found."""
    event = System0._event

    def with_a_plain_lock(self, e):
        if how == "with":
            with _plain:
                return event(self, e)
        _plain.acquire()
        try:
            return event(self, e)
        finally:
            _plain.release()

    monkeypatch.setattr(System0, "_event", with_a_plain_lock)
    audit, _ = _handler_path(tmp_path)
    assert [w for w in audit.plain() if "with_a_plain_lock" in w], audit.taken
