"""A stop signal never cuts a meta store call in half (A12 round 1 review, R2).

An interrupt that lands inside a SQLite transaction's context exit can leave the write lock held by a connection
nobody closes: the next write (a round's stop record) then waits the busy timeout and fails. While a stop handler
is in place (``rplat round``, ``rplat demo``, every station command), each store call runs whole
(``stop_signals.whole``): the signal latches at once and its interrupt lands after the call returns.
"""

from __future__ import annotations

import os
import signal
import sqlite3
import threading

import pytest

from rplat import stop_signals
from rplat.adapters.meta import _sql
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.schema import Event, Station, new_id


def _free(path) -> bool:
    c = sqlite3.connect(str(path), timeout=0.2)
    try:
        c.execute("BEGIN IMMEDIATE")
        c.rollback()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        c.close()


@pytest.mark.parametrize("call", ["put_new", "put_mutable", "put_if_unmoved"])
def test_a_stop_signal_inside_a_store_write_lands_after_it(tmp_path, monkeypatch, call):
    path = tmp_path / "meta.sqlite"
    store = SQLiteStore(str(path))
    ws = new_id("ws")
    st = store.put(Station(workspace_id=ws, name="sim6"))
    real = _sql.SQLRecords._set_links
    fired = []

    def interrupt_mid_transaction(self, s, record):  # inside the write transaction, holding the write lock
        if not fired:
            fired.append(1)
            os.kill(os.getpid(), signal.SIGINT)
            threading.Event().wait(0.05)  # let the signal reach its handler (no wall time is asserted)
        return real(self, s, record)

    monkeypatch.setattr(_sql.SQLRecords, "_set_links", interrupt_mid_transaction)
    ev = Event(workspace_id=ws, type="probe")
    with pytest.raises(KeyboardInterrupt), stop_signals.watching():
        if call == "put_new":
            store.put(ev)
        elif call == "put_mutable":
            store.put(st.model_copy(update={"live_checkpoint_id": None, "name": "sim6b"}))
        else:
            store.put_if_unmoved(ev, {})
    assert fired
    if call == "put_mutable":
        assert store.get(Station, st.id).name == "sim6b"  # the write landed whole
    else:
        assert store.get(Event, ev.id) == ev
    assert _free(path)  # no lock left behind: the next writer goes straight in


def test_outside_a_stop_scope_a_store_call_runs_as_is(tmp_path):
    """No handler in place: nothing is installed or held for a store call (a Ctrl-C then ends the command)."""
    store = SQLiteStore(str(tmp_path / "meta.sqlite"))
    before = signal.getsignal(signal.SIGINT)
    store.put(Event(workspace_id=new_id("ws"), type="probe"))
    assert signal.getsignal(signal.SIGINT) is before and not stop_signals.holding()
