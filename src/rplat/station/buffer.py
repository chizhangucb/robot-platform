"""The station's outbox: what it holds that the shared server does not have yet (B07, ADR 0003).

A station writes everything locally first: records to its own meta store, session files under ``<home>/sessions``,
other files to its own blob store. That local copy is the buffer. The outbox, one SQLite file at
``<home>/agent/outbox.db``, says for each item and each server what is still to send:

- An item is a record (``rec:<kind>:<id>``) or a file (``blob:<key>``). ``digest`` is the sha256 of its content as
  last scanned; ``pushed`` is the sha256 of what the server is known to hold (None: nothing confirmed yet).
- ``state`` is ``pending`` (to send), ``synced`` (the server holds exactly ``pushed``) or ``refused`` (the server
  will not take it, with the reason in ``why``; kept, never dropped, until the content changes or
  ``retry_refused``). A pending item that cannot go yet (the server's storage cap, a file it waits for) says why.
- A scan that finds new content for an item makes it pending again. An item is marked synced only after the server
  confirmed it, so a crash between the two sends it again, and the server takes an equal copy as a no-op: replay
  makes no duplicates.
- Items are kept per server (``server`` is part of the key): moving a station to another server sends everything
  there, and nothing marked synced for one server counts for another.
- A server is confirmed or not (``checks``). A check of everything marked synced (``rplat.store.sync``) marks the
  server unconfirmed before it starts and confirmed only when it finishes, so a check that fails or dies part way
  leaves nothing marked synced for that server confirmed; station retention keeps every session for it.
- One drainer at a time: ``lock`` takes an exclusive ``flock`` on ``<home>/agent/sync.lock`` (the OS drops it when
  the process ends). A second one is refused with a named reason, never run beside the first.

Every write is one SQLite transaction (``BEGIN IMMEDIATE``) and runs whole under a stop signal
(``stop_signals.whole``), so a Ctrl-C never leaves it half done or a write lock held.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rplat.stop_signals import whole

PENDING, SYNCED, REFUSED = "pending", "synced", "refused"
STATES = (PENDING, SYNCED, REFUSED)
REC, BLOB = "rec", "blob"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    server TEXT NOT NULL,
    item TEXT NOT NULL,
    kind TEXT NOT NULL,
    ref TEXT NOT NULL,
    digest TEXT NOT NULL,
    size INTEGER NOT NULL,
    stat TEXT,
    order_key TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('pending', 'synced', 'refused')),
    pushed TEXT,
    why TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    queued_ns INTEGER NOT NULL,
    synced_ns INTEGER,
    PRIMARY KEY (server, item)
);
CREATE INDEX IF NOT EXISTS items_state ON items (server, state);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server TEXT NOT NULL,
    started_ns INTEGER NOT NULL,
    ended_ns INTEGER NOT NULL,
    records INTEGER NOT NULL,
    blobs INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    stopped TEXT
);
CREATE TABLE IF NOT EXISTS checks (
    server TEXT PRIMARY KEY,
    unconfirmed TEXT,
    changed_ns INTEGER NOT NULL
);
"""


class BufferBusy(RuntimeError):
    """Another process is syncing this station's buffer."""


@dataclass(frozen=True)
class Item:
    """One thing to send: a record or a file, with its content digest as scanned."""

    kind: str  # "blob" or a record kind
    ref: str  # the record id or the blob key
    digest: str
    size: int
    order_key: str = ""  # records: created_at, so a server sees them in the order they were made
    stat: str | None = None  # files: size and mtime when hashed, so an unchanged file is not hashed again

    @property
    def key(self) -> str:
        return f"{BLOB}:{self.ref}" if self.kind == BLOB else f"{REC}:{self.kind}:{self.ref}"

    @property
    def is_blob(self) -> bool:
        return self.kind == BLOB


@dataclass(frozen=True)
class Row:
    """An item as the outbox holds it for one server."""

    item: Item
    state: str
    pushed: str | None
    why: str | None
    attempts: int
    queued_ns: int
    synced_ns: int | None


def outbox_path(home: str | Path) -> Path:
    return Path(home) / "agent" / "outbox.db"


class Outbox:
    """The outbox file. Thread safe within a process (one connection behind a lock); across processes, readers may
    read at any time and only the holder of ``lock()`` writes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mu = threading.RLock()
        self._db = sqlite3.connect(str(self.path), timeout=30, isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._mu:
            self._db.close()

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._mu:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    # ---- the one drainer ----
    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the station's sync lock for the block, or raise ``BufferBusy`` at once if another process holds it."""
        p = self.path.parent / "sync.lock"
        fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise BufferBusy(f"another sync of this station's buffer is running (it holds {p}); wait for it "
                                 "or stop it, never run two") from None
            yield
        finally:
            os.close(fd)  # closing the descriptor drops the lock

    # ---- scan ----
    @whole
    def offer(self, server: str, items: Iterable[Item]) -> dict[str, int]:
        """Record what a scan found. A new item, or one whose content changed since the server confirmed it, is
        pending; an item whose content is what the server holds is synced. Returns how many became pending."""
        now = time.time_ns()
        new = changed = 0
        with self._tx() as c:
            have = {r[0]: r[1:] for r in c.execute(
                "SELECT item, digest, state, pushed FROM items WHERE server = ?", (server,))}
            for it in items:
                old = have.get(it.key)
                if old is None:
                    c.execute("INSERT INTO items (server, item, kind, ref, digest, size, stat, order_key, state, "
                              "queued_ns) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                              (server, it.key, it.kind, it.ref, it.digest, it.size, it.stat, it.order_key, PENDING,
                               now))
                    new += 1
                    continue
                digest, state, pushed = old
                if digest == it.digest:
                    if it.stat is not None:
                        c.execute("UPDATE items SET stat = ? WHERE server = ? AND item = ?", (it.stat, server, it.key))
                    continue
                to = SYNCED if pushed == it.digest else PENDING
                c.execute("UPDATE items SET digest = ?, size = ?, stat = ?, order_key = ?, state = ?, why = NULL, "
                          "queued_ns = ? WHERE server = ? AND item = ?",
                          (it.digest, it.size, it.stat, it.order_key, to, now, server, it.key))
                changed += to == PENDING
        return {"new": new, "changed": changed}

    def cached_digest(self, server: str, key: str, stat: str) -> str | None:
        """The digest recorded for a file when it last had ``stat``, if it still has it."""
        with self._mu:
            r = self._db.execute("SELECT digest FROM items WHERE server = ? AND item = ? AND stat = ?",
                                 (server, f"{BLOB}:{key}", stat)).fetchone()
        return r[0] if r else None

    # ---- push results ----
    @whole
    def synced(self, server: str, item: Item, digest: str) -> None:
        """The server now holds exactly ``digest`` for ``item``. Pending stays pending if the content moved on since
        (the local digest is not ``digest``), so the newer content is sent next."""
        with self._tx() as c:
            c.execute("UPDATE items SET pushed = ?, synced_ns = ?, why = NULL, attempts = attempts + 1, "
                      "state = CASE WHEN digest = ? THEN 'synced' ELSE 'pending' END WHERE server = ? AND item = ?",
                      (digest, time.time_ns(), digest, server, item.key))

    @whole
    def refuse(self, server: str, item: Item, why: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE items SET state = 'refused', why = ?, attempts = attempts + 1 "
                      "WHERE server = ? AND item = ?", (why, server, item.key))

    @whole
    def wait(self, server: str, item: Item, why: str, attempted: bool = True) -> None:
        """Still pending, and why it did not go this time."""
        with self._tx() as c:
            c.execute("UPDATE items SET state = 'pending', why = ?, attempts = attempts + ? "
                      "WHERE server = ? AND item = ?", (why, int(attempted), server, item.key))

    @whole
    def requeue(self, server: str, item: Item, why: str) -> None:
        """A synced item the server no longer holds, or holds with other content: pending again, with why. A
        record's ``pushed`` is cleared, so it is put back as new (meta stores have no delete: a record gone from the
        server was lost there). A file's ``pushed`` stays: it is what this station wrote under that key."""
        with self._tx() as c:
            c.execute("UPDATE items SET state = 'pending', why = ?, pushed = CASE WHEN kind = 'blob' THEN pushed "
                      "ELSE NULL END WHERE server = ? AND item = ? AND state = 'synced'", (why, server, item.key))

    @whole
    def unconfirm(self, server: str, why: str) -> None:
        """Nothing marked synced for ``server`` is confirmed, with why (a check started, or failed)."""
        with self._tx() as c:
            c.execute("INSERT INTO checks (server, unconfirmed, changed_ns) VALUES (?, ?, ?) ON CONFLICT (server) "
                      "DO UPDATE SET unconfirmed = excluded.unconfirmed, changed_ns = excluded.changed_ns",
                      (server, why, time.time_ns()))

    @whole
    def confirm(self, server: str) -> None:
        """A check of everything marked synced for ``server`` finished: what is still marked synced is confirmed."""
        with self._tx() as c:
            c.execute("INSERT INTO checks (server, unconfirmed, changed_ns) VALUES (?, NULL, ?) ON CONFLICT (server) "
                      "DO UPDATE SET unconfirmed = NULL, changed_ns = excluded.changed_ns", (server, time.time_ns()))

    def unconfirmed(self, server: str) -> str | None:
        """Why nothing marked synced for ``server`` is confirmed now, or None."""
        with self._mu:
            r = self._db.execute("SELECT unconfirmed FROM checks WHERE server = ?", (server,)).fetchone()
        return r[0] if r else None

    @whole
    def retry_refused(self, server: str) -> int:
        with self._tx() as c:
            return c.execute("UPDATE items SET state = 'pending', why = NULL WHERE server = ? AND state = 'refused'",
                             (server,)).rowcount

    @whole
    def record_run(self, server: str, started_ns: int, ended_ns: int, records: int, blobs: int, nbytes: int,
                   stopped: str | None) -> None:
        with self._tx() as c:
            c.execute("INSERT INTO runs (server, started_ns, ended_ns, records, blobs, bytes, stopped) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?)", (server, started_ns, ended_ns, records, blobs, nbytes, stopped))

    # ---- reads ----
    _COLS = "kind, ref, digest, size, order_key, stat, state, pushed, why, attempts, queued_ns, synced_ns"

    def _select(self, where: str, args: list[Any]) -> list[Row]:
        with self._mu:
            out = self._db.execute(f"SELECT {self._COLS} FROM items WHERE {where}", args).fetchall()
        return [Row(Item(k, ref, d, s, o, st), state_, p, w, a, qn, sn)
                for k, ref, d, s, o, st, state_, p, w, a, qn, sn in out]

    def rows(self, server: str, state: str | None = None) -> list[Row]:
        """Items for ``server`` (in one state if given): files first by key, then records in the order made."""
        where, args = "server = ?", [server]
        if state is not None:
            if state not in STATES:
                raise ValueError(f"unknown state {state!r}; known: {STATES}")
            where, args = where + " AND state = ?", [*args, state]
        return self._select(where + " ORDER BY kind != 'blob', order_key, kind, ref", args)

    def get(self, server: str, item_key: str) -> Row | None:
        found = self._select("server = ? AND item = ?", [server, item_key])
        return found[0] if found else None

    def counts(self, server: str) -> dict[str, int]:
        with self._mu:
            got = dict(self._db.execute("SELECT state, COUNT(*) FROM items WHERE server = ? GROUP BY state",
                                        (server,)).fetchall())
        return {s: int(got.get(s, 0)) for s in STATES}

    def servers(self) -> list[str]:
        with self._mu:
            return [r[0] for r in self._db.execute("SELECT DISTINCT server FROM items ORDER BY server")]

    def runs(self, server: str, last: int = 5) -> list[dict[str, Any]]:
        with self._mu:
            out = self._db.execute("SELECT started_ns, ended_ns, records, blobs, bytes, stopped FROM runs "
                                   "WHERE server = ? ORDER BY id DESC LIMIT ?", (server, last)).fetchall()
        return [{"started_ns": a, "ended_ns": b, "records": r, "blobs": n, "bytes": nb, "stopped": s,
                 "seconds": round((b - a) / 1e9, 3)} for a, b, r, n, nb, s in out]
