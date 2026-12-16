"""The rescue queue: stations waiting for a person, across every station of a workspace.

Where it lives. In the meta store, the store every station and console shares: one ``rescue_queue`` event row per
station (its id derived from workspace and station, so every process finds the same row). The row holds the
station's open request, if any, and the last few it closed. Each change reads the row with its version and writes it
back only if nobody wrote in between (compare-and-set: ``put_if_unmoved`` to make the row, ``put_expecting`` to
change it). Two monitors asking at once leave one request; two people claiming at once leave one claimant, and the
other is told who has it. A meta store without compare-and-set is refused: nothing here falls back to a plain put.

States of a request: ``waiting`` (a person is needed) -> ``claimed`` (a person has it) -> resolved (closed, kept in
the row's history). A claim given back (``release``) waits again.

Every change to a request names it. ``claim``, ``release`` and ``resolve`` take the ``request_id`` the caller read
(``current``, ``open``, or the entry ``request`` returned) and act only while the station's row still holds that
request in the state they expect. A compare-and-set that lost reads the row again and stops, by name, when the
request it was for is gone or another one took its place: it never acts on whatever the station has open by then.

Order. Waiting stations are listed most urgent first: the higher rung first (``line_stop``, then
``operator_rescue``, then ``safe_stop``), then the longest waiting, then the station id, so the order never depends
on how the store happens to return rows.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rplat.rescue.escalation import PERSON_RUNGS, RUNGS

QUEUE_EVENT = "rescue_queue"
WAITING, CLAIMED = "waiting", "claimed"
HISTORY = 20  # closed requests kept on a station's row
_TRIES = 20


class QueueRefused(RuntimeError):
    """A queue change that does not fit the station's state (claiming a station nobody asked for, resolving someone
    else's claim). The message says what the state is."""


@dataclass(frozen=True)
class Entry:
    """One open request: which station, how urgent (``rung``), why (``cause``, ``monitor``), since when
    (``requested_ns``, wall clock, ns), and who has it."""

    request_id: str
    workspace_id: str
    station_id: str
    station: str
    rung: str
    cause: str
    monitor: str
    requested_ns: int
    state: str
    session_id: str | None = None
    episode_id: str | None = None
    claimed_by: str | None = None
    claimed_ns: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Entry":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__})

    def sort_key(self) -> tuple[int, int, str]:
        return (-RUNGS.index(self.rung), self.requested_ns, self.station_id)


def _entry(d: Any, station_id: str) -> Entry:
    """A stored open request, checked. One that cannot be read is refused by name, never skipped or guessed: a
    station hidden from the list would wait for nobody."""
    try:
        e = Entry.from_dict(d)
        ok = (e.rung in PERSON_RUNGS and e.state in (WAITING, CLAIMED) and e.station_id == station_id
              and isinstance(e.requested_ns, int) and not isinstance(e.requested_ns, bool)
              and all(isinstance(getattr(e, k), str) and getattr(e, k).strip()
                      for k in ("request_id", "workspace_id", "station", "cause", "monitor"))
              and (e.claimed_by is None if e.state == WAITING
                   else isinstance(e.claimed_by, str) and bool(e.claimed_by.strip())))
    except (TypeError, AttributeError):
        ok = False
    if not ok:
        raise QueueRefused(f"the rescue queue row of station {station_id} holds an unreadable request: {d!r}")
    return e


def order(entries: list[Entry]) -> list[Entry]:
    """Most urgent first: higher rung, then longest waiting, then station id."""
    return sorted(entries, key=Entry.sort_key)


def _text(v: Any, what: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{what} must be a non-blank string, got {v!r}")
    return v.strip()


def _wall_ns() -> int:
    return time.time_ns()


class RescueQueue:
    """The queue of one workspace in ``meta``. ``clock_ns`` gives wall time in ns (tests pass their own)."""

    def __init__(self, meta: Any, workspace_id: str, *, clock_ns: Any = None):
        for m in ("get_versioned", "put_expecting", "put_if_unmoved", "find"):
            if not callable(getattr(meta, m, None)):
                raise QueueRefused(f"this meta store has no {m}: the rescue queue needs compare-and-set writes, and "
                                   "a plain put could lose a request or let two people claim one station")
        self.meta = meta
        self.workspace_id = _text(workspace_id, "workspace_id")
        self._clock = clock_ns or _wall_ns

    # ------------------------------------------------------------ rows

    def _row_id(self, station_id: str) -> str:
        from rplat.schema.ids import derived_id

        return derived_id("ev", QUEUE_EVENT, self.workspace_id, station_id)

    def _read(self, station_id: str) -> tuple[Any, int | None]:
        """The station's row and its version, or (None, None) when it has none yet."""
        from rplat.schema import Event

        try:
            rec, version = self.meta.get_versioned(Event, self._row_id(station_id))
        except KeyError:
            return None, None
        if rec.workspace_id != self.workspace_id or rec.type != QUEUE_EVENT or rec.station_id != station_id:
            raise QueueRefused(f"row {rec.id} is not the rescue queue row of station {station_id} in "
                               f"{self.workspace_id}")
        return rec, version

    def _write(self, station_id: str, rec: Any, version: int | None, data: dict[str, Any]) -> bool:
        """Write the row's new data if nobody wrote since ``version``. False when someone did (read again)."""
        from rplat.schema import Event
        from rplat.store.integrity import StaleVersion

        try:
            if rec is None:
                new = Event(id=self._row_id(station_id), workspace_id=self.workspace_id, station_id=station_id,
                            type=QUEUE_EVENT, data=data)
                self.meta.put_if_unmoved(new, {("event", new.id): None})
            else:
                self.meta.put_expecting(Event.model_validate({**rec.model_dump(), "data": data}), version)
        except StaleVersion:
            return False
        except ValueError as e:
            if rec is None and "already stored" in str(e):
                return False  # another writer made the row first: read it and go again
            raise
        return True

    def _change(self, station_id: str, fn: Any, request_id: str | None = None) -> Any:
        """Read, apply ``fn(open request or None, row data) -> (new data, result)``, write if unmoved; again if moved.
        With ``request_id`` every read (the first and each retry) must still find that request open, or the change
        is refused by name before ``fn`` sees anything else."""
        station_id = _text(station_id, "station_id")
        for _ in range(_TRIES):
            rec, version = self._read(station_id)
            data = dict(rec.data) if rec is not None else {"open": None, "history": []}
            cur = _entry(data["open"], station_id) if data.get("open") is not None else None
            if request_id is not None:
                self._same(station_id, request_id, cur, data)
            new, result = fn(cur, data)
            if new is None:
                return result
            if self._write(station_id, rec, version, new):
                return result
        raise QueueRefused(f"station {station_id}: the queue row kept changing under {_TRIES} tries")

    @staticmethod
    def _same(station_id: str, request_id: str, cur: Entry | None, data: Mapping[str, Any]) -> None:
        """The row still holds ``request_id`` open, or a refusal that says what happened to it."""
        if cur is not None and cur.request_id == request_id:
            return
        closed = next((h for h in (data.get("history") or ()) if isinstance(h, Mapping)
                       and h.get("request_id") == request_id), None)
        was = (f"request {request_id} of station {station_id} is closed (resolved by {closed.get('resolved_by')})"
               if closed is not None else f"request {request_id} is not open at station {station_id}")
        now = f"; its open request is now {cur.request_id} ({cur.state})" if cur is not None else ""
        raise QueueRefused(was + now)

    def current(self, station_id: str) -> Entry | None:
        """The station's open request as stored now (one read), or None. A caller that wants to change it passes its
        ``request_id`` to the change, which refuses if it is no longer the one open."""
        rec, _ = self._read(_text(station_id, "station_id"))
        d = rec.data.get("open") if rec is not None else None
        return _entry(d, station_id) if d is not None else None

    def closed(self, station_id: str, request_id: str) -> dict[str, Any] | None:
        """The closed request ``request_id`` from the station's row history, or None when the row does not hold it."""
        rec, _ = self._read(_text(station_id, "station_id"))
        for h in (rec.data.get("history") or ()) if rec is not None else ():
            if isinstance(h, Mapping) and h.get("request_id") == request_id:
                return dict(h)
        return None

    # ------------------------------------------------------------ changes

    def request(self, station_id: str, *, station: str, rung: str, cause: str, monitor: str,
                session_id: str | None = None, episode_id: str | None = None) -> tuple[Entry, bool]:
        """Ask for a person at ``station_id``. Returns (the open request, True if this call made it). A station that
        already waits keeps its one request: a higher rung raises it, the wait time is kept."""
        if rung not in PERSON_RUNGS:
            raise ValueError(f"{rung!r} does not need a person; the queue takes {sorted(PERSON_RUNGS)}")
        station, cause, monitor = _text(station, "station"), _text(cause, "cause"), _text(monitor, "monitor")
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, int) or now <= 0:
            raise ValueError(f"the clock gave {now!r}, not a time in ns")

        def fn(cur: Entry | None, data: dict[str, Any]):
            if cur is not None:
                if RUNGS.index(rung) <= RUNGS.index(cur.rung):
                    return None, (cur, False)
                up = Entry(**{**cur.to_dict(), "rung": rung, "cause": cause, "monitor": monitor})
                return {**data, "open": up.to_dict()}, (up, False)
            from rplat.schema import new_id

            e = Entry(request_id=new_id("ev"), workspace_id=self.workspace_id, station_id=station_id,
                      station=station, rung=rung, cause=cause, monitor=monitor, requested_ns=now, state=WAITING,
                      session_id=session_id, episode_id=episode_id)
            return {**data, "open": e.to_dict()}, (e, True)

        return self._change(station_id, fn)

    def claim(self, station_id: str, by: str, *, request_id: str) -> Entry:
        """A person takes request ``request_id`` of the station. Refused when it is not the one open there (closed,
        or another took its place) or someone else has it."""
        by, request_id = _text(by, "by"), _text(request_id, "request_id")
        now = self._clock()

        def fn(cur: Entry | None, data: dict[str, Any]):
            if cur is None:
                raise QueueRefused(f"station {station_id} is not waiting for a person")
            if cur.state == CLAIMED:
                if cur.claimed_by == by:
                    return None, cur
                raise QueueRefused(f"station {station_id} is already claimed by {cur.claimed_by}")
            got = Entry(**{**cur.to_dict(), "state": CLAIMED, "claimed_by": by, "claimed_ns": now})
            return {**data, "open": got.to_dict()}, got

        return self._change(station_id, fn, request_id)

    def release(self, station_id: str, by: str, why: str, *, request_id: str) -> Entry:
        """Give the claim on request ``request_id`` back: the station waits again, keeping its place (its first
        request time)."""
        by, why, request_id = _text(by, "by"), _text(why, "why"), _text(request_id, "request_id")

        def fn(cur: Entry | None, data: dict[str, Any]):
            if cur is None or cur.state != CLAIMED or cur.claimed_by != by:
                raise QueueRefused(f"station {station_id} is not claimed by {by}")
            back = Entry(**{**cur.to_dict(), "state": WAITING, "claimed_by": None, "claimed_ns": None,
                            "cause": f"{cur.cause} (released by {by}: {why})"})
            return {**data, "open": back.to_dict()}, back

        return self._change(station_id, fn, request_id)

    def resolve(self, station_id: str, by: str, how: str, *, request_id: str, claim: bool = False) -> dict[str, Any]:
        """Close request ``request_id`` of the station: only the person who claimed it, or with ``claim`` a request
        nobody has claimed yet (claimed and closed in one write). Refused when it is not the one open there. Returns
        the closed request as recorded."""
        by, how, request_id = _text(by, "by"), _text(how, "how"), _text(request_id, "request_id")
        now = self._clock()

        def fn(cur: Entry | None, data: dict[str, Any]):
            if cur is None:
                raise QueueRefused(f"station {station_id} has no open request")
            if claim and cur.state == WAITING:
                cur = Entry.from_dict({**cur.to_dict(), "state": CLAIMED, "claimed_by": by, "claimed_ns": now})
            if cur.state != CLAIMED or cur.claimed_by != by:
                who = f"claimed by {cur.claimed_by}" if cur.state == CLAIMED else "not claimed"
                raise QueueRefused(f"station {station_id}'s request is {who}: claim it before resolving it")
            done = {**cur.to_dict(), "state": "resolved", "resolved_by": by, "resolved_ns": now, "how": how}
            hist = [*list(data.get("history") or []), done][-HISTORY:]
            return {**data, "open": None, "history": hist}, done

        return self._change(station_id, fn, request_id)

    # ------------------------------------------------------------ reading

    def _rows(self) -> list[Any]:
        from rplat.schema import Event

        return [r for r in self.meta.find(Event, type=QUEUE_EVENT) if r.workspace_id == self.workspace_id]

    def open(self) -> list[Entry]:
        """Every open request (waiting or claimed), most urgent first. A row that cannot be read is refused
        (``_entry``)."""
        out = []
        for r in self._rows():
            d = r.data.get("open")
            if d is not None:
                out.append(_entry(d, r.station_id))
        return order(out)

    def waiting(self) -> list[Entry]:
        """Stations waiting for a person (nobody has claimed them), most urgent first."""
        return [e for e in self.open() if e.state == WAITING]

    def history(self) -> list[dict[str, Any]]:
        """Closed requests, newest first."""
        out = [dict(h) for r in self._rows() for h in (r.data.get("history") or [])]
        return sorted(out, key=lambda h: -int(h.get("resolved_ns") or 0))

    def waited_s(self, e: Entry) -> float:
        return max(0.0, (self._clock() - e.requested_ns) / 1e9)


def describe(e: Entry, now_ns: int) -> dict[str, Any]:
    d = e.to_dict()
    w = (now_ns - e.requested_ns) / 1e9
    d["waited_s"] = round(w, 1) if math.isfinite(w) else None
    return d
