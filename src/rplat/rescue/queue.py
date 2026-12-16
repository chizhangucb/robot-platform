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

A person at a console (the web rescue console, B06). The claimant asks the station for the arm or to take it back
(``ask``), in the same row and the same compare-and-set as the claim, so the ask is refused unless the request is
still open and theirs. The station's run reads its claim and the asks in one read (``look``) and acts only on asks
made under the claim that holds now; it writes where its takeover stands to the row as well (``report``), for the
console to show.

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
ASKS = ("takeover", "handback")  # what a person at a console asks of the station (``ask``)
ASKS_KEPT = 20  # asks kept on a station's row, for its open request only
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


def _whole(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _ask_ok(a: Any) -> bool:
    return (isinstance(a, Mapping) and a.get("what") in ASKS and _whole(a.get("seq"))
            and all(isinstance(a.get(k), str) and a.get(k) for k in ("by", "request_id"))
            and (a.get("claimed_ns") is None or _whole(a.get("claimed_ns"))))


def _report_ok(r: Any) -> bool:
    return r is None or (isinstance(r, Mapping) and isinstance(r.get("state"), str) and _whole(r.get("ns")))


def _seq(v: Any, station_id: str) -> int:
    if v is None:
        return 0
    if not _whole(v):
        raise QueueRefused(f"the rescue queue row of station {station_id} holds an unreadable ask number: {v!r}")
    return v


@dataclass(frozen=True)
class Look:
    """One read of a station's queue row (``RescueQueue.look``)."""

    station_id: str
    open: Entry | None
    asks: tuple[dict[str, Any], ...]
    report: dict[str, Any] | None
    history: tuple[dict[str, Any], ...]
    version: int | None

    def latest_ask(self) -> dict[str, Any] | None:
        return self.asks[-1] if self.asks else None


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

    # ------------------------------------------------------------ a person at a console, and the station's report

    def ask(self, station_id: str, by: str, what: str, *, request_id: str,
            require: Any = None) -> dict[str, Any]:
        """The person who has request ``request_id`` of the station claimed asks the station for the arm (``takeover``)
        or to take it back (``handback``). One write to the same row as the claim: refused unless that request is the
        one open there and ``by`` has it, so an ask never lands for a claim that moved. Each ask carries the claim it
        was made under (``claimed_ns``) and a number (``seq``) that only grows on the row; the station acts on an ask
        only while that same claim holds (``look``). ``require(open request, station report)`` runs on the same read
        as the write and refuses by raising ``QueueRefused``, so what it checks still holds when the ask lands. A row
        holding an ask or report nobody can read is refused, never written over. Returns the ask as stored."""
        if what not in ASKS:
            raise ValueError(f"an ask is one of {list(ASKS)}, got {what!r}")
        by, request_id = _text(by, "by"), _text(request_id, "request_id")
        now = self._clock()

        def fn(cur: Entry | None, data: dict[str, Any]):
            if cur is None or cur.state != CLAIMED or cur.claimed_by != by:
                who = "not open" if cur is None else (f"claimed by {cur.claimed_by}" if cur.state == CLAIMED
                                                      else "not claimed")
                raise QueueRefused(f"request {request_id} of station {station_id} is {who}: claim it before asking "
                                   f"for {what}")
            bad = next((x for x in (data.get("asks") or ()) if not _ask_ok(x)), None)
            if bad is not None:
                raise QueueRefused(f"the rescue queue row of station {station_id} holds an unreadable ask: {bad!r}")
            if not _report_ok(data.get("report")):
                raise QueueRefused(f"the rescue queue row of station {station_id} holds an unreadable report: "
                                   f"{data.get('report')!r}")
            if require is not None:
                require(cur, data.get("report"))
            seq = _seq(data.get("ask_seq"), station_id) + 1
            a = {"seq": seq, "what": what, "by": by, "request_id": request_id, "claimed_ns": cur.claimed_ns, "ns": now}
            kept = [x for x in (data.get("asks") or ()) if x["request_id"] == request_id]
            return {**data, "ask_seq": seq, "asks": [*kept, a][-ASKS_KEPT:]}, a

        return self._change(station_id, fn, request_id)

    def report(self, station_id: str, report: Mapping[str, Any]) -> None:
        """The station's run says where it stands (the station writes this, nobody else): its session, the request it
        serves, where its takeover is. Replaces the last report; ``ns`` is when it was written (wall clock)."""
        if not isinstance(report, Mapping) or not isinstance(report.get("state"), str) or not report["state"].strip():
            raise ValueError(f"a report names its state, got {report!r}")
        now = self._clock()
        self._change(station_id, lambda cur, data: ({**data, "report": {**dict(report), "ns": now}}, None))

    def look(self, station_id: str) -> "Look":
        """One read of the station's row: its open request (checked, as ``current``), the asks made under that
        request's current claim, oldest first, the station's last report, and its closed requests, newest first. Any
        part that cannot be read is refused by name (``QueueRefused``), never skipped."""
        station_id = _text(station_id, "station_id")
        rec, version = self._read(station_id)
        data = rec.data if rec is not None else {}
        cur = _entry(data["open"], station_id) if data.get("open") is not None else None
        asks: list[dict[str, Any]] = []
        for a in data.get("asks") or ():
            if not _ask_ok(a):
                raise QueueRefused(f"the rescue queue row of station {station_id} holds an unreadable ask: {a!r}")
            if (cur is not None and cur.state == CLAIMED and a["request_id"] == cur.request_id
                    and a["by"] == cur.claimed_by and a.get("claimed_ns") == cur.claimed_ns):
                asks.append(dict(a))
        report = data.get("report")
        if not _report_ok(report):
            raise QueueRefused(f"the rescue queue row of station {station_id} holds an unreadable report: {report!r}")
        hist = []
        for h in data.get("history") or ():
            if not (isinstance(h, Mapping) and isinstance(h.get("request_id"), str) and _whole(h.get("resolved_ns"))):
                raise QueueRefused(f"the rescue queue row of station {station_id} holds an unreadable closed "
                                   f"request: {h!r}")
            hist.append(dict(h))
        return Look(station_id, cur, tuple(sorted(asks, key=lambda a: a["seq"])),
                    dict(report) if report is not None else None,
                    tuple(sorted(hist, key=lambda h: -h["resolved_ns"])), version)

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
