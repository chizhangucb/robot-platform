"""One stop latch per station, shared by every System 0 at that station.

Entries are never dropped on their own: a stop button or monitor may hold a station's latch with no System 0
alive, and a new latch for the same station would leave that button wired to nothing. A process serves a handful
of stations, so the registry stays small. ``forget_station`` drops one deliberately; ``reset_stations`` clears all
of them for tests (``tests/safety/conftest.py``) and only for tests: code under ``src/`` never calls it
(``tests/rules``, rule test-only-reset, CHI-1178). A run that needs its station clear reads that station's latch
and refuses while it is set (``rplat.station.loop.stop_problems``).

Spent start tokens are not kept here: they live in ``rplat.safety.tokens.SPENT`` for the whole process until
each expires, so forgetting a station and connecting it again cannot replay a token.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from rplat.safety.latch import StopLatch
from rplat.safety.tokens import SPENT


@dataclass(frozen=True)
class StationParts:
    latch: StopLatch


_PARTS: dict[str, StationParts] = {}
_LOCK = threading.Lock()


def station_parts(station_id: str) -> StationParts:
    """The station's latch, made on first use. Two System 0s on one station get the same one, so a stop at
    either stops both."""
    if not station_id:
        raise ValueError("station_parts needs a station id")
    with _LOCK:
        parts = _PARTS.get(station_id)
        if parts is None:
            parts = _PARTS[station_id] = StationParts(StopLatch())
        return parts


def station_latch(station_id: str) -> StopLatch:
    """The latch a stop button, monitor or console sets for this station."""
    return station_parts(station_id).latch


def forget_station(station_id: str) -> None:
    """Drop a station's latch (the station left this process). Refused while its latch is set: a stop is cleared
    by a person, never forgotten. Spent start tokens stay spent: they are not the station's to drop."""
    with _LOCK:
        parts = _PARTS.get(station_id)
        if parts is not None and parts.latch.is_set:
            raise PermissionError(f"station {station_id}: the stop latch is set; a person clears it first")
        _PARTS.pop(station_id, None)


def reset_stations() -> None:
    """Tests only: forget every station, set latches and spent tokens included, so one test's stop cannot leak
    into the next. Never from code under ``src/`` (``tests/rules``): in a process that hosts a station it would hand
    out a fresh, clear latch for a station a person stopped, leave its stop button wired to nothing and let a spent
    start token start motion again."""
    with _LOCK:
        _PARTS.clear()
        SPENT.clear()
