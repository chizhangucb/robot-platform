"""One stop latch and one start token ledger per station, shared by every System 0 at that station.

Entries are never dropped on their own: a stop button or monitor may hold a station's latch with no System 0
alive, and a new latch for the same station would leave that button wired to nothing. A process serves a handful
of stations, and each ledger forgets tokens past their expiry, so the registry stays small. ``forget_station``
drops one deliberately; ``reset_stations`` clears all of them for tests (``tests/safety/conftest.py``).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from rplat.safety.latch import StopLatch
from rplat.safety.tokens import TokenLedger


@dataclass(frozen=True)
class StationParts:
    latch: StopLatch
    ledger: TokenLedger


_PARTS: dict[str, StationParts] = {}
_LOCK = threading.Lock()


def station_parts(station_id: str) -> StationParts:
    """The station's latch and ledger, made on first use. Two System 0s on one station get the same ones, so a
    stop at either stops both and a start token starts motion once at that station."""
    if not station_id:
        raise ValueError("station_parts needs a station id")
    with _LOCK:
        parts = _PARTS.get(station_id)
        if parts is None:
            parts = _PARTS[station_id] = StationParts(StopLatch(), TokenLedger())
        return parts


def station_latch(station_id: str) -> StopLatch:
    """The latch a stop button, monitor or console sets for this station."""
    return station_parts(station_id).latch


def forget_station(station_id: str) -> None:
    """Drop a station's latch and ledger (the station left this process). Refused while its latch is set: a stop
    is cleared by a person, never forgotten."""
    with _LOCK:
        parts = _PARTS.get(station_id)
        if parts is not None and parts.latch.is_set:
            raise PermissionError(f"station {station_id}: the stop latch is set; a person clears it first")
        _PARTS.pop(station_id, None)


def reset_stations() -> None:
    """Tests only: forget every station, set latches included, so one test's stop cannot leak into the next."""
    with _LOCK:
        _PARTS.clear()
