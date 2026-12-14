"""One stop latch and one start token ledger per station, shared by every System 0 at that station."""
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
