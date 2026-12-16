"""Shared by the network line I/O adapters: the signal map, typed values and local test ports.

Standard library only, so discovering the adapters pulls in no vendor SDK.
"""
from __future__ import annotations

import math
import os
import re
import socket
from typing import Any, Callable, Mapping

from rplat.slots import SignalSpec
from rplat.slots.ops import SIGNAL_DIRECTIONS, SIGNAL_TYPES

SIGNAL_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
TEST_PORTS_ENV = "RPLAT_TEST_PORTS"  # "lo-hi": local test servers bind only a port in this range
LOCAL_HOST = "127.0.0.1"


def parse_signals(raw: Any, adapter: str, where: Mapping[str, Callable[[str, Any], Any]]) -> dict[str, tuple[SignalSpec, dict[str, Any]]]:
    """``{name: {direction, type, <where keys>}}`` as ``{name: (SignalSpec, {where key: checked value})}``.

    ``where``: the adapter's own location keys (a Modbus address, an OPC UA node), each with a check that returns
    the value or raises ValueError. Missing, unknown, blank or wrongly typed entries are refused by name; nothing
    is defaulted."""
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"line_io {adapter}: signals must be a non-empty mapping of name to settings, got {raw!r}")
    out: dict[str, tuple[SignalSpec, dict[str, Any]]] = {}
    keys = {"direction", "type", *where}
    for name, cfg in raw.items():
        if not isinstance(name, str) or not SIGNAL_NAME.match(name):
            raise ValueError(f"line_io {adapter}: signal name {name!r} must be lower case letters, digits and _")
        if not isinstance(cfg, Mapping):
            raise ValueError(f"line_io {adapter}: signal {name!r} must be a mapping, got {cfg!r}")
        missing = sorted(keys - set(cfg))
        unknown = sorted(set(map(str, cfg)) - keys)
        if missing or unknown:
            raise ValueError(f"line_io {adapter}: signal {name!r}: missing {missing}, unknown {unknown}; "
                             f"needs exactly {sorted(keys)}")
        direction, type_ = cfg["direction"], cfg["type"]
        if direction not in SIGNAL_DIRECTIONS or not isinstance(direction, str):
            raise ValueError(f"line_io {adapter}: signal {name!r}: direction must be one of {SIGNAL_DIRECTIONS}")
        if type_ not in SIGNAL_TYPES or not isinstance(type_, str):
            raise ValueError(f"line_io {adapter}: signal {name!r}: type must be one of {sorted(SIGNAL_TYPES)}")
        loc = {k: check(name, cfg[k]) for k, check in where.items()}
        out[name] = (SignalSpec(name, direction, type_), loc)
    return out


def typed(spec: SignalSpec, value: Any) -> Any:
    """``value`` as the signal's type. A wrong type is TypeError (True is not an int, "1" is not a bool); a float
    that is NaN or infinite is ValueError."""
    want = SIGNAL_TYPES[spec.type]
    if type(value) is not want and not (want is float and type(value) is int):
        raise TypeError(f"signal {spec.name!r} takes {spec.type}, got {type(value).__name__}")
    value = want(value)
    if want is float and not math.isfinite(value):
        raise ValueError(f"signal {spec.name!r} takes a finite number, got {value!r}")
    return value


def port_range() -> tuple[int, int] | None:
    """The port range local test servers must bind in (``RPLAT_TEST_PORTS=lo-hi``), or None for any free port.
    A value that does not parse is refused, never ignored."""
    raw = os.environ.get(TEST_PORTS_ENV)
    if raw is None or raw == "":
        return None
    m = re.fullmatch(r"(\d{1,5})-(\d{1,5})", raw.strip())
    if not m or not (1024 <= int(m[1]) <= int(m[2]) <= 65535):
        raise ValueError(f"{TEST_PORTS_ENV}={raw!r}: expected lo-hi with 1024 <= lo <= hi <= 65535")
    return int(m[1]), int(m[2])


def candidate_ports() -> list[int]:
    """Ports to try for a local test server, in order: the configured range, or one port the OS says is free."""
    rng = port_range()
    if rng is not None:
        return list(range(rng[0], rng[1] + 1))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((LOCAL_HOST, 0))
        return [s.getsockname()[1]]
