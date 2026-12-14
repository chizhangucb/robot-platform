"""In-memory PLC: a few line signals, inputs set by ``inject``."""
from __future__ import annotations

from typing import Any

from rplat.slots import LineIO, SignalSpec, register
from rplat.slots.ops import SIGNAL_TYPES


@register("line_io", "fake")
class FakePLC(LineIO):
    """Part present and cycle start in; done, fault and count out. Tests only."""

    CAPABILITIES = frozenset({"inject"})
    FAKE = True

    def __init__(self):
        self.connected = False
        self._specs = {s.name: s for s in (
            SignalSpec("part_present", "in", "bool"), SignalSpec("cycle_start", "in", "bool"),
            SignalSpec("done", "out", "bool"), SignalSpec("fault", "out", "bool"), SignalSpec("count", "out", "int"))}
        self._values: dict[str, Any] = {n: SIGNAL_TYPES[s.type]() for n, s in self._specs.items()}

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def signals(self) -> tuple[SignalSpec, ...]:
        return tuple(self._specs.values())

    def _spec(self, signal: str) -> SignalSpec:
        if not self.connected:
            raise RuntimeError("line I/O is not connected")
        if signal not in self._specs:
            raise KeyError(f"no signal {signal!r}")
        return self._specs[signal]

    def _typed(self, spec: SignalSpec, value: Any) -> Any:
        want = SIGNAL_TYPES[spec.type]
        if type(value) is not want and not (want is float and type(value) is int):
            raise TypeError(f"signal {spec.name!r} takes {spec.type}, got {type(value).__name__}")
        return want(value)

    def read(self, signal: str) -> Any:
        return self._values[self._spec(signal).name]

    def write_output(self, signal: str, value: Any) -> None:
        spec = self._spec(signal)
        if spec.direction != "out":
            raise PermissionError(f"{signal!r} is an input: the line sets it")
        self._values[signal] = self._typed(spec, value)

    def inject(self, signal: str, value: Any) -> None:
        spec = self._spec(signal)
        if spec.direction != "in":
            raise PermissionError(f"{signal!r} is an output: only write_output sets it")
        self._values[signal] = self._typed(spec, value)
