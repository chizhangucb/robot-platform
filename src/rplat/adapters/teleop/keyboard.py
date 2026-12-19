"""Keyboard teleop: held keys move joints at a set speed. Input is injected, so it runs with no terminal."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

from rplat.adapters.teleop._path import JOINTS, Stamper
from rplat.slots import Teleop, TeleopReading, register

#: two keys per joint, in ``JOINTS`` order: the first moves it up, the second down
DEFAULT_KEYS = ("qa", "ws", "ed", "rf", "tg", "yh")


@register("teleop", "keyboard")
class KeyboardTeleop(Teleop):
    """Six joints on twelve keys. A reading is the target pose: it moves ``speed`` rad/s while a key is held and
    stays where it is when none is. ``engaged`` is true while any mapped key is held (the deadman).

    ``keys`` is a callable that returns the keys held right now (an iterable of one-character strings). The default
    holds none, so a keyboard with no input source holds still: a real source is ``TerminalKeys``. No leader sync:
    a keyboard has no motors. Targets are not limited here: System 0's limits apply to every command.
    """

    CAPABILITIES = frozenset({"engaged_signal"})  # the deadman: no key held reads not engaged

    def __init__(self, arm: str = "follower", keys: Callable[[], Iterable[str]] | None = None, speed: float = 0.5,
                 keymap: Sequence[str] = DEFAULT_KEYS, clock_ns: Callable[[], int] | None = None):
        if not (isinstance(speed, (int, float)) and math.isfinite(speed) and speed > 0):
            raise ValueError(f"speed must be finite and > 0, got {speed!r}")
        if len(keymap) != len(JOINTS) or any(len(k) != 2 for k in keymap):
            raise ValueError(f"keymap is {len(JOINTS)} pairs of keys (up, down)")
        flat = "".join(keymap)
        if len(set(flat)) != len(flat):
            raise ValueError("a key may drive only one direction of one joint")
        self.arm = arm
        self.speed = float(speed)
        self.keymap = tuple(keymap)
        self._keys = keys or (lambda: ())
        self._stamp = Stamper(clock_ns)
        self.connected = False
        self._target = [0.0] * len(JOINTS)
        self._last = 0

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                                            components=JOINTS)])

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def begin(self, pose: Sequence[float]) -> None:
        """A take starts at ``pose`` (the follower's), so the first reading is where the arm is."""
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        vals = [float(v) for v in pose]
        if len(vals) != len(JOINTS) or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"begin takes {len(JOINTS)} finite values")
        self._target = vals
        self._last = self._stamp.now()

    def read(self) -> TeleopReading:
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        t = self._stamp.now()
        dt = max(0.0, (t - self._last) / 1e9) if self._last else 0.0
        self._last = t
        held = set(self._keys())
        engaged = False
        for i, (up, down) in enumerate(self.keymap):
            step = (up in held) - (down in held)
            if step:
                engaged = True
                self._target[i] += step * self.speed * dt
        return TeleopReading(time_ns=t, values=tuple(self._target), engaged=engaged)


class TerminalKeys:
    """Keys held at a terminal. A terminal reports key presses, not releases, so a key counts as held for ``hold_s``
    after it was last seen (the repeat rate keeps it held). ``stream`` is any file with a ``fileno`` (stdin by
    default); it is put in cbreak mode on ``open`` and restored on ``close``."""

    def __init__(self, stream=None, hold_s: float = 0.15, clock: Callable[[], float] | None = None):
        import sys
        import time

        self.stream = stream or sys.stdin
        self.hold_s = hold_s
        self._clock = clock or time.monotonic
        self._seen: dict[str, float] = {}
        self._saved = None

    def open(self) -> "TerminalKeys":
        import termios
        import tty

        fd = self.stream.fileno()
        self._saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        return self

    def close(self) -> None:
        if self._saved is not None:
            import termios

            termios.tcsetattr(self.stream.fileno(), termios.TCSADRAIN, self._saved)
            self._saved = None

    def __call__(self) -> set[str]:
        import os
        import select

        fd = self.stream.fileno()
        now = self._clock()
        while select.select([fd], [], [], 0)[0]:
            data = os.read(fd, 64)
            if not data:
                break
            for ch in data.decode("utf-8", "ignore"):
                self._seen[ch] = now
        return {k for k, t in self._seen.items() if now - t <= self.hold_s}
