"""Gamepad teleop (``gamepad``), and the same adapter on a scripted pad (``gamepad_fake``).

Sticks move joints at a set speed while the enable button is held. The enable button is required: there is no way
to build a gamepad without one, and nothing moves while it is not held. A pad at rest still reports small stick
values (drift), so without a deadman a pad left on a table would creep the arm. A reading is the target pose: it moves
``speed`` units/s per full stick while enabled, and stays where it is when not (released, or a state older than
``max_age_s``: a pad that stopped reporting counts as released). Re-enabling never catches up the time it was off.

Fail closed: a pad state that does not name the enable button or a mapped axis, or holds a stick value that is not a
finite number, is refused (ValueError), naming it. The enable button must be a real bool.

The real pad is read through SDL (pygame), chosen by its GUID: no pad or two pads with that GUID are refused, never
picked by index. Targets are not limited here: System 0's limits apply to every command. No leader sync: a pad has
no motors.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rplat.adapters.robot._feetech import JOINTS
from rplat.adapters.teleop._path import Stamper
from rplat.slots import Teleop, TeleopReading, register

#: stick axis -> (joint, direction). Two sticks and the d-pad drive the six joints
DEFAULT_AXES: dict[str, tuple[str, int]] = {
    "left_x": ("shoulder_pan", 1), "left_y": ("shoulder_lift", -1), "right_y": ("elbow_flex", -1),
    "right_x": ("wrist_flex", 1), "dpad_x": ("wrist_roll", 1), "dpad_y": ("gripper", 1),
}
DEFAULT_ENABLE = "rb"  # the right shoulder button: held while driving


@dataclass(frozen=True)
class PadState:
    """One read of a pad: ``time_ns`` on the station monotonic clock, axes in [-1, 1], buttons held."""

    time_ns: int
    axes: Mapping[str, float] = field(default_factory=dict)
    buttons: Mapping[str, bool] = field(default_factory=dict)


@register("teleop", "gamepad")
class GamepadTeleop(Teleop):
    """A gamepad driving arm ``arm``'s six joints, gated by ``enable_button``. ``guid`` picks the pad (SDL GUID);
    ``source`` (a callable returning a ``PadState``) replaces the SDL read, for tests and replays."""

    REQUIRES = ("hardware:gamepad", "pkg:pygame")
    BLOCKS = "gamepad teleop"

    def __init__(self, guid: str = "", *, arm: str = "follower", enable_button: str = DEFAULT_ENABLE,
                 axes: Mapping[str, tuple[str, int]] = DEFAULT_AXES, speed: float = 0.5, deadzone: float = 0.1,
                 max_age_s: float = 0.1, source: Callable[[], PadState] | None = None,
                 clock_ns: Callable[[], int] | None = None):
        if not isinstance(enable_button, str) or not enable_button.strip():
            raise ValueError("a gamepad needs an enable button (the deadman): nothing moves unless it is held")
        for what, v, lo, hi in (("speed", speed, 0.0, math.inf), ("deadzone", deadzone, -1e-12, 1.0),
                                ("max_age_s", max_age_s, 0.0, math.inf)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and lo < v < hi):
                raise ValueError(f"{what} must be a finite number in ({lo}, {hi}), got {v!r}")
        mapped = {}
        for ax, (joint, sign) in dict(axes).items():
            if joint not in JOINTS or sign not in (1, -1) or isinstance(sign, bool):
                raise ValueError(f"axis {ax!r} maps to {joint!r} {sign!r}: a joint of {list(JOINTS)} and 1 or -1")
            mapped[str(ax)] = (JOINTS.index(joint), sign)
        if sorted(i for i, _ in mapped.values()) != list(range(len(JOINTS))):
            raise ValueError(f"axes must drive each of {list(JOINTS)} exactly once")
        if enable_button in mapped:
            raise ValueError(f"{enable_button!r} is both the enable button and a stick")
        if source is None and (not isinstance(guid, str) or not guid.strip()):
            raise ValueError("name the pad by its GUID (never an index), or give a source")
        self.guid, self.arm, self.enable_button = guid, arm, enable_button
        self.axes, self.speed, self.deadzone, self.max_age_s = mapped, float(speed), float(deadzone), float(max_age_s)
        self._source = source
        self._sdl: SDLPad | None = None
        self._clock_ns = clock_ns or time.monotonic_ns
        self._stamp = Stamper(clock_ns)
        self.connected = False
        self._target = [0.0] * len(JOINTS)
        self._last = 0

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                                            components=JOINTS)])

    def connect(self) -> None:
        if self._source is None:
            self._sdl = SDLPad.open(self.guid)
        self.connected = True

    def disconnect(self) -> None:
        if self._sdl is not None:
            self._sdl.close()
            self._sdl = None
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

    def _state(self) -> PadState:
        s = self._source() if self._source is not None else self._sdl.state(self._clock_ns())
        if not isinstance(s, PadState):
            raise ValueError(f"the pad source gave {type(s).__name__}, not a PadState")
        return s

    def read(self) -> TeleopReading:
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        t = self._stamp.now()
        dt = max(0.0, (t - self._last) / 1e9) if self._last else 0.0
        self._last = t
        s = self._state()
        if self.enable_button not in s.buttons:
            raise ValueError(f"the pad reports no button {self.enable_button!r} (the enable button)")
        held = s.buttons[self.enable_button]
        if not isinstance(held, bool):
            raise ValueError(f"enable button {self.enable_button!r} reads {held!r}, not True or False")
        fresh = isinstance(s.time_ns, int) and 0 <= self._clock_ns() - s.time_ns <= self.max_age_s * 1e9
        engaged = held and fresh
        sticks = []
        for ax, (i, sign) in self.axes.items():
            if ax not in s.axes:
                raise ValueError(f"the pad reports no axis {ax!r}")
            v = s.axes[ax]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"axis {ax!r} reads {v!r}, not a finite number")
            sticks.append((i, sign, max(-1.0, min(1.0, float(v)))))
        if engaged:
            for i, sign, v in sticks:
                if abs(v) > self.deadzone:
                    self._target[i] += sign * v * self.speed * dt
        return TeleopReading(time_ns=t, values=tuple(self._target), engaged=engaged)


class SDLPad:
    """A real pad through SDL (pygame), opened by GUID. Stick and button numbers follow ``layout`` (SDL's
    GameController order for an Xbox-style pad by default; check it at the bench)."""

    LAYOUT = {"axes": {"left_x": 0, "left_y": 1, "right_x": 3, "right_y": 4},
              "hat": 0, "buttons": {"a": 0, "b": 1, "x": 2, "y": 3, "lb": 4, "rb": 5}}

    def __init__(self, pygame: Any, joystick: Any, layout: Mapping[str, Any]):
        self._pg, self._js, self.layout = pygame, joystick, layout

    @classmethod
    def open(cls, guid: str, layout: Mapping[str, Any] | None = None) -> "SDLPad":
        try:
            import pygame
        except ImportError as e:
            raise RuntimeError(f"pygame is not installed ({e}): a gamepad needs package pygame") from None
        pygame.joystick.init()
        pads = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
        hits = [p for p in pads if p.get_guid() == guid]
        if not hits:
            raise RuntimeError(f"no gamepad with GUID {guid!r} is connected (seen: {sorted(p.get_guid() for p in pads)})")
        if len(hits) > 1:
            raise RuntimeError(f"{len(hits)} gamepads have GUID {guid!r}: ambiguous, none opened")
        hits[0].init()
        return cls(pygame, hits[0], layout or cls.LAYOUT)

    def state(self, now_ns: int) -> PadState:
        self._pg.event.pump()
        js, lay = self._js, self.layout
        axes = {k: float(js.get_axis(n)) for k, n in lay["axes"].items()}
        hx, hy = js.get_hat(lay["hat"])
        axes |= {"dpad_x": float(hx), "dpad_y": float(hy)}
        buttons = {k: bool(js.get_button(n)) for k, n in lay["buttons"].items()}
        return PadState(now_ns, axes, buttons)

    def close(self) -> None:
        self._js.quit()


class ScriptedPad:
    """A pad on a script: ``axes`` and ``buttons`` are set by the test; every state carries the clock's time."""

    def __init__(self, clock_ns: Callable[[], int] | None = None, enable: str = DEFAULT_ENABLE):
        self.clock_ns = clock_ns or time.monotonic_ns
        self.axes: dict[str, float] = {k: 0.0 for k in DEFAULT_AXES}
        self.buttons: dict[str, bool] = {enable: False}
        self.frozen_at: int | None = None  # a pad that stopped reporting: every state carries this time

    def __call__(self) -> PadState:
        t = self.frozen_at if self.frozen_at is not None else self.clock_ns()
        return PadState(t, dict(self.axes), dict(self.buttons))


@register("teleop", "gamepad_fake")
class FakeGamepad(GamepadTeleop):
    """The gamepad adapter on a ``ScriptedPad`` (``pad``): enable released, sticks centred. Tests only."""

    FAKE = True  # stated here: FAKE is never inherited, and the real class above never states it
    REQUIRES = ()
    BLOCKS = ""

    def __init__(self, pad: ScriptedPad | None = None, **kw: Any):
        self.pad = pad or ScriptedPad(kw.get("clock_ns"), kw.get("enable_button", DEFAULT_ENABLE))
        super().__init__("", source=self.pad, **kw)
