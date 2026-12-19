"""SO-101 leader arm (``so101_leader``), and the same adapter over the fake bus (``so101_leader_fakebus``).

A person moves the leader; ``read`` gives its joints in the follower's frame and units (its own calibration maps
its ticks there), so the follower can follow it. Auto-sync: before a takeover, System 0 turns the leader's torque on
and drives it to the follower's pose (``sync_leader``, under the follower's joint, step and speed limits), then
releases it to the person. ``torque_leader`` and ``sync_to`` are those motor writes, called only by System 0; each
is read back (``rplat.adapters.robot._feetech``), and a mismatch or a bus fault raises, which holds the station.

``engaged``: a leader arm has no button, and the person's hands are both on it (the hands-free takeover flow), so a
reading is engaged unless a ``pedal`` (a callable returning a bool, such as a foot switch) says otherwise. A pedal
that returns anything but a bool is refused. Only a leader with a pedal states ``engaged_signal``: without one no
reading can say the person let go, so takeover refuses leader drive on it (it would release the torque with no hand
on the leader, ADR 0023). Teleop, and takeover with leader drive off, run without a pedal; handback then comes from
the console. A pedal, once given, can be swapped for another but never taken away.

The real adapter never states ``FAKE`` (System 0 then needs a start token, ADR 0005). ``so101_leader_fakebus``
states it and runs only on ``FakeFeetechBus``, asked again whenever anyone asks if it is a fake
(``rplat.adapters.robot.so101.fake_bus_problem``).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION, FakeFeetechBus
from rplat.adapters.robot._feetech import (
    DEFAULT_BAUD,
    DEFAULT_TIMEOUT_S,
    JOINTS,
    STS3215_MODEL,
    FeetechArm,
    FeetechBus,
    SerialTransport,
    parse_calibration,
)
from rplat.adapters.robot.so101 import fake_bus_problem
from rplat.adapters.teleop._path import Stamper
from rplat.slots import Teleop, TeleopReading, fake_backend, register


@register("teleop", "so101_leader")
class SO101Leader(Teleop):
    """An SO-101 leader arm on its own Feetech bus, bound by the USB adapter's serial number, driving the follower
    arm ``arm``. ``calibration`` maps its ticks to the follower's joint units (required)."""

    CAPABILITIES = frozenset({"leader_sync", "engaged_signal"})  # engaged_signal: only with a pedal (``has``)
    REQUIRES = ("hardware:so101_leader", "pkg:serial")
    BLOCKS = "teleop and takeover with a real SO-101 leader arm"

    def __init__(self, usb_serial: str, calibration: Mapping[str, Any], *, arm: str = "follower",
                 model_number: int = STS3215_MODEL, pedal: Callable[[], bool] | None = None,
                 clock_ns: Callable[[], int] | None = None, timeout_s: float = DEFAULT_TIMEOUT_S,
                 baud: int = DEFAULT_BAUD, on_event: Callable[[dict[str, Any]], None] | None = None):
        if not isinstance(usb_serial, str) or not usb_serial.strip():
            raise ValueError("usb_serial must name the leader bus adapter's USB serial number (never an OS index)")
        joints = parse_calibration(calibration)
        self.usb_serial, self.timeout_s, self.baud = usb_serial, timeout_s, baud
        self.arm = arm
        self._pedal: Callable[[], bool] | None = None
        if pedal is not None:
            self.pedal = pedal
        self._stamp = Stamper(clock_ns)
        self._leader = FeetechArm(joints, self._open_bus, model_number=model_number, who=f"so101 leader of {arm}",
                                  on_event=on_event)

    def _open_bus(self, on_event: Callable[[dict[str, Any]], None]) -> FeetechBus:
        return FeetechBus(SerialTransport.open_by_serial(self.usb_serial, self.baud), timeout_s=self.timeout_s,
                          on_event=on_event)

    @property
    def pedal(self) -> Callable[[], bool] | None:
        return self._pedal

    @pedal.setter
    def pedal(self, pedal: Callable[[], bool]) -> None:
        if not callable(pedal):  # None too: a leader built with a pedal never loses its engaged signal
            raise ValueError("pedal must be a callable that returns True while the person holds it")
        self._pedal = pedal

    def has(self, capability: str) -> bool:
        """The class's answer, except ``engaged_signal``: only while this leader has a pedal."""
        if capability == "engaged_signal":
            return self._pedal is not None and super().has(capability)
        return super().has(capability)

    @property
    def events(self) -> list[dict[str, Any]]:
        return self._leader.events

    @property
    def torque(self) -> str:
        return self._leader.torque

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                                            components=JOINTS)])

    def connect(self) -> None:
        self._leader.connect()

    def disconnect(self) -> None:
        self._leader.disconnect()

    def read(self) -> TeleopReading:
        values = tuple(self._leader.read())
        engaged = True
        if self.pedal is not None:
            engaged = self.pedal()
            if not isinstance(engaged, bool):
                raise ValueError(f"the pedal says {engaged!r}, not True or False")
        return TeleopReading(time_ns=self._stamp.now(), values=values, engaged=engaged)

    def torque_leader(self, on: bool) -> None:
        self._leader.write_torque(on)  # refuses anything but True or False, before any write

    def sync_to(self, values: tuple[float, ...]) -> None:
        goal = self._leader.goal_ticks(values)
        self._leader.need()
        self._leader.write_goal(goal)


@register("teleop", "so101_leader_fakebus")
@fake_backend(lambda dev: fake_bus_problem(dev, "_leader", _FAKE_OPENER))
class SO101LeaderFakeBus(SO101Leader):
    """The SO-101 leader adapter over the in-memory Feetech bus. Tests and sim proofs only; torque starts off."""

    FAKE = True  # stated here: FAKE is never inherited, and the real class above never states it
    REQUIRES = ()
    BLOCKS = ""

    def __init__(self, bus: FakeFeetechBus | None = None, calibration: Mapping[str, Any] | None = None, *,
                 arm: str = "follower", **kw: Any):
        bus = FakeFeetechBus.so101(torque=False, usb_serial="FAKE-FEETECH-LEADER") if bus is None else bus
        if type(bus) is not FakeFeetechBus:
            raise TypeError("so101_leader_fakebus runs only on a FakeFeetechBus")
        self.fake_bus = bus
        super().__init__(bus.usb_serial, FAKE_CALIBRATION if calibration is None else calibration, arm=arm, **kw)

    def _open_bus(self, on_event: Callable[[dict[str, Any]], None]) -> FeetechBus:
        return FeetechBus(self.fake_bus.reopen(), timeout_s=self.timeout_s, on_event=on_event)


_FAKE_OPENER = SO101LeaderFakeBus.__dict__["_open_bus"]  # captured at import: a patched class method is not it
