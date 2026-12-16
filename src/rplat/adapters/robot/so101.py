"""SO-101 follower arm on a Feetech STS3215 bus (``so101``), and the same adapter over the fake bus (``so101_fakebus``).

The real adapter binds the bus by the USB adapter's serial number, reads joints in radians (the gripper normalized
0..1) through a calibration, and writes goal positions with a read-back every step (``rplat.adapters.robot._feetech``).
It is real: it never states ``FAKE``, so System 0 asks a start token from a person at the station (ADR 0005), and
conformance never moves it. ``so101_fakebus`` runs the same code over ``FakeFeetechBus``: it states ``FAKE`` and
takes only the fake bus, so nothing it does can reach a serial port. Whether it still runs on that fake bus is asked
again every time anyone asks if it is a fake (``rplat.slots.is_fake`` with the device, ``fake_bus_problem``): a bus,
an opener or a class swapped after it was built is refused by name, never read as a fake.

Connect and disconnect write nothing (the LeRobot SO-101 default turns torque off on disconnect; this does not):
an arm left by a crash keeps holding its pose. Torque goes on and off only through ``set_torque`` (System 0), each
write read back and logged in ``events``. Any bus fault raises out of ``act`` or ``observe``, so System 0 holds.
"""
from __future__ import annotations

import time
import types
from collections.abc import Callable, Mapping
from typing import Any

from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION, FakeFeetechBus
from rplat.adapters.robot._feetech import (
    DEFAULT_BAUD,
    DEFAULT_TIMEOUT_S,
    STS3215_MODEL,
    FeetechArm,
    FeetechBus,
    SerialTransport,
    parse_calibration,
)
from rplat.slots import ArmProfile, EquipmentProfile, JointSpec, Observation, Robot, fake_backend, register

#: a cautious default control rate until the bench measures the bus (F04 found no round-trip figure)
DEFAULT_RATE_HZ = 30.0


@register("robot", "so101")
class SO101Robot(Robot):
    """An SO-101 follower: six STS3215 servos on one Feetech bus, bound by the USB adapter's serial number.

    ``calibration`` (required): ``{"joints": [{"name", "id", "zero", "sign", "lo", "hi"}, ...]}`` for the six joints
    in order (``rplat.adapters.robot._feetech.parse_calibration``); the joint limits come from it. ``model_number``
    is what each servo must read at connect. Every torque and register write lands in ``events`` and ``on_event``.
    """

    CAPABILITIES = frozenset({"torque_control"})
    REQUIRES = ("hardware:so101_follower", "pkg:serial")
    BLOCKS = "a real SO-101 follower arm at a bench station"

    def __init__(self, usb_serial: str, calibration: Mapping[str, Any], *, role: str = "follower",
                 rate_hz: float = DEFAULT_RATE_HZ, model_number: int = STS3215_MODEL,
                 timeout_s: float = DEFAULT_TIMEOUT_S, baud: int = DEFAULT_BAUD,
                 on_event: Callable[[dict[str, Any]], None] | None = None):
        if not isinstance(usb_serial, str) or not usb_serial.strip():
            raise ValueError("usb_serial must name the bus adapter's USB serial number (never an OS index)")
        joints = parse_calibration(calibration)
        self.usb_serial, self.timeout_s, self.baud = usb_serial, timeout_s, baud
        self._cal = {"joints": [dict(j) for j in calibration["joints"]]}
        specs = tuple(JointSpec(j.name, *j.limits(), units=j.units) for j in joints)
        arm = ArmProfile(role=role, joints=specs, command_spaces=("joint_position",), rate_hz=float(rate_hz),
                         serial=usb_serial, model="so101")
        self._eq = EquipmentProfile(arms=(arm,), model="so101")
        self.joint_names = [j.name for j in joints]
        self._arm = FeetechArm(joints, self._open_bus, model_number=model_number, who=f"so101 {role}",
                               on_event=on_event)

    def _open_bus(self, on_event: Callable[[dict[str, Any]], None]) -> FeetechBus:
        return FeetechBus(SerialTransport.open_by_serial(self.usb_serial, self.baud), timeout_s=self.timeout_s,
                          on_event=on_event)

    @property
    def events(self) -> list[dict[str, Any]]:
        """Every connect, torque write (with its read-back), rollback and bus fault, oldest first."""
        return self._arm.events

    @property
    def torque(self) -> str:
        return self._arm.torque

    def equipment(self) -> EquipmentProfile:
        return self._eq

    def connect(self) -> None:
        self._arm.connect()

    def disconnect(self) -> None:
        self._arm.disconnect()

    def observe(self) -> Observation:
        import numpy as np

        q = self._arm.read()
        return Observation(t=time.monotonic(), joints=np.asarray(q, dtype=float))

    def act(self, action: Any) -> None:
        import numpy as np

        a = np.asarray(action)
        if a.dtype.kind not in "iuf" or a.shape != (self._eq.dof,):
            raise ValueError(f"target is {a.dtype} {a.shape}, this robot takes ({self._eq.dof},) numbers")
        if not np.all(np.isfinite(a)):
            raise ValueError("target holds NaN or infinity")
        goal = self._arm.goal_ticks(a.tolist())
        self._arm.need()
        self._arm.write_goal(goal)

    def set_torque(self, on: bool) -> None:
        self._arm.write_torque(on)  # refuses anything but True or False, before any write

    def devices(self) -> list[dict[str, Any]]:
        arm = self._eq.arms[0]
        return [{"role": arm.role, "kind": "arm", "serial": arm.serial, "model": "so101",
                 "servos": list(self._arm.ids), "bus": "feetech"}]

    def calibration(self) -> dict[str, Any]:
        return {"joints": [dict(j) for j in self._cal["joints"]]}


@register("robot", "so101_fakebus")
@fake_backend(lambda dev: fake_bus_problem(dev, "_arm", _FAKE_OPENER))
class SO101FakeBus(SO101Robot):
    """The SO-101 adapter over the in-memory Feetech bus. Tests and sim proofs only: it takes nothing but a
    ``FakeFeetechBus``, so it cannot open a port. Servos start with torque on, at 2048 ticks."""

    FAKE = True  # stated here: FAKE is never inherited, and the real class above never states it
    REQUIRES = ()
    BLOCKS = ""

    def __init__(self, bus: FakeFeetechBus | None = None, calibration: Mapping[str, Any] | None = None, *,
                 role: str = "follower", **kw: Any):
        bus = FakeFeetechBus.so101(torque=True) if bus is None else bus
        if type(bus) is not FakeFeetechBus:
            raise TypeError("so101_fakebus runs only on a FakeFeetechBus")
        self.fake_bus = bus
        super().__init__(bus.usb_serial, FAKE_CALIBRATION if calibration is None else calibration, role=role, **kw)

    def _open_bus(self, on_event: Callable[[dict[str, Any]], None]) -> FeetechBus:
        return FeetechBus(self.fake_bus.reopen(), timeout_s=self.timeout_s, on_event=on_event)


def fake_bus_problem(dev: Any, arm_attr: str, opener: Callable[..., Any]) -> str:
    """"" when the SO-101 fake-bus adapter ``dev`` runs on its ``FakeFeetechBus`` right now, else why not: its
    ``fake_bus`` is exactly a ``FakeFeetechBus``, its arm (``arm_attr``) is a ``FeetechArm`` that opens the bus
    with ``opener`` (the fake class's own, bound to ``dev``), and a connected arm talks to that same fake bus.
    No method of the fake bus, the arm or the bus wrapper is replaced on the instance. Reads the instance's own
    attributes, never through a property or a class lookup. The fake bus's ``before`` hook is its fault-injection
    seam and is not inspected: code that forwards packets from it is deliberate."""
    d = getattr(dev, "__dict__", {})
    bus = d.get("fake_bus")
    if type(bus) is not FakeFeetechBus:
        return f"its bus is {type(bus).__name__}, not a FakeFeetechBus"
    if set(vars(bus)) & _METHODS[FakeFeetechBus]:
        return f"its fake bus has {sorted(set(vars(bus)) & _METHODS[FakeFeetechBus])} replaced on the instance"
    arm = d.get(arm_attr)
    if type(arm) is not FeetechArm:
        return f"its arm is {type(arm).__name__}, not a FeetechArm"
    a = arm.__dict__
    if set(a) & _METHODS[FeetechArm]:
        return f"its arm has {sorted(set(a) & _METHODS[FeetechArm])} replaced on the instance"
    opens = a.get("_open_bus")
    if type(opens) is not types.MethodType or opens.__func__ is not opener or opens.__self__ is not dev:
        return "its arm opens its bus with something other than the fake bus opener"
    live = a.get("bus")
    if live is not None and (type(live) is not FeetechBus or live.__dict__.get("t") is not bus
                             or set(vars(live)) & _METHODS[FeetechBus]):
        return "its arm is connected to something other than its fake bus"
    return ""


#: the methods of the classes the fake check trusts: none may be replaced on an instance (read at import)
_METHODS = {c: frozenset(n for n, v in vars(c).items() if callable(v) or isinstance(v, (property, staticmethod, classmethod)))
            for c in (FakeFeetechBus, FeetechArm, FeetechBus)}


_FAKE_OPENER = SO101FakeBus.__dict__["_open_bus"]  # captured at import: a patched class method is not the opener
