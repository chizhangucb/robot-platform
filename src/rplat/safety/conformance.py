"""Raw motor writes for slot conformance tests, on fakes only.

Conformance checks an adapter's own contract (a wrong length is refused, torque off stops ``act``), so it calls
the marked methods directly instead of through System 0. Each function here refuses any adapter that is not a fake
when asked now (``rplat.slots.is_fake`` with the adapter: its class states ``FAKE = True`` and, for a hardware
adapter's fake, it runs on its fake backend), except to call the slot interface's own refusing
default (an undeclared capability), which moves nothing. ``tests/rules`` allows importing this module only from
``tests/conformance``.
"""
from __future__ import annotations

from typing import Any

from rplat.slots import FakeDeviceRefused, LineIO, Robot, Teleop, is_fake


def _fake_only(adapter: Any, interface: type, method: str) -> None:
    try:
        if is_fake(adapter):
            return
    except FakeDeviceRefused as e:
        raise PermissionError(f"refusing a raw motor write: {e}") from None
    if getattr(type(adapter), method, None) is getattr(interface, method):
        return  # the interface's default: raises Unsupported, moves nothing
    raise PermissionError(f"refusing a raw motor write to non-fake {type(adapter).__qualname__}: real motion "
                          "goes through System 0 and needs a person at the station (ADR 0005)")


def fake_act(robot: Robot, target: Any) -> None:
    _fake_only(robot, Robot, "act")
    robot.act(target)


def fake_set_torque(robot: Robot, on: bool) -> None:
    _fake_only(robot, Robot, "set_torque")
    robot.set_torque(on)


def fake_reset_scene(robot: Robot, initial_condition: Any = None) -> None:
    _fake_only(robot, Robot, "reset_scene")
    robot.reset_scene(initial_condition)


def fake_torque_leader(device: Teleop, on: bool) -> None:
    _fake_only(device, Teleop, "torque_leader")
    device.torque_leader(on)


def fake_sync_to(device: Teleop, values: tuple[float, ...]) -> None:
    _fake_only(device, Teleop, "sync_to")
    device.sync_to(values)


def fake_write_output(line: LineIO, signal: str, value: Any) -> None:
    _fake_only(line, LineIO, "write_output")
    line.write_output(signal, value)
