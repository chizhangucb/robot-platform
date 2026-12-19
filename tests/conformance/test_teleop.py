"""Teleop conformance: readings match the device's action spec; leader sync when declared."""

import math

import pytest
from harness import assert_may_move, lacks, needs, needs_motion, slot_targets

from rplat.safety.conformance import fake_sync_to, fake_torque_leader
from rplat.slots import TeleopReading, Unsupported

pytestmark = slot_targets("teleop")


@pytest.fixture
def device(adapter):
    adapter.connect()
    yield adapter
    adapter.disconnect()


def test_readings_match_the_action_spec(device):
    names = device.action_spec().names
    last = -1
    for _ in range(5):
        r = device.read()
        assert isinstance(r, TeleopReading) and isinstance(r.engaged, bool)
        assert len(r.values) == len(names) and all(math.isfinite(v) for v in r.values)
        assert r.time_ns > last
        last = r.time_ns


def test_leader_sync(device):
    needs(device, "leader_sync")
    needs_motion(device)
    assert_may_move(device)
    target = tuple(0.1 * (i + 1) for i in range(len(device.action_spec().names)))
    with pytest.raises(RuntimeError):
        fake_sync_to(device, target)  # torque off: the leader does not move
    fake_torque_leader(device, True)
    fake_sync_to(device, target)
    got = device.read().values
    assert all(abs(a - b) < 0.05 for a, b in zip(got, target))
    with pytest.raises(ValueError):
        fake_sync_to(device, target + (0.0,))
    fake_torque_leader(device, False)


def test_a_real_leader_names_its_hardware(device):
    needs(device, "leader_sync")
    if not device.FAKE:
        assert any(r.startswith("hardware:") for r in device.REQUIRES)


def test_no_leader_sync_is_refused(device):
    lacks(device, "leader_sync")
    with pytest.raises(Unsupported):
        fake_torque_leader(device, True)
    with pytest.raises(Unsupported):
        fake_sync_to(device, (0.0,) * len(device.action_spec().names))
