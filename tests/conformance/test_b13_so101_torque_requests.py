"""B13: an SO-101 torque request that is not exactly True or False is refused by name and writes nothing.

Grok self-check finding: ``set_torque("off")`` went through ``bool(...)`` and turned torque on. Here, not under
tests/adapters, because only the conformance tests may make raw torque writes to a fake."""

import pytest

from rplat.adapters.robot._fake_feetech import FakeFeetechBus
from rplat.adapters.robot._feetech import ADDR_TORQUE
from rplat.adapters.robot.so101 import SO101FakeBus
from rplat.adapters.teleop.so101_leader import SO101LeaderFakeBus
from rplat.safety.conformance import fake_act, fake_set_torque, fake_torque_leader


@pytest.mark.parametrize("on", ["off", "on", 0, 1, None])
def test_a_torque_request_that_is_not_true_or_false_is_refused_and_writes_nothing(on):
    robot = SO101FakeBus(FakeFeetechBus.so101(torque=False))
    robot.connect()
    leader = SO101LeaderFakeBus()
    leader.connect()
    with pytest.raises(ValueError, match="True or False"):
        fake_set_torque(robot, on)
    with pytest.raises(ValueError, match="True or False"):
        fake_torque_leader(leader, on)
    assert robot.torque == leader.torque == "off"
    assert robot.fake_bus.writes(ADDR_TORQUE) == leader.fake_bus.writes(ADDR_TORQUE) == 0


def test_a_raw_write_to_a_fake_whose_bus_opener_was_swapped_is_refused():
    """B13 round 1: a fake counts as a fake only on its fake backend, asked at the write."""
    from rplat.adapters.robot.so101 import SO101Robot

    robot = SO101FakeBus(FakeFeetechBus.so101(torque=True))
    robot.connect()
    robot._arm._open_bus = SO101Robot._open_bus.__get__(robot)
    goals = robot.fake_bus.writes(42)
    with pytest.raises(PermissionError, match="refusing a raw motor write: SO101FakeBus states FAKE"):
        fake_act(robot, [0.0] * 6)
    assert robot.fake_bus.writes(42) == goals
