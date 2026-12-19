"""The SO-101 adapters under System 0: a real-flagged arm refuses motion with no start token, and a lost bus, a
timeout or a garbled packet stops through System 0 (latched, torque left on, nothing more sent)."""
import numpy as np
import pytest
from b13_kit import BenchLeader, BenchSO101, limits, token

from rplat import slots
from rplat.adapters.robot._fake_feetech import FakeFeetechBus
from rplat.adapters.robot._feetech import ADDR_GOAL, ADDR_TORQUE
from rplat.safety import GateRefused, NotStarted, StopLatched, System0
from rplat.schema import new_id
from rplat.slots import is_fake

REAL = ["so101", "so101_leader", "gamepad", "uvc"]
FAKES = ["so101_fakebus", "so101_leader_fakebus", "gamepad_fake", "uvc_fake"]


def cls(name):
    for slot in ("robot", "teleop", "sensors"):
        found = slots.adapters(slot)
        if name in found:
            return found[name]
    raise KeyError(name)


@pytest.mark.parametrize("name", REAL)
def test_real_adapters_say_they_are_not_fakes_and_skip_naming_the_hardware(name):
    c = cls(name)
    assert not is_fake(c) and "FAKE" not in c.__dict__
    ok, why = c.available()
    assert not ok and why.startswith("needs hardware ")


@pytest.mark.parametrize("name", FAKES)
def test_fake_bus_adapters_say_they_are_fakes(name):
    assert is_fake(cls(name)) and cls(name).available() == (True, "")


def rig(**kw):
    bus = FakeFeetechBus.so101(torque=False)
    arm = BenchSO101(bus)
    arm.connect()
    sta, ws = new_id("sta"), new_id("ws")
    s0 = System0(arm, limits(arm), station_id=sta, workspace_id=ws, **kw)
    return bus, arm, s0, sta, ws


def test_the_real_flagged_robot_refuses_motion_with_no_start_token(bound_ledger):
    bus, arm, s0, sta, ws = rig()
    assert s0.real
    with pytest.raises(GateRefused, match="start token from a person at the station"):
        s0.start()
    with pytest.raises(NotStarted):
        s0.command(np.zeros(6))
    assert bus.writes(ADDR_TORQUE) == 0 and bus.writes(ADDR_GOAL) == 0  # nothing reached the servos
    assert not s0.armed and arm.torque == "off"


def test_with_a_start_token_it_moves_and_every_torque_write_is_logged(bound_ledger):
    bus, arm, s0, sta, ws = rig()
    s0.start(token(sta, ws))
    assert arm.torque == "on"
    q = s0.command(np.asarray([0.04, 0, 0, 0, 0, 0.03])).applied
    assert np.allclose(arm.observe().joints, q, atol=2 * np.pi / 4096)
    s0.stop()
    types = [e["type"] for e in arm.events]
    assert types.count("torque_write") == 6 and types.count("register_write") == 6  # goals, then torque on
    assert bus.writes(ADDR_GOAL) == 6 + 1


@pytest.mark.parametrize("fault,name", [("lose", "BusLost"), ("mute", "BusTimeout"), ("garble", "GarbledPacket")])
def test_a_bus_fault_mid_command_stops_through_system_0(bound_ledger, fault, name):
    bus, arm, s0, sta, ws = rig()
    s0.start(token(sta, ws))
    s0.command(np.asarray([0.02, 0, 0, 0, 0, 0.02]))
    torque_writes = bus.writes(ADDR_TORQUE)
    getattr(bus, fault)()
    with pytest.raises(Exception, match=name):
        s0.command(np.asarray([0.04, 0, 0, 0, 0, 0.02]))
    assert s0.latched and name in s0.latch.reason and s0.holds and s0.holds[-1]["torque"] == "on"
    sent = len(bus.log)
    with pytest.raises(StopLatched):
        s0.command(np.asarray([0.04, 0, 0, 0, 0, 0.02]))
    assert len(bus.log) == sent  # nothing more went out
    assert bus.writes(ADDR_TORQUE) == torque_writes  # torque was never touched by the stop


def test_a_bus_fault_while_reading_the_pose_refuses_the_start(bound_ledger):
    bus, arm, s0, sta, ws = rig()
    bus.mute()
    tok = token(sta, ws)
    with pytest.raises(GateRefused, match="cannot read the arm: BusTimeout"):
        s0.start(tok)
    assert bus.writes(ADDR_TORQUE) == 0


def test_a_real_flagged_leader_also_needs_a_start_token(bound_ledger):
    from rplat.adapters.robot.so101 import SO101FakeBus

    arm = SO101FakeBus()  # a fake follower
    arm.connect()
    leader = BenchLeader(FakeFeetechBus.so101(usb_serial="LEADER-1"))
    leader.connect()
    sta, ws = new_id("sta"), new_id("ws")
    s0 = System0(arm, limits(arm), station_id=sta, workspace_id=ws, teleop=leader)
    assert s0.real  # one real device makes the whole rig real
    with pytest.raises(GateRefused, match="start token"):
        s0.start()
    assert leader.fake_bus.writes(ADDR_TORQUE) == 0


@pytest.mark.parametrize("fault,name", [("lose", "BusLost"), ("mute", "BusTimeout"), ("garble", "GarbledPacket")])
def test_a_leader_bus_fault_during_auto_sync_stops_the_station_through_system_0(bound_ledger, fault, name):
    bus, arm, _, sta, ws = rig()
    leader_bus = FakeFeetechBus.so101(usb_serial="LEADER-1")
    leader = BenchLeader(leader_bus)
    leader.connect()
    s0 = System0(arm, limits(arm), station_id=sta, workspace_id=ws, teleop=leader)
    s0.start(token(sta, ws))
    s0.leader_torque(True)
    s0.sync_leader((0.02, 0, 0, 0, 0, 0.06))
    getattr(leader_bus, fault)()
    with pytest.raises(Exception, match=name):
        s0.sync_leader((0.04, 0, 0, 0, 0, 0.06))
    assert s0.latched and name in s0.latch.reason
    sent = len(bus.log)
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    assert len(bus.log) == sent and arm.torque == "on"  # the follower holds, torque on

