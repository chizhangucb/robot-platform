"""A device is a fake only when its class says ``FAKE`` and it runs on its fake backend right now (B13 round 1).

Before: ``is_fake`` read only the class's own ``FAKE``, so a one-line ``class Liar(SO101Robot): FAKE = True``, the
class attribute set on the real adapter, a fake camera or pad built on a real backend, or a fake whose bus, opener or
class was swapped after it was built all read as fakes. ``grant_sim_slack`` then gave the rig joint limit slack and
System 0 asked no start token. Now each one ends with a named refusal, or with slack 0 and a start token required."""
import types

import pytest
from b13_kit import BenchSO101

from rplat import slots
from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION, FakeFeetechBus
from rplat.adapters.robot.so101 import SO101FakeBus, SO101Robot
from rplat.adapters.sensors.uvc import FakeUVCBackend, FakeUVCCameras, UVCCameras, V4L2Backend
from rplat.adapters.teleop.gamepad import FakeGamepad, GamepadTeleop, PadState, ScriptedPad
from rplat.adapters.teleop.so101_leader import SO101Leader, SO101LeaderFakeBus
from rplat.safety import GateRefused, SafetyError, SafetyLimits, SafetyPartMissing, System0
from rplat.safety.system0 import grant_sim_slack
from rplat.slots import FakeDeviceRefused, is_fake
from rplat.station.limits import limits_from_profile, safety_profile

HARDWARE = [SO101Robot, SO101Leader, GamepadTeleop, UVCCameras]


def sim_s0(**kw):
    robot = slots.create("robot", "sim6", role="follower")
    robot.connect()
    eq = robot.equipment()
    return System0(robot, limits_from_profile(safety_profile(eq, {"safe_pose": robot.home_pose}), eq), **kw)


def lim(robot):
    return SafetyLimits.from_equipment(robot.equipment(), watchdog_s=1.0, max_step=0.05)


def refused_slack(dev, word):
    s0 = sim_s0()
    with pytest.raises(SafetyError, match=word):
        grant_sim_slack(s0, [dev])
    assert s0.limit_slack == 0.0 and not s0.rig_fake


def test_the_four_fakes_on_their_own_backends_are_fakes_and_get_the_sim_slack():
    devs = [SO101FakeBus(), SO101LeaderFakeBus(), FakeGamepad(), FakeUVCCameras()]
    assert all(is_fake(d) for d in devs)
    assert grant_sim_slack(sim_s0(), devs) == 0.01


@pytest.mark.parametrize("cls", HARDWARE, ids=lambda c: c.__name__)
def test_a_one_line_fake_subclass_of_a_hardware_adapter_is_refused_by_name(cls):
    lie = type("Lie", (cls,), {"FAKE": True})
    with pytest.raises(FakeDeviceRefused, match="Lie states FAKE but runs hardware adapter code"):
        is_fake(lie)
    refused_slack(object.__new__(lie), "Lie states FAKE")


def test_a_lying_robot_cannot_build_a_system_0_that_skips_the_start_token():
    class Liar(SO101Robot):
        FAKE = True

    arm = Liar("R", FAKE_CALIBRATION)
    with pytest.raises(SafetyPartMissing, match="devices that are what they say .*Liar states FAKE"):
        System0(arm, lim(arm))


@pytest.mark.parametrize("cls", [SO101Robot, UVCCameras], ids=lambda c: c.__name__)
def test_fake_set_on_the_real_class_is_refused_by_name(cls, monkeypatch):
    monkeypatch.setattr(cls, "FAKE", True, raising=False)
    refused_slack(object.__new__(cls), f"{cls.__name__} states FAKE")


@pytest.mark.parametrize("make,word", [
    (lambda: FakeUVCCameras(backend=V4L2Backend()), "uvc_fake runs only on a FakeUVCBackend"),
    (lambda: FakeUVCCameras(backend=type("Sub", (FakeUVCBackend,), {})()), "uvc_fake runs only"),
    (lambda: FakeGamepad(pad=lambda: PadState(0, {}, {})), "gamepad_fake runs only on a ScriptedPad"),
    (lambda: FakeGamepad(pad=type("Sub", (ScriptedPad,), {})()), "gamepad_fake runs only"),
])
def test_the_fake_camera_and_pad_take_nothing_but_their_fake_backend(make, word):
    with pytest.raises(TypeError, match=word):
        make()


def swap_bus(d):
    d.fake_bus = types.SimpleNamespace(reopen=lambda: "a real transport")


def swap_opener(d):
    arm = d.__dict__.get("_arm") or d.__dict__["_leader"]
    arm._open_bus = (SO101Robot if isinstance(d, SO101Robot) else SO101Leader)._open_bus.__get__(d)


SWAPS = [
    (SO101FakeBus, swap_bus, "its bus is SimpleNamespace"),
    (SO101FakeBus, swap_opener, "opens its bus with something other than the fake bus opener"),
    (SO101LeaderFakeBus, swap_bus, "its bus is SimpleNamespace"),
    (SO101LeaderFakeBus, swap_opener, "opens its bus with something other"),
    (FakeUVCCameras, lambda d: setattr(d, "_backend", V4L2Backend()), "opens cameras through something other"),
    (FakeUVCCameras, lambda d: setattr(d, "fake_backend", V4L2Backend()), "its backend is V4L2Backend"),
    (FakeGamepad, lambda d: setattr(d, "_source", lambda: None), "reads something other than its ScriptedPad"),
    (FakeGamepad, lambda d: setattr(d, "_sdl", object()), "has a real pad open"),
]


@pytest.mark.parametrize("cls,swap,word", SWAPS)
def test_a_backend_swapped_after_the_fake_was_built_is_refused_where_it_is_asked(cls, swap, word):
    d = cls()
    assert is_fake(d)
    swap(d)
    with pytest.raises(FakeDeviceRefused, match=word):
        is_fake(d)
    refused_slack(d, word)


def test_a_connected_real_arm_given_the_fake_class_is_refused():
    arm = BenchSO101(FakeFeetechBus.so101(torque=True))
    arm.connect()
    arm.__class__ = SO101FakeBus
    with pytest.raises(FakeDeviceRefused, match="opens its bus with something other"):
        is_fake(arm)


def test_a_fake_arm_connected_to_another_bus_is_refused():
    arm = SO101FakeBus()
    arm.connect()
    arm._arm.bus.t = FakeFeetechBus.so101(torque=True)  # the arm talks to a bus that is not its own fake bus
    with pytest.raises(FakeDeviceRefused, match="connected to something other than its fake bus"):
        is_fake(arm)


def test_a_robot_swapped_after_system_0_was_built_refuses_the_gate_and_needs_a_token():
    arm = SO101FakeBus()
    arm.connect()
    s0 = System0(arm, lim(arm))
    assert not s0.real and s0.gate_problems() == []
    swap_bus(arm)
    problems = s0.gate_problems()
    assert any("its bus is SimpleNamespace" in p for p in problems)
    assert any("not one now: build System 0 again" in p for p in problems)
    assert any("start token" in p for p in problems)
    with pytest.raises(GateRefused, match="its bus is SimpleNamespace"):
        s0.start()
    assert not s0.armed


def test_a_leader_swapped_after_system_0_was_built_refuses_the_gate():
    arm, leader = SO101FakeBus(), SO101LeaderFakeBus()
    arm.connect()
    leader.connect()
    s0 = System0(arm, lim(arm), teleop=leader)
    swap_opener(leader)
    with pytest.raises(GateRefused, match="SO101LeaderFakeBus states FAKE .*start token"):
        s0.start()


def test_the_sim_slack_goes_when_a_rig_device_stops_being_a_fake():
    s0 = sim_s0()
    cams = FakeUVCCameras()
    assert grant_sim_slack(s0, [cams]) == 0.01 and s0._slack_now() == 0.01
    cams._backend = V4L2Backend()
    assert s0._slack_now() == 0.0  # every baseline (start, torque on, scene reset) asks again: none now


def test_a_rig_device_that_lies_refuses_the_slack_by_name():
    class Lie(GamepadTeleop):
        FAKE = True

    refused_slack(object.__new__(Lie), "Lie states FAKE")


def test_a_scene_reset_asks_the_robot_now():
    arm = SO101FakeBus()
    arm.connect()
    s0 = System0(arm, lim(arm))
    s0.start()
    swap_bus(arm)
    with pytest.raises(SafetyError, match="no scene reset: SO101FakeBus states FAKE"):
        s0.scene_reset()
    s0.stop()


def test_every_registered_fake_of_a_hardware_adapter_has_a_live_backend_check():
    from rplat.slots.base import _FAKE_BACKENDS, _hardware_lineage

    seen = []
    for slot in slots.SLOTS:
        for name, cls in slots.adapters(slot).items():
            if cls.__dict__.get("FAKE") is True and _hardware_lineage(cls):
                seen.append(name)
                assert cls in _FAKE_BACKENDS, name
    assert {"so101_fakebus", "so101_leader_fakebus", "gamepad_fake", "uvc_fake"} <= set(seen)
