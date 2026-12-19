"""CHI-1410 (ADR 0023): leader drive cannot be bound to a leader whose readings cannot say a person let go.

A teleop device states ``engaged_signal`` when its ``engaged`` can be False. The SO-101 leader states it only with a
pedal, and the fake-bus leader follows the same rule. ``Takeover.bind`` refuses leader drive on a device that does not
state it; teleop without takeover, and takeover with leader drive off, still run on a pedal-free leader."""

import numpy as np
import pytest
from b13_kit import HOLD, EveryStation, run_takeover

from rplat import slots
from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION
from rplat.adapters.teleop._path import JOINTS
from rplat.adapters.teleop.so101_leader import SO101Leader, SO101LeaderFakeBus
from rplat.slots import PolicyInput
from rplat.station.collect import TeleopDriver
from rplat.station.executor import LoadRefused


@pytest.fixture
def spent(clean_stations):
    """Spent start tokens in one in-memory store every station names (the real-flagged arms need a token)."""
    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.safety import SPENT

    mp = pytest.MonkeyPatch()
    store = FakeMetaStore().spent_tokens()
    SPENT.bind(store)
    mp.setattr(SPENT, "_stations", EveryStation(store.key))
    yield
    mp.undo()


# ---------------------------------------------------------------- box 1: the device states it


@pytest.mark.parametrize(
    "make",
    [
        lambda **kw: SO101Leader("LEADER-0001", FAKE_CALIBRATION, **kw),
        lambda **kw: SO101LeaderFakeBus(**kw),
    ],
    ids=["so101_leader", "so101_leader_fakebus"],
)
def test_an_so101_leader_states_an_engaged_signal_only_with_a_pedal(make):
    bare = make()
    assert not bare.has("engaged_signal") and bare.has("leader_sync")
    pedalled = make(pedal=lambda: True)
    assert pedalled.has("engaged_signal") and pedalled.has("leader_sync")
    assert type(bare).manifest().has("engaged_signal")  # the adapter can state it; each leader answers for itself

    pedalled.pedal = lambda: False  # a pedal can be swapped for another
    assert pedalled.has("engaged_signal")
    with pytest.raises(ValueError, match="pedal must be a callable"):
        pedalled.pedal = None  # never taken away: a leader bound with an engaged signal keeps it
    assert pedalled.has("engaged_signal")
    with pytest.raises(ValueError, match="pedal must be a callable"):
        make(pedal=True)
    bare.pedal = lambda: True  # fitted later: now it has one
    assert bare.has("engaged_signal")


def test_engaged_signal_is_a_flag_only_teleop_capability_stated_by_devices_whose_engaged_can_be_false():
    from rplat.slots import Teleop

    assert "engaged_signal" in Teleop.KNOWN_CAPABILITIES and Teleop.FLAG_ONLY_CAPABILITIES == {"engaged_signal"}
    states = {name for name, cls in slots.adapters("teleop").items() if "engaged_signal" in cls.CAPABILITIES}
    assert states == {"keyboard", "gamepad", "gamepad_fake", "sim_leader", "so101_leader", "so101_leader_fakebus"}

    sim = slots.create("teleop", "sim_leader")
    sim.connect()
    assert sim.has("engaged_signal") and sim.read().engaged is True
    sim.engaged = False  # the simulated person lets go
    assert sim.read().engaged is False


# ---------------------------------------------------------------- box 2: bind refuses


def test_takeover_refuses_leader_drive_on_a_leader_with_no_engaged_signal(tmp_path, spent):
    with pytest.raises(LoadRefused) as e:
        run_takeover(tmp_path, pedal=None)
    msg = str(e.value)
    assert "no engaged signal" in msg and "Fit a pedal" in msg and "turn leader drive off" in msg


def test_takeover_binds_leader_drive_on_a_leader_with_a_pedal(tmp_path, spent):
    run = run_takeover(tmp_path, operator=(1.0, 1.0), episode_s=6.0)
    assert run["leader"].has("engaged_signal")
    assert run["result"].end_reason == "finished" and not run["s0"].latched
    assert "correcting" in [e["to"] for e in run["machine"].log]


# ---------------------------------------------------------------- box 3: pedal-free still works without leader drive


def test_takeover_with_leader_drive_off_runs_on_a_pedal_free_leader(tmp_path, spent):
    run = run_takeover(tmp_path, pedal=None, leader_drive=False, hand=HOLD, operator=(1.0, 1.0), episode_s=7.0)
    assert not run["leader"].has("engaged_signal")
    assert run["result"].end_reason == "finished" and not run["s0"].latched
    s = [e["to"] for e in run["machine"].log]
    assert s[:3] == ["sync", "cued", "blend_in"] and "correcting" in s and "handback" in s and s[-1] == "autonomous"
    assert run["leader"].torque == "off"  # leader drive off: nothing ever powered the leader


def test_teleop_without_takeover_runs_on_a_pedal_free_leader():
    leader = SO101LeaderFakeBus()
    assert not leader.has("engaged_signal")
    leader.connect()
    try:
        pose = np.asarray(leader.read().values)
        t = [1_000_000_000]
        driver = TeleopDriver(
            leader,
            arm="follower",
            joints=JOINTS,
            horizon=5,
            dt=0.02,
            clock_ns=lambda: t[0],
            max_step={j: 0.05 for j in JOINTS},
            max_speed={j: 2.0 for j in JOINTS},
            steps_per_call=5,
        )
        for _ in range(3):
            t[0] += 100_000_000
            chunk = driver.infer(PolicyInput(observations={"follower/joint_states": pose}, time_ns=t[0]))
        assert driver.reads_engaged == 3  # every reading engaged: the follower follows the leader
        assert np.allclose(np.asarray(chunk.data[: len(JOINTS)]), pose, atol=0.01)
    finally:
        leader.disconnect()
