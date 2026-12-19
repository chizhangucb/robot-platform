"""Lesson (B01): station code reads what an arm needs (its joints, home, scripted path, camera serials) from the
arm's class, never from the name sim6. A seven-joint arm gets a seven-joint scripted baseline, leader arm and
camera serials of its own."""

import pytest

from rplat import slots
from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS, Sim6Arm
from rplat.adapters.robot.sim7 import HOME7, JOINTS, SCRIPTED_WAYPOINTS7, Sim7Arm, with_roll
from rplat.improve.round import device_kwargs
from rplat.station.discovery import SimWiring
from rplat.station.executor import LoadRefused
from rplat.station.loop import scripted_policy


def test_sim7_is_sim6_with_a_forearm_roll():
    assert JOINTS[:3] + JOINTS[4:] == tuple(Sim6Arm.JOINTS) and JOINTS[3] == "forearm_roll"
    assert len(HOME7) == 7 and all(len(w) == 7 for w in SCRIPTED_WAYPOINTS7)
    assert [list(w[:3]) + list(w[4:]) for w in SCRIPTED_WAYPOINTS7] == [list(w) for w in SCRIPTED_WAYPOINTS]
    with pytest.raises(ValueError):
        with_roll((0.0,) * 5)


def test_the_scripted_baseline_follows_the_arms_own_path():
    for cls in (Sim6Arm, Sim7Arm):
        p = scripted_policy("follower", 50.0, robot=cls(role="follower"))
        assert tuple(p.action_spec().names) == tuple(f"follower/{j}" for j in cls.JOINTS)

    class Pathless:
        JOINTS = JOINTS

    with pytest.raises(LoadRefused, match="scripted path"):
        scripted_policy("follower", 50.0, robot=Pathless())


def test_a_leader_arm_follows_the_station_arms_path_with_its_joints():
    kw = device_kwargs("sim_leader", SimWiring(station="sim7", robot="sim7"))
    assert kw["joints"] == JOINTS and kw["waypoints"] == SCRIPTED_WAYPOINTS7
    leader = slots.create("teleop", "sim_leader", **kw)
    assert tuple(leader.action_spec().names) == tuple(f"follower/{j}" for j in JOINTS)
    assert device_kwargs("sim_leader", "sim6")["joints"] == tuple(Sim6Arm.JOINTS)
    assert device_kwargs("sim_leader", "elsewhere") is None and device_kwargs("other", SimWiring()) is None


@pytest.mark.parametrize(
    "bad", [dict(joints=()), dict(joints=("a", "a")), dict(joints=("a", "b"), waypoints=[(0.0, 0.0, 0.0)])]
)
def test_a_leader_arm_with_joints_that_do_not_check_is_refused(bad):
    with pytest.raises(ValueError):
        slots.create("teleop", "sim_leader", **bad)


def test_camera_serials_name_the_arm_model():
    arm = Sim7Arm(role="follower")
    sens = slots.create("sensors", "sim", robot=arm)
    serials = {m.serial for m in sens.modalities() if m.kind == "image"}
    assert serials and all(s.startswith("sim7-cam-") for s in serials)
    assert arm.devices()[0]["adapter"] == "sim7" and arm.equipment().arms[0].serial == "sim7-follower"


def test_a_run_that_cannot_honour_the_policy_runtime_config_refuses_it(tmp_path):
    """A takeover session runs its scripted policy in this process: given a station config that puts the policy
    behind a server, it refuses rather than run the policy somewhere the config did not say."""
    from rplat.platform import Platform
    from rplat.rescue.takeover import ScriptedOperator, TakeoverSettings, run_takeover_session
    from rplat.station import snapshot as snap

    wiring = SimWiring(policy={"adapter": "http", "serve": "fake_remote", "timeout_s": 1.0})
    with pytest.raises(ValueError, match="policy runtime"):
        run_takeover_session(
            Platform.ephemeral(tmp_path / "home"),
            wiring,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            operator=ScriptedOperator(0.5, 0.5),
            settings=TakeoverSettings(leader_drive=False),
            allow_fakes=True,
            sim_time=True,
            threaded=False,
        )


@pytest.mark.parametrize("cls", [Sim6Arm, Sim7Arm])
def test_the_recorded_asset_pins_are_the_ones_the_model_was_checked_against(cls, monkeypatch):
    """pins.json changed after the arm loaded its MJCF: the arm still records the pins it checked the MJCF with."""
    real = cls.asset_pins.__func__
    calls = {"n": 0}

    def pins(c):
        calls["n"] += 1
        got = real(c)
        return got if calls["n"] == 1 else {k: "ab" * 32 for k in got}

    monkeypatch.setattr(cls, "asset_pins", classmethod(pins))
    arm = cls(role="follower")
    recorded = arm.devices()[0]["asset_pins"]
    monkeypatch.undo()
    assert recorded == cls.asset_pins()
