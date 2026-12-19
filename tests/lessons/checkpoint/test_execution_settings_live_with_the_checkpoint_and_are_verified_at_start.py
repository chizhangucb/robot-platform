"""Lesson: execution settings (control rate, chunk size and cadence, action space, joint order) live with the
checkpoint and are verified at start (A10). A station that would run it any other way refuses it by name, before
the arm moves."""

import pytest
from a10_kit import RATE, WS, loop_rig

from rplat.improve import latency as lat
from rplat.improve.checkpoint import open_checkpoint
from rplat.schema import Checkpoint
from rplat.station.executor import LoadRefused


def ready(t):
    op = open_checkpoint(t.platform.meta, t.platform.blob, t.outcome.checkpoint.id)
    lat.record(
        t.platform.meta,
        op.checkpoint.id,
        lat.benchmark(op.policy, artifact_sha256=t.outcome.artifact_sha256, calls=lat.MIN_CALLS, warmup=5),
    )
    return op.policy, t.platform.meta.get(Checkpoint, op.checkpoint.id)


def test_the_settings_are_recorded_with_the_checkpoint(trained):
    _, ck = ready(trained)
    ex = ck.model_dump(mode="json")["execution"]
    assert ex["extra"]["rate_hz"] == RATE and ex["horizon"] == 10 and ex["steps_per_call"] == 5
    assert ex["extra"]["command_space"] == "joint_position"
    assert ex["extra"]["joint_order"] == [f"follower/{j}" for j in ex["extra"]["joints"]]
    assert ex["action_spec"]["parts"][0]["space"] == "joint_position"


@pytest.mark.parametrize("change, why", [({"rate": 50.0}, "control rate"), ({"steps_per_call": 2}, "chunk execution")])
def test_a_station_running_it_another_way_is_refused_before_it_moves(trained, tmp_path, change, why):
    policy, ck = ready(trained)
    with pytest.raises(LoadRefused, match=why):
        loop_rig(tmp_path, policy, ck, **change)


def test_an_arm_with_its_joints_in_another_order_is_refused(trained):
    from rplat import slots
    from rplat.improve.checkpoint import CheckpointRefused, open_for_station
    from rplat.slots import ArmProfile, EquipmentProfile
    from rplat.station import snapshot as snap

    ready(trained)
    s = snap.current_snapshot(trained.platform.meta, snap.ensure_station(trained.platform.meta, "sim6", WS))
    arm = slots.create("robot", "sim6", role="follower", control_hz=RATE).equipment().arms[0]
    swapped = EquipmentProfile(
        arms=(
            ArmProfile(
                role=arm.role,
                joints=arm.joints[::-1],
                command_spaces=arm.command_spaces,
                rate_hz=arm.rate_hz,
                serial=arm.serial,
            ),
        )
    )
    with pytest.raises(CheckpointRefused, match="joint order") as e:
        open_for_station(
            trained.platform.meta,
            trained.platform.blob,
            trained.outcome.checkpoint.id,
            equipment=swapped,
            snapshot=s,
            workspace_id=WS,
        )
    assert "joints:" in str(e.value)
