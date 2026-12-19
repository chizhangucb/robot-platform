"""Lesson: a device keeps its own calibration; after a power cycle or a board swap it can differ from the approved
file and every run quietly records the wrong joint angles. Compare at entry, block, and restore in one step."""

from rplat.station import calibration as cal


def test_drift_blocks_naming_the_arm_and_restore_clears_it(world):
    assert world.check().passed
    world.device.write_calibration("follower", {"joint_offsets": [0.0, 0.0, 0.05, 0.0, 0.0, 0.0], "gripper_scale": 1.0})
    blocked = world.check()
    assert [f.check for f in blocked.findings] == ["calibration"] and blocked.findings[0].roles == ("follower",)
    cal.restore("follower", world.device, world.files, "sim6-follower")
    assert world.check().passed


def test_a_skip_for_calibration_is_waived_not_hidden(world):
    from rplat.station.health import Skip

    world.device.write_calibration("follower", {"gripper_scale": 2.0})
    r = world.check(skips=[Skip("calibration", "bench test", "mem_00000000000000aa", role="follower")])
    assert r.passed and [f.check for f, _ in r.waived] == ["calibration"]
