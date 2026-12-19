"""Calibration: device against file, mismatch blocks, one-step restore fixes."""
import pytest

from rplat.station import calibration as cal
from rplat.station import health


def test_values_digest_ignores_key_order_and_sees_changes():
    assert cal.values_digest({"a": 1, "b": [1, 2]}) == cal.values_digest({"b": [1, 2], "a": 1})
    assert cal.values_digest({"a": 1}) != cal.values_digest({"a": 2})
    c = cal.make_calibration("follower", {"a": 1.5})
    assert c.digest == cal.values_digest({"a": 1.5}) and c.role == "follower"


def test_enrollment_copies_the_device_calibration_to_the_file(world):
    assert world.files.read("follower") == cal.SIM6_NOMINAL
    assert cal.compare("follower", world.device, world.files).ok
    assert world.enrolled.calibrations[0].digest == cal.values_digest(cal.SIM6_NOMINAL)


def test_a_drifted_device_blocks_and_names_the_keys(world):
    world.device.write_calibration("follower", {**cal.SIM6_NOMINAL, "gripper_scale": 0.9})
    r = world.check()
    assert [(f.check, f.roles) for f in r.findings] == [("calibration", ("follower",))]
    assert "gripper_scale" in r.findings[0].detail and "restore" in r.findings[0].detail


def test_restore_fixes_it_in_one_step(world):
    world.device.write_calibration("follower", {"joint_offsets": [0.1] * 6, "gripper_scale": 1.0})
    assert not world.check().passed
    after = cal.restore("follower", world.device, world.files, "sim6-follower")
    assert after.ok and world.check().passed


def test_a_missing_file_blocks_and_restore_with_no_file_writes_nothing(world, tmp_path):
    empty = cal.CalibrationFile(tmp_path / "none", world.station.id, world.ws)
    diff = cal.compare("follower", world.device, empty)
    assert not diff.ok and diff.missing_file and "no calibration file" in diff.describe()
    world.device.write_calibration("follower", {"x": 1})
    with pytest.raises(FileNotFoundError):
        cal.restore("follower", world.device, empty, "sim6-follower")
    assert world.device.read_calibration("follower") == {"x": 1}


def test_a_restore_that_does_not_take_is_an_error_not_a_success(world):
    class Stubborn(cal.SimCalibrationDevice):
        def write_calibration(self, role, values):
            pass

    dev = Stubborn(None, nominal={"a": 1})
    with pytest.raises(RuntimeError, match="still differs"):
        cal.restore("follower", dev, world.files, "sim6-follower")


def test_role_names_cannot_escape_the_folder(world):
    for bad in ("../x", "a/b", ".hidden", ""):
        with pytest.raises(ValueError):
            world.files.read(bad)


def test_the_changed_calibration_changes_the_snapshot_hash(world):
    from rplat.station import snapshot as snap

    with world.live() as live:
        before = snap.live_snapshot(world.platform.meta, world.platform.blob, world.station, live.found(), world.device,
                                    30.0, 1).digest
        world.device.write_calibration("follower", {"joint_offsets": [0.1] * 6, "gripper_scale": 1.0})
        after = snap.live_snapshot(world.platform.meta, world.platform.blob, world.station, live.found(), world.device,
                                   30.0, 1).digest
    assert before == world.enrolled.digest and after != before
    assert health.check_calibrations(["follower"], world.device, world.files)
