"""Devices are bound by unique id; a fake robot is refused unless fakes are allowed."""

import pytest
from _helpers.station_world import SWAP

from rplat.config import ConfigError
from rplat.station.discovery import Found, SimStation, SimWiring, check_identity, load_wiring, require_allowed


def test_sim_station_discovers_an_arm_and_three_cameras_by_serial(world):
    with world.live() as live:
        found = {f.role: f for f in live.found()}
    assert set(found) == {"follower", "cam_overhead", "cam_front", "cam_wrist"}
    assert found["cam_front"].serial == "sim6-cam-front" and found["follower"].serial == "sim6-follower"
    assert found["follower"].joint_names and found["follower"].command_space == "joint_position"


def test_enrolled_bindings_hold_serials_references_and_the_bundle(world):
    by_role = {d.role: d for d in world.enrolled.devices}
    assert by_role["cam_wrist"].serial == "sim6-cam-wrist"
    assert by_role["cam_wrist"].reference_image.endswith("/cam_wrist.png")
    assert world.platform.blob.exists(by_role["cam_wrist"].reference_image)
    assert by_role["cam_wrist"].params["bundle_version"] == 1
    assert by_role["follower"].reference_image is None


def test_a_robot_that_is_a_fake_is_refused_without_allow_fakes(tmp_path):
    with pytest.raises(ConfigError, match="fake"):
        SimStation(SimWiring(), allow_fakes=False)
    for not_true in (None, 0, "1", "yes"):
        with pytest.raises(ConfigError, match="fake"):
            require_allowed("robot", "sim6", not_true)  # a real bool True only, as in Config
    assert require_allowed("robot", "sim6", True).__name__ == "Sim6Arm"
    with pytest.raises(ConfigError, match="no adapter"):
        require_allowed("robot", "nope", True)


def test_two_swapped_cameras_are_one_finding_naming_both(world):
    with world.live(SimWiring(cameras=SWAP)) as live:
        findings = check_identity(world.enrolled.devices, live.found())
    assert len(findings) == 1
    assert findings[0].roles == ("cam_front", "cam_overhead")
    assert "swapped" in findings[0].detail


def test_a_missing_camera_is_named(world):
    with world.live() as live:
        found = tuple(f for f in live.found() if f.role != "cam_wrist")
    (f,) = check_identity(world.enrolled.devices, found)
    assert f.roles == ("cam_wrist",) and "missing" in f.detail


def test_a_replaced_device_with_a_new_serial_is_named(world):
    with world.live() as live:
        found = tuple(
            Found(**{**f.__dict__, "serial": "other-1"}) if f.role == "cam_front" else f for f in live.found()
        )
    (f,) = check_identity(world.enrolled.devices, found)
    assert f.roles == ("cam_front",) and "other-1" in f.detail


def test_three_cameras_rotated_are_each_named():
    from rplat.schema import DeviceBinding

    exp = [DeviceBinding(role=f"cam_{c}", kind="camera", adapter="sim", serial=f"s-{c}") for c in "abc"]
    rotated = [Found(f"cam_{c}", "camera", f"s-{n}", "sim") for c, n in zip("abc", "bca")]
    findings = check_identity(exp, rotated)
    assert {r for f in findings for r in f.roles} == {"cam_a", "cam_b", "cam_c"}


@pytest.mark.parametrize(
    "bad",
    [
        "cameras: {overhead: front}",
        "cameras: {overhead: x, front: front, wrist: wrist}",
        "size: [0, 4]",
        "control_hz: 0",
        "nope: 1",
        "- a list",
        "size: [true, 4]",
    ],
)
def test_bad_station_configs_are_refused(tmp_path, bad):
    p = tmp_path / "s.yaml"
    p.write_text(bad)
    with pytest.raises(ConfigError):
        load_wiring(p)


def test_station_config_reads_a_swap(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("cameras: {overhead: front, front: overhead, wrist: wrist}\nrenderer: flat\n")
    assert load_wiring(p).cameras == SWAP
    assert load_wiring(None) == SimWiring()
