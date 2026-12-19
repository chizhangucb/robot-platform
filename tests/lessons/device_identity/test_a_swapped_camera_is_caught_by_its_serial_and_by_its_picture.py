"""Lesson: an OS index moves when a cable is replugged, so two cameras can trade places and every frame still looks
like a camera. Bind by unique id and check the picture against a reference."""

from _helpers.station_world import SWAP

from rplat.station.discovery import SimWiring


def test_swapped_cameras_are_blocked_twice_over_naming_both_roles(world):
    r = world.check(SimWiring(cameras=SWAP))
    assert not r.passed
    by_check = {}
    for f in r.findings:
        by_check.setdefault(f.check, set()).update(f.roles)
    assert by_check["identity"] == {"cam_front", "cam_overhead"}
    assert by_check["reference_image"] == {"cam_front", "cam_overhead"}
    assert "cam_wrist" not in str(by_check)


def test_the_wrist_camera_alone_is_never_blamed_for_a_swap_of_the_other_two(world):
    r = world.check(SimWiring(cameras=SWAP))
    assert all("cam_wrist" not in f.roles and "follower" not in f.roles for f in r.findings)


def test_a_check_without_references_still_catches_the_swap_by_serial(world):
    from rplat.schema import DeviceBinding, StationSnapshot

    bare = tuple(
        DeviceBinding(**{**d.model_dump(), "reference_image": None}) if d.kind == "camera" else d
        for d in world.enrolled.devices
    )
    s = StationSnapshot(
        workspace_id=world.ws,
        station_id=world.station.id,
        version=7,
        devices=bare,
        calibrations=world.enrolled.calibrations,
    )
    r = world.check(SimWiring(cameras=SWAP), expected=s)
    assert any(f.check == "identity" and f.roles == ("cam_front", "cam_overhead") for f in r.findings)
