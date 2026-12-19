"""The hashed snapshot, the camera bundle, and what depends on a snapshot."""

import pytest
from _helpers.station_world import SWAP

from rplat.schema import Session, StationSnapshot, Twin
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring


def test_enrolling_twice_changes_nothing(world):
    with world.live(nominal=True) as live:
        again = snap.enroll(
            world.platform.meta,
            world.platform.blob,
            world.station,
            live.found(),
            live.sensors,
            world.files,
            world.device,
            30.0,
        ).snapshot
    assert again.id == world.enrolled.id and again.version == 1
    assert len(world.platform.meta.find(StationSnapshot)) == 1
    assert snap.latest_bundle(world.platform.blob, world.station.id).version == 1


def test_the_digest_is_the_content_hash_and_stable(world):
    s = world.enrolled
    assert s.digest == s.content_digest() and len(s.digest) == 64
    with world.live() as live:
        again = snap.live_snapshot(
            world.platform.meta, world.platform.blob, world.station, live.found(), world.device, 30.0, 1
        )
    assert again.digest == s.digest  # a new record with the same content has the same hash


def test_a_swap_changes_the_hash_and_the_diff_names_the_roles(world):
    with world.live(SimWiring(cameras=SWAP)) as live:
        changed = snap.live_snapshot(
            world.platform.meta, world.platform.blob, world.station, live.found(), world.device, 30.0, 2
        )
    assert changed.digest != world.enrolled.digest
    assert snap.diff_snapshots(world.enrolled, changed) == ["cam_front: serial changed", "cam_overhead: serial changed"]


def test_the_bundle_is_one_versioned_object_that_moves_on_any_camera_change(world):
    b1 = snap.latest_bundle(world.platform.blob, world.station.id)
    assert b1.version == 1 and {c.role for c in b1.cameras} == {"cam_overhead", "cam_front", "cam_wrist"}
    assert b1.digest == b1.content_digest()
    with world.live(nominal=True) as live:
        refs = {f.role: (f, live.sensors.reference_image(f.role)) for f in live.found() if f.kind == "camera"}
        f, png = refs["cam_front"]
        refs["cam_front"] = (f, png + b"x")  # a new reference image
        b2 = snap.new_bundle(world.platform.blob, world.station.id, refs)
    assert b2.version == 2 and b2.digest != b1.digest
    assert snap.latest_bundle(world.platform.blob, world.station.id).version == 2
    assert world.platform.blob.exists(b1.camera("cam_front").reference_key)  # v1 stays


def test_a_new_bundle_makes_a_new_snapshot_version_and_updates_current(world):
    with world.live(nominal=True) as live:
        found = live.found()
        refs = {f.role: (f, live.sensors.reference_image(f.role) + b"x") for f in found if f.kind == "camera"}
        snap.new_bundle(world.platform.blob, world.station.id, refs)
        s2 = snap.live_snapshot(world.platform.meta, world.platform.blob, world.station, found, world.device, 30.0, 2)
    saved = snap.save_snapshot(world.platform.meta, world.station, s2)
    assert saved.version == 2 and saved.digest != world.enrolled.digest
    assert world.current().id == saved.id


def test_a_changed_snapshot_lists_its_dependents_empty_for_now(world):
    assert snap.dependents(world.platform.meta, world.enrolled.id) == []


def test_dependents_find_sessions_and_twins_and_take_extra_finders(world):
    meta = world.platform.meta
    t = meta.put(
        Twin(workspace_id=world.ws, station_id=world.station.id, snapshot_id=world.enrolled.id, fidelity_level="L1")
    )
    got = snap.dependents(meta, world.enrolled.id, extra_finders=[lambda sid: ["ds_0000000000000001"] if sid else []])
    assert t.id in got and "ds_0000000000000001" in got
    assert snap.dependents(meta, "snap_zzzzzzzzzzzzzzzz") == []


def test_the_snapshot_cannot_be_changed_after_it_is_made(world):
    with pytest.raises(Exception):
        world.enrolled.version = 5
    assert Session  # imported so a rename of the dependents' kinds shows here
