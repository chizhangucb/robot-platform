"""Reference image check, stream health, skipped checks as recorded exceptions."""
import numpy as np
import pytest
from _helpers.station_world import SWAP

from rplat.schema import CheckException
from rplat.station import health
from rplat.station.discovery import SimWiring

MEMBER = "mem_00000000000000aa"


def test_a_nominal_station_passes_all_four_checks(world):
    r = world.check()
    assert r.passed and r.ran == health.CHECKS and not r.findings
    assert "PASS" in r.text()


def test_swapped_cameras_block_by_identity_and_by_reference(world):
    r = world.check(SimWiring(cameras=SWAP))
    assert not r.passed
    checks = {(f.check, f.roles) for f in r.findings}
    assert ("identity", ("cam_front", "cam_overhead")) in checks
    assert ("reference_image", ("cam_front",)) in checks and ("reference_image", ("cam_overhead",)) in checks
    assert "BLOCKED" in r.text() and "cam_front" in r.text() and "cam_overhead" in r.text()


def test_a_camera_with_no_reference_blocks(world):
    from rplat.schema import DeviceBinding, StationSnapshot

    bare = tuple(DeviceBinding(**{**d.model_dump(), "reference_image": None}) if d.role == "cam_wrist" else d
                 for d in world.enrolled.devices)
    snap = StationSnapshot(workspace_id=world.ws, station_id=world.station.id, version=9, devices=bare,
                           calibrations=world.enrolled.calibrations)
    r = world.check(expected=snap)
    assert [(f.check, f.roles) for f in r.findings] == [("reference_image", ("cam_wrist",))]
    assert "no reference image" in r.findings[0].detail


def test_a_reference_missing_from_storage_blocks(world):
    key = next(d.reference_image for d in world.enrolled.devices if d.role == "cam_front")
    world.platform.blob.delete(key)
    r = world.check()
    assert [(f.check, f.roles) for f in r.findings] == [("reference_image", ("cam_front",))]
    assert "missing from storage" in r.findings[0].detail


def test_a_moved_ball_does_not_fail_the_reference_but_another_cell_does(world):
    from rplat.station.health import image_difference

    png = world.platform.blob.get(next(d.reference_image for d in world.enrolled.devices if d.role == "cam_overhead"))
    with world.live() as live:
        frame = live.sensors.read()["cam_overhead"].data
    assert image_difference(frame, png) == 0.0
    nudged = frame.copy()
    nudged[40:46, 40:46] = 255  # a small change
    assert 0 < image_difference(nudged, png) < health.REFERENCE_MAX_DIFF
    assert image_difference(frame[:10], png) is None  # a different size


class Frozen:
    """Sensors wrapper that breaks one stream in a chosen way."""

    def __init__(self, inner, mode):
        self.inner, self.mode = inner, mode

    def modalities(self):
        return self.inner.modalities()

    def read(self):
        got = self.inner.read()
        key = "cam_front"
        s = got[key]
        if self.mode == "missing":
            del got[key]
        elif self.mode == "nan":
            got["follower/joint_states"] = type(s)("follower/joint_states", s.capture_time_ns, s.receive_time_ns,
                                                    np.full(6, np.nan))
        elif self.mode == "shape":
            got[key] = type(s)(key, s.capture_time_ns, s.receive_time_ns, s.data[:5])
        elif self.mode == "stale":
            got[key] = type(s)(key, s.capture_time_ns - 5_000_000_000, s.receive_time_ns, s.data)
        elif self.mode == "backwards":
            self.n = getattr(self, "n", 0) + 1
            got[key] = type(s)(key, s.capture_time_ns - self.n * 50_000_000, s.receive_time_ns, s.data)
        return got


@pytest.mark.parametrize("mode,words", [("missing", "no sample"), ("nan", "NaN"), ("shape", "shape"),
                                         ("stale", "stale"), ("backwards", "do not advance")])
def test_a_broken_stream_blocks_and_names_its_role(world, mode, words):
    with world.live() as live:
        findings, _ = health.check_streams(Frozen(live.sensors, mode))
    assert len(findings) == 1 and findings[0].check == "stream_health"
    assert words in findings[0].detail
    assert findings[0].roles == (("follower",) if mode == "nan" else ("cam_front",))


def test_a_driver_that_raises_is_a_block_not_a_crash(world):
    class Dead:
        def modalities(self):
            return ()

        def read(self):
            raise OSError("usb gone")

    findings, _ = health.check_streams(Dead())
    assert findings[0].check == "stream_health" and "usb gone" in findings[0].detail


def test_no_enrollment_is_one_named_block(world):
    r = world.check(expected=None)
    assert [f.check for f in r.findings] == ["enrollment"]


def test_a_skip_waives_the_finding_and_is_recorded_as_an_exception(world):
    wiring = SimWiring(cameras=SWAP)
    skips = [health.Skip("identity", "cables are being re-run", MEMBER),
             health.Skip("reference_image", "same", MEMBER, role="cam_front")]
    r = world.check(wiring, skips=skips)
    assert [(f.check, f.roles) for f in r.findings] == [("reference_image", ("cam_overhead",))]  # not waived
    assert len(r.waived) == 2
    ids = health.record_skips(world.platform.meta, r, world.ws, world.station.id)
    stored = [world.platform.meta.get(CheckException, i) for i in ids]
    assert {e.check for e in stored} == {"identity", "reference_image:cam_front"}
    assert all(e.station_id == world.station.id and e.excludes_from_clean_comparisons for e in stored)
    assert "skipped identity" in r.text() and "waived" in r.text()


def test_skipping_everything_passes_but_the_report_says_it_was_skipped(world):
    skips = [health.Skip(c, "bench day", MEMBER) for c in health.CHECKS]
    r = world.check(SimWiring(cameras=SWAP), skips=skips)
    assert r.passed and r.waived and r.to_dict()["skipped"]
