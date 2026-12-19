"""PR 22 round 1: the live station must equal the enrolled snapshot, enrolling never overwrites approved state by
accident, calibration files belong to one station and arm, writes are atomic, duplicate serials and replayed samples
block, bad input is a named refusal, asset pins are part of the hash."""

import json
import os
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from _helpers.station_world import cli_sim6_folder

from rplat.cli import build_app
from rplat.safety import reset_stations
from rplat.station import calibration as cal
from rplat.station import health
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring, check_identity

runner = CliRunner()


def run(*args):
    return runner.invoke(build_app(), list(args))


@pytest.fixture
def cli_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    reset_stations()
    yield tmp_path
    reset_stations()


# 1. the live snapshot must equal the enrolled one


def test_a_station_that_differs_from_its_snapshot_blocks_naming_what_changed(world):
    r = world.check(SimWiring(control_hz=50.0), snapshot=True)
    assert [f.check for f in r.findings] == ["snapshot"]
    assert "control_hz changed" in r.findings[0].detail
    text = r.text()
    assert r.enrolled_digest in text and r.live_digest in text and r.enrolled_digest != r.live_digest


def test_calibration_drift_blocks_in_the_snapshot_check_too(world):
    world.device.write_calibration("follower", {"joint_offsets": [0.3] * 6, "gripper_scale": 1.0})
    r = world.check(snapshot=True)
    assert {f.check for f in r.findings} == {"calibration", "snapshot"}
    snap_f = next(f for f in r.findings if f.check == "snapshot")
    assert "follower: calibration changed" in snap_f.detail and snap_f.roles == ("follower",)


def test_an_unchanged_station_passes_the_snapshot_check_with_equal_digests(world):
    r = world.check(snapshot=True)
    assert r.passed and r.live_digest == r.enrolled_digest
    assert f"enrolled {r.enrolled_digest} live {r.live_digest}" in r.text()


def test_the_snapshot_check_can_be_skipped_only_as_a_recorded_exception(world):
    r = world.check(
        SimWiring(control_hz=50.0), snapshot=True, skips=[health.Skip("snapshot", "bench", "mem_00000000000000aa")]
    )
    assert r.passed and [f.check for f, _ in r.waived] == ["snapshot"]


def test_cli_check_blocks_on_a_config_that_changes_control_hz(cli_home):
    run("station", "enroll", "sim6")
    cfg = cli_home / "hz.yaml"
    cfg.write_text("control_hz: 60\n")
    r = run("station", "check", "sim6", "-c", str(cfg))
    assert r.exit_code == 1 and "snapshot: the station differs" in r.output and "control_hz changed" in r.output
    assert "enrolled " in r.output and " live " in r.output


# 2. enrolling over an enrolled station


def test_enroll_over_a_drifted_device_is_refused_and_changes_nothing(world):
    world.device.write_calibration("follower", {"joint_offsets": [0.1] * 6, "gripper_scale": 1.0})
    before = world.files.read("follower")
    with world.live(nominal=True) as live, pytest.raises(snap.EnrollRefused, match="--replace") as e:
        snap.enroll(
            world.platform.meta,
            world.platform.blob,
            world.station,
            live.found(),
            live.sensors,
            world.files,
            world.device,
            30.0,
        )
    assert any("calibration" in c for c in e.value.changes)
    assert world.files.read("follower") == before and world.current().id == world.enrolled.id


def test_enroll_with_replace_keeps_the_old_calibration_and_bundle_and_says_so(world):
    world.device.write_calibration("follower", {"joint_offsets": [0.1] * 6, "gripper_scale": 1.0})
    old = world.files.read("follower")
    with world.live(nominal=True) as live:
        refs = {f.role: (f, live.sensors.reference_image(f.role) + b"x") for f in live.found() if f.kind == "camera"}

        class Changed:
            def reference_image(self, role):
                return refs[role][1]

        done = snap.enroll(
            world.platform.meta,
            world.platform.blob,
            world.station,
            live.found(),
            Changed(),
            world.files,
            world.device,
            30.0,
            replace=True,
        )
    assert done.snapshot.version == 2 and world.current().id == done.snapshot.id
    assert world.files.read("follower")["joint_offsets"] == [0.1] * 6
    kept = [r for r in done.replaced if "old calibration file kept at" in r]
    assert kept and json.loads(open(kept[0].split(" kept at ")[1]).read())["values"] == old
    assert any("camera bundle v1 kept; v2 replaces it" in r for r in done.replaced)
    assert snap.latest_bundle(world.platform.blob, world.station.id).version == 2
    assert world.platform.blob.exists(snap.reference_key(world.station.id, 1, "cam_front"))


def test_enroll_of_an_unchanged_station_needs_no_replace(world):
    with world.live(nominal=True) as live:
        done = snap.enroll(
            world.platform.meta,
            world.platform.blob,
            world.station,
            live.found(),
            live.sensors,
            world.files,
            world.device,
            30.0,
        )
    assert done.replaced == [] and done.snapshot.id == world.enrolled.id


def test_cli_enroll_refuses_then_replaces(cli_home):
    assert run("station", "enroll", "sim6").exit_code == 0
    dev = cal.SimCalibrationDevice(cli_sim6_folder(cli_home / "home") / "device")
    dev.write_calibration("follower", {"joint_offsets": [0.2] * 6, "gripper_scale": 1.0})
    r = run("station", "enroll", "sim6")
    assert r.exit_code == 1 and "--replace" in r.output
    r = run("station", "enroll", "sim6", "--replace")
    assert r.exit_code == 0 and "replaced:" in r.output and "old calibration file kept" in r.output
    assert run("station", "check", "sim6").exit_code == 0


# 3. calibration files belong to one station and arm; the fake gate covers every command


def test_the_calibration_file_records_station_workspace_role_and_arm(world):
    doc = json.loads(world.files._path("follower").read_text())
    assert doc["station_id"] == world.station.id and doc["workspace_id"] == world.ws
    assert doc["role"] == "follower" and doc["arm_serial"] == "sim6-follower"
    assert world.station.id in str(world.files.folder) and world.ws in str(world.files.folder)


def test_another_stations_file_is_refused_for_compare_and_restore(world, tmp_path):
    other = cal.CalibrationFile(tmp_path / "home" / "calibration", "sta_zzzzzzzzzzzzzzzz", world.ws)
    other.write("follower", "sim6-follower", {"gripper_scale": 9.0})
    # someone copies it over this station's file
    world.files._path("follower").write_text(other._path("follower").read_text())
    with pytest.raises(cal.CalibrationFileError, match="station_id"):
        world.files.read("follower")
    diff = cal.compare("follower", world.device, world.files, "sim6-follower")
    assert not diff.ok and "station_id" in diff.describe()
    before = world.device.read_calibration("follower")
    with pytest.raises(cal.CalibrationFileError):
        cal.restore("follower", world.device, world.files, "sim6-follower")
    assert world.device.read_calibration("follower") == before


def test_a_file_for_another_arm_or_workspace_is_refused(world):
    with pytest.raises(cal.CalibrationFileError, match="arm"):
        world.files.read("follower", "some-other-arm")
    doc = json.loads(world.files._path("follower").read_text())
    for key, bad in (("workspace_id", "ws_00000000000000bb"), ("role", "leader")):
        world.files._path("follower").write_text(json.dumps({**doc, key: bad}))
        with pytest.raises(cal.CalibrationFileError, match=key):
            world.files.read("follower")


def test_cli_restore_refuses_a_copied_file(cli_home):
    run("station", "enroll", "sim6")
    d = cli_sim6_folder(cli_home / "home") / "calibration"
    (path,) = list(d.rglob("follower.json"))
    doc = json.loads(path.read_text())
    path.write_text(json.dumps({**doc, "station_id": "sta_zzzzzzzzzzzzzzzz"}))
    r = run("station", "restore", "sim6", "--role", "follower")
    assert r.exit_code == 1 and "station_id" in r.output


@pytest.mark.parametrize(
    "args", [("enroll", "sim6"), ("snapshot", "sim6"), ("check", "sim6"), ("restore", "sim6", "--role", "follower")]
)
def test_every_station_command_refuses_fakes_before_touching_anything(cli_home, monkeypatch, args):
    monkeypatch.delenv("RPLAT_ALLOW_FAKES")
    r = run("station", *args)
    assert r.exit_code == 2 and "fake" in r.output
    assert not (cli_home / "home" / "work").exists()  # nothing written, no station record made


# 4. atomic writes


def test_a_failed_write_leaves_the_old_file_whole_and_no_temp(world, monkeypatch):
    path = world.files._path("follower")
    old = path.read_text()
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        world.files.write("follower", "sim6-follower", {"gripper_scale": 3.0})
    assert path.read_text() == old
    assert not [p for p in path.parent.iterdir() if p.name.startswith(".")]


def test_a_write_that_reads_back_wrong_is_an_error(world, monkeypatch):
    real = os.replace

    def corrupting(src, dst):
        with open(src, "a") as f:
            f.write("junk")
        real(src, dst)

    monkeypatch.setattr(os, "replace", corrupting)
    with pytest.raises(OSError, match="read back"):
        cal.atomic_write(world.files.folder / "x.json", "{}")


def test_the_device_calibration_write_is_atomic_too(world, monkeypatch):
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("nope")))
    old = world.device.read_calibration("follower")
    with pytest.raises(OSError):
        world.device.write_calibration("follower", {"a": 1})
    assert world.device.read_calibration("follower") == old


# 5. duplicate serials


def test_two_roles_with_one_serial_block_and_name_both(world):
    with world.live() as live:
        orig = live.found()
    dup = tuple(replace(f, serial="sim6-cam-front") if f.role == "cam_wrist" else f for f in orig)
    findings = check_identity(world.enrolled.devices, dup)
    shared = [f for f in findings if "share serial" in f.detail]
    assert len(shared) == 1 and shared[0].roles == ("cam_front", "cam_wrist")
    extra = orig + (replace(next(f for f in orig if f.role == "cam_front"), role="cam_extra"),)
    assert any(f.roles == ("cam_extra", "cam_front") for f in check_identity(world.enrolled.devices, extra))


# 6. a replayed sample is not a live stream


def test_the_same_sample_read_again_blocks_and_names_the_stream(world):
    with world.live() as live:
        data = live.sensors.read()

        class Replay:
            def modalities(self):
                return live.sensors.modalities()

            def read(self):
                return data

        findings, _ = health.check_streams(Replay())
    roles = {r for f in findings for r in f.roles}
    assert roles == {"cam_overhead", "cam_front", "cam_wrist", "follower"}
    assert all("do not advance" in f.detail for f in findings)


# 7. bad input is a named refusal


def test_an_unreadable_calibration_file_is_a_named_block_not_a_traceback(world):
    world.files._path("follower").write_text("{not json")
    r = world.check()
    assert [(f.check, f.roles) for f in r.findings] == [("calibration", ("follower",))]
    assert "cannot be read" in r.findings[0].detail
    world.files._path("follower").write_text("[1, 2]")
    assert "not a calibration file" in world.check().findings[0].detail
    world.files._path("follower").write_bytes(b"\xff\xfe\x00")
    assert world.check().findings[0].check == "calibration"


def test_cli_unreadable_file_blocks_with_exit_1(cli_home):
    run("station", "enroll", "sim6")
    (path,) = list((cli_sim6_folder(cli_home / "home") / "calibration").rglob("follower.json"))
    path.write_text("{")
    r = run("station", "check", "sim6")
    assert r.exit_code == 1 and "calibration" in r.output and "Traceback" not in r.output


@pytest.mark.parametrize("by", ["me", "mem_short", "ws_00000000000000aa", "MEM_00000000000000AA", ""])
def test_a_bad_by_is_refused_before_anything_runs(cli_home, by):
    run("station", "enroll", "sim6")
    r = run("station", "check", "sim6", "--skip", "identity", "--reason", "x", "--by", by)
    assert r.exit_code == 2 and "Traceback" not in r.output and isinstance(r.exception, SystemExit)
    assert "PASS" not in r.output and "BLOCKED" not in r.output  # it never got as far as the check


# 8. asset pins are part of the hash


def test_the_arm_binding_carries_the_pinned_asset_hashes_and_a_changed_pin_changes_the_hash(world, monkeypatch):
    from rplat import assets

    arm = next(d for d in world.enrolled.devices if d.kind == "arm")
    assert dict(arm.params["asset_pins"]) == assets.pins()
    real = assets.pins()
    # pins.json changed before the live arm is built (an arm records the pins it checked its cell against, B01):
    # its own cell still matches, another pinned file changed
    monkeypatch.setattr(assets, "pins", lambda: {**real, "other_cell.xml": "0" * 64})
    with world.live() as live:
        changed = snap.live_snapshot(
            world.platform.meta, world.platform.blob, world.station, live.found(), world.device, 30.0, 1
        )
    assert changed.digest != world.enrolled.digest
    assert snap.diff_snapshots(world.enrolled, changed) == ["follower: params changed"]


# round 2


@pytest.mark.parametrize(
    "args", [("enroll", "sim6"), ("snapshot", "sim6"), ("check", "sim6"), ("restore", "sim6", "--role", "follower")]
)
def test_the_fake_gate_runs_before_the_platform_opens_or_creates_anything(tmp_path, monkeypatch, args):
    from unittest.mock import patch

    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    from rplat.station import discovery

    home = tmp_path / "fresh"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "0")
    calls = []
    real = discovery.require_allowed

    def gate(*a, **kw):
        calls.append("GATE")
        return real(*a, **kw)

    def sql(conn, cursor, statement, *rest):
        calls.append(statement.strip().splitlines()[0])

    event.listen(Engine, "before_cursor_execute", sql)
    try:
        with patch.object(discovery, "require_allowed", gate):
            r = run("station", *args)
    finally:
        event.remove(Engine, "before_cursor_execute", sql)
    assert r.exit_code == 2 and "fake" in r.output
    assert calls == ["GATE"], calls
    assert not home.exists()


def test_a_bundle_edited_in_storage_with_its_digest_kept_is_a_named_block(world):
    import json

    b = snap.latest_bundle(world.platform.blob, world.station.id)
    key = f"stations/{world.station.id}/bundle/v{b.version}.json"
    doc = json.loads(world.platform.blob.get(key))
    doc["cameras"][0]["rows"] += 1
    world.platform.blob.put(key, json.dumps(doc).encode())
    with pytest.raises(snap.BundleError, match="does not match its digest"):
        snap.latest_bundle(world.platform.blob, world.station.id)
    r = world.check(snapshot=True)
    assert not r.passed
    f = next(f for f in r.findings if f.check == "snapshot")
    assert "does not match its digest" in f.detail
    world.platform.blob.put(key, b"not json")
    assert "cannot be read" in next(f for f in world.check().findings if f.check == "snapshot").detail


def test_a_reference_image_changed_in_storage_is_a_named_block(world):
    key = next(d.reference_image for d in world.enrolled.devices if d.role == "cam_front")
    world.platform.blob.put(key, world.platform.blob.get(key) + b"x")
    r = world.check()
    assert any(
        f.check == "reference_image" and f.roles == ("cam_front",) and "no longer matches" in f.detail
        for f in r.findings
    )


def test_cli_snapshot_and_enroll_name_a_bad_bundle_without_a_traceback(cli_home):
    import json

    from rplat.platform import Platform

    run("station", "enroll", "sim6")
    blob = Platform().blob
    (key,) = [k for k in blob.list("stations/") if k.endswith("/bundle/v1.json")]
    doc = json.loads(blob.get(key))
    doc["cameras"][0]["columns"] += 1
    blob.put(key, json.dumps(doc).encode())
    for cmd in (("snapshot", "sim6"), ("enroll", "sim6")):
        r = run("station", *cmd)
        assert r.exit_code == 1 and "does not match its digest" in r.output
    assert run("station", "check", "sim6").exit_code == 1
