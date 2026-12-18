"""`rplat station`: enroll, snapshot prints the hash, check is pass or a named block, restore."""
import json
import re

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.safety import reset_stations

runner = CliRunner()
SWAP_YAML = "cameras: {overhead: front, front: overhead, wrist: wrist}\n"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    monkeypatch.chdir(tmp_path)
    reset_stations()
    yield tmp_path
    reset_stations()


def run(*args):
    return runner.invoke(build_app(), list(args))


def test_help_lists_the_station_commands():
    out = re.sub(r"\x1b\[[0-9;]*m", "", run("station", "--help").output)
    for word in ("enroll", "snapshot", "check", "restore"):
        assert word in out


def test_check_before_enrollment_is_a_named_block():
    r = run("station", "check", "sim6")
    assert r.exit_code == 1 and "BLOCKED" in r.output and "enrollment" in r.output


def test_enroll_then_snapshot_prints_the_same_hash_and_check_passes():
    e = run("--json", "station", "enroll", "sim6")
    assert e.exit_code == 0, e.output
    digest = json.loads(e.output)["digest"]
    s = run("station", "snapshot", "sim6")
    assert s.exit_code == 0 and s.output.strip() == digest and re.fullmatch(r"[0-9a-f]{64}", digest)
    c = run("station", "check", "sim6")
    assert c.exit_code == 0 and c.output.startswith("PASS")


def test_the_flag_form_of_json_works_on_every_command():
    run("station", "enroll", "sim6")
    for cmd in ("snapshot", "check"):
        r = run("station", cmd, "sim6", "--json")
        assert r.exit_code == 0 and isinstance(json.loads(r.output), dict)


def test_a_swap_in_config_blocks_and_names_both_roles(home):
    run("station", "enroll", "sim6")
    cfg = home / "swap.yaml"
    cfg.write_text(SWAP_YAML)
    r = run("--json", "station", "check", "sim6", "--config", str(cfg))
    assert r.exit_code == 1
    out = json.loads(r.output)
    ident = [b for b in out["blocks"] if b["check"] == "identity"]
    assert len(ident) == 1 and ident[0]["roles"] == ["cam_front", "cam_overhead"]
    assert out["passed"] is False


def test_a_changed_station_snapshot_says_what_changed(home):
    run("station", "enroll", "sim6")
    cfg = home / "swap.yaml"
    cfg.write_text(SWAP_YAML)
    r = run("--json", "station", "snapshot", "sim6", "-c", str(cfg))
    out = json.loads(r.output)
    assert out["changed"] and out["changes"] == ["cam_front: serial changed", "cam_overhead: serial changed"]
    assert out["dependents"] == []
    assert out["digest"] != out["enrolled_digest"]


def test_fakes_are_refused_unless_allowed(monkeypatch):
    monkeypatch.delenv("RPLAT_ALLOW_FAKES")
    r = run("station", "check", "sim6")
    assert r.exit_code == 2 and "fake" in r.output


def test_a_skip_needs_a_reason_and_a_member_and_is_recorded(home):
    run("station", "enroll", "sim6")
    cfg = home / "swap.yaml"
    cfg.write_text(SWAP_YAML)
    bad = run("station", "check", "sim6", "-c", str(cfg), "--skip", "identity")
    assert bad.exit_code == 2
    r = run("--json", "station", "check", "sim6", "-c", str(cfg), "--skip", "identity", "--skip", "reference_image",
            "--skip", "snapshot", "--reason", "recabling", "--by", "mem_00000000000000aa")
    out = json.loads(r.output)
    assert r.exit_code == 0 and out["passed"] and len(out["exceptions"]) == 3
    assert run("station", "check", "sim6", "--skip", "nonsense", "--reason", "x", "--by", "m").exit_code == 2


def test_restore_puts_the_file_back_in_one_command(home):
    from rplat.station.calibration import SimCalibrationDevice
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    run("station", "enroll", "sim6")
    (folder,) = (home / "home" / "work" / "stations" / LOCAL_WORKSPACE_ID).iterdir()
    SimCalibrationDevice(folder / "device").write_calibration("follower", {"joint_offsets": [0.2] * 6,
                                                                           "gripper_scale": 1.0})
    bad = run("station", "check", "sim6")
    assert bad.exit_code == 1 and "calibration" in bad.output
    r = run("station", "restore", "sim6", "--role", "follower")
    assert r.exit_code == 0 and "restored" in r.output
    assert run("station", "check", "sim6").exit_code == 0
    assert run("station", "restore", "sim6", "--role", "nobody").exit_code == 1


def test_unknown_station_and_bad_config_are_refused(home):
    assert run("station", "check", "nope").exit_code == 2
    (home / "bad.yaml").write_text("nope: 1\n")
    r = run("station", "check", "sim6", "-c", str(home / "bad.yaml"))
    assert r.exit_code == 2 and "unknown keys" in r.output
