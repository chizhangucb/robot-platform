"""CHI-1147: a station's work folder (its calibration file and sim calibration device) is keyed by workspace and
station id, so calibration written through one workspace is never read back through another. Folders made before,
keyed by station name only, move once to their owners and keep their calibration."""
import re
from pathlib import Path

import pytest

from rplat.config import Config
from rplat.data.index import Index
from rplat.platform import Platform
from rplat.schema import new_id
from rplat.station import calibration as cal
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import run_sim_session

MARKER = {"joint_offsets": [0.123] * 6, "gripper_scale": 0.789}
SRC = Path(__file__).resolve().parents[2] / "src" / "rplat"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    return tmp_path / "home"


def _ctx(ws):
    from rplat.cli.station import _Ctx

    return _Ctx("sim6", None, ws)


def test_calibration_written_in_one_workspace_is_not_seen_from_another(home):
    ws_a, ws_b = new_id("ws"), new_id("ws")
    a = _ctx(ws_a)
    a.device.write_calibration("follower", MARKER)
    b = _ctx(ws_b)
    assert a.dir != b.dir
    assert b.device.read_calibration("follower") == cal.SIM6_NOMINAL
    assert a.device.read_calibration("follower") == MARKER


def test_a_run_in_one_workspace_never_reads_the_device_another_workspace_wrote(home):
    platform = Platform(Config.load())
    ws_a, ws_b = new_id("ws"), new_id("ws")

    def run(ws):
        return run_sim_session(platform, SimWiring(control_hz=50), episodes=1, episode_s=0.1, workspace_id=ws,
                               sim_time=True, threaded=False, allow_fakes=True, policy_name="scripted")

    run(ws_b)  # B enrolled, its calibration file approved from its device
    _ctx(ws_a).device.write_calibration("follower", MARKER)  # A's arm is recalibrated
    assert run(ws_b).episodes  # B's station check still passes: its device was never touched


def test_folders_keyed_by_name_move_once_and_keep_their_calibration(home):
    platform = Platform(Config.load())
    ws_a, ws_b, ws_c = new_id("ws"), new_id("ws"), new_id("ws")
    sta = {ws: snap.ensure_station(platform.meta, "sim6", ws, Index(platform.home / "index").locked()).id
           for ws in (ws_a, ws_b)}
    old = home / "work" / "stations" / "sim6"
    approved = {"joint_offsets": [0.05] * 6, "gripper_scale": 1.0}
    for ws in (ws_a, ws_b):
        cal.CalibrationFile(old / "calibration", sta[ws], ws).write("follower", "sim6-follower", approved)
    cal.SimCalibrationDevice(old / "device").write_calibration("follower", MARKER)

    for ws in (ws_a, ws_b):
        c = _ctx(ws)
        assert c.station.id == sta[ws]
        assert c.files.read("follower", "sim6-follower") == approved
        assert c.device.read_calibration("follower") == MARKER  # each owner keeps the device as it last saw it
    assert not old.exists()
    assert _ctx(ws_c).device.read_calibration("follower") == cal.SIM6_NOMINAL  # not an owner: sees nothing


def test_the_move_never_overwrites_a_folder_of_its_own_and_keeps_the_old_one(home):
    from rplat.station.folder import move_name_keyed

    platform = Platform(Config.load())
    root = home / "work" / "stations"
    ws, sta = new_id("ws"), new_id("sta")
    old = root / "sim6"
    cal.CalibrationFile(old / "calibration", sta, ws).write("follower", "s", {"joint_offsets": [0.5] * 6})
    cal.SimCalibrationDevice(old / "device").write_calibration("follower", MARKER)
    newer = {"joint_offsets": [0.0] * 6, "gripper_scale": 1.0}
    cal.SimCalibrationDevice(root / ws / sta / "device").write_calibration("follower", newer)

    assert move_name_keyed(home, platform.meta) == ["sim6"]
    assert cal.SimCalibrationDevice(root / ws / sta / "device").read_calibration("follower") == newer
    assert not (root / ws / sta / "calibration").exists()
    kept = home / "work" / "stations-by-name" / "sim6"
    assert cal.SimCalibrationDevice(kept / "device").read_calibration("follower") == MARKER
    assert cal.CalibrationFile(kept / "calibration", sta, ws).read("follower", "s") == {"joint_offsets": [0.5] * 6}
    assert move_name_keyed(home, platform.meta) == []  # once
    assert [p.name for p in root.iterdir()] == [ws]


def test_a_station_with_only_a_device_keeps_it(home):
    platform = Platform(Config.load())
    ws = new_id("ws")
    snap.ensure_station(platform.meta, "sim6", ws)
    cal.SimCalibrationDevice(home / "work" / "stations" / "sim6" / "device").write_calibration("follower", MARKER)
    assert _ctx(ws).device.read_calibration("follower") == MARKER
    assert _ctx(new_id("ws")).device.read_calibration("follower") == cal.SIM6_NOMINAL


def test_a_workspace_that_first_opens_the_station_after_the_upgrade_gets_none_of_the_old_device(home):
    Platform(Config.load())
    old = home / "work" / "stations" / "sim6"
    ws_a, sta_a = new_id("ws"), new_id("sta")
    cal.CalibrationFile(old / "calibration", sta_a, ws_a).write("follower", "s", {"gripper_scale": 1.0})
    cal.SimCalibrationDevice(old / "device").write_calibration("follower", MARKER)
    b = _ctx(new_id("ws"))  # its station is made after the move: not an owner
    assert b.device.read_calibration("follower") == cal.SIM6_NOMINAL
    assert not old.exists()


@pytest.mark.parametrize("name", [".bench", "cell/01", "ws_" + "0" * 16, "sim6", "cell/device"])
def test_any_station_name_moves_to_its_owners(home, name):
    from rplat.station.folder import station_folder

    platform = Platform(Config.load())
    root = home / "work" / "stations"
    ws, sta = new_id("ws"), new_id("sta")
    other_ws = new_id("ws")
    other = snap.ensure_station(platform.meta, name, other_ws)  # device only: its station record names it
    cal.CalibrationFile(root / name / "calibration", sta, ws).write("follower", "s", {"gripper_scale": 0.5})
    cal.SimCalibrationDevice(root / name / "device").write_calibration("follower", MARKER)

    platform = Platform(Config.load())  # the upgrade: the next open moves it
    mine = station_folder(platform, ws, sta)
    assert cal.CalibrationFile(mine / "calibration", sta, ws).read("follower", "s") == {"gripper_scale": 0.5}
    for d in (mine, station_folder(platform, other_ws, other.id)):
        assert cal.SimCalibrationDevice(d / "device").read_calibration("follower") == MARKER
    assert not (root / name).exists()
    assert sorted(p.name for p in root.iterdir()) == sorted({ws, other_ws})
    assert (home / "work" / "stations-by-name" / name / "device").is_dir()


def test_a_name_inside_another_name_moves_in_the_same_pass(home):
    from rplat.station.folder import move_name_keyed

    platform = Platform(Config.load())
    root = home / "work" / "stations"
    got = {}
    for name in ("cell", "cell/01", "cell/device"):
        ws, sta = new_id("ws"), new_id("sta")
        cal.CalibrationFile(root / name / "calibration", sta, ws).write("follower", "s", {"gripper_scale": 0.5})
        got[name] = (ws, sta)

    assert move_name_keyed(home, platform.meta) == ["cell/01", "cell/device", "cell"]
    for name, (ws, sta) in got.items():
        assert cal.CalibrationFile(root / ws / sta / "calibration", sta, ws).read("follower", "s") == {
            "gripper_scale": 0.5}, name
    assert not (root / "cell").exists()


def test_many_callers_at_once_move_each_folder_once(home):
    from concurrent.futures import ThreadPoolExecutor

    from rplat.station.folder import move_name_keyed

    platform = Platform(Config.load())
    root = home / "work" / "stations"
    owners = [(new_id("ws"), new_id("sta")) for _ in range(3)]
    for ws, sta in owners:
        cal.CalibrationFile(root / "sim6" / "calibration", sta, ws).write("follower", "s", {"gripper_scale": 2.0})

    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda i: move_name_keyed(home, platform.meta), range(24)))
    assert sorted(got) == [[]] * 23 + [["sim6"]]
    for ws, sta in owners:
        assert cal.CalibrationFile(root / ws / sta / "calibration", sta, ws).read("follower", "s") == {
            "gripper_scale": 2.0}
    assert [p.name for p in (home / "work" / "stations-by-name").iterdir()] == ["sim6"]


def test_no_station_folder_is_keyed_by_name_alone():
    found = [f"{p.relative_to(SRC)}:{n}" for p in SRC.rglob("*.py")
             for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
             if re.search(r"""workdir\(\s*["']stations["']""", line)]
    assert found == []
