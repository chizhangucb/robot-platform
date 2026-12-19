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


def _as_the_old_code_left_it(home):
    """Stations made so far count as made before the upgrade: the old code never recorded a first open."""
    from rplat.station.folder import FIRST_OPEN

    (home / FIRST_OPEN).unlink()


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
    _as_the_old_code_left_it(home)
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
    _as_the_old_code_left_it(home)

    platform = Platform(Config.load())  # the upgrade: the next open moves it
    mine = station_folder(platform, ws, sta)
    assert cal.CalibrationFile(mine / "calibration", sta, ws).read("follower", "s") == {"gripper_scale": 0.5}
    for d in (mine, station_folder(platform, other_ws, other.id)):
        assert cal.SimCalibrationDevice(d / "device").read_calibration("follower") == MARKER
    assert not (root / name).exists()
    assert sorted(p.name for p in root.iterdir()) == sorted({ws, other_ws})
    assert (home / "work" / "stations-by-name" / name.replace("/", "%2F") / "device").is_dir()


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
    assert sorted(p.name for p in (home / "work" / "stations-by-name").iterdir()) == [
        "cell", "cell%2F01", "cell%2Fdevice"]  # each name's own folder, none inside another's
    assert sorted(p.name for p in (home / "work" / "stations-by-name" / "cell").iterdir()) == [".name", "calibration"]


def test_a_folder_that_appears_after_the_first_open_gives_stations_made_since_nothing(home):
    """A process still on the old code, or a restored backup, writes a folder keyed by name after the upgrade."""
    before = _ctx(new_id("ws"))  # made before the upgrade, in a workspace whose arm the old code last wrote
    _as_the_old_code_left_it(home)
    Platform(Config.load())  # the upgrade's first open: nothing to move yet
    since = _ctx(new_id("ws"))  # made after it, never calibrated
    old = home / "work" / "stations" / "sim6"
    cal.SimCalibrationDevice(old / "device").write_calibration("follower", MARKER)
    ws_held, sta_held = since.workspace, since.station.id
    assert _ctx(ws_held).device.read_calibration("follower") == cal.SIM6_NOMINAL
    assert _ctx(before.workspace).device.read_calibration("follower") == MARKER
    assert not old.exists()

    cal.CalibrationFile(old / "calibration", sta_held, ws_held).write("follower", "s", {"gripper_scale": 0.5})
    assert _ctx(ws_held).files.read("follower", "s") == {"gripper_scale": 0.5}  # its own approved calibration: moved


def test_owners_are_found_in_every_workspace_through_a_store_scoped_to_one(home):
    from rplat.station.folder import move_name_keyed, station_folder
    from rplat.store.scope import scoped

    platform = Platform(Config.load())
    ws = new_id("ws")
    sta = snap.ensure_station(platform.meta, "sim6", ws).id
    cal.SimCalibrationDevice(home / "work" / "stations" / "sim6" / "device").write_calibration("follower", MARKER)
    _as_the_old_code_left_it(home)
    assert move_name_keyed(home, scoped(platform.meta, new_id("ws"))) == ["sim6"]
    assert cal.SimCalibrationDevice(station_folder(platform, ws, sta) / "device").read_calibration("follower") == MARKER


def test_a_scan_that_meets_a_folder_another_caller_just_moved_carries_on(home, monkeypatch):
    from rplat.station import folder

    platform = Platform(Config.load())
    root = home / "work" / "stations"
    ws, sta = new_id("ws"), new_id("sta")
    cal.CalibrationFile(root / "cell" / "01" / "calibration", sta, ws).write("follower", "s", {"gripper_scale": 0.5})
    dirs, raced = folder._dirs, []

    def slow(d):  # the scan has queued cell; another caller moves it all before the scan lists it
        if d == root / "cell" and not raced:
            raced.append(None)
            raced[0] = folder.move_name_keyed(home, platform.meta)
        return dirs(d)

    monkeypatch.setattr(folder, "_dirs", slow)
    assert folder.move_name_keyed(home, platform.meta) == []
    assert raced == [["cell/01"]]
    assert cal.CalibrationFile(root / ws / sta / "calibration", sta, ws).read("follower", "s") == {"gripper_scale": 0.5}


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


def test_a_long_nested_name_is_kept_under_a_folder_name_the_disk_takes(home):
    from rplat.station.folder import move_name_keyed

    platform = Platform(Config.load())
    name = "a" * 130 + "/" + "b" * 130  # each part a valid folder name, the two together too long for one
    ws, sta = new_id("ws"), new_id("sta")
    cal.CalibrationFile(home / "work" / "stations" / name / "calibration", sta, ws).write("follower", "s", {"g": 1})
    assert move_name_keyed(home, platform.meta) == [name]
    assert move_name_keyed(home, platform.meta) == []
    assert Platform(Config.load())  # opens again
    (kept,) = (home / "work" / "stations-by-name").iterdir()
    assert len(kept.name.encode()) <= 200 and (kept / ".name").read_text() == name
    mine = home / "work" / "stations" / ws / sta / "calibration"
    assert cal.CalibrationFile(mine, sta, ws).read("follower", "s") == {"g": 1}


@pytest.mark.parametrize("record", ["", "2026-01-01T00:00:00"], ids=["empty", "no time zone"])
def test_a_first_open_record_that_cannot_be_read_gives_no_station_a_folder_by_name_alone(home, record):
    from rplat.station.folder import FIRST_OPEN

    a = _ctx(new_id("ws"))
    (home / FIRST_OPEN).write_text(record)  # a write cut short, a bad edit
    old = home / "work" / "stations" / "sim6"
    cal.SimCalibrationDevice(old / "device").write_calibration("follower", MARKER)
    cal.CalibrationFile(old / "calibration", a.station.id, a.workspace).write("follower", "s", {"g": 1})
    b = _ctx(new_id("ws"))  # opens
    assert b.device.read_calibration("follower") == cal.SIM6_NOMINAL
    assert _ctx(a.workspace).files.read("follower", "s") == {"g": 1}  # owners by approved calibration still move


def test_restoring_the_work_folder_keeps_the_first_open(home):
    _ctx(new_id("ws"))
    since = _ctx(new_id("ws"))
    import shutil

    shutil.rmtree(home / "work")  # a backup of work from before the upgrade comes back
    cal.SimCalibrationDevice(home / "work" / "stations" / "sim6" / "device").write_calibration("follower", MARKER)
    assert _ctx(since.workspace).device.read_calibration("follower") == cal.SIM6_NOMINAL


def test_an_open_that_cannot_record_its_first_open_is_refused_and_records_nothing_late(home, monkeypatch):
    import errno

    from rplat.station import folder

    link = folder.os.link

    def broken(*a):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(folder.os, "link", broken)
    with pytest.raises(OSError, match="first open"):
        Platform(Config.load())
    assert not (home / folder.FIRST_OPEN).exists()
    monkeypatch.setattr(folder.os, "link", link)
    a = _ctx(new_id("ws"))  # the first open that records it; made after
    cal.SimCalibrationDevice(home / "work" / "stations" / "sim6" / "device").write_calibration("follower", MARKER)
    assert _ctx(a.workspace).device.read_calibration("follower") == cal.SIM6_NOMINAL


@pytest.mark.parametrize("code", ["ENOTSUP", "EOPNOTSUPP", "EPERM"])
def test_a_home_with_no_hard_links_still_records_its_first_open(home, monkeypatch, code):
    """CHI-1419: FAT, exFAT and some SMB or FUSE mounts refuse a hard link. The record is then written with an
    exclusive create, so the home still opens, keeps its first open and moves nothing to a station made since."""
    import errno

    from rplat.station import folder

    def no_links(*a):
        raise OSError(getattr(errno, code), "no hard links here")

    monkeypatch.setattr(folder.os, "link", no_links)
    a = _ctx(new_id("ws"))  # the first open: recorded without a link
    first = (home / folder.FIRST_OPEN).read_text()
    Platform(Config.load())  # opens again, the record as it was
    assert (home / folder.FIRST_OPEN).read_text() == first
    assert [p.name for p in home.iterdir() if p.name.startswith(folder.FIRST_OPEN + ".")] == []  # no temp file left
    cal.SimCalibrationDevice(home / "work" / "stations" / "sim6" / "device").write_calibration("follower", MARKER)
    assert _ctx(a.workspace).device.read_calibration("follower") == cal.SIM6_NOMINAL
