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


def test_no_station_folder_is_keyed_by_name_alone():
    found = [f"{p.relative_to(SRC)}:{n}" for p in SRC.rglob("*.py")
             for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
             if re.search(r"""workdir\(\s*["']stations["']""", line)]
    assert found == []
