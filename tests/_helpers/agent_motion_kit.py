"""C08: a sim6 station enrolled on a throwaway platform, an agent's cell key, motions and their artifacts.

Import the fixtures into a directory's ``conftest.py``; the helpers are plain functions.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
EPISODE_S = 4.0  # long enough for the test motions (well under a second each), short enough to keep runs quick
NO_AGENT = {}  # a review's environment: no agent key in it


def source(start, *, waypoints=None, **over) -> bytes:
    """A motion an agent would write: out along shoulder_pan by 0.1 rad and back to the start pose."""
    out = [round(start[0] + 0.1, 6), *start[1:]]
    doc = {
        "format": "rplat.agent_motion",
        "version": 1,
        "station": "sim6",
        "arm": "follower",
        "joints": list(JOINTS),
        "units": "rad",
        "speed": 0.5,
        "waypoints": waypoints if waypoints is not None else [out, list(start)],
        "note": "pan out and back",
    }
    doc.update(over)
    return json.dumps(doc).encode()


def blob_path(platform, sha, ws=WS):
    from rplat.agent.motion import blob_key

    return platform.blob.path(blob_key(ws, sha))


def flip_one_byte(platform, sha, ws=WS) -> None:
    """Change one byte of the stored artifact (a digit of the speed) and nothing else."""
    from pathlib import Path

    p = Path(blob_path(platform, sha, ws))
    b = bytearray(p.read_bytes())
    i = b.index(b'"speed": 0.5') + len(b'"speed": 0.')
    b[i] = ord("6")
    p.write_bytes(bytes(b))


def sessions(platform) -> list:
    d = platform.home / "sessions"
    return sorted(d.glob("*.mcap")) if d.exists() else []


def refusals(platform, stage=None) -> list:
    from rplat.agent.motion import EV_REFUSED
    from rplat.schema import Event

    return [e for e in platform.meta.find(Event, type=EV_REFUSED) if stage is None or e.data.get("stage") == stage]


@pytest.fixture
def platform(tmp_path, monkeypatch):
    from rplat.platform import Platform

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RPLAT_AGENT_KEY", raising=False)
    return Platform.ephemeral(tmp_path / "home")


@pytest.fixture
def wiring():
    from rplat.station.discovery import SimWiring

    return SimWiring()


@pytest.fixture
def enrolled(platform, wiring):
    """sim6 enrolled in the local workspace: its station record and current snapshot."""
    from rplat.agent.cell import ensure_enrolled

    station, snap, _, _, _ = ensure_enrolled(platform, wiring, WS, True)
    return SimpleNamespace(station=station, snap=snap, start=tuple(snap.safety_profile["start_pose"]))


@pytest.fixture
def agent_key(platform, enrolled):
    from rplat.agent.permissions import KeyStore

    return KeyStore(platform.home).issue(level="R1", station="sim6", workspace_id=WS, name="motion agent")[1]


@pytest.fixture
def owner(platform):
    """The local owner: a person, Admin of the local workspace."""
    from rplat.api.local_owner import ensure_local_owner
    from rplat.data.index import Index

    with Index(platform.home / "index").locked():
        return ensure_local_owner(platform.meta)


@pytest.fixture
def submit(platform, wiring, agent_key, enrolled):
    """Submit a motion (by default ``source(start)``); returns its sha256."""
    from rplat.agent import motion as M

    def go(data=None, **kw):
        r = M.submit(
            platform,
            wiring,
            data if data is not None else source(enrolled.start),
            key=agent_key,
            workspace_id=WS,
            allow_fakes=True,
            episode_s=EPISODE_S,
            **kw,
        )
        return r["sha256"]

    return go


@pytest.fixture
def approved(platform, submit, owner):
    """A submitted motion the local owner approved; returns its sha256."""
    from rplat.agent import motion as M

    sha = submit()
    M.review(platform, sha, member_id=owner, workspace_id=WS, approve=True, env=NO_AGENT)
    return sha


@pytest.fixture
def run(platform, wiring):
    from rplat.agent import motion as M

    def go(sha, w=None, **kw):
        return M.run_motion(platform, w or wiring, sha, workspace_id=WS, allow_fakes=True, episode_s=EPISODE_S, **kw)

    return go


@pytest.fixture
def motion_watch(monkeypatch):
    """Counts System 0 starts and the commands it took."""
    from rplat.safety import System0

    seen = SimpleNamespace(starts=0, writes=0)
    start, command = System0.start, System0.command

    def counted_start(self, *a, **k):
        seen.starts += 1
        return start(self, *a, **k)

    def counted_command(self, *a, **k):
        seen.writes += 1
        return command(self, *a, **k)

    monkeypatch.setattr(System0, "start", counted_start)
    monkeypatch.setattr(System0, "command", counted_command)
    return seen


def folder(platform):
    """sim6's station folder in WS (``rplat.station.folder``)."""
    from rplat.station import snapshot as snap
    from rplat.station.folder import station_folder

    return station_folder(platform, WS, snap.ensure_station(platform.meta, "sim6", WS).id)


def device(platform):
    from rplat.station.calibration import SimCalibrationDevice

    return SimCalibrationDevice(folder(platform) / "device")


def reenrol(platform, wiring, watchdog_s=0.4):
    """Enrol sim6 again (``--replace``) with its calibration unchanged and another safety setting (``watchdog_s``):
    a new current snapshot, the same calibration digests. Returns the new snapshot."""
    from dataclasses import replace

    from rplat.station import calibration as cal
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation

    station = snap.ensure_station(platform.meta, "sim6", WS)
    files = cal.CalibrationFile(folder(platform) / "calibration", station.id, WS)
    with SimStation(replace(wiring.nominal(), safety={**wiring.safety, "watchdog_s": watchdog_s}), True) as live:
        snap.enroll(
            platform.meta,
            platform.blob,
            station,
            live.found(),
            live.sensors,
            files,
            device(platform),
            wiring.control_hz,
            replace=True,
            safety_profile=live.safety_profile(),
        )
    return snap.current_snapshot(platform.meta, station)


def recalibrate(platform, wiring, offset=0.01, enrol=True):
    """Give the sim arm's device a new calibration and, with ``enrol``, enrol it again (``--replace``): the station's
    calibration changes. Returns the new current snapshot (or the old one when not enrolled again)."""
    from rplat.station import calibration as cal
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation

    dev = device(platform)
    dev.write_calibration("follower", {"joint_offsets": [offset, 0.0, 0.0, 0.0, 0.0, 0.0], "gripper_scale": 1.0})
    station = snap.ensure_station(platform.meta, "sim6", WS)
    if enrol:
        files = cal.CalibrationFile(folder(platform) / "calibration", station.id, WS)
        with SimStation(wiring.nominal(), True) as live:
            snap.enroll(
                platform.meta,
                platform.blob,
                station,
                live.found(),
                live.sensors,
                files,
                dev,
                wiring.control_hz,
                replace=True,
                safety_profile=live.safety_profile(),
            )
    return snap.current_snapshot(platform.meta, station)


def snapshot_without_calibration(platform):
    """Make the station's current snapshot one that holds no calibration (an older or broken enrolment)."""
    from rplat.schema import StationSnapshot
    from rplat.station import snapshot as snap

    station = snap.ensure_station(platform.meta, "sim6", WS)
    cur = snap.current_snapshot(platform.meta, station)
    bare = StationSnapshot(
        workspace_id=WS,
        station_id=station.id,
        version=cur.version + 1,
        devices=cur.devices,
        calibrations=(),
        safety_profile=cur.safety_profile,
        control_hz=cur.control_hz,
    )
    return snap.save_snapshot(platform.meta, station, bare)


@pytest.fixture(autouse=True)
def clean_stations():
    """No station latch or ledger carried in from another test, and none left behind; no System 0 this test armed
    left armed."""
    from rplat import stop_signals
    from rplat.safety import reset_stations

    from rplat.safety import system0

    before = set(system0._ALL.copy())
    reset_stations()
    yield
    for k, ref in system0._ALL.copy().items():  # nothing this test armed is left armed (run_if_none_armed)
        s = ref()
        if k not in before and s is not None and s.armed:
            s.stop()
    reset_stations()
    stop_signals.errors.clear()
