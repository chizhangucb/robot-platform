import pytest

from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.station import calibration as cal
from rplat.station import health
from rplat.station import snapshot as snap
from rplat.station.discovery import SimStation, SimWiring

SWAP = {"overhead": "front", "front": "overhead", "wrist": "wrist"}


class World:
    """A local platform with one enrolled sim6 station. ``check(...)`` runs the station check on a chosen wiring."""

    def __init__(self, home):
        self.platform = Platform.ephemeral(home)
        self.ws = snap.LOCAL_WORKSPACE_ID
        self.station = snap.ensure_station(self.platform.meta, "sim6", self.ws)
        self.files = cal.CalibrationFile(home / "calibration")
        self.device = cal.SimCalibrationDevice(home / "device")
        self.wiring = SimWiring()
        with self.live(nominal=True) as live:
            self.enrolled = snap.enroll(self.platform.meta, self.platform.blob, self.station, live.found(),
                                        live.sensors, self.files, self.device, self.wiring.control_hz)

    def live(self, wiring=None, nominal=False):
        w = wiring or self.wiring
        return SimStation(w.nominal() if nominal else w, allow_fakes=True)

    def current(self):
        return snap.current_snapshot(self.platform.meta, self.station)

    def check(self, wiring=None, skips=(), expected="current"):
        with self.live(wiring) as live:
            return health.run_check(
                station="sim6", expected=self.current() if expected == "current" else expected, found=live.found(),
                sensors=live.sensors, blob=self.platform.blob, files=self.files, device=self.device, skips=skips)


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "home")
