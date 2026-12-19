"""A local platform with one enrolled sim6 station (tests/station, tests/lessons/calibration, device_identity)."""

from rplat.platform import Platform
from rplat.station import calibration as cal
from rplat.station import health
from rplat.station import snapshot as snap
from rplat.station.discovery import SimStation, SimWiring

SWAP = {"overhead": "front", "front": "overhead", "wrist": "wrist"}


def cli_sim6_folder(home):
    """The folder the CLI keeps sim6 in under ``home`` (the local workspace's only station, ``rplat.station.folder``)."""
    (d,) = (home / "work" / "stations" / snap.LOCAL_WORKSPACE_ID).iterdir()
    return d


class World:
    """A local platform with one enrolled sim6 station. ``check(...)`` runs the station check on a chosen wiring."""

    def __init__(self, home):
        self.platform = Platform.ephemeral(home)
        self.ws = snap.LOCAL_WORKSPACE_ID
        self.station = snap.ensure_station(self.platform.meta, "sim6", self.ws)
        self.files = cal.CalibrationFile(home / "calibration", self.station.id, self.ws)
        self.device = cal.SimCalibrationDevice(home / "device")
        self.wiring = SimWiring()
        with self.live(nominal=True) as live:
            self.enrolled = snap.enroll(
                self.platform.meta,
                self.platform.blob,
                self.station,
                live.found(),
                live.sensors,
                self.files,
                self.device,
                self.wiring.control_hz,
            ).snapshot

    def live(self, wiring=None, nominal=False):
        w = wiring or self.wiring
        return SimStation(w.nominal() if nominal else w, allow_fakes=True)

    def current(self):
        return snap.current_snapshot(self.platform.meta, self.station)

    def check(self, wiring=None, skips=(), expected="current", snapshot=False):
        """``snapshot=True`` adds the live-against-enrolled snapshot check, as the command line always does."""
        exp = self.current() if expected == "current" else expected
        with self.live(wiring) as live:
            live_snap = None
            if snapshot and exp is not None:
                live_snap = lambda: snap.live_snapshot(
                    self.platform.meta,
                    self.platform.blob,
                    self.station,  # noqa: E731
                    live.found(),
                    self.device,
                    (wiring or self.wiring).control_hz,
                    exp.version,
                )
            return health.run_check(
                station="sim6",
                expected=exp,
                found=live.found(),
                sensors=live.sensors,
                blob=self.platform.blob,
                files=self.files,
                device=self.device,
                skips=skips,
                live_snapshot=live_snap,
            )
