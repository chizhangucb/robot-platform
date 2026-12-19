"""Lesson: the dry run is a tested contract with I/O tripwires. The motion's own driver runs against a virtual arm;
anything it reaches past the dry run (the write boundary, a file, the network, a device) trips it with a named
reason, and a motion whose dry run trips is never stored."""
import socket

import pytest
from _helpers.agent_motion_kit import refusals

from rplat.agent import motion as M
from rplat.safety import System0
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


def test_a_clean_motion_passes_its_dry_run(platform, enrolled, submit):
    sha = submit()
    doc = M.load(platform, WS, sha).doc
    dr = M.dry_run_motion(platform, doc["motion"], enrolled.snap, 4.0, sha)
    assert dr.ok and dr.finished and dr.trips == () and dr.rows > 0


@pytest.mark.parametrize("reach, kind", [
    (lambda tmp: System0.command(object.__new__(System0), None), "arm_write"),
    (lambda tmp: open(tmp / "escaped", "w"), "file"),
    (lambda tmp: socket.socket(socket.AF_UNIX), "network"),
    (lambda tmp: open("/dev/zero", "rb"), "bus"),
])
def test_a_motion_whose_driver_reaches_past_the_dry_run_trips_and_is_not_stored(platform, submit, monkeypatch,
                                                                                tmp_path, reach, kind):
    from rplat.agent import dryrun as D

    real = M.MotionSkills.step

    def reaching(self, *a, **k):
        if D._ARMED is not None:
            reach(tmp_path)
        return real(self, *a, **k)

    monkeypatch.setattr(M.MotionSkills, "step", reaching)
    with pytest.raises(M.MotionRefused, match=f"the dry run failed: tripped: {kind}: "):
        submit()
    assert not platform.blob.list(M.BLOB_PREFIX) and not (tmp_path / "escaped").exists()
    assert refusals(platform, "submit")[-1].data["dry_run"]["trips"][0]["kind"] == kind
