"""C08: the binding to a station and its calibration, and everything that fails closed: an unknown station, a missing
calibration, an artifact for another station, a real arm, a bad key, a malformed motion."""
from __future__ import annotations

import json

import pytest
from _helpers.agent_motion_kit import (NO_AGENT, device, recalibrate, refusals, sessions,
                                       snapshot_without_calibration, source)

from rplat.agent import motion as M
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


def test_a_calibration_change_voids_the_binding_until_bound_again_and_reviewed(platform, wiring, approved, run,
                                                                                submit, owner, motion_watch):
    recalibrate(platform, wiring)
    with pytest.raises(M.MotionRefused, match="calibration changed since the motion was bound"):
        run(approved)
    assert motion_watch.starts == 0 and sessions(platform) == []
    again = submit()  # bound to the calibration now: new bytes, a new sha256
    assert again != approved
    with pytest.raises(M.MotionRefused, match="not reviewed"):
        run(again)
    M.review(platform, again, member_id=owner, workspace_id=WS, approve=True, env=NO_AGENT)
    assert run(again).completed
    with pytest.raises(M.MotionRefused, match="calibration changed"):  # the old artifact stays void
        run(approved)


def test_a_device_that_drifted_from_the_bound_calibration_is_refused(platform, wiring, approved, run, motion_watch):
    recalibrate(platform, wiring, enrol=False)
    with pytest.raises(M.MotionRefused, match="device's calibration of follower is not the bound one"):
        run(approved)
    assert motion_watch.starts == 0


def test_the_binding_is_checked_again_after_the_station_check(platform, wiring, approved, run, monkeypatch,
                                                               motion_watch):
    """A calibration that changes after the checks before the run, and before its first command, is still caught:
    here the station is enrolled again with a new calibration (device, file and snapshot agree, so the station check
    passes) between ``ready`` and the run, and the binding read again as the skills are made refuses it."""
    from rplat.agent import cell

    real = cell.run_plan_session

    def recalibrated_then_run(*a, **k):
        recalibrate(platform, wiring, offset=0.02)
        return real(*a, **k)

    monkeypatch.setattr(cell, "run_plan_session", recalibrated_then_run)
    with pytest.raises(M.MotionRefused, match="calibration changed since the motion was bound"):
        run(approved)
    assert motion_watch.starts == 0 and motion_watch.writes == 0


def test_a_calibration_change_inside_the_station_check_is_refused(platform, wiring, approved, run, monkeypatch,
                                                                  motion_watch):
    """The device drifts while the cell enrols: the station check itself blocks the run."""
    from rplat.agent import cell

    real = cell.ensure_enrolled

    def enrolled_then_drifted(*a, **k):
        out = real(*a, **k)
        recalibrate(platform, wiring, offset=0.02, enrol=False)
        return out

    monkeypatch.setattr(cell, "ensure_enrolled", enrolled_then_drifted)
    with pytest.raises(M.MotionRefused, match="the station check did not pass"):
        run(approved)
    assert motion_watch.starts == 0


def test_an_unknown_station_is_refused(platform, wiring):
    """sim6 was never enrolled: no station of that name, and none is made for the motion."""
    from rplat.agent.permissions import KeyStore
    from rplat.schema import Station

    key = KeyStore(platform.home).issue(level="R1", station="sim6", workspace_id=WS)[1]
    with pytest.raises(M.MotionRefused, match="unknown station 'sim6'"):
        M.submit(platform, wiring, source((0.0, 0.0, 1.4, 0.3, 0.0, 0.0)), key=key, workspace_id=WS, allow_fakes=True)
    assert refusals(platform, "submit")
    assert not platform.blob.list(M.BLOB_PREFIX) and not platform.meta.find(Station, workspace_id=WS, name="sim6")


def test_a_missing_calibration_is_refused_at_submit_and_at_run(platform, submit, approved, run, motion_watch):
    snapshot_without_calibration(platform)
    with pytest.raises(M.MotionRefused, match="holds no calibration for arm 'follower'"):
        submit()
    with pytest.raises(M.MotionRefused, match="holds no calibration for arm 'follower'"):
        run(approved)
    assert motion_watch.starts == 0


def test_an_artifact_for_another_station_is_refused(platform, wiring, approved, run, enrolled, motion_watch):
    from rplat.agent.cell import ensure_enrolled
    from rplat.schema import Station

    doc = M.load(platform, WS, approved).doc
    assert M.calibration_problems(platform, WS, "sim7", doc) == ["the artifact is for station 'sim6', not 'sim7'"]
    platform.meta.update(Station, enrolled.station.id, name="sim6-retired")  # the bound station is gone ...
    ensure_enrolled(platform, wiring, WS, True)  # ... and a new sim6 stands in its place
    with pytest.raises(M.MotionRefused, match="bound to station id"):
        run(approved)
    assert motion_watch.starts == 0


def test_a_real_arm_is_refused_before_anything_moves(platform, wiring, approved, run, motion_watch):
    from dataclasses import replace

    with pytest.raises(M.MotionRefused, match="is real"):
        run(approved, w=replace(wiring, robot="so101"))
    with pytest.raises(M.MotionRefused, match="not a simulated cell"):
        run(approved, w=replace(wiring, station="bench-1"))
    assert motion_watch.starts == 0 and sessions(platform) == []


def test_submit_needs_the_agents_cell_key_for_this_station(platform, wiring, enrolled):
    from rplat.agent.permissions import KeyStore

    keys = KeyStore(platform.home)
    r0 = keys.issue(level="R0", station="sim6", workspace_id=WS)[1]
    other = keys.issue(level="R2", station="sim7", workspace_id=WS)[1]
    grant, gone = keys.issue(level="R2", station="sim6", workspace_id=WS)
    keys.revoke(grant.key_id)
    cases = {None: "no agent key", "": "no agent key", "not-a-key": "not an rplat agent key",
             r0: "needs R1", other: "for station sim7", gone: "revoked"}
    for key, why in cases.items():
        with pytest.raises(M.MotionRefused, match=why):
            M.submit(platform, wiring, source(enrolled.start), key=key, workspace_id=WS, allow_fakes=True)
    assert not platform.blob.list(M.BLOB_PREFIX) and len(refusals(platform, "submit")) == len(cases)


@pytest.mark.parametrize("change, why", [
    ({"extra": 1}, "unknown keys"),
    ({"format": "rplat.motion"}, "format"),
    ({"version": True}, "version"),
    ({"version": 2}, "version"),
    ({"station": "sim7"}, "for station"),
    ({"arm": "leader"}, "drives arm"),
    ({"joints": ["a", "b", "c", "d", "e", "f"]}, "names joints"),
    ({"units": "deg"}, "units"),
    ({"speed": 0}, "speed"),
    ({"speed": True}, "speed"),
    ({"speed": 11.0}, "speed"),
    ({"waypoints": []}, "waypoints"),
    ({"waypoints": [[0.0] * 5]}, "waypoint 0"),
    ({"waypoints": [[0.0, 0.0, 1.4, 0.3, 0.0, True]]}, "waypoint 0"),
    ({"waypoints": [[0.0, 0.0, 9.0, 0.3, 0.0, 0.0]]}, "outside the station's limits"),
    ({"waypoints": [[0.0, 0.0, 1.4, 0.3, 0.0, 0.0]] * 257}, "1 to 256"),
])
def test_a_malformed_motion_is_refused_with_a_named_reason(platform, submit, enrolled, change, why):
    with pytest.raises(M.MotionRefused, match=why):
        submit(source(enrolled.start, **change))
    assert not platform.blob.list(M.BLOB_PREFIX)


@pytest.mark.parametrize("raw, why", [
    (b'{"format": "rplat.agent_motion", "format": "x"}', "names the key \"format\" twice"),
    (b'{"speed": NaN}', "NaN"),
    (b'{"speed": Infinity}', "Infinity"),
    (b"\xff\xfe", "not UTF-8"),
    (b"[]", "JSON object"),
    (b"x" * (M.MAX_BYTES + 1), "more than"),
    (b"[" * 5000, "nests too deep|not JSON"),
])
def test_bytes_that_are_not_one_plain_json_motion_are_refused(platform, submit, raw, why):
    with pytest.raises(M.MotionRefused, match=why):
        submit(raw)


def test_a_motion_with_a_missing_key_is_refused(platform, submit, enrolled):
    doc = json.loads(source(enrolled.start))
    del doc["speed"]
    with pytest.raises(M.MotionRefused, match="does not state speed"):
        submit(json.dumps(doc).encode())


def test_the_device_calibration_folder_is_the_one_the_station_check_reads(platform, enrolled):
    """The binding's device check reads the same device the cell's station check does."""
    from rplat.station.calibration import values_digest

    cals = {c.role: c.digest for c in enrolled.snap.calibrations}
    assert values_digest(device(platform).read_calibration("follower")) == cals["follower"]


def test_a_device_calibration_that_cannot_be_read_is_refused(platform, approved, run, motion_watch):
    p = device(platform)._folder / "follower.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json")
    with pytest.raises(M.MotionRefused, match="device's calibration of follower cannot be read: JSONDecodeError"):
        run(approved)
    p.write_text("[1, 2]")
    with pytest.raises(M.MotionRefused, match="device's calibration of follower (cannot be read|is not the bound)"):
        run(approved)
    assert motion_watch.starts == 0


def test_the_same_bytes_submitted_twice_are_one_artifact(platform, submit, enrolled):
    from rplat.schema import Event

    a = submit(now_ns=1_700_000_000_000_000_000)
    b = submit(now_ns=1_700_000_000_000_000_000)
    assert a == b and len([e for e in platform.meta.find(Event, type=M.EV_SUBMITTED)]) == 1
