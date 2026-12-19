"""The integrity gate: a clean session passes, each seeded fault is caught by the check meant for it."""

import pytest
from gate_faults import FAULTS, build

from rplat.data.gate import GateBlocked, gate_session
from rplat.schema import CheckException, new_id


def failed(report):
    return {c.name for c in report.failed}


def test_a_clean_session_passes(tmp_path):
    path, _ = build(tmp_path / "clean.mcap")
    r = gate_session(path)
    assert r.passed and r.clean and r.failed == () and len(r.checks) == 6
    assert r.render().endswith("pass (6 checks)")
    assert r.require() is r


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_each_fault_is_caught_by_its_check_and_no_other(tmp_path, fault):
    path, _ = build(tmp_path / f"{fault}.mcap", fault)
    r = gate_session(path)
    assert failed(r) == {FAULTS[fault]}, r.render()
    with pytest.raises(GateBlocked, match=FAULTS[fault]):
        r.require()


def test_findings_name_the_stream_and_the_episode(tmp_path):
    path, (ep1, ep2) = build(tmp_path / "s.mcap", "slow_camera")
    (rate,) = [c for c in gate_session(path).failed]
    assert {f.stream for f in rate.findings} == {"/camera/cam_side/image/compressed"}
    assert {f.episode_id for f in rate.findings} == {ep1, ep2}  # slow all the way through
    path, (ep1, ep2) = build(tmp_path / "t.mcap", "frozen_camera")
    r = gate_session(path)
    (rep,) = r.failed
    assert [f.episode_id for f in rep.findings] == [ep1]
    assert r.failed_for(ep1) and not r.failed_for(ep2)  # the second episode is fine


def test_a_dead_camera_is_named_with_its_nominal_rate(tmp_path):
    path, _ = build(tmp_path / "d.mcap", "dead_camera")
    (f,) = gate_session(path).failed[0].findings
    assert f.stream == "/camera/cam_side/image/compressed" and "no samples" in f.message and "30 Hz" in f.message


def test_a_resting_arm_is_not_a_frozen_arm(tmp_path):
    path, _ = build(tmp_path / "rest.mcap", "frozen_joint_rest")
    assert gate_session(path).passed


def test_a_frozen_joint_stream_while_commanded_to_move_fails(tmp_path):
    path, _ = build(tmp_path / "fj.mcap", "frozen_joint")
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"} and "/arm/follower/joint_states" in r.render()


def test_checks_can_be_covered_by_a_recorded_exception(tmp_path):
    path, _ = build(tmp_path / "e.mcap", "stale_camera")
    bad = gate_session(path)
    exc = CheckException(
        workspace_id=bad.workspace_id,
        check="frame_age",
        skipped_by=new_id("mem"),
        reason="camera is on a slow USB hub today",
        session_id=bad.session_id,
    )
    r = gate_session(path, exceptions=[exc])
    assert r.passed and not r.clean and r.failed == () and [c.name for c in r.excepted] == ["frame_age"]
    assert r.exception_ids == (exc.id,) and "excepted by" in r.render()
    assert r.require() is r


def test_an_exception_covers_only_its_check_and_its_scope(tmp_path):
    path, _ = build(tmp_path / "e.mcap", "stale_camera")
    bad = gate_session(path)
    other_check = CheckException(
        workspace_id=bad.workspace_id, check="warm_up", skipped_by=new_id("mem"), reason="x", session_id=bad.session_id
    )
    other_session = CheckException(
        workspace_id=bad.workspace_id, check="frame_age", skipped_by=new_id("mem"), reason="x", session_id=new_id("ses")
    )
    assert not gate_session(path, exceptions=[other_check, other_session]).passed
    whole = CheckException(
        workspace_id=bad.workspace_id,
        check="integrity",
        skipped_by=new_id("mem"),
        reason="x",
        session_id=bad.session_id,
    )
    assert gate_session(path, exceptions=[whole]).passed  # "integrity" names every check
    on_station = CheckException(
        workspace_id=bad.workspace_id,
        check="integrity",
        skipped_by=new_id("mem"),
        reason="x",
        station_id=bad.station_id,
    )  # no end: it would excuse every later session
    assert not gate_session(path, exceptions=[on_station]).passed


def test_an_episode_exception_covers_that_episode_only(tmp_path):
    path, (ep1, ep2) = build(tmp_path / "e.mcap", "slow_camera")
    bad = gate_session(path)
    e1 = CheckException(
        workspace_id=bad.workspace_id, check="stream_rate", skipped_by=new_id("mem"), reason="x", episode_id=ep1
    )
    r = gate_session(path, exceptions=[e1])
    assert not r.passed  # the second episode is still slow
    assert r.failed_for(ep2) and not r.failed_for(ep1)
