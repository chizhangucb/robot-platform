"""Lesson: agent-authored motion is a reviewed, hashed artifact bound to a station and its calibration.

The live proof's shape: submit, review and run on sim6; change one byte and retry: refused, nothing moved. And a
calibration change voids the binding."""
import pytest
from _helpers.agent_motion_kit import flip_one_byte, recalibrate, sessions

from rplat.agent import motion as M


def test_reviewed_bytes_run_and_one_changed_byte_is_refused_before_anything_moves(platform, approved, run,
                                                                                motion_watch):
    assert run(approved).completed
    starts, writes, files = motion_watch.starts, motion_watch.writes, sessions(platform)
    flip_one_byte(platform, approved)
    with pytest.raises(M.MotionRefused, match="changed after it was submitted"):
        run(approved)
    assert (motion_watch.starts, motion_watch.writes, sessions(platform)) == (starts, writes, files)


def test_an_unreviewed_artifact_never_runs(platform, submit, run, motion_watch):
    with pytest.raises(M.MotionRefused, match="not reviewed"):
        run(submit())
    assert motion_watch.starts == 0 and sessions(platform) == []


def test_a_calibration_change_voids_the_binding(platform, wiring, approved, run, motion_watch):
    recalibrate(platform, wiring)
    with pytest.raises(M.MotionRefused, match="calibration changed since the motion was bound"):
        run(approved)
    assert motion_watch.starts == 0 and sessions(platform) == []
