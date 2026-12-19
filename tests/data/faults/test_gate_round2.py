"""Review round 2 of the gate: short episodes, what "the arm moves" means, trial scope, runs across episodes, and what
a fresh read of the gate found (a sensor missing from early episodes, a camera with no nominal rate)."""

import pytest
from gate_faults import LATENCY, build, jpeg, record

from rplat import slots
from rplat.data.gate import GateConfig, gate_session
from rplat.schema import CheckException, Episode, new_id

CAM = "/camera/cam/image/compressed"
JOINT = "/arm/arm/joint_states"
STALE = 250_000_000


def failed(report):
    return {c.name for c in report.failed}


def exc_for(report, check, **scope):
    return CheckException(workspace_id=report.workspace_id, check=check, skipped_by=new_id("mem"), reason="x", **scope)


# 1. short episodes are judged for frame age too


def test_a_short_episode_with_every_frame_stale_fails(tmp_path):
    path, (ep,) = record(tmp_path / "s.mcap", hz=10, cam_hz=10, ticks=9, age=lambda e, i: STALE)
    r = gate_session(path)
    assert failed(r) == {"frame_age"}, r.render()
    assert {(f.stream, f.episode_id) for f in r.failed[0].findings} == {(CAM, ep)}


def test_a_short_healthy_episode_passes(tmp_path):
    path, _ = record(tmp_path / "s.mcap", hz=10, cam_hz=10, ticks=9)
    assert gate_session(path).clean


def test_one_late_frame_is_not_a_stale_camera_but_two_in_a_short_episode_are(tmp_path):
    one, _ = record(tmp_path / "one.mcap", hz=10, cam_hz=10, ticks=9, age=lambda e, i: STALE if i == 4 else LATENCY)
    assert gate_session(one).clean  # the floor: one late sample never fails a stream in an episode
    two, _ = record(
        tmp_path / "two.mcap", hz=10, cam_hz=10, ticks=9, age=lambda e, i: STALE if i in (4, 5) else LATENCY
    )
    assert failed(gate_session(two)) == {"frame_age"}


def test_a_long_episode_tolerates_five_percent_late_by_nearest_rank(tmp_path):
    path, _ = record(tmp_path / "l.mcap", ticks=100, age=lambda e, i: STALE if i % 20 == 0 else LATENCY)  # 5 of 100
    assert gate_session(path).clean
    six = {0, 17, 34, 51, 68, 85}
    path, _ = record(tmp_path / "m.mcap", ticks=100, age=lambda e, i: STALE if i in six else LATENCY)  # 6 of 100
    assert failed(gate_session(path)) == {"frame_age"}


# 2. "the arm moves" is read from what moves it, in its own command form


def test_a_frozen_camera_under_a_constant_velocity_command_fails(tmp_path):
    path, _ = record(tmp_path / "v.mcap", command=lambda e, i: ([0.5], "joint_velocity"), frame=lambda e, i: jpeg(1))
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"} and {f.stream for f in r.failed[0].findings} == {CAM}, r.render()


def test_a_frozen_joint_stream_under_a_constant_velocity_command_fails(tmp_path):
    path, _ = record(tmp_path / "j.mcap", joint=lambda e, i: [0.3], command=lambda e, i: ([0.5], "joint_velocity"))
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"} and {f.stream for f in r.failed[0].findings} == {JOINT}, r.render()


def test_a_zero_velocity_command_is_an_arm_at_rest(tmp_path):
    path, _ = record(
        tmp_path / "z.mcap",
        joint=lambda e, i: [0.3],
        command=lambda e, i: ([0.0], "joint_velocity"),
        frame=lambda e, i: jpeg(1),
    )
    assert gate_session(path).clean


def test_a_frozen_camera_while_the_arm_moves_to_a_fixed_target_fails(tmp_path):
    # the command is one position the whole time: only the measured joints show the arm moving
    path, _ = record(tmp_path / "t.mcap", command=lambda e, i: ([1.8], "joint_position"), frame=lambda e, i: jpeg(1))
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"} and {f.stream for f in r.failed[0].findings} == {CAM}, r.render()


def test_a_frozen_joint_stream_far_from_a_fixed_target_fails(tmp_path):
    path, _ = record(tmp_path / "g.mcap", joint=lambda e, i: [0.3], command=lambda e, i: ([1.5], "joint_position"))
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"} and {f.stream for f in r.failed[0].findings} == {JOINT}, r.render()


def test_an_arm_holding_just_off_its_target_is_at_rest(tmp_path):
    # MuJoCo's sim6 arm sags about 0.006 rad under its hold target; a real arm has a few encoder ticks of error
    path, _ = record(
        tmp_path / "h.mcap",
        joint=lambda e, i: [0.3],
        command=lambda e, i: ([0.306], "joint_position"),
        frame=lambda e, i: jpeg(1),
    )
    assert gate_session(path).clean


def test_noise_on_a_resting_arm_is_not_motion(tmp_path):
    noise = (0.0, 0.002, -0.001, 0.003)
    path, _ = record(
        tmp_path / "n.mcap",
        joint=lambda e, i: [0.3 + noise[i % 4]],
        command=lambda e, i: ([0.3 + noise[(i + 1) % 4]], "joint_position"),
        frame=lambda e, i: jpeg(1),
    )
    assert gate_session(path).clean


# 3. a trial-scoped exception does not widen to the session


def test_a_trial_scoped_exception_covers_nothing_in_the_gate(tmp_path):
    path, ids = build(tmp_path / "each.mcap", "frozen_camera_each")
    bad = gate_session(path)
    for scope in (
        {"session_id": bad.session_id, "trial_id": new_id("tr")},
        {"session_id": bad.session_id, "episode_id": ids[0], "trial_id": new_id("tr")},
        {"trial_id": new_id("tr")},
    ):
        r = gate_session(path, exceptions=[exc_for(bad, "repeated_frames", **scope)])
        assert not r.passed and r.exception_ids == () and all(r.failed_for(e) for e in ids), scope


# 4. a repeated run is judged per episode, for the part of it inside that episode


def test_a_run_from_a_moving_episode_into_an_idle_one_blames_the_moving_one_only(tmp_path):
    def joint(e, i):
        return [0.02 * i] if e == 0 else [1.78]  # episode 2: the arm rests where episode 1 left it

    def command(e, i):
        return joint(e, i), "joint_position"

    path, (moving, idle) = record(
        tmp_path / "m.mcap",
        episodes=2,
        joint=joint,
        command=command,
        frame=lambda e, i: jpeg(1) if e == 1 or i >= 20 else jpeg(i),
    )
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"}, r.render()
    assert {f.episode_id for f in r.failed[0].findings} == {moving}
    assert r.failed_for(moving) and not r.failed_for(idle)
    eps = [
        Episode(
            id=e,
            workspace_id=r.workspace_id,
            session_id=r.session_id,
            station_id=r.station_id,
            index=k,
            num_frames=90,
            source="sim",
        )
        for k, e in enumerate((moving, idle))
    ]
    out = slots.create("pipeline_step", "integrity").run(eps, {"sessions": {r.session_id: str(path)}})
    assert out.kept == (idle,) and set(out.dropped) == {moving}


def test_a_run_that_moves_on_both_sides_of_an_episode_boundary_blames_both(tmp_path):
    # 9 frozen frames at the end of one episode, 9 at the start of the next, the arm moving all along: no episode
    # holds max_repeat_run of them, the run does
    path, ids = record(
        tmp_path / "b.mcap",
        episodes=2,
        gap_ticks=1,
        joint=lambda e, i: [0.02 * (90 * e + i)],
        command=lambda e, i: ([0.02 * (90 * e + i)], "joint_position"),
        frame=lambda e, i: jpeg(1) if (e == 0 and i >= 81) or (e == 1 and i < 9) else jpeg(100 * e + i),
    )
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"}, r.render()
    assert set(ids) <= {f.episode_id for f in r.failed[0].findings}


def test_an_episode_exception_covers_only_the_part_of_a_run_in_its_episode(tmp_path):
    path, ids = build(tmp_path / "both.mcap", "frozen_camera_both")
    bad = gate_session(path)
    r = gate_session(path, exceptions=[exc_for(bad, "repeated_frames", session_id=bad.session_id, episode_id=ids[0])])
    assert not r.failed_for(ids[0]) and r.failed_for(ids[1])


# own review: a stream missing from whole episodes, a camera with no nominal rate


def test_a_camera_that_starts_in_the_third_episode_fails_the_two_before(tmp_path):
    # warm_up names only the first episode; the second has no frame from this camera at all
    path, (one, two, three) = record(
        tmp_path / "late.mcap", episodes=3, frame=lambda e, i: None if e < 2 else jpeg(1000 * e + i)
    )
    r = gate_session(path)
    rate = [c for c in r.checks if c.name == "stream_rate"][0]
    assert rate.status == "fail" and {f.episode_id for f in rate.findings} == {one, two}, r.render()
    assert r.failed_for(one) and r.failed_for(two) and not r.failed_for(three)


def test_a_camera_missing_from_a_middle_episode_fails_that_episode(tmp_path):
    path, ids = record(tmp_path / "gone.mcap", episodes=3, cam_from=lambda e: 90 if e == 1 else 0)
    r = gate_session(path)
    assert failed(r) == {"stream_rate"} and {f.episode_id for f in r.failed[0].findings} == {ids[1]}, r.render()


def test_a_dead_camera_with_no_nominal_rate_fails(tmp_path):
    path, _ = record(tmp_path / "dead.mcap", cam_hz=None, frame=lambda e, i: None)
    r = gate_session(path)
    assert failed(r) == {"stream_rate"} and "no samples" in r.render(), r.render()


@pytest.mark.parametrize("cfg", [GateConfig(), GateConfig(max_repeat_run=5)])
def test_the_clean_fixtures_pass_at_default_and_tighter_motion_tolerance(tmp_path, cfg):
    path, _ = build(tmp_path / "c.mcap")
    assert gate_session(path, cfg).clean
    path, _ = record(tmp_path / "r.mcap", episodes=2)
    assert gate_session(path, cfg).clean


def test_a_long_dropout_in_a_long_episode_is_not_averaged_away(tmp_path):
    # 3 s without frames in a 20 s episode still delivers 85 percent of the nominal rate
    path, (ep,) = record(tmp_path / "drop.mcap", ticks=600, frame=lambda e, i: None if 200 <= i < 290 else jpeg(i))
    r = gate_session(path)
    assert failed(r) == {"stream_rate"}, r.render()
    (f,) = r.failed[0].findings
    assert f.stream == CAM and f.episode_id == ep and "silent for 3.03 s" in f.message


# review round 3


def test_a_stream_with_no_nominal_rate_that_misses_a_whole_episode_fails_it(tmp_path):
    path, ids = record(
        tmp_path / "none.mcap", episodes=3, cam_hz=None, frame=lambda e, i: None if e == 1 else jpeg(1000 * e + i)
    )
    r = gate_session(path)
    assert failed(r) == {"stream_rate"} and {f.episode_id for f in r.failed[0].findings} == {ids[1]}, r.render()
    assert "delivered nothing" in r.render()
    path, _ = record(tmp_path / "ok.mcap", episodes=3, cam_hz=None)
    assert gate_session(path).clean


def test_ten_frozen_frames_across_motion_fail_as_a_whole(tmp_path):
    # 10 identical frames while the arm moves 0.18 rad: the repeats before it crossed the tolerance count too
    path, _ = record(tmp_path / "ten.mcap", frame=lambda e, i: jpeg(20) if 20 <= i < 30 else jpeg(i))
    r = gate_session(path)
    assert failed(r) == {"repeated_frames"}, r.render()
    path, _ = record(tmp_path / "nine.mcap", frame=lambda e, i: jpeg(20) if 20 <= i < 29 else jpeg(i))
    assert gate_session(path).clean  # nine are under the limit


def test_exceptions_may_be_any_iterable(tmp_path):
    path, _ = record(tmp_path / "both.mcap", frame=lambda e, i: jpeg(1), age=lambda e, i: STALE)
    bad = gate_session(path)
    assert failed(bad) == {"repeated_frames", "frame_age"}
    r = gate_session(path, exceptions=iter([exc_for(bad, "integrity", session_id=bad.session_id)]))
    assert r.passed and {c.name for c in r.excepted} == {"repeated_frames", "frame_age"}
