"""The control loop on a sim6 arm, in sim time: provenance on every frame, stale chunks, resets, episodes."""
import numpy as np
import pytest
from loop_kit import RATE, ROLE, Counting, rig, scripted, topic

from rplat.adapters.robot.sim6 import HOME
from rplat.safety import reset_stations
from rplat.schema import InitialCondition
from rplat.station.executor import LoadRefused


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def ic(seed=0, start=HOME):
    return InitialCondition(seed=seed, arm_start={ROLE: list(start)})


def test_every_frame_has_a_control_source_and_policy_frames_name_their_chunk(tmp_path):
    r = rig(tmp_path, episode_s=1.0)
    r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    frames = list(r.read().frames())
    assert len(frames) > 50
    calls = set()
    for f in frames:
        assert f.control_source in ("policy", "scripted_skill")
        assert f.commanded is not None and f.applied is not None
        if f.control_source == "policy":
            assert f.policy_call_id and f.chunk_offset is not None
            calls.add(f.policy_call_id)
        else:
            assert f.policy_call_id is None and f.chunk_offset is None
    chunks = {m.data["policy_call_id"] for m in topic(r.read(), "/policy/chunk")}
    assert calls <= chunks  # every call a frame names is recorded with its chunk
    # the episode is policy frames only; the hold before it is scripted_skill, outside it
    inside = [f for f in frames if f.episode_id]
    assert inside and all(f.control_source == "policy" for f in inside)


def test_partial_chunks_run_steps_per_call_rows_then_the_next_chunk(tmp_path):
    r = rig(tmp_path, steps_per_call=3, episode_s=1.0)
    r.loop.run_episode(ic())
    r.writer.close()
    frames = [f for f in r.read().frames() if f.control_source == "policy"]
    by_call = {}
    for f in frames:
        by_call.setdefault(f.policy_call_id, []).append(f.chunk_offset)
    assert len(by_call) >= len(frames) // 3
    for offs in by_call.values():
        assert offs == list(range(offs[0], offs[0] + len(offs)))  # consecutive rows of one chunk
        assert len(offs) <= 3
    assert not any("late" in f.flags or "stale" in f.flags for f in frames)


def test_a_slow_call_runs_late_rows_and_a_stale_chunk_is_flagged_and_never_executed(tmp_path):
    # the third call takes 0.1 s (5 ticks): the chunk before it runs past its 5 steps, flagged late. The fourth
    # takes 0.5 s: the chunk before it runs out of rows (stale, the arm holds), and the fourth itself arrives with
    # every row in the past, so it is stale on arrival and none of its rows ever runs
    lat = {2: 0.1, 3: 0.5}
    r = rig(tmp_path, Counting(horizon=10), steps_per_call=5, episode_s=1.5, sim_latency_s=lambda i: lat.get(i, 0.0))
    r.loop.run_episode(ic())
    r.writer.close()
    rd = r.read()
    frames = [f for f in rd.frames() if f.control_source == "policy"]
    calls = list(dict.fromkeys(f.policy_call_id for f in frames))
    late = [f for f in frames if "late" in f.flags]
    stale = [f for f in frames if "stale" in f.flags]
    assert late and all(f.policy_call_id == calls[1] and f.chunk_offset > 5 for f in late)
    assert stale and all(f.chunk_offset >= 10 for f in stale)
    # stale ticks command the pose applied before them, not a row of any chunk
    for prev, f in zip(frames, frames[1:]):
        if "stale" in f.flags:
            assert np.allclose(f.commanded, prev.applied)
    ran_out, on_arrival = calls[2], calls[3]
    assert any(f.policy_call_id == ran_out and not f.flags for f in frames)  # ran its rows, then held
    assert all("stale" in f.flags for f in frames if f.policy_call_id == on_arrival)  # never ran a row
    ev = [e["data"]["policy_call_id"] for e in rd.events() if e["type"] == "chunk_stale"]
    assert ev == [ran_out, on_arrival]
    # control came back with the next chunk
    assert not frames[-1].flags


def test_resets_go_through_system0_and_are_recorded(tmp_path, monkeypatch):
    r = rig(tmp_path, episode_s=0.2)
    seen = []
    orig = r.s0.scene_reset
    monkeypatch.setattr(r.s0, "scene_reset", lambda c: (seen.append(c), orig(c))[1])
    r.loop.run_episode(ic(seed=1))
    r.loop.run_episode(ic(seed=2))
    r.writer.close()
    assert [c.seed for c in seen] == [1, 2]
    assert [c.seed for c in r.robot.resets[-2:]] == [1, 2]
    ev = [e for e in r.read().events() if e["type"] == "scene_reset"]
    assert [e["data"]["initial_condition"]["seed"] for e in ev] == [1, 2]
    starts = [e for e in r.read().events() if e["type"] == "episode_start"]
    assert [e["data"]["initial_condition"]["seed"] for e in starts] == [1, 2]


def test_policy_state_does_not_leak_across_episodes(tmp_path):
    p = Counting()
    r = rig(tmp_path, p, episode_s=0.4)
    r.loop.run_episode(ic())
    first_calls = p.calls
    r.loop.run_episode(ic())
    r.writer.close()
    assert first_calls > 2 and p.resets >= 3  # warm-up reset, then one before each episode
    frames = list(r.read().frames())
    eps = sorted({f.episode_id for f in frames if f.episode_id})
    assert len(eps) == 2
    # the gripper column carries the call count since reset: the second episode starts from 1 again
    firsts = [next(f for f in frames if f.episode_id == e) for e in eps]
    assert [round(f.commanded[5], 3) for f in firsts] == [0.01, 0.01]


def test_the_scripted_policy_starts_each_episode_from_scratch(tmp_path):
    r = rig(tmp_path, episode_s=0.5)
    r.loop.run_episode(ic(seed=3))
    r.loop.run_episode(ic(seed=3))
    r.writer.close()
    chunks = topic(r.read(), "/policy/chunk")
    starts = [e["log_time_ns"] for e in r.read().events() if e["type"] == "episode_start"]
    first = [next(c for c in chunks if c.log_time_ns >= starts[0]), next(c for c in chunks if c.log_time_ns >= starts[1])]
    # same start, same scene: the first chunk of each episode is the same
    assert first[0].data["policy_call_id"] != first[1].data["policy_call_id"]
    assert np.allclose(_chunk_rows(first[0]), _chunk_rows(first[1]))


def _chunk_rows(m):
    return np.asarray(m.data["data"], dtype=float)


def test_the_scripted_policy_runs_behind_system0_speed_clamps(tmp_path):
    # the scripted speed (0.8 rad/s) is above this station's max_speed (0.3 rad/s): System 0 clamps every step,
    # and the applied pose never moves faster than the limit
    p = scripted(speed=0.8)
    r = rig(tmp_path, p, episode_s=1.0, settings={"max_speed": 0.3})
    r.loop.run_episode(ic())
    r.writer.close()
    frames = [f for f in r.read().frames() if f.control_source == "policy"]
    clamped = [f for f in frames if "clamped" in f.flags]
    assert len(clamped) > len(frames) // 2
    applied = np.asarray([f.applied for f in frames])
    step = np.max(np.abs(np.diff(applied, axis=0)), axis=1)
    assert step.max() <= 0.3 / RATE + 1e-9
    # the policy still makes progress: it never sends the arm back for lagging behind its chunk
    assert p.progress > 0.2


def test_a_policy_that_asks_for_simulator_truth_is_refused(tmp_path):
    from rplat.schema import ObservationPart

    class Cheat(Counting):
        def observation_spec(self):
            return super().observation_spec() + (ObservationPart(key="ball", kind="object_pose", role="ball",
                                                                 shape=(3,)),)

    with pytest.raises(LoadRefused, match="not recorded at this station"):
        rig(tmp_path, Cheat())


def test_a_policy_with_a_camera_reads_only_recorded_images(tmp_path):
    from rplat.schema import ObservationPart

    class Sees(Counting):
        def observation_spec(self):
            return super().observation_spec() + (ObservationPart(key="cam_overhead", kind="image",
                                                                 role="cam_overhead", shape=(120, 160, 3)),)

    p = Sees()
    r = rig(tmp_path, p, episode_s=0.1, sensors=True)
    r.loop.run_episode(ic())
    r.writer.close()
    assert p.inputs and set(p.inputs[-1].observations) == {f"{ROLE}/joint_states", "cam_overhead"}
    chunks = topic(r.read(), "/policy/chunk")
    used = {t for c in chunks for t in c.data["obs_topics"]}
    assert used == {f"/arm/{ROLE}/joint_states", "/camera/cam_overhead/image/compressed"}


def test_events_name_the_policy_its_warm_up_and_the_loop_timing(tmp_path):
    r = rig(tmp_path, episode_s=0.2)
    r.loop.run_episode(ic())
    r.writer.close()
    ev = {e["type"]: e["data"] for e in r.read().events()}
    assert ev["policy_load"]["checkpoint_id"] == r.loop.checkpoint.id
    assert ev["policy_load"]["action_spec_sha256"] == r.loop.policy.action_spec().sha256()
    assert "seconds" in ev["policy_warmup"]
    assert ev["control_loop"]["rate_hz"] == RATE and ev["control_loop"]["ticks"] > 0
    assert {"motion_started", "motion_stopped"} <= set(ev)
