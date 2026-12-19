"""T2 (CHI-1007): a late tick and its catch-up replay, reproduced needs the recorded joints tracked, the tracking
error is reported, and an episode with no station is refused."""

from types import SimpleNamespace

import pytest
from b08_helpers import run_all, upgrade
from test_b10 import rig  # noqa: F401  fixture for this module

from rplat import assets
from rplat.adapters.data_source import sim_generator as sg
from rplat.adapters.data_source.sim_generator import JOINTS, SimGenError
from rplat.adapters.robot.sim6 import HOME
from rplat.data.session import SessionMeta, SessionWriter, sha256_file
from rplat.schema import InitialCondition, new_id
from rplat.twin.gates import TwinState
from rplat.twin.reproduce import TRACKING_LIMIT_RAD, ReproduceRefused, actions_of, reproduce
from rollout_sessions import record_failure
from rplat.twin.scene import scene_from_sim6

ASSET_DT = 0.002  # sim6_cell.xml's timestep


def _l3():
    scene = upgrade(scene_from_sim6(), "L3")
    state = TwinState()
    run_all(scene, state, image=True)
    return scene, state


def _failure(rig, steps=8):  # noqa: F811
    path = rig.home / f"failure-{new_id('ses')}.mcap"
    sid, eid, _ball, success = record_failure(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seed=3,
        steps=steps,
    )
    assert success is False
    rig.ds.index.ingest(path, raw_log_key=str(path.resolve()))
    rig.ds.index.set_outcome(eid, "failure")
    ep = rig.ds.index.episode(eid)
    return ep, actions_of(ep, path, sha256_file(path))


# ---------------------------------------------------------------- a late tick and its catch-up


@pytest.mark.parametrize("hold_s", [0.00221, 0.003, 0.0035, 0.0045, 0.005, 0.0053, 0.0005, 0.000001])
def test_a_recorded_gap_whole_steps_do_not_fit_runs_finer_never_coarser(hold_s):
    """B10 round 2: short gaps between whole asset steps were refused. A replayed gap now runs as equal steps no
    longer than the scene's, and the gap is exact."""
    with pytest.raises(SimGenError, match="cannot be applied across"):
        sg._fit_step(hold_s, ASSET_DT)  # what a replay used to do with it
    n, dt = sg._fit_step(hold_s, ASSET_DT, finer_ok=True)
    assert n * dt == pytest.approx(hold_s, rel=1e-12)
    assert dt <= ASSET_DT + 1e-15
    assert n == 1 or dt > ASSET_DT * (n - 1) / n  # the fewest steps that do it


def test_the_control_period_still_fits_the_scene_or_is_refused():
    """Opening a scene is unchanged: the control period must fit whole scene steps within the tolerance."""
    assert sg._fit_step(1 / 50, ASSET_DT) == (10, pytest.approx(ASSET_DT))
    with pytest.raises(SimGenError, match="cannot be applied across"):
        sg._fit_step(0.003, ASSET_DT)


def test_a_late_tick_and_its_catch_up_replay_at_their_recorded_times(monkeypatch):
    """A 30 Hz tick 24 ms late, then the catch-up 3 ms after it: replayed, not refused, every gap exact."""
    seen = []
    fit = sg._fit_step

    def spy(hold_s, scene_dt, **kw):
        n, dt = fit(hold_s, scene_dt, **kw)
        seen.append((hold_s, scene_dt, n, dt))
        return n, dt

    monkeypatch.setattr(sg, "_fit_step", spy)
    times = (0, 33_333_333, 90_666_666, 93_666_666, 100_000_000, 133_333_333)
    rolled = sg.replay_actions({"seed": 3}, [HOME] * len(times), hz=30.0, times_ns=times)
    assert [f.time_ns - rolled.frames[0].time_ns for f in rolled.frames] == list(times)
    holds = [h for h, *_ in seen[1:]]  # the first fit is the control period, when the scene is opened
    assert holds == pytest.approx([0.033333333, 0.057333333, 0.003, 0.006333334, 0.033333333, 0.033333333])
    for hold_s, scene_dt, n, dt in seen[1:]:
        assert n * dt == pytest.approx(hold_s, rel=1e-12)
        assert dt <= scene_dt + sg.TIMESTEP_FIT_ATOL_S


def test_a_replay_at_recorded_times_starts_like_the_recording():
    """B10 round 2 measured 0.0133 rad of drift replaying a sim6 run at its recorded times. Most of it was the first
    command, issued at the reset time itself: System 0's speed limit held it at the start, so the replay lagged the
    recording from step 1. It now comes one period after the reset, as recorded, and the replay matches."""
    rolled = next(iter(sg.iter_rollouts([3], steps=8)))
    replay = sg.replay_actions(
        rolled.start, [f.commanded for f in rolled.frames], hz=sg.HZ, times_ns=[f.time_ns for f in rolled.frames]
    )
    assert replay.frames[0].applied == pytest.approx(rolled.frames[0].applied, abs=1e-12)
    for got, want in zip(replay.frames, rolled.frames):
        assert got.state == pytest.approx(want.state, abs=1e-12)


# ---------------------------------------------------------------- reproduced needs the recorded joints


def test_a_failure_that_tracks_its_recorded_joints_reproduces_and_reports_it(rig):  # noqa: F811
    ep, recorded = _failure(rig)
    assert len(recorded.states) == len(recorded.actions)
    result = reproduce(
        rig.scene,
        rig.state,
        ep,
        recorded.actions,
        twin_id=rig.twin.id,
        hz=recorded.hz,
        times_ns=recorded.times_ns,
        station_id=rig.station.id,
        states=recorded.states,
    )
    assert result.reproduced is True and result.reason == ""
    assert result.tracking.max_rad < 1e-9 and result.tracking.ok
    body = result.to_dict()["tracking"]
    assert body["limit_rad"] == TRACKING_LIMIT_RAD and body["ok"] is True
    assert "tracking: max 0.0000 rad" in result.text()


def test_a_failure_whose_replay_drifts_from_the_recorded_joints_is_not_reproduced(rig):  # noqa: F811
    """B10 round 2: reproduced only meant the replay also failed. Seed 0 succeeded on the asset and failed on the
    stand-in L2 twin, 0.066 rad off the recorded gripper; that is a different episode, not the failure again."""
    ep, recorded = _failure(rig)
    drifted = [(*s[:5], s[5] + 0.066) if i == 5 else s for i, s in enumerate(recorded.states)]
    result = reproduce(
        rig.scene,
        rig.state,
        ep,
        recorded.actions,
        twin_id=rig.twin.id,
        hz=recorded.hz,
        times_ns=recorded.times_ns,
        station_id=rig.station.id,
        states=drifted,
    )
    assert result.replay_succeeded is False  # the replay failed, as the episode did
    assert result.reproduced is False
    assert result.tracking.joint == "gripper" and result.tracking.step == 5
    assert result.tracking.max_rad == pytest.approx(0.066, abs=1e-6)
    assert "did not track the recorded joint states: gripper was 0.0660 rad off at step 5" in result.reason
    assert result.to_dict()["tracking"]["ok"] is False


@pytest.mark.parametrize(
    "states,match",
    [
        (None, "has no recorded joint states"),
        ([], "has no recorded joint states"),
        ([HOME], "1 recorded joint states for 2 actions"),
        ([HOME, HOME[:5]], "recorded joint state 1 is not 6 finite numbers"),
        ([HOME, (*HOME[:5], float("nan"))], "recorded joint state 1 is not 6 finite numbers"),
        ([HOME, ("a",) * 6], "recorded joint state 1 is not numbers"),
    ],
)
def test_missing_or_bad_recorded_joints_are_refused_before_motion(states, match, monkeypatch):
    scene, state = _l3()
    called = []
    monkeypatch.setattr(sg, "replay_actions", lambda *a, **k: called.append(1))
    ep = SimpleNamespace(
        id="ep_t2", outcome="failure", station_id="sta_sim", initial_condition=InitialCondition(seed=3)
    )
    with pytest.raises(ReproduceRefused, match=match):
        reproduce(
            scene,
            state,
            ep,
            [HOME, HOME],
            twin_id="tw_t2",
            hz=50.0,
            station_id="sta_sim",
            asset_pins=assets.pins(),
            states=states,
        )
    assert called == []


def _session(path, names, *, first_state_late=False):
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        started_at_ns=1_000,
    )
    w = SessionWriter(path, meta, clock_ns=lambda: 1_000)
    w.add_arm("follower", list(names), 30)
    eid = new_id("ep")
    t0 = 1_000_000
    w.begin_episode(eid, source="sim", t_ns=t0, initial_condition={"seed": 3})
    for i in range(3):
        t = t0 + i * 33_333_333
        if i or not first_state_late:
            w.joint_states("follower", t, list(HOME), [0.0] * 6)
        w.action_commanded("follower", t, list(HOME))
        w.action_applied("follower", t, list(HOME))
        w.control_step("follower", t, i, control_source="policy", takeover_phase="autonomous", applied_time_ns=t)
    w.end_episode(t_ns=t0 + 2 * 33_333_333)
    w.close()
    return meta.session_id, eid


def test_actions_of_reads_the_recorded_joints_and_refuses_gaps_and_other_names(tmp_path):
    from rplat.data.index import Index

    index = Index(tmp_path / "index")
    good = tmp_path / "good.mcap"
    _sid, eid = _session(good, JOINTS)
    index.ingest(good)
    rec = actions_of(index.episode(eid), good, sha256_file(good))
    assert rec.states == (tuple(HOME),) * 3

    late = tmp_path / "late.mcap"
    _sid, eid = _session(late, JOINTS, first_state_late=True)
    index.ingest(late)
    with pytest.raises(ReproduceRefused, match="no recorded joint state at or before commanded action 0"):
        actions_of(index.episode(eid), late, sha256_file(late))

    other = tmp_path / "other.mcap"
    _sid, eid = _session(other, [f"j{i}" for i in range(6)])
    index.ingest(other)
    with pytest.raises(ReproduceRefused, match="joint states are named"):
        actions_of(index.episode(eid), other, sha256_file(other))


# ---------------------------------------------------------------- the station is always checked


@pytest.mark.parametrize(
    "ep_station,twin_station,match",
    [
        (None, None, "records no station"),
        ("", None, "records no station"),
        ("  ", "sta_sim", "records no station"),
        (None, "sta_sim", "records no station"),
        ("sta_sim", None, "twin station was not given"),
        ("sta_sim", " ", "twin station was not given"),
        ("sta_bench", "sta_sim", "not the twin's station"),
    ],
)
def test_an_episode_and_twin_station_are_always_checked(ep_station, twin_station, match, monkeypatch):
    """B10 round 2: a stand-in episode with no station and no twin station passed through to the replay."""
    scene, state = _l3()
    called = []
    monkeypatch.setattr(sg, "replay_actions", lambda *a, **k: called.append(1))
    ep = SimpleNamespace(
        id="ep_t2", outcome="failure", station_id=ep_station, initial_condition=InitialCondition(seed=3)
    )
    with pytest.raises(ReproduceRefused, match=match):
        reproduce(
            scene,
            state,
            ep,
            [HOME, HOME],
            twin_id="tw_t2",
            hz=50.0,
            station_id=twin_station,
            asset_pins=assets.pins(),
            states=[HOME, HOME],
        )
    assert called == []


@pytest.mark.parametrize("bad", [True, False, -1, 1.0, "2", None])
def test_whole_refuses_what_is_not_a_whole_number(bad):
    with pytest.raises(SimGenError, match="whole number"):
        sg._whole(bad, "count", 0)
    assert sg._whole(3, "count", 0) == 3
