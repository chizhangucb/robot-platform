"""PR 26 review round 1: each finding and each reviewer probe as a test."""

import threading
import time

import numpy as np
import pytest
from loop_kit import RATE, ROLE, Counting, rig, topic
from test_station_executor import Clock, _sim_eq, executor, inp, joint_part

from rplat.adapters.robot.sim6 import HOME
from rplat.safety import reset_stations
from rplat.schema import ActionChunk, InitialCondition, ObservationPart, PredictedFrame, PredictedStates
from rplat.slots import Observation
from rplat.station.executor import LoadRefused, ObservationSource, PolicyError, Sample
from rplat.station.startpose import StartPoseBlocked

H, DT = 10, 20_000_000  # rows per chunk, ns per row (50 Hz)


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def ic():
    return InitialCondition(seed=0, arm_start={ROLE: list(HOME)})


# ---------------------------------------------------------------- 1. rows by issue time, never past their deadline


def test_a_late_wake_judges_the_row_by_when_it_wakes_not_by_its_schedule():
    p, clk = Counting(horizon=H), Clock()
    ex = executor(p, clk)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    # scheduled for row 9, woke at row 10 and 11: past the chunk's end, so nothing runs
    for now in (200_000_000, 220_000_000):
        pk = ex.pick(180_000_000, now, prev=np.zeros(6))
        assert pk.target is None and pk.flags == ("stale",) and pk.offset >= H
    # scheduled for row 8, woke three horizons later
    p, clk = Counting(horizon=H), Clock()
    ex = executor(p, clk)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    pk = ex.pick(8 * DT, 30 * DT, prev=np.zeros(6))
    assert pk.target is None and pk.flags == ("stale",)


def test_the_last_row_runs_until_half_a_row_after_its_time_and_not_after():
    p, clk = Counting(horizon=H), Clock()
    ex = executor(p, clk)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    edge = round((H - 0.5) * DT)
    pk = ex.pick(edge - 1, edge - 1, prev=np.zeros(6))
    assert pk.offset == H - 1 and pk.target is not None and pk.deadline_ns == edge
    pk = ex.pick(edge, edge, prev=np.zeros(6))
    assert pk.target is None and pk.flags == ("stale",)


def test_a_chunk_arriving_at_its_last_rows_deadline_never_runs():
    p, clk = Counting(horizon=H), Clock()
    ex = executor(p, clk, sim_latency_s=(H - 0.5) * DT / 1e9)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    t = round((H - 0.5) * DT)
    pk = ex.pick(t, t, prev=np.zeros(6))
    assert pk.target is None and pk.flags == ("stale",)


def test_a_row_whose_deadline_passes_before_the_command_is_held_not_sent(tmp_path):
    # the clock jumps 15 ms between picking a row and sending it: past the row's deadline (10 ms after its time)
    r = rig(tmp_path, Counting(), episode_s=0.3)
    pick = r.loop.executor.pick

    def slow_pick(*a, **kw):
        out = pick(*a, **kw)
        if r.loop.executor._current is not None:
            r.clock.tick(0.015)
        return out

    r.loop.executor.pick = slow_pick
    r.loop.run_episode(ic())
    r.writer.close()
    frames = [f for f in r.read().frames() if f.control_source == "policy"]
    assert frames and all("stale" in f.flags for f in frames)
    for prev, f in zip(frames, frames[1:]):
        assert np.allclose(f.commanded, prev.applied)  # a hold, not the row


def _row_windows_hold(path):
    """Every executed policy row was issued inside its window: within half a row of its time."""
    from rplat.data import msgs
    from rplat.data.session import SessionReader

    rd = SessionReader(path)
    row0 = {e["data"]["policy_call_id"]: e["data"]["t_row0_ns"] for e in rd.events() if e["type"] == "first_chunk"}
    chunks = {m.data["policy_call_id"]: m.data for m in rd.messages(["/policy/chunk"])}
    checked = 0
    for m in rd.messages([f"/arm/{ROLE}/control_step"]):
        d = m.data
        if d["control_source"] != "policy" or "stale" in d["flags"]:
            continue
        c = chunks[d["policy_call_id"]]
        t0 = row0.get(d["policy_call_id"], msgs.stamp_ns(c["header"]["stamp"]))
        dt = c["dt"] * 1e9
        assert d["chunk_offset"] < c["horizon"]
        assert m.log_time_ns <= t0 + (d["chunk_offset"] + 0.5) * dt, (d["step"], d["chunk_offset"])
        checked += 1
    return checked


def test_real_clock_a_loop_that_wakes_late_never_runs_a_row_past_its_time(tmp_path):
    from rplat import slots
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.safety import System0
    from rplat.schema import new_id
    from rplat.station.limits import limits_from_profile, safety_profile
    from rplat.station.loop import ControlLoop, LoopSettings, RealClock, checkpoint_for

    clock = RealClock()
    robot = slots.create("robot", "sim6", role=ROLE, control_hz=RATE, clock=clock.seconds)
    robot.connect()
    profile = safety_profile(robot.equipment(), {"safe_pose": HOME})
    path = tmp_path / "late.mcap"
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        planner_adapter="none",
        started_at_ns=clock.mono_ns() + clock.offset_ns,
    )
    w = SessionWriter(path, meta, clock_ns=lambda: clock.mono_ns() + clock.offset_ns)
    s0 = System0(
        robot,
        limits_from_profile(profile, robot.equipment()),
        station_id=meta.station_id,
        workspace_id=meta.workspace_id,
    )
    pol = Counting(horizon=H)
    ck = checkpoint_for(pol, "test", 5, task_id=new_id("task"), workspace_id=meta.workspace_id)
    loop = ControlLoop(
        robot=robot,
        system0=s0,
        policy=pol,
        writer=w,
        profile=profile,
        clock=clock,
        checkpoint=ck,
        settings=LoopSettings(rate_hz=RATE, steps_per_call=5, episode_s=1.5),
        threaded=True,
    )
    loop.setup()
    sleep, n = clock.sleep_until, {"k": 0}

    def oversleep(t_ns):  # every 7th wait wakes 13 ms late, every 23rd 250 ms late (past a whole chunk)
        sleep(t_ns)
        n["k"] += 1
        if n["k"] % 23 == 0:
            time.sleep(0.25)
        elif n["k"] % 7 == 0:
            time.sleep(0.013)

    clock.sleep_until = oversleep
    try:
        res = loop.run_episode(ic())
    finally:
        loop.close()
        w.close()
    assert res.end_reason == "finished"
    assert _row_windows_hold(path) > 20
    from rplat.data.session import SessionReader

    flags = [f.flags for f in SessionReader(path).frames() if f.control_source == "policy"]
    assert any("stale" in f for f in flags)  # the long oversleeps left chunks with no row for now


# ---------------------------------------------------------------- 2. per-call in-flight tracking


def test_a_finished_call_cannot_mark_a_newer_call_done():
    old_done, let_old_finish_up, second_started, let_second_finish = (threading.Event() for _ in range(4))
    seen = {}

    class Slow(Counting):
        def infer(self, inp):
            if self.calls == 1:
                second_started.set()
                assert let_second_finish.wait(5)
            return super().infer(inp)

        def reset(self):
            seen["reset_during_infer"] = second_started.is_set() and not let_second_finish.is_set()
            super().reset()

    p = Slow()
    ex = executor(p, time.monotonic_ns, threaded=True)
    run = ex._run

    def paused_run(call, i):  # the old job finishes its call, then its worker pauses before returning
        run(call, i)
        if call.index == 0:
            old_done.set()
            assert let_old_finish_up.wait(5)

    ex._run = paused_run
    try:
        ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
        assert old_done.wait(5)
        ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
        let_old_finish_up.set()
        assert second_started.wait(5)
        assert ex.in_flight and ex.wait(0.01) is False  # the second call is outstanding
        threading.Timer(0.1, let_second_finish.set).start()
        ex.reset()  # waits for the second call
        assert seen["reset_during_infer"] is False
        assert p.calls == 0
        ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
        assert ex.wait(5)
        assert ex.arrived()[-1].chunk.row(0)[5] == pytest.approx(0.01)  # the new episode counts from one
    finally:
        let_old_finish_up.set()
        let_second_finish.set()
        ex.close()


# ---------------------------------------------------------------- 3. start pose re-checked before the first command


def test_an_arm_pushed_off_the_start_pose_while_the_first_call_runs_blocks_the_episode(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.1, sim_latency_s=0.2)
    observe = r.robot.observe
    pushed = {}

    def displaced():
        obs = observe()
        q = np.asarray(obs.joints, float).copy()
        if "at" in pushed and r.clock.mono_ns() >= pushed["at"]:
            q[0] += 0.2  # a push while the first call runs
        return Observation(t=obs.t, joints=q, extra=obs.extra)

    req = r.loop.executor.request

    def request(*a, **kw):
        pushed.setdefault("at", r.clock.mono_ns() + 60_000_000)
        return req(*a, **kw)

    r.loop.executor.request = request
    r.robot.observe = displaced
    with pytest.raises(StartPoseBlocked):
        r.loop.run_episode(ic())
    r.writer.close()
    ev = r.read().events()
    assert not [e for e in ev if e["type"] == "episode_start"]
    assert not [f for f in r.read().frames() if f.control_source == "policy"]


# ---------------------------------------------------------------- 4. chunk dt and horizon match the checkpoint


def test_a_chunk_whose_dt_differs_from_the_checkpoint_is_refused():
    class BigDt(Counting):
        def infer(self, i):
            c = super().infer(i)
            return ActionChunk(names=c.names, horizon=c.horizon, dt=10.0, data=c.data)

    p, clk = BigDt(horizon=H), Clock()
    ex = executor(p, clk, dt=1 / RATE, horizon=H)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    with pytest.raises(PolicyError, match="execution dt"):
        ex.pick(100 * DT, 100 * DT, prev=np.zeros(6))


def test_a_chunk_whose_horizon_differs_from_the_checkpoint_is_refused():
    p, clk = Counting(horizon=12), Clock()
    ex = executor(p, clk, dt=1 / RATE, horizon=H)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    with pytest.raises(PolicyError, match="horizon 12 differs"):
        ex.pick(DT, DT, prev=np.zeros(6))


def test_the_loop_checks_chunks_against_its_checkpoint(tmp_path):
    class BigDt(Counting):
        def infer(self, i):
            c = super().infer(i)
            return ActionChunk(names=c.names, horizon=c.horizon, dt=10.0, data=c.data)

    r = rig(tmp_path, BigDt())
    with pytest.raises(PolicyError, match="execution dt"):
        r.loop.run_episode(ic())


def test_a_chunk_dt_of_zero_or_nan_cannot_be_made():
    for bad in (0.0, -0.02, float("nan")):
        with pytest.raises(ValueError):
            ActionChunk(names=("a",), horizon=1, dt=bad, data=(0.0,))


# ---------------------------------------------------------------- 5. predicted futures recorded


class Futures(Counting):
    CAPABILITIES = Counting.CAPABILITIES | {"predicted_futures"}
    role = "cam_overhead"

    def infer(self, i):
        ch = super().infer(i)
        return ch.model_copy(
            update={
                "predicted_states": PredictedStates(names=ch.names, horizon=ch.horizon, dt=ch.dt, data=ch.data),
                "predicted_frames": (PredictedFrame(role=self.role, offset=1, format="png", data=b"fake"),),
            }
        )


def test_predicted_states_and_frames_are_recorded_under_their_call(tmp_path):
    r = rig(tmp_path, Futures(), episode_s=0.2, sensors=True)
    r.loop.run_episode(ic())
    r.writer.close()
    rd = r.read()
    chunks = {m.data["policy_call_id"]: m for m in topic(rd, "/policy/chunk")}
    states = topic(rd, "/policy/predicted_states")
    frames = topic(rd, "/policy/predicted/cam_overhead/image")
    assert chunks and len(states) == len(chunks) == len(frames)
    for s in states:
        c = chunks[s.data["policy_call_id"]]
        assert s.log_time_ns == c.log_time_ns and s.data["data"] == c.data["data"]
    assert {f.data["policy_call_id"] for f in frames} == set(chunks)
    assert all(f.data["offset"] == 1 and bytes(f.data["data"]) == b"fake" for f in frames)


def test_futures_from_a_policy_that_does_not_declare_them_are_refused(tmp_path):
    class Quiet(Futures):
        CAPABILITIES = Counting.CAPABILITIES

    r = rig(tmp_path, Quiet(), sensors=True)
    with pytest.raises(PolicyError, match="does not declare predicted_futures"):
        r.loop.run_episode(ic())


def test_a_predicted_frame_for_a_camera_the_station_lacks_is_refused(tmp_path):
    class Elsewhere(Futures):
        role = "cam_ceiling"

    r = rig(tmp_path, Elsewhere(), sensors=True)
    with pytest.raises(PolicyError, match="cam_ceiling"):
        r.loop.run_episode(ic())


# ---------------------------------------------------------------- 6. the instruction only for a language part


def test_the_instruction_goes_only_to_a_policy_that_reads_language():
    blind = ObservationSource((joint_part(),), _sim_eq(), {}, 0.02, instruction="put the ball in the tray")
    blind.push({ROLE: Sample(np.zeros(6), ("/j", 0, 0))}, {})
    assert blind.build(0)[0].instruction == ""
    lang = ObservationPart(key="instruction", kind="language")
    reads = ObservationSource((joint_part(), lang), _sim_eq(), {}, 0.02, instruction="put the ball in the tray")
    reads.push({ROLE: Sample(np.zeros(6), ("/j", 0, 0))}, {})
    assert reads.build(0)[0].instruction == "put the ball in the tray"


# ---------------------------------------------------------------- 7. warm-up and reset every episode


def test_every_episode_warms_the_policy_up_then_resets_it_before_motion(tmp_path):
    p = Counting()
    r = rig(tmp_path, p, episode_s=0.2)
    r.loop.run_episode(ic())
    r.loop.run_episode(ic())
    r.writer.close()
    ev = [e for e in r.read().events() if e["type"] in ("policy_warmup", "motion_started")]
    assert [e["type"] for e in sorted(ev, key=lambda e: e["log_time_ns"])] == ["policy_warmup", "motion_started"] * 2
    assert [e["data"]["episode_index"] for e in ev if e["type"] == "policy_warmup"] == [0, 1]
    assert p.resets == 2


# ---------------------------------------------------------------- reviewer probes: limits and store aliases


def test_the_loop_refuses_a_profile_other_than_the_one_system0_runs(tmp_path):
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.schema import new_id
    from rplat.station.limits import safety_profile
    from rplat.station.loop import ControlLoop

    r = rig(tmp_path, Counting(), episode_s=0.2)
    strict = safety_profile(r.robot.equipment(), {"safe_pose": HOME, "max_speed": 0.01})
    sm = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
    )
    w = SessionWriter(tmp_path / "strict.mcap", sm, clock_ns=r.loop._now)
    with pytest.raises(LoadRefused, match="other limits"):
        ControlLoop(
            robot=r.robot,
            system0=r.s0,
            policy=r.loop.policy,
            writer=w,
            profile=strict,
            settings=r.loop.settings,
            clock=r.clock,
            checkpoint=r.loop.checkpoint,
            threaded=False,
        )
    w.close()
