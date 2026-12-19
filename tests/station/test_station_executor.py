"""Chunk executor parts on their own: rows to joint targets, observations by spec, row picking and resets."""

import threading
import time

import numpy as np
import pytest
from loop_kit import ROLE, Counting

from rplat import slots
from rplat.schema import ActionPart, ActionSpec, ObservationPart
from rplat.station.executor import ActionMap, ChunkExecutor, LoadRefused, ObservationSource, PolicyError, Sample

J = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@pytest.fixture(scope="module")
def eq():
    return _sim_eq()


def _sim_eq():
    r = slots.create("robot", "sim6", role=ROLE)
    return r.equipment()


def spec(*parts):
    return ActionSpec(parts=[ActionPart(arm=ROLE, units="rad", **p) for p in parts])


def test_absolute_delta_and_velocity_columns(eq):
    m = ActionMap(
        spec(
            dict(space="joint_position", reference="absolute", components=J[:3]),
            dict(space="joint_position", reference="delta", components=J[3:5]),
            dict(space="joint_velocity", reference="absolute", components=J[5:]),
        ),
        eq,
    )
    anchor, prev = np.full(6, 1.0), np.full(6, 2.0)
    out = m.target([0.1, 0.2, 0.3, 0.5, -0.5, 4.0], anchor=anchor, prev=prev, period_s=0.02)
    assert np.allclose(out, [0.1, 0.2, 0.3, 1.5, 0.5, 2.08])


def test_a_joint_no_column_drives_fails_closed(eq):
    with pytest.raises(LoadRefused, match="no action column drives"):
        ActionMap(spec(dict(space="joint_position", reference="absolute", components=J[:5])), eq)


def test_ee_pose_and_unknown_arms_are_refused(eq):
    with pytest.raises(LoadRefused, match="inverse kinematics"):
        ActionMap(
            ActionSpec(
                parts=[
                    ActionPart(
                        arm=ROLE,
                        space="ee_pose",
                        reference="absolute",
                        units="m",
                        components=("x", "y", "z", "qw", "qx", "qy", "qz"),
                        rotation_form="quat_wxyz",
                        frame=f"{ROLE}/base",
                    )
                ]
            ),
            eq,
        )
    with pytest.raises(LoadRefused, match="drives arm 'leader'"):
        ActionMap(
            ActionSpec(
                parts=[
                    ActionPart(arm="leader", space="joint_position", reference="absolute", units="rad", components=J)
                ]
            ),
            eq,
        )


def joint_part(history=1):
    return ObservationPart(key=f"{ROLE}/joint_states", kind="joint_state", role=ROLE, shape=(6,), history=history)


def test_observations_come_only_from_what_the_station_records(eq):
    for bad in (
        ObservationPart(key="ball", kind="object_pose", role="ball", shape=(7,)),
        ObservationPart(key="truth", kind="joint_state", role="ball", shape=(6,)),
        ObservationPart(key="cam_top", kind="image", role="cam_top", shape=(120, 160, 3)),
    ):
        with pytest.raises(LoadRefused, match="not recorded"):
            ObservationSource((joint_part(), bad), eq, {"cam_overhead": (120, 160, 3)}, 0.02)
    with pytest.raises(LoadRefused, match="shape"):
        ObservationSource(
            (ObservationPart(key="cam", kind="image", role="cam_overhead", shape=(10, 10, 3)),),
            eq,
            {"cam_overhead": (120, 160, 3)},
            0.02,
        )


def test_history_never_reaches_back_into_the_episode_before(eq):
    src = ObservationSource((joint_part(history=3),), eq, {}, 0.02)
    for i in range(5):
        src.push({ROLE: Sample(np.full(6, float(i)), ("/j", i, i))}, {})
    inp, used = src.build(0)
    assert inp.observations[f"{ROLE}/joint_states"][:, 0].tolist() == [2.0, 3.0, 4.0]
    assert [u[2] for u in used] == [2, 3, 4]
    src.reset()
    with pytest.raises(PolicyError, match="no sample"):
        src.build(0)
    src.push({ROLE: Sample(np.full(6, 9.0), ("/j", 9, 9))}, {})
    inp, _ = src.build(0)
    assert inp.observations[f"{ROLE}/joint_states"][:, 0].tolist() == [9.0, 9.0, 9.0]  # padded with this episode


class Clock:
    def __init__(self):
        self.ns = 0

    def __call__(self):
        return self.ns


def executor(policy, clock, **kw):
    return ChunkExecutor(
        policy,
        ActionMap(policy.action_spec(), _sim_eq()),
        steps_per_call=kw.pop("spc", 5),
        period_s=0.02,
        clock_ns=clock,
        threaded=kw.pop("threaded", False),
        **kw,
    )


def inp(policy):
    from rplat.slots import PolicyInput

    return PolicyInput(observations={f"{ROLE}/joint_states": np.zeros(6)})


def test_rows_follow_time_and_a_chunk_past_its_horizon_is_stale_not_run():
    p, clk = Counting(horizon=10), Clock()
    ex = executor(p, clk, sim_latency_s=0.0)
    prev = np.zeros(6)
    ex.request(inp(p), obs_ns=0, anchor=prev, consumed=())
    pk = ex.pick(60_000_000, 60_000_000, prev=prev)  # three periods after the observation: row 3
    assert pk.offset == 3 and pk.target is not None and not pk.flags
    pk = ex.pick(200_000_000, 200_000_000, prev=prev)  # row 10 of a 10 row chunk
    assert pk.target is None and pk.flags == ("stale",) and pk.offset == 10 and pk.stale_call is not None
    again = ex.pick(220_000_000, 220_000_000, prev=prev)
    assert again.flags == ("stale",) and again.stale_call is None  # reported once


def test_a_chunk_runs_late_past_its_steps_until_the_next_arrives():
    p, clk = Counting(horizon=10), Clock()
    ex = executor(p, clk, spc=2)
    prev = np.zeros(6)
    ex.request(inp(p), obs_ns=0, anchor=prev, consumed=())
    flags = [ex.pick(t * 20_000_000, t * 20_000_000, prev=prev).flags for t in range(1, 5)]
    assert flags == [(), (), ("late",), ("late",)]
    assert ex.due()


def test_a_chunk_is_not_used_before_its_reply_time():
    p, clk = Counting(horizon=10), Clock()
    ex = executor(p, clk, sim_latency_s=0.05)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    assert ex.pick(20_000_000, 20_000_000, prev=np.zeros(6)).target is None
    assert ex.pick(60_000_000, 60_000_000, prev=np.zeros(6)).offset == 3


def test_a_failed_call_raises_on_the_tick_that_would_use_it():
    class Broken(Counting):
        def infer(self, inp):
            raise RuntimeError("boom")

    p, clk = Broken(), Clock()
    ex = executor(p, clk)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    with pytest.raises(PolicyError, match="boom"):
        ex.pick(20_000_000, 20_000_000, prev=np.zeros(6))


def test_a_short_horizon_or_wrong_columns_are_refused():
    p, clk = Counting(horizon=5), Clock()
    ex = executor(p, clk, spc=5)
    ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    with pytest.raises(PolicyError, match="too short"):
        ex.pick(20_000_000, 20_000_000, prev=np.zeros(6))


def test_reset_waits_for_a_call_in_flight_and_drops_its_reply_from_picking():
    gate = threading.Event()

    class Slow(Counting):
        def infer(self, inp):
            gate.wait(5)
            return super().infer(inp)

    p = Slow()
    ex = executor(p, time.monotonic_ns, threaded=True)
    try:
        ex.request(inp(p), obs_ns=time.monotonic_ns(), anchor=np.zeros(6), consumed=())
        assert ex.in_flight
        threading.Timer(0.05, gate.set).start()
        ex.reset()  # waits for the call, then resets the policy
        assert p.resets == 1 and p.calls == 0
        assert not ex.in_flight
        handed = ex.arrived()  # still handed over, to be recorded (PR 26 round 3)
        assert len(handed) == 1 and handed[0].chunk is not None
        assert not ex.arrived()  # once: never handed twice (round 5, no retries)
        now = time.monotonic_ns()
        assert ex.pick(now, now, prev=np.zeros(6)).target is None  # but never picked: the old episode's chunk is gone
    finally:
        gate.set()
        ex.close()


def test_one_call_at_a_time():
    gate = threading.Event()

    class Slow(Counting):
        def infer(self, inp):
            gate.wait(5)
            return super().infer(inp)

    p = Slow()
    ex = executor(p, time.monotonic_ns, threaded=True)
    try:
        ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
        with pytest.raises(PolicyError, match="already running"):
            ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    finally:
        gate.set()
        ex.close()
