"""Lesson: step and velocity limits apply to model output, not just scripts (Aftershock dropped this)."""
import numpy as np

from rplat import slots
from rplat.slots import PolicyInput


def test_a_wild_policy_chunk_is_clamped_on_every_step(system0, robot):
    s0 = system0(max_step=0.05)
    lim = s0.limits
    chunk = np.tile(np.asarray(lim.hi) * 5.0, (10, 1))  # a model asking for far past every limit
    s0.start()
    prev = np.asarray(robot.observe().joints, dtype=float)
    for row in chunk:
        st = s0.command(row)
        assert np.all(st.applied <= np.asarray(lim.hi)) and np.all(np.abs(st.applied - prev) <= 0.05 + 1e-12)
        prev = st.applied
    assert s0.counts["step"] + s0.counts["speed"] == 10 and s0.counts["joint"] == 10


def test_policy_chunks_go_through_the_same_limits(system0, robot):
    policy = slots.create("policy", "fake", step=5.0)  # a policy whose every step is far too big
    s0 = system0(max_step=0.01)
    s0.start()
    q = np.asarray(robot.observe().joints, dtype=float)
    inp = PolicyInput(observations={"follower/joint_states": q, "cam_top": np.zeros((48, 64, 3), np.uint8),
                                    "instruction": "go"}, instruction="go")
    chunk = policy.infer(inp)
    rows = np.asarray(chunk.data).reshape(chunk.horizon, len(chunk.names))
    prev = q
    for row in rows:
        st = s0.command(row)
        assert np.all(np.abs(st.applied - prev) <= 0.01 + 1e-12) and not np.array_equal(st.applied, st.commanded)
        prev = st.applied
