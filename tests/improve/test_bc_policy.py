"""bc_mlp: the artifact is exact bytes, refused when anything is off, and the policy returns absolute rows."""

import struct

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.policy import bc_mlp
from rplat.slots import PolicyInput


def policy(**kw):
    p = slots.create("policy", "bc_mlp", **kw)
    p.load(None)
    return p


def test_the_artifact_round_trips_byte_for_byte(tmp_path):
    p = policy(seed=3)
    a = p.to_bytes()
    q = policy(seed=9)
    q.load_bytes(a)
    assert q.to_bytes() == a and q.artifact_sha256 is not None
    inp = PolicyInput({"follower/joint_states": np.full(6, 0.2)}, time_ns=1)
    assert q.infer(inp) == p.infer(inp)
    path = tmp_path / "m.bcmlp"
    p.save(str(path))
    assert path.read_bytes() == a


def test_the_untrained_default_is_seeded_and_never_has_an_artifact():
    assert policy(seed=1).to_bytes() == policy(seed=1).to_bytes()
    assert policy(seed=1).to_bytes() != policy(seed=2).to_bytes()
    assert policy().artifact_sha256 is None and policy().norm_stats_id is None


def test_rows_are_absolute_positions_around_the_state():
    p = policy(hidden=(8,))
    for a in p.arrays:
        a[...] = 0.0  # the network says "no offset": every row is the state itself
    s = np.array([0.1, -0.2, 0.3, 0.0, 0.5, 0.05])
    ch = p.infer(PolicyInput({"follower/joint_states": s}, time_ns=1))
    assert ch.horizon == 10 and list(ch.names) == p.action_spec().names
    rows = np.asarray(ch.data).reshape(10, 6)
    assert np.allclose(rows, s)


def _with_header(data: bytes, change) -> bytes:
    import json

    (n,) = struct.unpack("<Q", data[8:16])
    h = json.loads(data[16 : 16 + n])
    change(h)
    head = bc_mlp.canonical(h)
    return data[:8] + struct.pack("<Q", len(head)) + head + data[16 + n :]


@pytest.mark.parametrize(
    "bad, why",
    [
        (lambda d: b"NOTBCMLP" + d[8:], "magic"),
        (lambda d: d[:-8], "short"),
        (lambda d: d + b"\0" * 8, "past its last array"),
        (lambda d: d[:16], "length"),
        (lambda d: _with_header(d, lambda h: h.pop("norm")), "missing keys"),
        (lambda d: _with_header(d, lambda h: h.update(extra=1)), "unknown keys"),
        (lambda d: _with_header(d, lambda h: h["norm"].update(state_std=[0.0] * 6)), "<= 0"),
        (lambda d: _with_header(d, lambda h: h.update(horizon=0)), "horizon"),
        (lambda d: _with_header(d, lambda h: h.update(dt=-1)), "dt"),
        (lambda d: _with_header(d, lambda h: h["arrays"][0].update(shape=[6, 63])), "W0"),
        (lambda d: _with_header(d, lambda h: h.update(activation="relu")), "activation"),
        (lambda d: _with_header(d, lambda h: h["norm"].update(stats_id="ns_x")), "both set or both null"),
        (lambda d: _with_header(d, lambda h: h["norm"].update(action_min=[1.0] * 6, action_max=[0.0] * 6)), "above"),
        (lambda d: _with_header(d, lambda h: h["norm"].pop("action_max")), "exactly"),
    ],
)
def test_a_bad_artifact_is_refused_with_the_reason(bad, why):
    data = policy().to_bytes()
    with pytest.raises(ValueError, match=why):
        bc_mlp.read_artifact(bad(data))


def test_nan_weights_are_refused_on_read_and_never_written():
    p = policy()
    data = bytearray(p.to_bytes())
    data[-8:] = struct.pack("<d", float("nan"))
    with pytest.raises(ValueError, match="NaN"):
        bc_mlp.read_artifact(bytes(data))
    p.arrays[0][0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        p.to_bytes()


def test_a_failed_load_keeps_nothing_half_loaded():
    p = policy(seed=4)
    before = p.to_bytes()
    with pytest.raises(ValueError):
        p.load_bytes(b"RPLATBC1" + b"\xff" * 30)
    assert p.to_bytes() == before and p.artifact_sha256 is None


def test_rows_never_go_past_the_action_range_seen_in_training():
    import json

    p = policy(hidden=(4,))
    p.arrays[-1][...] = 50.0  # the network asks for a huge offset on every joint
    data = p.to_bytes()
    lo, hi = [-0.5, -0.4, 0.0, 0.1, -1.0, 0.0], [0.5, 0.4, 1.2, 1.4, 1.0, 0.0]
    q = policy()
    q.load_bytes(_with_header(data, lambda h: h["norm"].update(action_min=lo, action_max=hi)))
    rows = np.asarray(q.infer(PolicyInput({"follower/joint_states": np.zeros(6)}, time_ns=1)).data).reshape(10, 6)
    assert np.allclose(rows, np.array(hi)[None, :])  # held at the top of the range, the gripper exactly at 0
    assert json.loads(json.dumps(q.header["norm"]["action_max"])) == hi
