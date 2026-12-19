"""The GR00T client (B03) against the fake GR00T server: what crosses GR00T's wire is checked, bound to its call and
to the served model, sized before any parse, and every bad answer refused by name, never turned into a chunk. All
over ipc sockets (the suite blocks TCP)."""

import io
import shutil
import tempfile
from pathlib import Path

import msgpack
import numpy as np
import pytest
from fake_servers.gr00t_server import FakeGr00tServer

from rplat import slots
from rplat.adapters.policy import gr00t
from rplat.adapters.policy.gr00t import Gr00tPolicy
from rplat.adapters.policy.http import RemotePolicyError, RemoteTimeout, ReplyTooLarge, ServerRefused, WrongReply
from rplat.slots import PolicyInput

KEYS = {"follower/joint_states": "state.arm"}
ACTION_KEYS = [["arm", 5], ["gripper", 1]]


def scripted(shift=0.0):
    p = slots.create("policy", "scripted", waypoints=[[shift] * 6, [0.3] * 6], speed=0.5)
    p.load(None)
    return p


def settings(p, keys=KEYS, **kw):
    return {
        "observation_spec": p.observation_spec(),
        "action_spec": p.action_spec(),
        "horizon": p.horizon,
        "dt": getattr(p, "dt", 0.05),
        "keys": keys,
        "action_keys": ACTION_KEYS,
        "timeout_s": 0.5,
        **kw,
    }


def state(x=0.0):
    return PolicyInput(observations={"follower/joint_states": np.full(6, x, dtype=np.float32)}, time_ns=1)


@pytest.fixture(params=["nd", "as_npy"])
def served(request):
    with FakeGr00tServer(scripted(), KEYS, ACTION_KEYS, encoding=request.param) as server:
        yield server


@pytest.fixture
def client(served):
    c = Gr00tPolicy.connect(served.url, **settings(served.policy))
    yield c
    c.close()


@pytest.fixture
def short_dir():
    d = Path(tempfile.mkdtemp(prefix="rpg-"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- what a good server gives


def test_a_chunk_is_the_policys_with_the_checkpoints_timing(served, client):
    want = scripted().infer(state())
    got = client.infer(state())
    assert got.dt == want.dt and got.horizon == 10 and got.names == want.names
    assert np.allclose(got.data, want.data, atol=1e-6)  # GR00T actions are float32
    assert client.identity == served.identity and client.server_version == "fake_gr00t/1"
    assert client.loaded["modality"]["action"]["modality_keys"] == ["arm", "gripper"]


def test_reset_reaches_the_server_and_clears_its_state(served, client):
    a = client.infer(state())
    client.infer(state(0.2))
    resets = served.resets
    client.reset()
    assert served.resets == resets + 1
    assert client.infer(state()) == a


# ---------------------------------------------------------------- profile, pins, modality config, reconnects


def test_a_server_as_shipped_without_rplat_info_is_refused_by_name():
    with FakeGr00tServer(scripted(), KEYS, ACTION_KEYS, profile=False) as server:
        with pytest.raises(ServerRefused, match="rplat_info.*NEEDS"):
            Gr00tPolicy.connect(server.url, **settings(server.policy))
        assert server.calls == 0


@pytest.mark.parametrize(
    "pin, match", [({"identity": "artifact:" + "a" * 64}, "identity"), ({"server_version": "fake_gr00t/2"}, "version")]
)
def test_a_pinned_identity_or_version_that_differs_is_refused(served, pin, match):
    with pytest.raises(ServerRefused, match=match):
        Gr00tPolicy.connect(served.url, **settings(served.policy, **pin))
    assert served.calls == 0


def _mc(**change):
    base = {
        "state": {"modality_keys": ["arm"], "delta_indices": [0]},
        "action": {"modality_keys": ["arm", "gripper"], "delta_indices": list(range(10))},
    }
    base.update(change)
    return {k: {"__ModalityConfig__": True, "as_json": v} for k, v in base.items() if v is not None}


@pytest.mark.parametrize(
    "mc, match",
    [
        (_mc(action={"modality_keys": ["gripper", "arm"], "delta_indices": list(range(10))}), "action keys"),
        (_mc(action={"modality_keys": ["arm", "gripper"], "delta_indices": list(range(16))}), "horizon"),
        (_mc(action=None), "action keys are None"),
        (_mc(state={"modality_keys": ["other"], "delta_indices": [0]}), "no state key 'arm'"),
        (_mc(state={"modality_keys": ["arm"], "delta_indices": [-1, 0]}), "takes 2 steps"),
        (_mc(state={"modality_keys": "arm", "delta_indices": [0]}), "no modality_keys"),
        ({"error": "boom"}, "boom"),
        ([1], "not a map"),
    ],
)
def test_a_modality_config_that_does_not_fit_the_config_is_refused(served, mc, match):
    served.modality_override = mc
    with pytest.raises(ServerRefused, match=match):
        Gr00tPolicy.connect(served.url, **settings(served.policy))
    assert served.calls == 0


def test_what_the_handshake_checked_is_hashed_and_a_value_that_cannot_be_hashed_is_refused(served):
    c = Gr00tPolicy.connect(served.url, **settings(served.policy))
    first = c.loaded["handshake_sha256"]
    c.close()
    served.info_extra = {"note": "same model"}
    c = Gr00tPolicy.connect(served.url, **settings(served.policy))
    assert c.loaded["handshake_sha256"] != first
    c.close()
    served.info_extra = {"blob": b"\x00"}
    with pytest.raises(ServerRefused, match="not plain data"):
        Gr00tPolicy.connect(served.url, **settings(served.policy))


def test_a_reply_from_another_identity_is_refused_and_so_is_the_next_connection(served, client):
    client.infer(state())
    served.identity = "artifact:" + "b" * 64  # the server now serves something else
    with pytest.raises(WrongReply, match="identity"):
        client.infer(state())
    calls = served.calls
    with pytest.raises(WrongReply, match="new connection"):
        client.infer(state())
    assert served.calls == calls  # no get_action on a connection whose handshake differs


def test_a_restarted_server_serving_another_policy_never_answers_a_call(short_dir):
    url = f"ipc://{short_dir}/g.sock"
    first = FakeGr00tServer(scripted(), KEYS, ACTION_KEYS, address=url).start()
    c = Gr00tPolicy.connect(url, **settings(first.policy))
    try:
        c.infer(state())
        first.close()
        with FakeGr00tServer(scripted(shift=0.2), KEYS, ACTION_KEYS, address=url) as second:
            with pytest.raises((RemoteTimeout, WrongReply)):  # the old socket never reconnects underneath
                c.infer(state())
            with pytest.raises(WrongReply, match="new connection"):
                c.infer(state())
            assert second.calls == 0
    finally:
        c.close()


# ---------------------------------------------------------------- hostile replies


@pytest.mark.parametrize(
    "fault, error, match",
    [
        ("huge", ReplyTooLarge, "before any parse"),
        ("wrong_shape", RemotePolicyError, "shape"),
        ("replay", WrongReply, "answers call"),
        ("stall", RemoteTimeout, "within"),
        ("error", RemotePolicyError, "server failed: fake failure"),
        ("nan", RemotePolicyError, "NaN"),
        ("other_identity", WrongReply, "identity"),
        ("no_echo", WrongReply, "answers call 'None'"),
        ("multipart", RemotePolicyError, "more than one part"),
    ],
)
def test_a_bad_reply_is_refused_by_name_and_the_next_call_works(served, client, fault, error, match):
    first = client.infer(state())
    served.fault, served.stall_s = fault, 0.6  # one REP thread: held this long, then it answers the next request
    with pytest.raises(error, match=match):
        client.infer(state(0.1))
    assert served.fault_sent is not None
    client.reset()
    assert client.infer(state()) == first


def test_an_input_gr00t_cannot_take_is_refused_before_anything_is_sent(served, client):
    calls = served.calls
    with pytest.raises(ValueError):
        client.infer(PolicyInput(observations={"follower/joint_states": np.zeros(5, np.float32)}))
    with pytest.raises(ValueError, match="float32 cannot hold"):
        client.infer(PolicyInput(observations={"follower/joint_states": np.full(6, 1e300)}))
    assert served.calls == calls


def test_video_must_be_uint8():
    p = slots.create("policy", "fake")
    keys = {"follower/joint_states": "state.arm", "cam_top": "video.top", "instruction": "language.task"}
    with FakeGr00tServer(p, keys, ACTION_KEYS) as server:
        c = Gr00tPolicy.connect(server.url, **{**settings(p, keys), "horizon": 4, "dt": 0.05})
        try:
            inp = PolicyInput(
                observations={
                    "follower/joint_states": np.zeros(6, np.float32),
                    "cam_top": np.zeros((48, 64, 3), np.float32),
                },
                instruction="go",
            )
            with pytest.raises(ValueError, match="uint8"):
                c.infer(inp)
            assert server.calls == 0
        finally:
            c.close()


# ---------------------------------------------------------------- the codec


def _npy(a, **kw):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, a, **kw)
    return buf.getvalue()


def _nd(change=None):
    return {b"nd": True, b"type": "<f4", b"kind": b"", b"shape": [2], b"data": b"\0" * 8, **(change or {})}


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"__ndarray_class__": True, "as_npy": _npy(np.array([{}], dtype=object), allow_pickle=True)}, "dtype"),
        ({"__ndarray_class__": True, "as_npy": _npy(np.zeros(2, ">f4"))}, "dtype"),
        ({"__ndarray_class__": True, "as_npy": _npy(np.zeros(2, "<f4"))[:-1]}, "bytes"),
        (
            {"__ndarray_class__": True, "as_npy": b"\x93NUMPY\x01\x00" + (5000).to_bytes(2, "little") + b" " * 5000},
            "header",
        ),
        ({"__ndarray_class__": True}, "malformed"),
        (_nd({b"kind": b"O"}), "object"),
        (_nd({b"type": "|O"}), "dtype"),
        (_nd({b"data": b"\0" * 9}), "bytes"),
        ({**_nd(), b"extra": 1}, "malformed"),
    ],
)
def test_only_checked_arrays_are_decoded(bad, match):
    with pytest.raises(ValueError, match=match):
        gr00t.unpack(msgpack.packb({"a": bad}), max_len=64, what="x")


def test_both_array_forms_fortran_order_scalars_and_modality_configs_decode():
    f = np.asfortranarray(np.arange(6, dtype="<f8").reshape(2, 3))
    got = gr00t.unpack(
        msgpack.packb(
            {
                "f": {"__ndarray_class__": True, "as_npy": _npy(f)},
                "n": {b"nd": True, b"type": "<f4", b"kind": b"", b"shape": [2], b"data": np.ones(2, "<f4").tobytes()},
                "s": {b"nd": False, b"type": "<i8", b"kind": b"", b"data": np.int64(7).tobytes()},
                "m": {"__ModalityConfig__": True, "as_json": '{"modality_keys": ["a"], "delta_indices": [0]}'},
            }
        ),
        max_len=64,
        what="x",
    )
    assert got["f"].tolist() == f.tolist() and got["n"].tolist() == [1.0, 1.0] and got["s"] == 7
    assert got["m"] == {"modality_keys": ["a"], "delta_indices": [0]}


def test_what_the_client_sends_is_what_gr00t_reads():
    sent = msgpack.unpackb(gr00t.pack({"a": np.arange(3, dtype=np.float32)}), raw=False)
    assert sent["a"]["__ndarray_class__"] is True
    assert np.load(io.BytesIO(sent["a"]["as_npy"]), allow_pickle=False).tolist() == [0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match="dtype"):
        gr00t.pack({"a": np.zeros(2, np.complex64)})


# ---------------------------------------------------------------- settings and Ctrl-C


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"keys": {"follower/joint_states": "video.arm"}}, "maps to state"),
        ({"keys": {"follower/joint_states": "arm"}}, "maps to state"),
        ({"keys": {"follower/joint_states": "state."}}, "maps to state"),
        ({"action_keys": [["arm", 5]]}, "sum to 5"),
        ({"action_keys": [["arm", 5], ["arm", 1]]}, "twice"),
        ({"action_keys": [["arm", 5.0], ["gripper", 1]]}, "width"),
        ({"action_keys": "arm"}, "pairs"),
        ({"horizon": 3000}, "cap"),
    ],
)
def test_bad_settings_are_refused_by_name(kw, match):
    with pytest.raises(ValueError, match=match):
        Gr00tPolicy("ipc:///tmp/x.sock", **{**settings(scripted()), **kw})


@pytest.mark.parametrize("url", ["", "tcp://h", "tcp://*:5555", "tcp://h:1/x", "ipc://rel", "ws://h:1", None])
def test_a_url_that_is_not_tcp_or_ipc_is_refused(url):
    with pytest.raises(ValueError, match="url"):
        gr00t.parse_url(url)


def test_nothing_listening_is_a_timeout_not_a_hang(short_dir):
    with pytest.raises(RemoteTimeout, match="no server took"):
        Gr00tPolicy.connect(f"ipc://{short_dir}/none.sock", **settings(scripted()))


def test_ctrl_c_during_the_handshake_closes_the_socket(served, monkeypatch):
    made = []
    real_open = Gr00tPolicy._open

    def interrupted(self, deadline):
        made.append(self)
        real_open(self, deadline)
        raise KeyboardInterrupt

    monkeypatch.setattr(Gr00tPolicy, "_open", interrupted)
    with pytest.raises(KeyboardInterrupt):
        Gr00tPolicy.connect(served.url, **settings(served.policy))
    assert made and made[0]._sock is None and made[0]._ctx is None


# ---------------------------------------------------------------- self-check findings

IDENT = "settings:" + "ab" * 32


def test_an_identity_or_version_with_anything_around_it_is_refused():
    for ident, version in ((IDENT + "\n", "v"), (IDENT, " "), (IDENT, "\n"), (IDENT, "v1\n")):
        with FakeGr00tServer(scripted(), KEYS, ACTION_KEYS, server_version=version) as server:
            server.identity = ident
            with pytest.raises(ServerRefused, match="rplat/identity|server_version"):
                Gr00tPolicy.connect(server.url, **settings(server.policy))
            assert server.calls == 0


@pytest.mark.parametrize("instruction", [float("nan"), None, 3])
def test_an_instruction_that_is_not_text_is_refused_before_anything_is_sent(instruction):
    p = slots.create("policy", "fake")
    keys = {"follower/joint_states": "state.arm", "cam_top": "video.top", "instruction": "language.task"}
    with FakeGr00tServer(p, keys, ACTION_KEYS) as server:
        c = Gr00tPolicy.connect(server.url, **{**settings(p, keys), "horizon": 4, "dt": 0.05})
        try:
            inp = PolicyInput(
                observations={
                    "follower/joint_states": np.zeros(6, np.float32),
                    "cam_top": np.zeros((48, 64, 3), np.uint8),
                },
                instruction=instruction,
            )
            with pytest.raises(ValueError, match="instruction"):
                c.infer(inp)
            assert server.calls == 0
        finally:
            c.close()
