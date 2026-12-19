"""C14: the Isaac wire and server, both ends of the link. Everything missing, unknown, NaN or out of turn is refused by
name; a dropped station leaves the arm held where its last step put it."""

import json
import socket
import struct
import threading

import numpy as np
import pytest

from rplat.adapters.robot.sim6 import HOME, NOMINAL_BALL
from rplat.adapters.simulator.fake_isaac import MujocoCellBackend, fake_server
from rplat.adapters.simulator.isaac_lab import _scene_digest, private_socket
from rplat.adapters.simulator.isaac_server import isaac_lab_backend as real
from rplat.adapters.simulator.isaac_server import wire
from rplat.adapters.simulator.isaac_server.server import IsaacServer
from rplat import assets

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SHA = assets.pins()["sim6_cell.xml"]


# ---------------------------------------------------------------- addresses


@pytest.mark.parametrize(
    "addr", ["tcp://127.0.0.1:8900", "tcp://localhost:8901", "tcp://[::1]:8902", "unix:///tmp/x/isaac.sock"]
)
def test_loopback_and_socket_files_are_accepted(addr):
    kind, _ = wire.parse_address(addr)
    assert kind in ("tcp", "unix")


@pytest.mark.parametrize(
    "addr,why",
    [
        ("tcp://10.0.0.5:8900", "only a loopback host"),
        ("tcp://gpu-box.example:8900", "only a loopback host"),
        ("tcp://0.0.0.0:8900", "only a loopback host"),
        ("tcp://127.0.0.1", "nothing more"),
        ("tcp://127.0.0.1:99999", "port"),
        ("tcp://127.0.0.1:8900/x", "nothing more"),
        ("tcp://u:p@127.0.0.1:8900", "nothing more"),
        ("unix://rel/path", "absolute"),
        ("ws://127.0.0.1:1", "scheme"),
        ("", "must be"),
        (None, "must be"),
        (8900, "must be"),
    ],
)
def test_anything_else_is_refused_by_name(addr, why):
    with pytest.raises(ValueError, match=why):
        wire.parse_address(addr)


def test_a_remote_host_is_pointed_at_the_ssh_tunnel():
    with pytest.raises(ValueError, match="ssh -N -L 8900:127.0.0.1:8900"):
        wire.parse_address("tcp://203.0.113.9:8900")


# ---------------------------------------------------------------- frames


def _pair():
    return socket.socketpair()


def test_a_frame_round_trips_every_field():
    a, b = _pair()
    msg = {"wire": 1, "seq": 3, "op": "step", "target": [0.1, -2.5e-17, 1.4], "tick": 9}
    wire.send_frame(a, msg)
    assert wire.read_frame(b) == msg


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nan_or_infinity_is_never_sent(bad):
    with pytest.raises(wire.WireError, match="cannot encode"):
        wire.encode({"op": "step", "target": [bad]})


@pytest.mark.parametrize("body", [b"NaN", b'{"x": Infinity}', b"[1, 2]", b"not json", b"\xff\xfe"])
def test_a_frame_that_breaks_the_rules_is_refused(body):
    a, b = _pair()
    a.sendall(struct.pack(">I", len(body)) + body)
    with pytest.raises(wire.WireError):
        wire.read_frame(b)


@pytest.mark.parametrize("n", [0, wire.MAX_FRAME + 1])
def test_a_frame_length_outside_the_limit_is_refused(n):
    a, b = _pair()
    a.sendall(struct.pack(">I", n))
    with pytest.raises(wire.WireError, match="outside 1 to"):
        wire.read_frame(b)


def test_a_connection_that_closes_mid_frame_is_named():
    a, b = _pair()
    a.sendall(struct.pack(">I", 50) + b'{"op"')
    a.close()
    with pytest.raises(wire.WireError, match=r"closed while reading the message \(after 5 bytes\)"):
        wire.read_frame(b)


def test_a_too_big_message_is_refused_before_sending():
    with pytest.raises(wire.WireError, match="frame limit"):
        wire.encode({"op": "x", "pad": "a" * (wire.MAX_FRAME + 10)})


# ---------------------------------------------------------------- states and facts


def state(**kw):
    s = {
        "tick": 1,
        "sim_time": 0.02,
        "joints": list(HOME),
        "ball": [0.2, -0.08, 0.02, 1, 0, 0, 0],
        "ball_speed": 0.0,
        "tray": [0.0, 0.2, 0.0],
        "settled_s": 0.0,
        "fault": None,
        "held": None,
    }
    s.update(kw)
    return s


def test_a_good_state_passes():
    assert wire.check_state(state(), 6)["joints"] == list(HOME)


@pytest.mark.parametrize(
    "kw,why",
    [
        ({"joints": list(HOME)[:5]}, "6 numbers"),
        ({"joints": [*HOME[:5], None]}, "finite number"),
        ({"joints": [*HOME[:5], True]}, "finite number"),
        ({"ball": [0.2, -0.08, 0.02]}, "7 numbers"),
        ({"tick": -1}, "whole number"),
        ({"tick": 1.0}, "whole number"),
        ({"tick": True}, "whole number"),
        ({"ball_speed": -0.1}, "negative"),
        ({"sim_time": "0.1"}, "finite number"),
        ({"fault": ""}, "sentence"),
        ({"held": 3}, "sentence"),
        ({"tray": [0, 0]}, "3 numbers"),
    ],
)
def test_a_state_that_breaks_the_wire_is_refused(kw, why):
    with pytest.raises(wire.WireError, match=why):
        wire.check_state(state(**kw), 6)


def test_a_state_with_a_missing_or_unknown_field_is_a_version_mismatch():
    s = state()
    del s["settled_s"]
    with pytest.raises(wire.WireError, match=r"missing \['settled_s'\]"):
        wire.check_state(s, 6)
    with pytest.raises(wire.WireError, match=r"unknown \['velocity'\]"):
        wire.check_state(state(velocity=[0] * 6), 6)


def test_facts_must_be_complete():
    good = {
        "engine": "isaac_lab",
        "engine_version": "3.0.0",
        "gpu": "NVIDIA L40S",
        "asset_sha256": SHA,
        "scene_digest": "d",
        "joints": JOINTS,
        "lo": [-1.0] * 6,
        "hi": [1.0] * 6,
        "control_hz": 30.0,
    }
    assert wire.check_facts(good)["engine"] == "isaac_lab"
    for k in good:
        bad = {**good}
        del bad[k]
        with pytest.raises(wire.WireError):
            wire.check_facts(bad)
    with pytest.raises(wire.WireError, match="engine"):
        wire.check_facts({**good, "engine": ""})
    with pytest.raises(wire.WireError, match="facts.lo"):
        wire.check_facts({**good, "lo": [-1.0] * 5})


# ---------------------------------------------------------------- the server


class Station:
    """A raw station on the wire: whatever it sends, the server must answer by the rules."""

    def __init__(self, address):
        self.sock = wire.connect(address, 5.0)
        self.seq = 0

    def ask(self, op, **fields):
        self.seq += 1
        wire.send_frame(self.sock, {"wire": 1, "seq": self.seq, "op": op, **fields})
        return wire.read_frame(self.sock)

    def hello(self, hz=50.0, **kw):
        args = {
            "role": "follower",
            "control_hz": hz,
            "joints": JOINTS,
            "asset": {"file": "sim6_cell.xml", "sha256": SHA},
            "scene_digest": _scene_digest(SHA),
            **kw,
        }
        return self.ask("hello", **args)

    def reset(self, arm=HOME):
        return self.ask("reset", arm=list(arm), ball=[*NOMINAL_BALL, 0.02, 1, 0, 0, 0], tray=[0.0, 0.2, 0.0])


@pytest.fixture
def served():
    with fake_server() as srv:
        yield srv


def test_nothing_runs_before_hello(served):
    st = Station(served.address)
    for op in ("reset", "step", "state"):
        r = st.ask(op)
        assert r["ok"] is False and "say hello first" in r["error"]


def test_hello_states_what_was_built(served):
    st = Station(served.address)
    r = st.hello()
    assert r["ok"] and r["facts"]["engine"] == "fake_isaac" and r["facts"]["joints"] == JOINTS
    assert r["facts"]["asset_sha256"] == SHA and r["facts"]["control_hz"] == 50.0
    wire.check_facts(r["facts"])


@pytest.mark.parametrize(
    "kw,why",
    [
        ({"asset": {"file": "sim6_cell.xml", "sha256": "0" * 64}}, "builds sim6_cell.xml"),
        ({"asset": {"file": "other.xml", "sha256": SHA}}, "builds sim6_cell.xml"),
        ({"scene_digest": "f" * 64}, "pinned sim6 scene"),
        ({"joints": JOINTS[:5]}, "joints"),
        ({"control_hz": 0}, "control_hz"),
        ({"control_hz": float("nan")}, None),
        ({"role": ""}, "role"),
        ({"gravity": 1}, "unknown fields"),
    ],
)
def test_hello_refuses_a_cell_it_cannot_build_exactly(served, kw, why):
    st = Station(served.address)
    if why is None:  # NaN cannot even be sent
        with pytest.raises(wire.WireError):
            st.hello(**kw)
        return
    r = st.hello(**kw)
    assert r["ok"] is False and why in r["error"], r
    assert st.ask("step", target=list(HOME), tick=1)["ok"] is False  # still nothing built


def test_wire_version_and_seq_are_checked(served):
    st = Station(served.address)
    wire.send_frame(st.sock, {"wire": 2, "seq": 1, "op": "state"})
    assert "wire version 2" in wire.read_frame(st.sock)["error"]
    wire.send_frame(st.sock, {"wire": 1, "seq": "1", "op": "state"})
    assert "seq" in wire.read_frame(st.sock)["error"]
    assert "unknown op" in st.ask("teleport")["error"]


def test_a_step_must_be_the_next_tick(served):
    st = Station(served.address)
    st.hello()
    assert st.reset()["state"]["tick"] == 0
    assert st.ask("step", target=list(HOME), tick=1)["state"]["tick"] == 1
    for tick, word in ((1, "repeated"), (3, "lost"), (0, "next tick is 2")):
        r = st.ask("step", target=list(HOME), tick=tick)
        assert r["ok"] is False and word in r["error"] and "next tick is 2" in r["error"]
    assert served.tick == 1 and served.backend.steps == 1  # nothing stepped


@pytest.mark.parametrize(
    "target,why", [([0.0] * 5, "6 numbers"), ([0.0] * 5 + [None], "finite"), ([0.0] * 5 + [False], "finite")]
)
def test_a_bad_target_moves_nothing(served, target, why):
    st = Station(served.address)
    st.hello()
    st.reset()
    r = st.ask("step", target=target, tick=1)
    assert r["ok"] is False and why in r["error"] and served.backend.steps == 0


def test_a_reset_outside_the_limits_is_refused(served):
    st = Station(served.address)
    st.hello()
    r = st.reset(arm=[5.0, *HOME[1:]])
    assert r["ok"] is False and "shoulder_pan = 5.0 is outside its limits" in r["error"]


def test_a_second_station_is_refused_while_one_is_served(served, monkeypatch):
    from rplat.adapters.simulator.isaac_server import server as srv_mod

    monkeypatch.setattr(srv_mod, "BUSY_WAIT_S", 0.2)
    a = Station(served.address)
    a.hello()
    b = Station(served.address)
    r = wire.read_frame(b.sock)
    assert r["ok"] is False and "busy" in r["error"]
    assert a.ask("state")["ok"]  # the first is untouched


def test_a_station_that_just_left_frees_the_server_for_the_next():
    with fake_server() as srv:
        for _ in range(5):
            st = Station(srv.address)
            assert st.hello()["ok"]
            st.ask("bye")
            st.sock.close()


def test_a_dropped_station_leaves_the_arm_held_where_its_last_step_put_it(served):
    st = Station(served.address)
    st.hello()
    st.reset()
    path = np.linspace(HOME, [0.3, 0.2, 1.2, 0.5, 0.1, 0.4], 30)
    for i, t in enumerate(path, 1):
        last = st.ask("step", target=list(t), tick=i)["state"]
    st.sock.close()  # the link drops: no bye
    for _ in range(200):
        if served.held:
            break
        threading.Event().wait(0.01)
    assert served.held and "closed" in served.held and "tick 30" in served.held
    assert served.backend.held == served.held  # the backend was told: nothing steps
    a = served.backend.arm
    assert np.array_equal(a.data.ctrl, np.clip(path[-1], a._lo, a._hi))  # the targets stay: the servos hold
    s = served.state()
    assert s["tick"] == 30 and s["joints"] == last["joints"] and served.backend.steps == 30
    held = [e for e in served.events if e["event"] == "held"]
    assert len(held) == 1 and held[0]["tick"] == 30


def test_a_new_hello_after_a_hold_starts_again(served):
    st = Station(served.address)
    st.hello()
    st.reset()
    st.ask("bye")
    st.sock.close()
    for _ in range(200):
        if served.held:
            break
        threading.Event().wait(0.01)
    assert served.held and "bye" in served.held
    st2 = Station(served.address)
    st2.hello()
    assert served.held is None and st2.reset()["state"]["held"] is None


def test_a_backend_failure_is_named_and_the_server_keeps_serving():
    class Broken(MujocoCellBackend):
        def step(self, target):
            raise RuntimeError("GPU fell off the bus")

    with IsaacServer(Broken(), private_socket(), log=lambda _: None) as srv:
        st = Station(srv.address)
        st.hello()
        st.reset()
        r = st.ask("step", target=list(HOME), tick=1)
        assert r["ok"] is False and "the fake_isaac backend failed: RuntimeError: GPU fell off the bus" in r["error"]
        assert st.ask("state")["ok"] and srv.tick == 0


def test_a_physics_fault_stops_steps_until_a_reset(served):
    st = Station(served.address)
    st.hello()
    st.reset()
    served.backend.fault = "runaway velocity 999"
    r = st.ask("step", target=list(HOME), tick=1)
    assert r["ok"] is False and "physics faulted (runaway velocity 999)" in r["error"]
    assert st.reset()["state"]["fault"] is None
    assert st.ask("step", target=list(HOME), tick=1)["ok"]


def test_the_server_never_listens_beyond_loopback():
    with pytest.raises(ValueError, match="loopback"):
        IsaacServer(MujocoCellBackend(), "tcp://0.0.0.0:8900")


def test_an_existing_socket_file_is_not_taken_over(tmp_path):
    p = tmp_path / "s.sock"
    p.write_text("x")
    with pytest.raises(ValueError, match="already exists"):
        IsaacServer(MujocoCellBackend(), f"unix://{p}").start()
    assert p.read_text() == "x"


def test_json_floats_reach_the_server_bit_for_bit(served):
    st = Station(served.address)
    st.hello()
    st.reset()
    t = [0.1 + 1e-15, 0.30000000000000004, 1.3999999999999999, 0.3, 1e-300, 0.0]
    st.ask("step", target=t, tick=1)
    a = served.backend.arm
    assert np.array_equal(a.data.ctrl, np.clip(np.asarray(t), a._lo, a._hi))
    assert json.loads(json.dumps(t)) == t


# ---------------------------------------------------------------- the real server's requirements (no GPU here)


@pytest.mark.parametrize(
    "smi",
    [
        "NVIDIA GeForce RTX 4090, 24564",
        "NVIDIA L40S, 46068",
        "NVIDIA RTX A6000, 49140",
        "NVIDIA A10G, 23028",
        "NVIDIA L4, 23034",
        "NVIDIA GeForce RTX 4080, 16376",
        "NVIDIA A100-SXM4-80GB, 81920\nNVIDIA L40S, 46068",
    ],
)
def test_an_rtx_class_gpu_with_16_gib_qualifies(smi):
    assert real.gpu_problem(smi) == ""


@pytest.mark.parametrize(
    "smi,why",
    [
        ("NVIDIA A100-SXM4-80GB, 81920", "A100-SXM4-80GB 81920 MiB (no RT cores known for this GPU)"),
        ("NVIDIA H100 80GB HBM3, 81559", "H100 80GB HBM3 81559 MiB (no RT cores known"),
        ("Tesla T4, 15360", "Tesla T4 15360 MiB (no RT cores known"),
        ("NVIDIA GeForce RTX 3060, 12288", "RTX 3060 12288 MiB (under 16 GiB)"),
        ("Some Future GPU, 99999", "(no RT cores known for this GPU)"),
        ("NVIDIA L40S, [N/A]", "(unreadable)"),
        ("NVIDIA L40S, nan", "(unreadable)"),
        ("", "nvidia-smi lists no GPU"),
        (None, "no NVIDIA driver here (nvidia-smi not found)"),
    ],
)
def test_anything_else_names_why_isaac_sim_cannot_run(smi, why):
    assert why in real.gpu_problem(smi)


def test_every_unmet_requirement_is_named_at_once():
    got = real.requirement_problems(gpus=None, has_isaaclab=False)
    assert len(got) == 2 and "nvidia-smi not found" in got[0] and "missing package isaaclab" in got[1]
    assert real.requirement_problems(gpus="NVIDIA L40S, 46068", has_isaaclab=True) == []


def test_the_real_server_exits_naming_what_is_missing(monkeypatch, capsys):
    from rplat.adapters.simulator.isaac_server.__main__ import main

    monkeypatch.setattr(real, "requirement_problems", lambda: ["no NVIDIA driver here (nvidia-smi not found)"])
    assert main(["--listen", "tcp://127.0.0.1:8900"]) == 2
    assert "isaac-server: cannot start: no NVIDIA driver here" in capsys.readouterr().err


def test_this_machine_has_no_isaac_lab_and_says_so():
    assert any("isaaclab" in p for p in real.requirement_problems())


def test_the_fake_server_runs_from_the_command_line():
    """``python -m rplat.adapters.simulator.isaac_server --fake``, as a person starts it: serves, answers a hello,
    and exits 0 on SIGTERM."""
    import os
    import shutil
    import signal
    import subprocess
    import sys

    addr = private_socket()
    proc = subprocess.Popen(
        [sys.executable, "-m", "rplat.adapters.simulator.isaac_server", "--fake", "--listen", addr],
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        lines = [proc.stderr.readline() for _ in range(2)]
        assert f"fake-isaac: serving the sim6 cell (MuJoCo) on {addr}\n" in lines, lines
        st = Station(addr)
        assert st.hello()["facts"]["engine"] == "fake_isaac"
        st.ask("bye")
        st.sock.close()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(30) == 0
        assert not os.path.exists(addr[len("unix://") :])  # the server removed its socket file
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)  # its own session: only what this test started
            proc.wait()
        shutil.rmtree(os.path.dirname(addr[len("unix://") :]))


# ---------------------------------------------------------------- self-check findings (Grok pass), each a test


def test_a_dangling_symlink_at_the_socket_path_is_refused_not_followed():
    import os
    import shutil
    import tempfile

    d = tempfile.mkdtemp(prefix="rpi-")
    try:
        target = os.path.join(d, "elsewhere.sock")
        os.symlink(target, os.path.join(d, "isaac.sock"))
        with pytest.raises(ValueError, match="already exists"):
            IsaacServer(MujocoCellBackend(), f"unix://{d}/isaac.sock").start()
        assert not os.path.exists(target)
    finally:
        shutil.rmtree(d)


def test_the_socket_is_owner_only():
    import os
    import stat

    with fake_server() as srv:
        mode = stat.S_IMODE(os.stat(srv.address[len("unix://") :]).st_mode)
    assert mode == 0o600, oct(mode)


def test_a_step_past_a_limit_is_refused_and_one_within_the_tolerance_is_clipped(served):
    st = Station(served.address)
    st.hello()
    st.reset()
    a = served.backend.arm
    r = st.ask("step", target=[11.9, *HOME[1:]], tick=1)
    assert r["ok"] is False and "target shoulder_pan = 11.9 is outside its limits" in r["error"]
    assert served.backend.steps == 0
    edge = float(a._hi[0]) + 5e-7
    assert st.ask("step", target=[edge, *HOME[1:]], tick=1)["ok"]
    assert a.data.ctrl[0] == a._hi[0]


def test_a_backend_whose_limits_skip_joints_is_refused_at_hello(monkeypatch):
    real_build = MujocoCellBackend.build
    monkeypatch.setattr(MujocoCellBackend, "build", lambda self, h: {**real_build(self, h), "lo": [-1.0], "hi": [1.0]})
    with fake_server() as srv:
        st = Station(srv.address)
        r = st.hello()
        assert r["ok"] is False and "facts.lo" in r["error"]
        assert "say hello first" in st.reset(arm=[0.0, 50.0, 50.0, 50.0, 50.0, 50.0])["error"]
        assert srv.backend.steps == 0


def test_a_step_that_raises_part_way_is_never_run_again(served, monkeypatch):
    st = Station(served.address)
    st.hello()
    st.reset()
    real = served.backend.step

    def moves_then_fails(target):
        real(target)
        raise RuntimeError("integrator blew up after the step")

    monkeypatch.setattr(served.backend, "step", moves_then_fails)
    r1 = st.ask("step", target=[0.3, *HOME[1:]], tick=1)
    assert r1["ok"] is False and "integrator blew up" in r1["error"]
    r2 = st.ask("step", target=[0.3, *HOME[1:]], tick=1)
    assert r2["ok"] is False and "the cell is unknown: say hello to rebuild it" in r2["error"]
    assert "unknown" in st.reset()["error"]
    assert served.backend.steps == 1
    monkeypatch.undo()
    assert st.hello()["ok"] and st.reset()["ok"] and st.ask("step", target=list(HOME), tick=1)["ok"]


def test_close_waits_for_the_step_in_flight(monkeypatch):
    entered, release, order = threading.Event(), threading.Event(), []

    class Slow(MujocoCellBackend):
        def step(self, target):
            entered.set()
            release.wait(5)
            super().step(target)
            order.append("step done")

        def close(self):
            order.append("closed")

    srv = IsaacServer(Slow(), private_socket(), log=lambda _: None).start()
    st = Station(srv.address)
    st.hello()
    st.reset()
    wire.send_frame(st.sock, {"wire": 1, "seq": 99, "op": "step", "target": list(HOME), "tick": 1})
    assert entered.wait(5)
    closer = threading.Thread(target=srv.close)
    closer.start()
    closer.join(0.3)
    assert closer.is_alive() and order == []  # still waiting on the step
    release.set()
    closer.join(5)
    assert order == ["step done", "closed"]


@pytest.mark.parametrize(
    "smi,visible,why",
    [
        ("NVIDIA A100-SXM4-80GB, 81920\nNVIDIA L40S, 46068", None, "A100-SXM4-80GB 81920 MiB (no RT cores"),
        ("NVIDIA A100-SXM4-80GB, 81920\nNVIDIA L40S, 46068", "1", ""),
        ("NVIDIA L40S, 46068\nNVIDIA A100-SXM4-80GB, 81920", "1,0", "A100"),
        ("NVIDIA L40S, 46068", "GPU-5d2c", "name GPUs by nvidia-smi index"),
        ("NVIDIA L40S, 46068", "3", "names GPU 3, nvidia-smi lists 1"),
        ("NVIDIA L40S, 46068", "", ""),
    ],
)
def test_the_gpu_checked_is_the_gpu_cuda_0_will_be(smi, visible, why):
    got = real.requirement_problems(gpus=smi, has_isaaclab=True, visible=visible, has=lambda pkg: True)
    assert (why in " ".join(got)) and (bool(got) == bool(why)), got


def test_the_real_server_needs_what_its_scene_digest_is_computed_from():
    got = real.requirement_problems(
        gpus="NVIDIA L40S, 46068", has_isaaclab=True, visible=None, has=lambda pkg: pkg != "pydantic"
    )
    assert got == [
        "missing package pydantic in Isaac Lab's Python (./isaaclab.sh -p -m pip install pydantic): the "
        "server computes the scene digest it reports"
    ]


def test_the_real_backend_computes_the_scene_digest_it_reports():
    """The real backend reports the digest of the scene it builds, computed on its machine, and refuses a hello
    asking for another (it never echoes the station's word back)."""
    import inspect

    assert real.scene_digest() == _scene_digest(SHA)
    src = inspect.getsource(real.IsaacLabBackend.build)
    assert '"scene_digest": digest' in src and 'digest != hello["scene_digest"]' in src
    assert 'hello["scene_digest"], "joints"' not in src


def test_a_step_already_sent_when_the_link_is_cut_never_runs(served, monkeypatch):
    """CI found this on Linux: a request already in the socket buffer at the cut was still read and stepped. Here
    the shutdown delivers nothing (as Linux delivers buffered data anyway) so the test does not lean on the OS."""
    import socket

    monkeypatch.setattr(socket.socket, "shutdown", lambda self, how: None)
    st = Station(served.address)
    st.hello()
    st.reset()
    sent = threading.Event()

    def cut_after_the_next_step_is_queued(tick):
        if tick == 2:
            assert sent.wait(5)
            served.cut("test: link dropped")

    served.after_step = cut_after_the_next_step_is_queued
    for t in (1, 2):
        assert st.ask("step", target=list(HOME), tick=t)["ok"]
    wire.send_frame(st.sock, {"wire": 1, "seq": 99, "op": "step", "target": list(HOME), "tick": 3})
    sent.set()
    with pytest.raises(wire.WireError):
        wire.read_frame(st.sock)
    for _ in range(200):
        if served.held:
            break
        threading.Event().wait(0.01)
    assert served.tick == 2 and served.backend.steps == 2 and "tick 2" in served.held
