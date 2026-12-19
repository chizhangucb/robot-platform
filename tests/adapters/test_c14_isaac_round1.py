"""C14, PR 116 review round 1: each finding as a test that fails on 20a4069."""

import os
import socket
import sys
import threading
import time
import types

import numpy as np
import pytest

from rplat import assets
from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.simulator import isaac_server
from rplat.adapters.simulator.fake_isaac import MujocoCellBackend, fake_server
from rplat.adapters.simulator.isaac_lab import (
    IsaacCellArm,
    IsaacCellFault,
    IsaacUnavailable,
    _scene_digest,
    private_socket,
)
from rplat.adapters.simulator.isaac_server import isaac_lab_backend as real
from rplat.adapters.simulator.isaac_server import server as server_mod
from rplat.adapters.simulator.isaac_server import wire
from rplat.adapters.simulator.isaac_server.server import IsaacServer
from rplat.safety import System0
from rplat.safety.limits import SafetyLimits

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SHA = assets.pins()["sim6_cell.xml"]


def wait(event_or_cond, s=5.0):
    for _ in range(int(s / 0.01)):
        if event_or_cond():
            return True
        threading.Event().wait(0.01)
    return False


def system0(arm):
    return System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=2.0, max_step=10.0))


# ---------------------------------------------------------------- 1. one deadline per frame


def dribble(sock, data, gap_s, stop):
    for b in data:
        if stop.is_set():
            return
        try:
            sock.sendall(bytes([b]))
        except OSError:
            return
        stop.wait(gap_s)


def test_a_frame_that_trickles_in_runs_out_of_its_one_deadline():
    a, b = socket.socketpair()
    frame = wire.encode({"wire": 1, "seq": 1, "ok": True, "pad": "x" * 40})
    stop = threading.Event()
    t = threading.Thread(target=dribble, args=(a, frame, 0.05, stop), daemon=True)
    t.start()
    b.settimeout(0.3)  # each byte comes well inside this; the frame (about 2.5 s) never does
    t0 = time.time()
    try:
        with pytest.raises(wire.WireError, match=r"no whole message within the timeout \(\d+ of \d+ bytes came\)"):
            wire.read_frame(b)
        assert time.time() - t0 < 1.5
        assert b.gettimeout() == 0.3  # the socket's own timeout is put back
    finally:
        stop.set()
        a.close()
        b.close()


def test_a_server_that_trickles_its_hello_reply_is_unavailable_in_time():
    addr = private_socket()
    path = addr[len("unix://") :]
    ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ls.bind(path)
    ls.listen(1)
    stop = threading.Event()

    def serve():
        conn, _ = ls.accept()
        req = wire.read_frame(conn)
        dribble(conn, wire.encode({"wire": 1, "seq": req["seq"], "ok": True, "facts": {"x": "y" * 60}}), 0.05, stop)
        stop.wait(5)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    t0 = time.time()
    try:
        with pytest.raises(IsaacUnavailable, match="no whole reply to hello"):
            IsaacCellArm(server=addr, timeout_s=0.3, hello_timeout_s=0.3)
        assert time.time() - t0 < 2.0
    finally:
        stop.set()
        ls.close()
        os.unlink(path)
        os.rmdir(os.path.dirname(path))


# ---------------------------------------------------------------- 2. control rate bounded, close never wedged


class Station:
    def __init__(self, address):
        self.sock = wire.connect(address, 5.0)
        self.seq = 0

    def ask(self, op, **fields):
        self.seq += 1
        wire.send_frame(self.sock, {"wire": 1, "seq": self.seq, "op": op, **fields})
        return wire.read_frame(self.sock)

    def hello(self, hz=50.0):
        return self.ask(
            "hello",
            role="follower",
            control_hz=hz,
            joints=JOINTS,
            asset={"file": "sim6_cell.xml", "sha256": SHA},
            scene_digest=_scene_digest(SHA),
        )


@pytest.mark.parametrize("hz", [1e-6, 0.5, 1000.5, 5000.0])
def test_the_server_refuses_a_control_rate_outside_its_range_before_building(hz):
    with fake_server() as srv:
        r = Station(srv.address).hello(hz=hz)
        assert r["ok"] is False and "control_hz must be 1 to 1000 Hz" in r["error"]
        assert not [e for e in srv.events if e["event"] == "built"] and srv.backend.arm is None


@pytest.mark.parametrize("hz", [1e-6, 0.0, 2000.0])
def test_the_station_refuses_the_same_range_before_connecting(hz):
    with pytest.raises(ValueError, match="control_hz must be 1 to 1000 Hz"):
        IsaacCellArm(server="unix:///nowhere/isaac.sock", control_hz=hz)


def test_close_gives_up_on_a_wedged_backend_and_says_so(monkeypatch):
    monkeypatch.setattr(server_mod, "CLOSE_WAIT_S", 0.2)
    entered, release, closed = threading.Event(), threading.Event(), []

    class Wedged(MujocoCellBackend):
        def step(self, target):
            entered.set()
            release.wait(30)

        def close(self):
            closed.append(True)

    srv = IsaacServer(Wedged(), private_socket(), log=lambda _: None).start()
    st = Station(srv.address)
    st.hello()
    st.ask("reset", arm=list(HOME), ball=[0.2, -0.08, 0.02, 1, 0, 0, 0], tray=[0.0, 0.2, 0.0])
    wire.send_frame(st.sock, {"wire": 1, "seq": 99, "op": "step", "target": list(HOME), "tick": 1})
    assert entered.wait(5)
    t0 = time.time()
    try:
        srv.close()
        assert time.time() - t0 < 3.0 and closed == []
        assert [e for e in srv.events if e["event"] == "close_abandoned"]
    finally:
        release.set()


class _LinuxListener:
    """A listener whose ``close`` leaves a thread blocked in ``accept`` blocked, as Linux does (macOS wakes it). CI
    failed on this: close waited the full accept-thread join before its bounded wait for the backend."""

    def __init__(self, real):
        self.real = real

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self.real, name)


def _wedged_server(entered, release):
    class Wedged(MujocoCellBackend):
        def step(self, target):
            entered.set()
            release.wait(30)

        def close(self):
            pass

    srv = IsaacServer(Wedged(), private_socket(), log=lambda _: None).start()
    st = Station(srv.address)
    st.hello()
    st.ask("reset", arm=list(HOME), ball=[0.2, -0.08, 0.02, 1, 0, 0, 0], tray=[0.0, 0.2, 0.0])
    wire.send_frame(st.sock, {"wire": 1, "seq": 99, "op": "step", "target": list(HOME), "tick": 1})
    assert entered.wait(5)
    return srv


def test_close_ends_the_accept_loop_even_when_closing_the_listener_does_not_wake_it(monkeypatch):
    monkeypatch.setattr(server_mod, "CLOSE_WAIT_S", 0.2)
    entered, release = threading.Event(), threading.Event()
    srv = _wedged_server(entered, release)
    real = srv._listener
    srv._listener = _LinuxListener(real)
    t0 = time.time()
    try:
        srv.close()
        took = time.time() - t0
        assert took < 3.0, f"close took {took:.2f} s"
        assert not srv._thread.is_alive()  # the accept loop saw the stop, it was not left blocked
        assert [e for e in srv.events if e["event"] == "close_abandoned"]
    finally:
        release.set()
        real.close()


def test_close_is_bounded_by_close_wait_even_when_the_accept_thread_never_ends(monkeypatch):
    monkeypatch.setattr(server_mod, "CLOSE_WAIT_S", 0.2)
    entered, release, stuck = threading.Event(), threading.Event(), threading.Event()
    srv = _wedged_server(entered, release)
    srv._thread = threading.Thread(target=stuck.wait, args=(30,), daemon=True)
    srv._thread.start()
    t0 = time.time()
    try:
        srv.close()
        took = time.time() - t0
        assert took < 3.0, f"close took {took:.2f} s"  # one deadline for the whole close, not 5 s join + wait
        assert [e for e in srv.events if e["event"] == "close_abandoned"]
    finally:
        release.set()
        stuck.set()


# ---------------------------------------------------------------- 3. states past the limits or back in time


def test_check_state_refuses_joints_past_the_limits_and_time_that_does_not_move_forward():
    s = {
        "tick": 2,
        "sim_time": 0.04,
        "joints": [3.0] * 6,
        "ball": [0.2, -0.08, 0.02, 1, 0, 0, 0],
        "ball_speed": 0.0,
        "tray": [0.0, 0.2, 0.0],
        "settled_s": 0.0,
        "fault": None,
        "held": None,
    }
    lo, hi = [-1.9] * 6, [1.9] * 6
    with pytest.raises(wire.WireError, match="past the cell's limits by more than 0.02 rad: joint 0 = 3.0"):
        wire.check_state(s, 6, lo=lo, hi=hi)
    ok = {**s, "joints": [1.9 + 0.019] * 6}  # MuJoCo's soft limits: inside the tolerance passes
    assert wire.check_state(ok, 6, lo=lo, hi=hi)["joints"][0] == pytest.approx(1.919)
    for after in (0.04, 0.05):  # standing still or going back
        with pytest.raises(wire.WireError, match=f"does not move forward from {after}"):
            wire.check_state(ok, 6, lo=lo, hi=hi, after=after)
    assert wire.check_state(ok, 6, after=0.02)["sim_time"] == 0.04


@pytest.fixture
def armed():
    with fake_server() as srv:
        arm = IsaacCellArm(server=srv.address, timeout_s=2.0)
        arm.connect()
        s0 = system0(arm)
        s0.start()
        try:
            yield srv, arm, s0
        finally:
            s0.stop()
            arm.disconnect()


@pytest.mark.parametrize(
    "change,why",
    [
        (lambda s: {**s, "joints": [3.0] * 6}, "past the cell's limits"),
        (lambda s: {**s, "sim_time": 0.0}, "does not move forward"),
    ],
)
def test_the_station_never_saves_a_state_it_cannot_account_for(armed, monkeypatch, change, why):
    srv, arm, s0 = armed
    good = np.asarray(HOME) + 0.0005
    s0.command(good)
    real_state = srv.state
    monkeypatch.setattr(srv, "state", lambda: change(real_state()))
    with pytest.raises(IsaacCellFault, match=why):
        s0.command(good + 0.0005)
    assert s0.latched and why in s0.latch.reason
    assert arm._state["tick"] == 1 and max(arm._state["joints"]) < 2.0  # the last state it could account for
    with pytest.raises(RuntimeError, match=why):
        arm.observe()


# ---------------------------------------------------------------- 4. an ok reply with no state


@pytest.mark.parametrize("op", ["step", "reset"])
def test_an_ok_reply_without_a_state_is_named(armed, monkeypatch, op):
    srv, arm, s0 = armed
    real_handle = srv._handle

    def no_state(req):
        reply, done = real_handle(req)
        if req.get("op") == op:
            reply.pop("state", None)
        return reply, done

    monkeypatch.setattr(srv, "_handle", no_state)
    with pytest.raises(IsaacCellFault, match=f"the Isaac server's reply to {op} has no state"):
        if op == "step":
            s0.command(np.asarray(HOME) + 0.0005)
        else:
            s0.scene_reset({"seed": 1})


# ---------------------------------------------------------------- 5. the real server's preflight names mujoco


def test_the_real_server_names_mujoco_when_it_is_missing():
    got = real.requirement_problems(
        gpus="NVIDIA L40S, 46068", has_isaaclab=True, visible=None, has=lambda pkg: pkg != "mujoco"
    )
    assert len(got) == 1 and got[0].startswith("missing package mujoco in Isaac Lab's Python")


def test_the_package_doc_lists_what_the_server_needs():
    doc = isaac_server.__doc__
    assert all(p in doc for p in ("pyyaml", "pydantic", "mujoco"))
    assert "needs only the standard library, numpy and Isaac Lab" not in doc


# ---------------------------------------------------------------- 6. no USD temp dir left behind


class _Any:
    """Stands in for any Isaac Lab object: every attribute and call returns another one."""

    def __init__(self, *a, **k):
        self.kw = k

    def __getattr__(self, name):
        return _Any()

    def __call__(self, *a, **k):
        return _Any(*a, **k)


def _stub_isaaclab(monkeypatch, made):
    class Converter:
        def __init__(self, cfg):
            d = cfg.kw["usd_dir"]
            made.append(d)
            self.usd_path = os.path.join(d, "cell.usd")
            open(self.usd_path, "w").close()

    class Limits:
        def cpu(self):
            return self

        def tolist(self):
            return [[-1.9, 1.9]] * 6

    class Cell(_Any):
        joint_names = JOINTS
        data = types.SimpleNamespace(joint_pos_limits=[Limits()])

    sim = types.ModuleType("isaaclab.sim")
    sim.SimulationContext, sim.SimulationCfg, sim.UsdFileCfg = _Any, _Any, _Any
    conv = types.ModuleType("isaaclab.sim.converters")
    conv.MjcfConverter, conv.MjcfConverterCfg = Converter, _Any
    assets_mod = types.ModuleType("isaaclab.assets")
    assets_mod.Articulation, assets_mod.ArticulationCfg = Cell, _Any
    assets_mod.RigidObject, assets_mod.RigidObjectCfg = _Any, _Any
    pkg = types.ModuleType("isaaclab")
    pkg.sim, pkg.assets = sim, assets_mod
    for name, mod in (
        ("isaaclab", pkg),
        ("isaaclab.sim", sim),
        ("isaaclab.sim.converters", conv),
        ("isaaclab.assets", assets_mod),
        ("torch", types.ModuleType("torch")),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(real, "read_gpus", lambda: "NVIDIA L40S, 46068")


def test_each_build_removes_the_usd_of_the_one_before_and_close_removes_the_last(monkeypatch):
    made = []
    _stub_isaaclab(monkeypatch, made)
    b = object.__new__(real.IsaacLabBackend)  # no AppLauncher: Isaac Sim is not here
    b._app, b._sim, b._usd_dir = _Any(), None, None
    b._held, b._fault, b._settled = None, None, 0.0
    hello = {
        "control_hz": 50.0,
        "joints": JOINTS,
        "asset": {"file": "sim6_cell.xml", "sha256": SHA},
        "scene_digest": _scene_digest(SHA),
        "role": "follower",
    }
    for _ in range(3):
        facts = b.build(hello)
        assert facts["scene_digest"] == _scene_digest(SHA) and facts["gpu"] == "NVIDIA L40S, 46068"
    assert len(made) == 3 and [os.path.isdir(d) for d in made] == [False, False, True]
    b.close()
    assert not os.path.isdir(made[-1])
