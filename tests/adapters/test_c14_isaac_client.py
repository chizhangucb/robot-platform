"""C14: the station's side of the Isaac link (robot ``sim6_isaac``). Every motion goes through System 0; a link that
fails in any way is lost for good, System 0 holds naming why, and nothing is read from it after."""

import numpy as np
import pytest

from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.simulator import fake_isaac
from rplat.adapters.simulator.fake_isaac import fake_server
from rplat.adapters.robot.sim6 import Sim6Fault
from rplat.adapters.simulator.isaac_lab import ENV, IsaacCellArm, IsaacLinkLost, IsaacServerError, IsaacUnavailable
from rplat.adapters.simulator.isaac_server import wire
from rplat.safety import StopLatched, System0
from rplat.safety.limits import SafetyLimits


def system0(arm, **kw):
    kw.setdefault("watchdog_s", 2.0)
    kw.setdefault("max_step", 10.0)
    return System0(arm, SafetyLimits.from_equipment(arm.equipment(), **kw))


def creep(arm, n):
    """``n`` small steps away from home: the speed limit never clamps them."""
    return [np.asarray(HOME) + 0.0005 * (i + 1) for i in range(n)]


def wait_for(cond, s=2.0):
    import threading

    for _ in range(int(s / 0.01)):
        if cond():
            return
        threading.Event().wait(0.01)


@pytest.fixture
def armed():
    """A connected arm on a fresh fake server, with System 0 started over it."""
    made = []

    def build(**server_kw):
        cm = fake_server(**server_kw)
        srv = cm.__enter__()
        arm = IsaacCellArm(server=srv.address, engine="fake_isaac", timeout_s=2.0)
        arm.connect()
        s0 = system0(arm)
        s0.start()
        made.append((cm, arm, s0))
        return srv, arm, s0

    yield build
    for cm, arm, s0 in made:
        s0.stop()
        arm.disconnect()
        cm.__exit__(None, None, None)


# ---------------------------------------------------------------- where the server is


def test_no_server_address_is_refused_by_name(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(ValueError, match=f"no Isaac server address: set {ENV}"):
        IsaacCellArm()
    monkeypatch.setenv(ENV, "   ")
    with pytest.raises(ValueError, match=ENV):
        IsaacCellArm()


def test_a_public_address_is_refused_before_anything_connects(monkeypatch):
    monkeypatch.setenv(ENV, "tcp://198.51.100.7:8900")
    with pytest.raises(ValueError, match="only a loopback host is allowed; reach a remote Isaac server through an ssh"):
        IsaacCellArm()


def test_the_address_comes_from_the_environment(monkeypatch):
    with fake_server() as srv:
        monkeypatch.setenv(ENV, srv.address)
        arm = IsaacCellArm()
        assert arm.facts["engine"] == "fake_isaac"
        arm.disconnect()


def test_an_unreachable_server_is_named(tmp_path):
    with pytest.raises(IsaacUnavailable, match="cannot reach the Isaac server at unix://"):
        IsaacCellArm(server=f"unix://{tmp_path}/none.sock")


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "5"])
def test_timeouts_must_be_positive_numbers(bad):
    with pytest.raises(ValueError, match="timeout_s"):
        IsaacCellArm(server="unix:///tmp/x.sock", timeout_s=bad)


# ---------------------------------------------------------------- what the server says it built


@pytest.mark.parametrize(
    "change,why",
    [
        ({"lo": [-1.0] * 6}, "joint shoulder_pan: the server's limits"),
        ({"scene_digest": "e" * 64}, "the server built scene eeeeeeeeeeee"),
        ({"asset_sha256": "a" * 64}, "the server built sim6_cell.xml aaaaaaaaaaaa"),
        ({"joints": ["a", "b", "c", "d", "e", "f"]}, "the server's joints"),
    ],
)
def test_a_cell_that_is_not_this_stations_is_refused(monkeypatch, change, why):
    real = fake_isaac.MujocoCellBackend.build

    def lying(self, hello):
        return {**real(self, hello), **change}

    monkeypatch.setattr(fake_isaac.MujocoCellBackend, "build", lying)
    with fake_server() as srv:
        if "joints" in change:  # the server itself refuses a cell whose joints are not the station's
            with pytest.raises(IsaacServerError, match="joints"):
                IsaacCellArm(server=srv.address)
            return
        with pytest.raises(IsaacServerError, match="the Isaac server's cell is not this station's: .*" + why[:20]):
            IsaacCellArm(server=srv.address)
        assert srv.backend.steps == 0


def test_hello_facts_that_break_the_wire_are_refused(monkeypatch):
    real = fake_isaac.MujocoCellBackend.build
    monkeypatch.setattr(fake_isaac.MujocoCellBackend, "build", lambda self, h: {**real(self, h), "gpu": None})
    with fake_server() as srv:
        with pytest.raises(IsaacServerError, match="facts.gpu must be a string"):  # the server refuses its own backend
            IsaacCellArm(server=srv.address)


def test_the_arm_reports_what_served_it():
    with fake_server() as srv:
        arm = IsaacCellArm(server=srv.address)
        (dev,) = arm.devices()
        pins = dev["asset_pins"]
        assert pins["isaac.engine"].startswith("fake_isaac 1 (MuJoCo ")
        assert pins["isaac.gpu"] == "none" and pins["isaac.scene"] == arm.facts["scene_digest"]
        assert dev["serial"] == "sim6_isaac-follower" and dev["adapter"] == "sim6_isaac"
        arm.disconnect()


# ---------------------------------------------------------------- motion through System 0


def test_every_step_on_the_server_is_a_system0_command(armed):
    srv, arm, s0 = armed()
    for t in creep(arm, 12):
        s0.command(t)
    assert srv.tick == 12 and srv.backend.steps == 12 and len(arm.sent) == 12
    assert np.allclose(arm.observe().joints, srv.state()["joints"])
    s0.scene_reset({"seed": 4})
    assert srv.tick == 0 and srv.backend.steps == 12  # a reset steps nothing


def test_reading_never_moves_anything(armed):
    srv, arm, s0 = armed()
    for _ in range(20):
        arm.observe()
        arm.truth()
        arm.task_success()
        arm.devices()
    assert srv.tick == 0 and srv.backend.steps == 0


def test_a_dropped_link_ends_motion_with_a_named_reason_and_the_arm_held(armed):
    srv, arm, s0 = armed(drop_at_tick=5)
    steps = creep(arm, 8)
    for t in steps[:5]:
        s0.command(t)
    with pytest.raises(IsaacLinkLost, match="is lost"):  # the write's own error, after System 0 held on it
        s0.command(steps[5])
    assert s0.latched and "IsaacLinkLost" in s0.latch.reason and "is lost" in s0.latch.reason
    with pytest.raises(StopLatched):  # held: nothing more is sent
        s0.command(steps[6])
    with pytest.raises(IsaacLinkLost, match="is lost"):
        arm.observe()
    wait_for(lambda: srv.held)
    assert srv.tick == 5 and srv.backend.steps == 5
    assert srv.held and "tick 5" in srv.held


def test_a_server_that_stops_answering_is_a_lost_link(armed):
    with fake_server(step_delay_s=1.0) as srv:
        arm = IsaacCellArm(server=srv.address, timeout_s=0.2)
        arm.connect()
        s0 = system0(arm)
        s0.start()
        try:
            with pytest.raises(IsaacLinkLost):
                s0.command(creep(arm, 1)[0])
            assert s0.latched and "no whole reply to step header within the timeout" in s0.latch.reason
            with pytest.raises(IsaacLinkLost):
                arm.observe()
        finally:
            s0.stop()


def test_a_state_off_by_a_tick_latches_a_fault(armed, monkeypatch):
    srv, arm, s0 = armed()
    real = srv.state
    monkeypatch.setattr(srv, "state", lambda: {**real(), "tick": srv.tick + 1})
    with pytest.raises(IsaacServerError):
        s0.command(creep(arm, 1)[0])
    assert "the Isaac server is at tick 2, the station expected 1" in s0.latch.reason
    with pytest.raises(RuntimeError, match="tick 2"):
        arm.observe()


def test_a_held_state_is_never_taken_as_running(armed, monkeypatch):
    srv, arm, s0 = armed()
    real = srv.state
    monkeypatch.setattr(srv, "state", lambda: {**real(), "held": "operator"})
    with pytest.raises(IsaacServerError):
        s0.command(creep(arm, 1)[0])
    assert "the Isaac server holds the arm: operator" in s0.latch.reason


def test_a_reply_to_another_request_is_a_broken_link(armed, monkeypatch):
    srv, arm, s0 = armed()
    real = wire.read_frame
    monkeypatch.setattr(wire, "read_frame", lambda sock, what="message": {**real(sock, what), "seq": 999})
    with pytest.raises(IsaacLinkLost):
        s0.command(creep(arm, 1)[0])
    assert "answers request 999" in s0.latch.reason


def test_ctrl_c_mid_request_drops_the_link(armed, monkeypatch):
    srv, arm, s0 = armed()

    def interrupted(sock, what="message"):
        raise KeyboardInterrupt

    monkeypatch.setattr(wire, "read_frame", interrupted)
    with pytest.raises(KeyboardInterrupt):
        s0.scene_reset({"seed": 1})
    monkeypatch.undo()
    with pytest.raises(IsaacLinkLost, match="interrupted mid-request"):
        arm.observe()


def test_a_physics_fault_on_the_server_is_a_sim_fault_until_the_cell_is_rebuilt(armed, monkeypatch):
    srv, arm, s0 = armed()
    real = srv.backend.step

    def diverge(target):
        real(target)
        srv.backend.fault = "runaway velocity 999"

    monkeypatch.setattr(srv.backend, "step", diverge)
    with pytest.raises(Sim6Fault):
        s0.command(creep(arm, 1)[0])
    assert "simulation faulted on the Isaac server: runaway velocity 999" in s0.latch.reason
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="runaway"):
        arm.observe()
    with pytest.raises(Exception, match="cannot read the arm: Sim6Fault"):  # System 0 starts on no faulted arm
        system0(arm).start()
    arm.disconnect()  # as a station does after a sim fault: set up again, a new arm, the server rebuilds the cell
    new = IsaacCellArm(server=srv.address, timeout_s=2.0)
    new.connect()
    fresh = system0(new)
    fresh.start()
    try:
        assert new.fault is None and srv.backend.fault is None and srv.tick == 0
        fresh.command(creep(new, 1)[0])
        assert srv.tick == 1
    finally:
        fresh.stop()
        new.disconnect()


def test_a_reconnect_before_any_motion_keeps_the_pose_and_after_motion_is_refused(armed):
    """Opening a link resets the cell outside System 0, so it is allowed only before System 0 drives the arm: no
    caller can teleport the arm mid-session (codex, PR 116 round 1)."""
    srv, arm, s0 = armed()
    s0.stop()
    before = arm.observe().joints.copy()
    arm.disconnect()
    arm.connect()  # setup may reconnect: nothing has moved yet
    assert np.array_equal(arm.observe().joints, before) and srv.tick == 0
    s0 = system0(arm)
    s0.start()
    for t in creep(arm, 10):
        s0.command(t)
    s0.stop()
    builds = sum(e["event"] == "built" for e in srv.events)
    arm.disconnect()
    with pytest.raises(IsaacUnavailable, match="will not reconnect an arm System 0 has driven"):
        arm.connect()
    assert not arm.connected and sum(e["event"] == "built" for e in srv.events) == builds  # no hello, no reset


def test_a_scene_reset_alone_also_ends_reconnects(armed):
    srv, arm, s0 = armed()
    s0.scene_reset({"seed": 3})
    s0.stop()
    arm.disconnect()
    with pytest.raises(IsaacUnavailable, match="System 0 has driven"):
        arm.connect()
