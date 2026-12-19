"""C14: the Isaac Lab simulator runs the simulator conformance on the fake Isaac server, and its arm is the sim6 arm.

The slot's own conformance (``tests/conformance/test_simulator.py``) runs on every registered simulator, so
``fake_isaac`` runs it there and ``isaac_lab`` skips there naming its hardware. This file adds what is particular to
an arm whose physics lives on a server: tick for tick it is MuJoCo's sim6 (the fake server's backend), and it reports
what served it."""

import numpy as np
import pytest
from harness import Target

from rplat import slots
from rplat.adapters.robot.sim6 import Sim6Arm
from rplat.adapters.simulator.fake_isaac import FakeIsaacSimulator, fake_server
from rplat.adapters.simulator.isaac_lab import IsaacCellArm, IsaacLabSimulator
from rplat.safety.conformance import fake_act, fake_reset_scene


def test_both_isaac_simulators_and_the_arm_are_registered():
    assert slots.adapters("simulator")["isaac_lab"] is IsaacLabSimulator
    assert slots.adapters("simulator")["fake_isaac"] is FakeIsaacSimulator
    assert slots.adapters("robot")["sim6_isaac"] is IsaacCellArm


def test_the_real_simulator_skips_naming_the_gpu_it_needs():
    ok, why = Target("isaac_lab", IsaacLabSimulator, IsaacLabSimulator.for_conformance, network=False).ready()
    assert (ok, why) == (False, "needs hardware nvidia_rtx_gpu")
    m = IsaacLabSimulator.manifest()
    assert not m.fake and m.requires == ("hardware:nvidia_rtx_gpu",)
    assert FakeIsaacSimulator.manifest().fake and FakeIsaacSimulator.available() == (True, "")


def test_the_fake_simulator_builds_connected_arms_that_report_the_fake_engine():
    with FakeIsaacSimulator.for_conformance(None) as sim:
        arm = sim.build(sim.example_scene())
        arm.connect()
        try:
            assert arm.facts["engine"] == "fake_isaac" and arm.facts["control_hz"] == 50.0
            (dev,) = arm.devices()
            assert dev["asset_pins"]["isaac.engine"].startswith("fake_isaac 1 (MuJoCo ")
            assert dev["asset_pins"]["isaac.scene"] == arm.facts["scene_digest"]
        finally:
            arm.disconnect()
        with pytest.raises(ValueError, match="unknown scene keys"):
            sim.build({"robot": "sim6", "gravity": 1})
        with pytest.raises(ValueError, match="builds only"):
            sim.build({"robot": "sim7"})


def test_the_real_simulator_refuses_a_fake_server():
    with fake_server() as srv:
        with pytest.raises(RuntimeError, match="the server is engine 'fake_isaac', this arm needs 'isaac_lab'"):
            IsaacLabSimulator(server=srv.address).build({"robot": "sim6"})
        # the refused link was closed: the server is free for the next station
        arm = FakeIsaacSimulator(server=srv.address).build({"robot": "sim6"})
        arm.connect()
        arm.disconnect()


@pytest.mark.parametrize("hz", [30.0, 50.0])
def test_tick_for_tick_the_same_as_the_mujoco_arm(hz):
    """The same initial condition and the same targets give the same joints, ball and verdict on every tick."""
    local = Sim6Arm(control_hz=hz)
    local.connect()
    with fake_server() as srv:
        remote = IsaacCellArm(control_hz=hz, server=srv.address)
        remote.connect()
        ic = {"seed": 7}
        fake_reset_scene(local, ic)
        fake_reset_scene(remote, ic)
        path = np.asarray(local.SCRIPTED_PATH)
        targets = np.concatenate([np.linspace(a, b, 40) for a, b in zip(path[:-1], path[1:])])
        for t in targets:
            fake_act(local, t)
            fake_act(remote, t)
            a, b = local.observe(), remote.observe()
            assert np.array_equal(a.joints, b.joints)
            # the ball as the physics has it after the step (the MuJoCo arm's own observe reads the body pose of the
            # step's forward pass, one integration earlier): exactly the local cell's
            assert np.array_equal(local.data.qpos[local._ball_adr : local._ball_adr + 3], b.extra["ball"])
            assert a.extra["in_tray"] == b.extra["in_tray"]
        la, ra = local.truth(), remote.truth()
        assert {k: la[k] for k in la if k != "ball_pos"} == {k: ra[k] for k in la if k != "ball_pos"}
        assert ra["ball_pos"] == [float(x) for x in local.data.qpos[local._ball_adr : local._ball_adr + 3]]
        assert srv.tick == len(targets) and srv.backend.steps == len(targets)
        remote.disconnect()


def test_the_cameras_draw_the_cell_as_the_server_has_it():
    """The mirror is posed from the server's state, so a renderer draws what the server simulated: pixel for pixel the
    picture of the MuJoCo cell in the same state (posed with forward kinematics), after a reset and after motion."""
    import mujoco

    from rplat.adapters.renderer.flat import FlatRenderer

    r = FlatRenderer()
    local = Sim6Arm()
    local.connect()
    with fake_server() as srv:
        remote = IsaacCellArm(server=srv.address)
        remote.connect()
        fake_reset_scene(local, {"seed": 3})
        fake_reset_scene(remote, {"seed": 3})
        cams = local.camera_names()
        start = {cam: r.render(remote, cam, 80, 60) for cam in cams}
        for cam in cams:
            assert np.array_equal(r.render(local, cam, 80, 60), start[cam])
        for t in np.linspace(local.home_pose, local.SCRIPTED_PATH[0], 60):
            fake_act(local, t)
            fake_act(remote, t)
        mujoco.mj_forward(local.model, local.data)  # the local cell posed at its state now, as the mirror is
        for cam in cams:
            now = r.render(remote, cam, 80, 60)
            assert np.array_equal(r.render(local, cam, 80, 60), now)
            assert not np.array_equal(now, start[cam])
        remote.disconnect()


def test_discovering_the_isaac_adapters_stays_light():
    """Adapter discovery has a 200 ms budget (tests/conformance/test_registry.py): the Isaac adapters must not pull
    in rplat.safety (CI measured 305 ms when its errors imported SafetyError at the top)."""
    import subprocess
    import sys

    probe = (
        "import sys; from rplat import slots; slots.discover(); "
        "import rplat.adapters.simulator.isaac_lab, rplat.adapters.simulator.fake_isaac; "
        "print(sorted(m for m in sys.modules if m == 'rplat.safety' or m.startswith('rplat.safety.')))"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout
