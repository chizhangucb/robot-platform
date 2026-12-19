"""Cameras and sensors on sim6: the ball is in view, both renderers agree on where, bindings and references work."""

import io

import numpy as np
import pytest
from cells import RENDERERS, ball_centroid, ball_pixels, renderer
from sim6_loop import make_station

from rplat import slots
from rplat.adapters.robot.sim6 import HOME, Sim6Arm
from rplat.safety import reset_stations


@pytest.fixture
def cell():
    r = Sim6Arm()
    r.connect()
    return r


def test_on_a_mac_the_mujoco_renderer_must_work():
    """A broken GL on the Mac fails here, loudly, instead of every mujoco-renderer test skipping and flat taking over.
    A sandboxed or headless Mac process sets RPLAT_NO_GL=1 to skip this one test on purpose."""
    import os
    import sys

    if sys.platform != "darwin":
        pytest.skip("only the Mac is expected to have a GL context")
    if os.environ.get("RPLAT_NO_GL") == "1":
        pytest.skip("RPLAT_NO_GL=1: a headless Mac run (no window server) is a stated choice; flat renderer only")
    ok, why = slots.get("renderer", "mujoco").available()
    assert ok, f"renderer:mujoco is not available on this Mac: {why}"


@pytest.mark.parametrize("name", RENDERERS)
@pytest.mark.parametrize("camera", ["overhead", "front"])
def test_the_ball_is_visible_from_overhead_and_front(name, camera, cell):
    img = renderer(name).render(cell, camera, 320, 240)
    assert img.shape == (240, 320, 3) and img.dtype == np.uint8
    assert ball_pixels(img).sum() >= 30


@pytest.mark.parametrize("name", RENDERERS)
def test_the_ball_moves_in_the_picture_when_it_moves_in_the_cell(name):
    draw = renderer(name)
    seen = []
    for xy in ([0.16, -0.10], [0.24, -0.04]):
        r = Sim6Arm(initial_condition={"objects": {"ball": xy}})
        r.connect()
        seen.append(ball_centroid(draw.render(r, "overhead", 320, 240)))
    assert seen[0] and seen[1] and abs(seen[0][0] - seen[1][0]) + abs(seen[0][1] - seen[1][1]) > 15


@pytest.mark.parametrize("camera", ["overhead", "front"])
def test_flat_and_mujoco_put_the_ball_in_the_same_place(camera, cell):
    a = ball_centroid(renderer("flat").render(cell, camera, 320, 240))
    b = ball_centroid(renderer("mujoco").render(cell, camera, 320, 240))
    assert a and b and abs(a[0] - b[0]) <= 6 and abs(a[1] - b[1]) <= 6


def test_the_wrist_camera_follows_the_hand_and_sees_the_ball_in_the_tray():
    """At tick 360 the hand has put the ball in the tray and is coming away; at rest it looks at the sky."""
    reset_stations()
    from sim6_loop import run_scripted

    clock, robot, s0, policy = make_station()
    run_scripted(robot, s0, policy, clock, 360, {"seed": 1})
    reset_stations()
    img = renderer("flat").render(robot, "wrist", 320, 240)
    assert ball_pixels(img).sum() >= 100
    home = Sim6Arm()
    home.connect()
    assert ball_pixels(renderer("flat").render(home, "wrist", 320, 240)).sum() == 0  # at home it looks at the sky


@pytest.mark.parametrize("name", RENDERERS)
def test_same_state_same_picture(name, cell):
    draw = renderer(name)
    assert np.array_equal(draw.render(cell, "front", 96, 72), draw.render(cell, "front", 96, 72))


def test_the_flat_renderer_refuses_other_robots():
    with pytest.raises(TypeError):
        slots.create("renderer", "flat").render(slots.create("robot", "kinematic"), "overhead", 8, 8)


# ---------------------------------------------------------------- sensors


def test_sensors_deliver_three_cameras_and_the_joint_state(cell):
    s = slots.create("sensors", "sim", robot=cell)
    s.open()
    got = s.read()
    s.close()
    assert set(got) == {"cam_overhead", "cam_front", "cam_wrist", "follower/joint_states"}
    assert np.allclose(got["follower/joint_states"].data, HOME)
    assert {m.serial for m in s.modalities() if m.kind == "image"} == {
        f"sim6-cam-{c}" for c in ("overhead", "front", "wrist")
    }


def test_a_swapped_binding_reads_the_other_camera_under_each_role(cell):
    plain = slots.create("sensors", "sim", robot=cell)
    swapped = slots.create(
        "sensors", "sim", robot=cell, cameras={"overhead": "front", "front": "overhead", "wrist": "wrist"}
    )
    for s in (plain, swapped):
        s.open()
    a, b = plain.read(), swapped.read()
    assert np.array_equal(a["cam_overhead"].data, b["cam_front"].data)
    assert np.array_equal(a["cam_front"].data, b["cam_overhead"].data)
    assert not np.array_equal(a["cam_overhead"].data, b["cam_overhead"].data)
    mods = {m.key: m for m in swapped.modalities()}
    assert mods["cam_overhead"].serial == "sim6-cam-front" and mods["cam_overhead"].role == "cam_overhead"
    # the reference for a role stays its own camera's view, so a station check can tell the swap
    assert swapped.reference_image("cam_overhead") == plain.reference_image("cam_overhead")


def test_reference_images_are_pngs_of_the_nominal_cell():
    from PIL import Image

    s = slots.create("sensors", "sim")
    ref = Image.open(io.BytesIO(s.reference_image("cam_overhead")))
    assert ref.format == "PNG" and ref.size == (160, 120)
    with pytest.raises(KeyError):
        s.reference_image("follower/joint_states")


def test_bad_bindings_and_sizes_are_refused(cell):
    with pytest.raises(ValueError):
        slots.create("sensors", "sim", robot=cell, cameras={"overhead": "front"})
    with pytest.raises(ValueError):
        slots.create("sensors", "sim", robot=cell, cameras={"overhead": "nope", "front": "front", "wrist": "wrist"})
    with pytest.raises(ValueError):
        slots.create("sensors", "sim", robot=cell, size=(0, 10))
    with pytest.raises(TypeError):
        slots.create("sensors", "sim", robot=slots.create("robot", "kinematic"))


def test_sample_times_follow_the_station_clock():
    clock, robot, s0, _ = make_station()
    s = slots.create("sensors", "sim", robot=robot, clock=clock.seconds)
    s.open()
    t0 = s.read()["cam_front"].capture_time_ns
    clock.tick(0.02)
    t1 = s.read()["cam_front"].capture_time_ns
    assert t1 - t0 == 20_000_000
    s.close()
