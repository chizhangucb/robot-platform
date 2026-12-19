"""G1: integrity gate false refusals (CHI-984, CHI-1019 item 2).

CHI-984: the A10 expert batch (51 scripted sim6 episodes) had 1 refused for repeated wrist camera frames while the
arm moved. Cause: the flat renderer filled every surface with one flat colour, so the wrist camera panning over the
floor (which filled its whole view) drew the same frame for 10 ticks while shoulder_pan swept 0.24 rad. The renderer
was wrong, not the gate: surfaces now carry a world-fixed texture. The gate is unchanged, and a frozen camera (the
wrist one included) is still refused.

CHI-1019 item 2: 60 and 120 Hz sessions failed ``stream_rate`` under load. The gate counts truly: the station's
loop skipped those ticks, so those samples do not exist. It still fails, and the finding now names the station's
own record of the skipped ticks, so it is not read as a sensor fault.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from rplat.data.gate import GateConfig, gate_session
from rplat.data.session import SessionMeta, SessionWriter
from rplat.schema import new_id

# ---------------------------------------------------------------- CHI-984: the flat renderer

# the refused run of the A10 batch (session seed 20, episode 5): shoulder_pan swept while the rest held, wrist camera
# looking down at the floor; on main its 10 frames were one flat colour (140, 144, 153), byte for byte the same JPEG
SWEEP = [(float(pan), 0.6265, 1.0727, 1.3141, -0.0002, 0.0) for pan in np.linspace(-0.2374, 0.0067, 10)]
JPEG_QUALITY = 90  # the station loop's
LIMIT = GateConfig().max_repeat_run


def jpeg(img) -> bytes:
    b = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(b, format="JPEG", quality=JPEG_QUALITY)
    return b.getvalue()


def arm_at(q):
    pytest.importorskip("mujoco")
    from rplat.adapters.robot.sim6 import Sim6Arm

    r = Sim6Arm(initial_condition={"arm_start": {"follower": q}})
    r.connect()
    return r


def flat():
    from rplat import slots

    return slots.create("renderer", "flat")


def test_the_refused_wrist_sweep_now_draws_a_new_frame_every_tick():
    draw = flat()
    frames = [jpeg(draw.render(arm_at(q), "wrist", 160, 120)) for q in SWEEP]
    assert len(frames) == LIMIT  # the run the gate refused
    assert all(a != b for a, b in zip(frames, frames[1:], strict=False)), "two ticks of the sweep drew one frame"


@pytest.mark.parametrize("move", ["slide", "turn"])
def test_a_camera_over_one_surface_filling_its_view_sees_it_move(move, monkeypatch):
    """A camera 5 cm over the table, looking straight down: the table fills the view. Slide it 1 cm or turn it
    0.03 rad and the picture changes (on main both were one flat colour, identical)."""
    r = arm_at((0.0, 0.0, 1.4, 0.3, 0.0, 0.0))
    poses = []
    for k in range(2):
        pos = np.array([0.0 + (0.01 * k if move == "slide" else 0.0), -0.2, 0.05])
        a = 0.03 * k if move == "turn" else 0.0
        rot = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        poses.append({"down": (pos, rot, 75.0)})
    draw = flat()
    pics = []
    for p in poses:
        monkeypatch.setattr(r, "camera_poses", lambda p=p: p)
        pics.append(draw.render(r, "down", 160, 120))
    table = np.array([204, 199, 184]) * 0.93  # the table's colour as drawn (the renderer darkens every 3rd part by 7%)
    assert np.abs(pics[0].reshape(-1, 3).mean(axis=0) - table).max() < 4  # it is the table that fills the view
    assert jpeg(pics[0]) != jpeg(pics[1])


def test_a_still_scene_still_draws_identical_frames():
    """The texture is fixed to the world: the same pose draws the same bytes, so a hold stays a hold."""
    draw = flat()
    for cam in ("overhead", "front", "wrist"):
        a = draw.render(arm_at(SWEEP[3]), cam, 160, 120)
        b = draw.render(arm_at(SWEEP[3]), cam, 160, 120)
        assert np.array_equal(a, b), cam


def test_the_texture_is_faint():
    """Within 6% of each part's flat colour: what the cameras show is unchanged in kind."""
    r = arm_at(SWEEP[0])
    img = flat().render(r, "wrist", 160, 120).reshape(-1, 3).astype(float)
    floor = np.array([140, 145, 153], float)
    near_floor = img[np.abs(img - floor).max(axis=1) < 0.1 * floor.max()]
    assert len(near_floor) > 0.5 * len(img)
    assert np.abs(near_floor / floor - 1).max() <= 0.06 + 1.5 / 140  # plus rounding to whole levels


@pytest.mark.parametrize("cam_z", [0.2, 0.999, 3.0])
def test_texture_hit_points_are_in_front_of_the_camera(cam_z):
    """Grok self-check: from inside a sphere the hit was the surface behind the camera. Every hit is at t >= 0 along
    its ray, on the part's surface."""
    from rplat.adapters.renderer.flat import _hit_box, _hit_sphere

    cam = np.array([0.0, 0.0, cam_z])
    d = np.array([[0.0, 0.0, -1.0], [0.0, 0.2, -0.98]], dtype=np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)  # both rays meet the unit sphere from every camera height here
    ball = {"kind": "sphere", "pos": np.zeros(3), "size": np.array([1.0, 0.0, 0.0])}
    box = {"kind": "box", "pos": np.zeros(3), "mat": np.eye(3), "size": np.array([1.0, 1.0, 1.0])}
    for p, hit in ((ball, _hit_sphere), (box, _hit_box)):
        h = hit(p, cam, d, np)
        t = ((h - cam) * d).sum(axis=1)
        assert (t >= -1e-5).all(), (p["kind"], h, t)
    h = _hit_sphere(ball, cam, d, np)
    assert np.allclose(np.linalg.norm(h, axis=1), 1.0, atol=1e-4)  # on the shell


# ---------------------------------------------------------------- CHI-1019 item 2: rate shortfall named

T0 = 1_800_000_000_000_000_000


def record_loop(path, *, hz=60.0, seconds=3.0, keep=lambda k: True, control_loop: dict | None = None, cam_keep=None):
    """One arm and one camera at ``hz``, sensed and commanded on the ticks ``keep(k)`` says ran (a loop that skips a
    tick senses nothing for it). ``control_loop``: the station's own event for the episode (``ticks``, ``skipped``,
    ``rate_hz``), written as the loop writes it. ``cam_keep``: a camera dropping frames on its own."""
    t = [T0]
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ef" * 32,
        mode="sim",
        started_at_ns=T0,
    )
    w = SessionWriter(path, meta, clock_ns=lambda: t[0])
    w.add_arm("arm", ["j"], hz)
    w.add_camera("cam", hz)
    period = int(1e9 / hz)
    ep = new_id("ep")
    w.begin_episode(ep, t_ns=T0, source="sim")
    n = int(seconds * hz)
    for k in range(1, n + 1):
        if not keep(k):
            continue
        cur = T0 + k * period
        t[0] = cur + 2_000_000
        w.joint_states("arm", cur, [0.01 * k])
        w.action_commanded("arm", cur, [0.01 * k])
        w.control_step("arm", cur, k, control_source="policy", takeover_phase="autonomous")
        if cam_keep is None or cam_keep(k):
            w.image("cam", cur, b"\xff\xd8" + k.to_bytes(4, "big") * 8 + b"\xff\xd9")
    end = T0 + n * period
    t[0] = end + 2_000_000
    w.end_episode(t_ns=end)
    if control_loop is not None:
        w.event("control_loop", {"rate_hz": hz, "episode_id": ep, **control_loop}, t_ns=end + 3_000_000)
    t[0] = end + 1_000_000_000
    w.poll()
    w.close()
    return path, ep


def every_other_of_five(k):  # 3 of 5 ticks run: 36 Hz of 60, as CHI-1019 saw
    return k % 5 in (0, 2, 4)


def rate_findings(r):
    return [f for c in r.failed if c.name == "stream_rate" for f in c.findings]


def test_a_loop_that_fell_behind_still_fails_and_the_finding_says_why(tmp_path):
    n = 180
    ran = sum(every_other_of_five(k) for k in range(1, n + 1))
    path, ep = record_loop(
        tmp_path / "behind.mcap", keep=every_other_of_five, control_loop={"ticks": ran, "skipped": n - ran}
    )
    r = gate_session(path)
    assert [c.name for c in r.failed] == ["stream_rate"], r.render()
    fs = rate_findings(r)
    assert {f.stream for f in fs} == {"/arm/arm/joint_states", "/camera/cam/image/compressed"}
    for f in fs:
        assert f.episode_id == ep
        assert "Hz of nominal 60 Hz" in f.message
        assert f"the station's control loop skipped {n - ran} of {n} ticks in this episode" in f.message
        assert "60 Hz rate" in f.message
    assert not r.passed and "skipped" in r.render()


def test_a_sensor_that_drops_frames_on_its_own_is_not_blamed_on_the_loop(tmp_path):
    """The loop ran every tick (its event says 0 skipped), the camera alone delivered 36 Hz: a sensor fault, named as
    before with no loop note."""
    path, _ = record_loop(
        tmp_path / "cam.mcap", cam_keep=every_other_of_five, control_loop={"ticks": 180, "skipped": 0}
    )
    r = gate_session(path)
    fs = rate_findings(r)
    assert [f.stream for f in fs] == ["/camera/cam/image/compressed"], r.render()
    assert "skipped" not in fs[0].message and "Hz of nominal 60 Hz" in fs[0].message


def test_no_loop_record_still_fails_with_no_note(tmp_path):
    path, _ = record_loop(tmp_path / "none.mcap", keep=every_other_of_five)
    fs = rate_findings(gate_session(path))
    assert len(fs) == 2 and all("skipped" not in f.message for f in fs)


@pytest.mark.parametrize(
    "bad",
    [
        {"ticks": "108", "skipped": 72},
        {"ticks": 108, "skipped": True},
        {"ticks": 108, "skipped": -72},
        {"ticks": 108},
        {"skipped": 72},
    ],
)
def test_a_malformed_loop_record_adds_no_note_and_never_passes_the_session(tmp_path, bad):
    path, _ = record_loop(tmp_path / "bad.mcap", keep=every_other_of_five, control_loop=bad)
    r = gate_session(path)
    fs = rate_findings(r)
    assert not r.passed and len(fs) == 2 and all("skipped" not in f.message for f in fs)


def test_a_loop_that_skipped_a_few_ticks_but_kept_the_rate_still_passes(tmp_path):
    """Unchanged: a loop that skipped 1 in 10 ticks delivered 90% of its rate, over the 80% floor."""
    keep = lambda k: k % 10 != 0  # noqa: E731
    path, _ = record_loop(tmp_path / "few.mcap", keep=keep, control_loop={"ticks": 162, "skipped": 18})
    r = gate_session(path)
    assert r.passed and r.clean, r.render()


def test_a_camera_that_fell_behind_while_the_loop_skipped_a_few_ticks_is_named_not_the_loop(tmp_path):
    """CHI-1155 round 1: under load the loop skipped a few ticks (it still kept 90% of its rate) and the camera worker
    fell behind on its own (60% of the rate). The camera's finding said the loop's skipped ticks were why; the loop's
    ticks alone met the rate, so the finding names the camera."""
    n = 180
    keep = lambda k: k % 10 != 0  # noqa: E731
    path, ep = record_loop(
        tmp_path / "cam-behind.mcap",
        keep=keep,
        cam_keep=every_other_of_five,
        control_loop={"ticks": 162, "skipped": 18},
    )
    r = gate_session(path)
    fs = rate_findings(r)
    assert [f.stream for f in fs] == ["/camera/cam/image/compressed"], r.render()
    msg = fs[0].message
    assert "Hz of nominal 60 Hz" in msg
    assert f"ran 162 of {n} ticks in this episode, enough for the rate, so the stream itself fell behind" in msg
    assert "skipped 18" not in msg and "did not keep up" not in msg
