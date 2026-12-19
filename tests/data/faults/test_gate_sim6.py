"""The gate on a real sim6 recording: MuJoCo draws a still scene as identical frames, so holds and the gaps between
episodes must not read as a frozen camera. A short session is recorded here (scripted policy through System 0)."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rplat import slots
from rplat.data.gate import gate_session
from rplat.data.session import SessionMeta, SessionReader, SessionWriter
from rplat.safety import reset_stations
from rplat.schema import new_id
from rplat.slots import PolicyInput

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim"))
from sim6_loop import ARM, STEPS_PER_CALL, make_station  # noqa: E402

TICKS, HOLD, GAP, HZ, CAM_HZ = 500, 100, 75, 50.0, 25.0  # 10 s of motion, 2 s hold, 1.5 s between episodes
# The pure numpy renderer: CI has no GL context. All three cameras, the wrist one included: its surfaces carry a
# world-fixed texture, so a wrist camera moving over one surface filling its view still changes its picture (CHI-984).
CAMS = ("overhead", "front", "wrist")
RENDERER = "flat"


def record(path: Path, episodes: int = 2, *, freeze: str | None = None, freeze_after: int | None = None) -> Path:
    reset_stations()
    clock, robot, s0, policy = make_station()
    draw = slots.create("renderer", RENDERER)
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        started_at_ns=clock(),
    )
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm(ARM, robot.joint_names, HZ)
    for c in CAMS:
        w.add_camera(f"cam_{c}", CAM_HZ)
    next_cam = clock()
    step, last, n_frozen, frozen = 0, None, 0, None

    def jpeg(img):
        b = io.BytesIO()
        Image.fromarray(img).save(b, format="JPEG", quality=85)
        return b.getvalue()

    def sense():
        nonlocal next_cam, n_frozen, frozen
        t = clock()
        w.joint_states(ARM, t, list(map(float, robot.observe().joints)))
        if t >= next_cam:
            next_cam += int(1e9 / CAM_HZ)
            for c in CAMS:
                data = jpeg(draw.render(robot, c, 64, 48))
                if c == freeze and freeze_after is not None:
                    n_frozen += 1
                    if n_frozen > freeze_after:  # the driver hangs and keeps handing over its last frame
                        frozen = frozen or data
                        data = frozen
                w.image(f"cam_{c}", t, data)

    def command(target):
        nonlocal step
        st = s0.command(target)
        t = clock()
        w.action_commanded(ARM, t, list(map(float, st.commanded)))
        w.action_applied(ARM, t, list(map(float, st.applied)))
        w.control_step(ARM, t, step, control_source="policy", takeover_phase="autonomous", applied_time_ns=t)
        step += 1

    with s0.running():
        for e in range(episodes):
            policy.reset()
            s0.scene_reset({"seed": e + 1})
            w.begin_episode(new_id("ep"), source="sim", initial_condition={"seed": e + 1})
            chunk, off = None, 0
            for i in range(TICKS + HOLD):
                clock.tick(1 / HZ)
                sense()
                if i < TICKS:
                    if chunk is None or off >= STEPS_PER_CALL:
                        chunk = policy.infer(PolicyInput({policy.state_key: robot.observe().joints}, time_ns=clock()))
                        off = 0
                    last = np.asarray(chunk.row(off))
                    off += 1
                command(last)  # after the motion: hold
            w.end_episode()
            for _ in range(GAP):  # between episodes: sensors on, the control loop holds the arm
                clock.tick(1 / HZ)
                sense()
                command(last)
                w.poll()
    w.close()
    reset_stations()
    return path


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    return record(tmp_path_factory.mktemp("sim6") / "sim6.mcap")


def longest_repeat(path, topic):
    best = run = 1
    prev = None
    for m in SessionReader(path).messages([topic]):
        run = run + 1 if m.data["data"] == prev else 1
        best, prev = max(best, run), m.data["data"]
    return best


def test_the_recording_really_has_still_identical_frames(session):
    assert longest_repeat(session, "/camera/cam_front/image/compressed") >= 10


def test_a_correct_sim6_session_with_holds_and_gaps_passes(session):
    r = gate_session(session)
    assert r.passed and r.clean, r.render()


def test_the_wrist_camera_is_in_the_gated_recording(session):
    topics = {s.topic for s in SessionReader(session).streams()}
    assert "/camera/cam_wrist/image/compressed" in topics
    assert longest_repeat(session, "/camera/cam_wrist/image/compressed") >= 10  # it holds still in the holds too


@pytest.mark.parametrize("cam", ["front", "wrist"])
def test_a_camera_frozen_while_the_arm_moves_still_fails(tmp_path, cam):
    path = record(tmp_path / "frozen.mcap", episodes=1, freeze=cam, freeze_after=60)  # from 2.4 s into the motion
    r = gate_session(path)
    assert [c.name for c in r.failed] == ["repeated_frames"], r.render()
    assert {f.stream for f in r.failed[0].findings} == {f"/camera/cam_{cam}/image/compressed"}
