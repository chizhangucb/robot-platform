"""Write throughput: 3 cameras at 640x480 and 30 fps plus joints at 100 Hz. It fails below real time.

Run ``uv run pytest tests/data/test_raw_perf.py -s`` to print the numbers.
"""

import io
import time

import numpy as np
from data_helpers import Clock, jpeg, new_meta  # noqa: F401
from PIL import Image

from rplat.data.session import SessionReader, SessionWriter, station_clock
from rplat.schema import new_id

SECONDS = 10
CAMS = ("cam_top", "cam_side", "cam_wrist")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def frames(n: int = 8) -> list[bytes]:
    """JPEGs of a textured 640x480 scene with sensor noise: about what a webcam gives (tens of KB)."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:480, 0:640]
    out = []
    for i in range(n):
        base = (np.stack([xx / 3 + i * 9, yy / 2, (xx + yy) / 4], axis=-1) % 256).astype(np.float32)
        img = np.clip(base + rng.normal(0, 14, base.shape), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=85)
        out.append(buf.getvalue())
    return out


def record(path, jpegs, seconds=SECONDS, *, encode=False):
    """Drive the writer as fast as it goes, with sample times of a real station: camera 30 Hz, joints 100 Hz."""
    clock = station_clock()
    t0 = clock()
    w = SessionWriter(path, new_meta(started_at_ns=t0), clock_ns=clock)
    w.add_arm("follower", JOINTS, 100.0)
    for c in CAMS:
        w.add_camera(c, 30.0)
    ep = new_id("ep")
    w.begin_episode(ep, t_ns=t0, source="sim")
    pos = [0.1] * len(JOINTS)
    n_img = n_joint = step = 0
    start = time.perf_counter()
    for k in range(seconds * 300):  # one tick = 1/300 s: lcm of 30 and 100 Hz
        t = t0 + k * 1_000_000_000 // 300
        if k % 3 == 0:  # 100 Hz
            w.joint_states("follower", t, pos, pos)
            w.action_commanded("follower", t, pos)
            w.action_applied("follower", t + 1000, pos)
            w.control_step(
                "follower",
                t,
                step,
                control_source="policy",
                takeover_phase="autonomous",
                policy_call_id=ep.replace("ep_", "pc_"),
                chunk_offset=step % 10,
                applied_time_ns=t + 1000,
            )
            step += 1
            n_joint += 1
        if k % 10 == 0:  # 30 Hz
            for c in CAMS:
                w.image(c, t, jpegs[n_img % len(jpegs)])
                n_img += 1
    t_end = t0 + seconds * 1_000_000_000
    w.end_episode(t_ns=t_end)
    w.joint_states("follower", t_end + 1, pos)
    for c in CAMS:
        w.image(c, t_end + 1, jpegs[0])
    w.close()
    return time.perf_counter() - start, n_img, n_joint


def test_the_writer_keeps_up_with_three_cameras_and_joints_at_100_hz(tmp_path):
    jpegs = frames()
    avg_kb = sum(map(len, jpegs)) / len(jpegs) / 1024
    elapsed, n_img, n_joint = record(tmp_path / "s.mcap", jpegs)
    size = (tmp_path / "s.mcap").stat().st_size
    factor = SECONDS / elapsed
    print(
        f"\nwriter: {SECONDS} s of data ({n_img} frames of {avg_kb:.0f} KB, {n_joint} joint steps) written in "
        f"{elapsed:.2f} s = {factor:.1f}x real time, {size / elapsed / 1e6:.0f} MB/s, file {size / 1e6:.1f} MB"
    )
    assert elapsed < SECONDS, "the writer fell below real time"
    assert factor > 2, "less than 2x headroom: the control loop shares this core"
    r = SessionReader(tmp_path / "s.mcap")
    counts = {s.topic: s.message_count for s in r.streams()}
    assert counts["/arm/follower/joint_states"] == n_joint + 1
    assert all(counts[f"/camera/{c}/image/compressed"] == n_img // 3 + 1 for c in CAMS)


def test_encoding_the_frames_too_still_keeps_up(tmp_path):
    """The whole camera path: each frame is JPEG encoded by Pillow on the way in."""
    raw = [np.asarray(Image.open(io.BytesIO(j))) for j in frames(3)]
    start = time.perf_counter()
    clock = station_clock()
    w = SessionWriter(tmp_path / "s.mcap", new_meta(started_at_ns=clock()), clock_ns=clock)
    for c in CAMS:
        w.add_camera(c, 30.0)
    t0 = clock()
    secs = 3
    for k in range(secs * 30):
        t = t0 + k * 1_000_000_000 // 30
        for c in CAMS:
            buf = io.BytesIO()
            Image.fromarray(raw[k % 3]).save(buf, format="JPEG", quality=85)
            w.image(c, t, buf.getvalue())
    w.close()
    elapsed = time.perf_counter() - start
    print(f"\nencode and write: {secs} s of 3 cameras in {elapsed:.2f} s = {secs / elapsed:.1f}x real time")
    assert elapsed < secs
