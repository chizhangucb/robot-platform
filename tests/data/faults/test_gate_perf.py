"""Gate time on a realistic session: 3 cameras at 30 fps (640x480 JPEG size) plus an arm at 100 Hz.

The gate fails when it takes more than 10 percent of the session's duration. Run
``uv run pytest tests/data/faults/test_gate_perf.py -s`` to print the numbers.
"""

import numpy as np

from rplat.data.gate import gate_session
from rplat.data.session import SessionMeta, SessionWriter
from rplat.schema import new_id

SECONDS = 30
CAMS = ("cam_top", "cam_side", "cam_wrist")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
T0 = 1_800_000_000_000_000_000


class Clock:
    t = T0

    def __call__(self):
        return self.t


def record(path, seconds=SECONDS):
    """Sample times of a real station, written 5 ms after capture (a hand clock, so write time is honest)."""
    rng = np.random.default_rng(0)
    frames = [rng.bytes(40_000) for _ in range(8)]  # about what a 640x480 JPEG weighs
    clock = Clock()
    w = SessionWriter(
        path,
        SessionMeta(
            session_id=new_id("ses"),
            workspace_id=new_id("ws"),
            station_id=new_id("sta"),
            snapshot_id=new_id("snap"),
            snapshot_digest="ab" * 32,
            mode="sim",
            started_at_ns=T0,
        ),
        clock_ns=clock,
    )
    w.add_arm("follower", JOINTS, 100.0)
    for c in CAMS:
        w.add_camera(c, 30.0)
    w.begin_episode(new_id("ep"), t_ns=T0, source="sim")
    pos, n_img, step = [0.1] * len(JOINTS), 0, 0
    for k in range(seconds * 300):  # one tick = 1/300 s: lcm of 30 and 100 Hz
        t = T0 + k * 1_000_000_000 // 300 + 1
        clock.t = t + 5_000_000
        if k % 3 == 0:
            p = [0.1 + 0.001 * step] * len(JOINTS)
            w.joint_states("follower", t, p, pos)
            w.action_commanded("follower", t, p)
            w.action_applied("follower", t + 1000, p)
            w.control_step(
                "follower", t, step, control_source="policy", takeover_phase="autonomous", applied_time_ns=t + 1000
            )
            step += 1
        if k % 10 == 0:
            for c in CAMS:
                w.image(c, t, frames[n_img % len(frames)])
                n_img += 1
    end = T0 + seconds * 1_000_000_000
    clock.t = end + 5_000_000
    w.end_episode(t_ns=end)
    w.joint_states("follower", end + 1, pos, pos)
    for c in CAMS:
        w.image(c, end + 1, frames[0])
    clock.t = end + 700_000_000
    w.close()


def test_the_gate_takes_under_10_percent_of_the_session(tmp_path):
    record(tmp_path / "s.mcap")
    r = gate_session(tmp_path / "s.mcap")
    assert r.passed and r.clean, r.render()
    share = r.gate_s / r.duration_s
    print(
        f"\ngate: {r.gate_s:.2f} s for a {r.duration_s:.0f} s session "
        f"(3 cameras at 30 fps, joints at 100 Hz) = {share:.1%} of its duration"
    )
    assert share < 0.10
