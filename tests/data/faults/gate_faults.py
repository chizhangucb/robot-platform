"""Seeded faults for the integrity gate: one builder that records a small session, with or without a fault."""

from __future__ import annotations

from pathlib import Path

from rplat.data.session import SessionMeta, SessionWriter
from rplat.schema import new_id

JOINTS = ("shoulder_pan", "elbow_flex", "gripper")
T0 = 1_800_000_000_000_000_000
TICK = 33_333_333  # 30 Hz
LATENCY = 5_000_000  # a healthy sample is written 5 ms after capture
TICKS = 90  # 3 s per episode

# fault -> the one check meant to catch it
FAULTS = {
    "dead_camera": "stream_rate",  # cam_side registered, never delivers
    "slow_camera": "stream_rate",  # cam_side at 10 Hz
    "frozen_camera": "repeated_frames",  # cam_top repeats one frame
    "stale_camera": "frame_age",  # cam_side written 250 ms after capture
    "empty_joint_values": "missing_fields",  # joint samples with no positions
    "empty_camera_frames": "missing_fields",  # camera frames with no data
    "reordered_joint": "timestamp_order",  # two joint samples written in the wrong order
    "late_camera": "warm_up",  # cam_side starts 1.5 s into the first episode
}


class Clock:
    def __init__(self):
        self.t = T0

    def __call__(self) -> int:
        return self.t


def jpeg(n: int) -> bytes:
    return b"\xff\xd8" + n.to_bytes(4, "big") * 8 + b"\xff\xd9"


def record(
    path: Path,
    *,
    episodes: int = 1,
    ticks: int = 90,
    hz: float = 30.0,
    cam_hz: float | None = 30.0,
    joint=lambda e, i: [0.02 * i],
    command=lambda e, i: ([0.02 * i], "joint_position"),
    frame=lambda e, i: jpeg(1000 * e + i),
    age=lambda e, i: LATENCY,
    cam_from=lambda e: 0,
    gap_ticks: int = 20,
) -> tuple[Path, list[str]]:
    """One arm (one joint) and one camera ``cam``, both at ``hz``. Every part is a function of the episode index and
    the tick: ``joint`` gives the measured position, ``command`` the command and its form, ``frame`` the camera frame
    (``None`` skips it), ``age`` how late the frame is written, ``cam_from(e)`` the first tick the camera delivers.
    Between episodes the arm is held where it is and the camera keeps the episode's last frame, for ``gap_ticks`` ticks."""
    clock = Clock()
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="cd" * 32,
        mode="sim",
        started_at_ns=clock.t,
    )
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm("arm", ["j"], hz)
    w.add_camera("cam", cam_hz)
    tick = int(1e9 / hz)
    ids, cur = [], T0

    def step(e: int, i: int, *, inside: bool) -> None:
        clock.t = cur + LATENCY
        w.joint_states("arm", cur, joint(e, i))
        values, space = command(e, i) if inside else (joint(e, i), "joint_position")  # between episodes: hold
        w.action_commanded("arm", cur, values, space=space)
        w.control_step("arm", cur, i, control_source="policy", takeover_phase="autonomous")
        data = frame(e, i) if (i >= cam_from(e) or not inside) else None
        if data is not None:
            clock.t = cur + (age(e, i) if inside else LATENCY)
            w.image("cam", cur, data)

    for e in range(episodes):
        ep = new_id("ep")
        ids.append(ep)
        w.begin_episode(ep, t_ns=cur, source="sim")
        for i in range(ticks):
            cur += tick
            step(e, i, inside=True)
        clock.t = cur + LATENCY
        w.end_episode(t_ns=cur)
        for _ in range(gap_ticks):  # between episodes: the arm holds its last pose
            cur += tick
            step(e, ticks - 1, inside=False)
            w.poll()
        cur += tick
    clock.t = cur + 1_000_000_000
    w.poll()
    w.close()
    return path, ids


def build(path: Path, fault: str | None = None, *, episodes: int = 2) -> tuple[Path, list[str]]:
    """Record ``episodes`` episodes of 3 s on one arm and two cameras at 30 Hz. Returns the path and episode ids."""
    clock = Clock()
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        started_at_ns=clock.t,
    )
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm("follower", JOINTS, 30.0)
    cams = ("cam_top", "cam_side")
    for c in cams:
        w.add_camera(c, 30.0)

    def at(t: int, latency: int = LATENCY) -> int:
        clock.t = t + latency
        return t

    def joint(t: int, k: int, *, empty: bool = False) -> None:
        if fault in ("frozen_joint", "frozen_joint_rest") and e == 0 and k > 20:
            k = 20  # the driver keeps handing over its last reading
        if fault == "static_scene":
            k = 0
        w.joint_states(
            "follower",
            at(t),
            [] if empty else [0.02 * k] * len(JOINTS),  # the arm follows its command
            [] if empty else [0.1] * len(JOINTS),
        )

    ids, n, cur = [], 0, T0
    for e in range(episodes):
        ep = new_id("ep")
        ids.append(ep)
        w.begin_episode(ep, t_ns=cur, source="sim")
        first = e == 0
        held = None  # a joint sample the reordered fault writes one tick late
        for i in range(TICKS):
            n += 1
            cur += TICK
            t = cur
            if fault == "reordered_joint" and first and i == 40:
                held = (t, n)
            else:
                joint(t, n, empty=fault == "empty_joint_values" and first and 10 <= i < 20)
                if held:
                    joint(*held)
                    held = None
            for c in cams:
                if c == "cam_side" and fault == "dead_camera":
                    continue
                if c == "cam_side" and fault == "slow_camera" and i % 3:
                    continue
                if c == "cam_side" and fault == "late_camera" and first and i < 45:
                    continue
                data, latency = jpeg(n * 2 + (c == "cam_side")), LATENCY
                if c == "cam_top" and fault == "frozen_camera" and first and i >= 20:
                    data = jpeg(20)
                if c == "cam_top" and fault == "frozen_camera_each" and i >= 20:
                    data = jpeg(20 + e)  # frozen in every episode, a different frame in each
                if c == "cam_top" and fault == "frozen_camera_both" and n >= 20:
                    data = jpeg(20)  # frozen from the first episode through the last
                if fault == "static_scene":
                    data = jpeg(1)  # a still scene draws the same frame
                if c == "cam_side" and (fault == "stale_camera" or (fault == "stale_last" and e == episodes - 1)):
                    latency = 250_000_000
                if c == "cam_top" and fault == "empty_camera_frames" and first and 10 <= i < 25:
                    data = b""
                w.image(c, at(t, latency), data)
            clock.t = t + LATENCY
            rest = fault == "frozen_joint_rest" and first and n > 20  # at rest: the command stops moving too
            cmd = [0.02 * (20 if rest else n)] * 3
            if fault == "static_scene":
                cmd = [0.0] * 3
            w.action_commanded("follower", t, cmd)
            w.action_applied("follower", t + 1000, cmd)
            w.control_step(
                "follower", t, n, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000
            )
        clock.t = cur + LATENCY
        w.end_episode(t_ns=cur)
        n += 1
        cur += TICK
        joint(cur, n)
        for c in cams:
            if not (c == "cam_side" and fault == "dead_camera"):
                same = fault == "static_scene" or (fault == "frozen_camera_both" and c == "cam_top")
                w.image(c, at(cur), jpeg(1 if fault == "static_scene" else 20 if same else n * 2))
        cur += 700_000_000  # the idle gap between episodes, past the commit wait
        clock.t = cur
        w.poll()
    w.close()
    return path, ids
