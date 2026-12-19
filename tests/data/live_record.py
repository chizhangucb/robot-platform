"""Live proof for A01: record the kinematic arm with a synthetic camera into a raw session file you can open.

    uv run python tests/data/live_record.py /tmp/live.mcap --seconds 30
    rerun /tmp/live.mcap          # or open it in Foxglove

A scripted policy drives the kinematic arm through System 0 on sim time, 30 Hz, in 10 s episodes. The synthetic camera
draws the arm's first two joints as a moving box, JPEG encoded, so the image stream visibly follows the joint plots.
Not a test: pytest does not collect it (``test_live_record.py`` runs a short version).
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import rplat
from rplat import slots
from rplat.data.session import SessionMeta, SessionWriter
from rplat.safety import SafetyLimits, System0, reset_stations
from rplat.schema import InitialCondition, new_id
from rplat.slots import PolicyInput

ARM, CAM = "follower", "cam_top"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HZ = 30.0
DT = 1 / HZ
LEG = [0.5, 0.2, -0.3, 0.4, 0.1, 0.3]
WAYPOINTS = [LEG if i % 2 == 0 else [-x for x in LEG] for i in range(5)]
STEPS_PER_CALL, HORIZON = 5, 10


class SimClock:
    def __init__(self, ns: int = 1_000_000_000):
        self.ns = ns

    def __call__(self) -> int:
        return self.ns

    def seconds(self) -> float:
        return self.ns / 1e9

    def tick(self, s: float) -> None:
        self.ns += round(s * 1e9)


def synthetic_frame(q: np.ndarray, step: int) -> bytes:
    """640x480 JPEG: a box that follows the first two joints on a gradient background, with a frame counter."""
    yy, xx = np.mgrid[0:480, 0:640]
    bg = np.stack([xx / 4, yy / 3, np.full_like(xx, 90)], axis=-1).astype(np.uint8)
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)
    cx, cy = 320 + int(q[0] * 280), 240 + int(q[1] * 400)
    d.rectangle([cx - 40, cy - 40, cx + 40, cy + 40], fill=(240, 200, 40), outline=(0, 0, 0), width=3)
    d.text((12, 12), f"step {step}", fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def record(path: Path, seconds: float = 30.0, episode_s: float = 10.0) -> dict:
    reset_stations()
    clock = SimClock()
    offset_ns = time.time_ns() - clock()
    now = lambda: clock() + offset_ns  # noqa: E731
    sim = slots.create("simulator", "kinematic", clock=clock.seconds)
    robot = sim.build({"robot": "kinematic", "arm": ARM, "joints": list(JOINTS), "goal": [0.4] * 6})
    robot.connect()
    eq = robot.equipment()
    limits = SafetyLimits.from_equipment(eq, watchdog_s=0.5, max_step=0.1, max_speed=1.0)
    policy = slots.create(
        "policy", "scripted", arm=ARM, joints=JOINTS, waypoints=WAYPOINTS, speed=0.5, horizon=HORIZON, dt=DT
    )
    policy.load(None)
    spec = policy.action_spec()
    arm_idx = [i for i, n in enumerate(eq.joint_order) if n.split("/", 1)[0] == ARM]
    cols = [spec.names.index(n) for n in eq.joint_order]

    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        planner_adapter="none",
        started_at_ns=now(),
    )
    w = SessionWriter(path, meta, clock_ns=now)
    w.add_arm(ARM, JOINTS, HZ)
    w.add_camera(CAM, HZ)
    w.add_policy()
    w.event("clock_sync", {"offset_ns": offset_ns})
    s0 = System0(
        robot,
        limits,
        station_id=meta.station_id,
        workspace_id=meta.workspace_id,
        session_id=meta.session_id,
        clock_ns=clock,
    )
    episodes = max(1, round(seconds / episode_s))
    step_index, per_episode = 0, round(seconds / episodes * HZ)
    t_wall = time.perf_counter()
    with s0.running():
        for e in range(episodes):
            ep = new_id("ep")
            policy.reset()
            s0.scene_reset(InitialCondition(arm_start={ARM: [0.0] * 6}, seed=e))
            w.begin_episode(ep, t_ns=now(), source="sim", task_id=None, initial_condition={"seed": e})
            chunk, offset, call = None, 0, ""
            for n in range(per_episode):
                clock.tick(DT)
                obs = robot.observe()
                t_obs = round(obs.t * 1e9) + offset_ns
                q = np.asarray(obs.joints)[arm_idx]
                js = w.joint_states(ARM, t_obs, q.tolist())
                w.image(CAM, t_obs, synthetic_frame(q, step_index))
                if chunk is None or offset >= STEPS_PER_CALL:
                    t_req = now()
                    chunk = policy.infer(PolicyInput(observations={policy.state_key: q}, time_ns=t_obs))
                    call = new_id("pc")
                    w.chunk(
                        now(),
                        policy_call_id=call,
                        checkpoint_id=new_id("ck"),
                        names=list(chunk.names),
                        horizon=chunk.horizon,
                        dt=chunk.dt,
                        data=np.asarray([chunk.row(i) for i in range(chunk.horizon)]).ravel().tolist(),
                        request_ns=t_req,
                        obs_capture_ns=t_obs,
                        observations=[(f"/arm/{ARM}/joint_states", t_obs, js)],
                    )
                    offset = 0
                t_cmd = now()
                step = s0.command(np.asarray(chunk.row(offset))[cols])
                w.action_commanded(ARM, t_cmd, step.commanded[arm_idx].tolist())
                w.action_applied(ARM, step.t_ns + offset_ns, step.applied[arm_idx].tolist())
                w.control_step(
                    ARM,
                    t_cmd,
                    step_index,
                    control_source="policy",
                    takeover_phase="autonomous",
                    policy_call_id=call,
                    chunk_offset=offset,
                    flags=["clamped"] if step.clamped else [],
                    applied_time_ns=step.t_ns + offset_ns,
                )
                step_index += 1
                offset += 1
            w.end_episode(t_ns=now())
            clock.tick(DT)  # every sensor stream delivers a sample captured after the end, then the commit
            q = np.asarray(robot.observe().joints)[arm_idx]
            w.joint_states(ARM, now(), q.tolist())
            w.image(CAM, now(), synthetic_frame(q, step_index))
    w.close()
    reset_stations()
    return {
        "session_id": meta.session_id,
        "path": str(path),
        "steps": step_index,
        "episodes": episodes,
        "wall_s": time.perf_counter() - t_wall,
        "rplat": rplat.__version__,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    if a.seconds < 1 / HZ:
        sys.exit(f"--seconds {a.seconds} records nothing: give at least {1 / HZ:.3f}")
    info = record(a.out, a.seconds)
    print(info)
    sys.exit(0)
