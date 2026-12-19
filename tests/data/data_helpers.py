"""Shared builders for the raw session tests."""

from __future__ import annotations

import io
from pathlib import Path

import zstandard
from mcap.exceptions import EndOfFile
from mcap.records import Channel, Chunk, Message
from mcap.stream_reader import StreamReader

from rplat.data.session import SessionMeta, SessionWriter
from rplat.schema import new_id

JOINTS = ("shoulder_pan", "elbow_flex", "gripper")
STEP = 33_000_000  # 30 Hz in ns
T0 = 1_800_000_000_000_000_000


class Clock:
    """A station clock the test moves by hand."""

    def __init__(self, t: int = T0):
        self.t = t

    def __call__(self) -> int:
        return self.t

    def tick(self, ns: int) -> int:
        self.t += ns
        return self.t


def new_meta(**kw) -> SessionMeta:
    d = dict(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        planner_adapter="none",
    )
    d.update(kw)
    return SessionMeta(**d)


def jpeg(tag: int) -> bytes:
    return b"\xff\xd8" + bytes([tag % 256]) * 20 + b"\xff\xd9"


def record_episode(
    w: SessionWriter,
    clock: Clock,
    *,
    role: str = "follower",
    cams=("cam_top",),
    steps: int = 10,
    step0: int = 0,
    ep_id: str | None = None,
    finish: bool = True,
    task_id: str | None = None,
    **start,
) -> tuple[str, int]:
    """One episode of ``steps`` control steps at 30 Hz. Returns the episode id and the next step index. With
    ``finish`` it ends the episode and delivers one sample per sensor stream captured after the end."""
    ep = ep_id or new_id("ep")
    start.setdefault("source", "sim")
    w.begin_episode(ep, t_ns=clock.t, task_id=task_id, **start)
    for i in range(steps):
        t = clock.tick(STEP)
        w.joint_states(role, t, [0.01 * (step0 + i)] * len(JOINTS), [0.0] * len(JOINTS))
        for c in cams:
            w.image(c, t, jpeg(step0 + i))
        w.action_commanded(role, t, [0.02 * (step0 + i)] * len(JOINTS))
        w.action_applied(role, t + 1000, [0.015 * (step0 + i)] * len(JOINTS))
        w.control_step(
            role, t, step0 + i, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000
        )
    if finish:
        w.end_episode(t_ns=clock.t)
        t = clock.tick(STEP)
        w.joint_states(role, t, [0.0] * len(JOINTS))
        for c in cams:
            w.image(c, t, jpeg(0))
    return ep, step0 + steps


def new_writer(
    path: Path, clock: Clock | None = None, *, cams=("cam_top",), meta: SessionMeta | None = None, **kw
) -> tuple[SessionWriter, Clock]:
    clock = clock or Clock()
    w = SessionWriter(path, meta or new_meta(started_at_ns=clock.t), clock_ns=clock, **kw)
    w.add_arm("follower", JOINTS, 30.0)
    for c in cams:
        w.add_camera(c, 30.0)
    return w, clock


def chunks_of(path: Path) -> list[list[tuple[str, int]]]:
    """Each chunk of a file as its list of (topic, sequence), in file order, read without the mcap summary."""
    out: list[list[tuple[str, int]]] = []
    topics: dict[int, str] = {}

    def records(stream, **kw):
        try:
            yield from StreamReader(stream, **kw).records
        except EndOfFile:
            return  # an unsealed file ends at a record boundary

    with open(path, "rb") as f:
        for rec in records(f, emit_chunks=True):
            if isinstance(rec, Chunk):
                body = rec.data
                if rec.compression == "zstd":
                    body = zstandard.ZstdDecompressor().decompress(body, max_output_size=rec.uncompressed_size)
                msgs = []
                for r in records(io.BytesIO(body), skip_magic=True):
                    if isinstance(r, Channel):
                        topics[r.id] = r.topic
                    elif isinstance(r, Message):
                        msgs.append((topics[r.channel_id], r.sequence))
                out.append(msgs)
    return out
