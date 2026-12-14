"""Teleop data source: the episodes people (or a scripted demonstrator) drove, as source episodes.

With ``sessions`` it reads sealed raw session files recorded by ``rplat collect`` (or any session) and yields each
committed episode with its frames tagged by the control source the file recorded (``human`` for teleop rows, so a
later step can tell them from policy rows). With none it drives a simulated leader arm against a kinematic follower
for a few frames, which is what the conformance test and a quick demo use. Reads files only: it never touches a
robot.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from rplat.slots import DataSource, SourceEpisode, SourceFrame, register

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@register("data_source", "teleop")
class TeleopDataSource(DataSource):
    """Teleop episodes from recorded sessions, or a short simulated take when none are named."""

    CAPABILITIES = frozenset({"actions", "rights"})

    def __init__(self, sessions: Sequence[str | Path] = (), arm: str = "follower", frames: int = 30,
                 rate_hz: float = 30.0):
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 2:
            raise ValueError("frames must be a whole number >= 2")
        self.sessions = tuple(Path(p) for p in sessions)
        self.arm, self.n_frames, self.rate_hz = arm, frames, float(rate_hz)

    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        left = max(0, limit)
        for ep in (self._from_files() if self.sessions else self._simulated()):
            if left <= 0:
                return
            left -= 1
            yield ep

    def _simulated(self) -> Iterator[SourceEpisode]:
        """One take of a simulated leader against a follower that reaches each target one step later."""
        import numpy as np

        from rplat.adapters.teleop.sim_leader import SimLeader

        names = tuple(f"{self.arm}/{j}" for j in JOINTS)
        t = [1_000_000_000]
        dev = SimLeader(arm=self.arm, waypoints=[(0.3,) * 6], speed=0.5, clock_ns=lambda: t[0])
        dev.connect()
        dev.begin((0.0,) * 6)
        q = np.zeros(6, dtype=np.float32)
        frames = []
        for _ in range(self.n_frames):
            t[0] += round(1e9 / self.rate_hz)
            r = dev.read()
            frames.append(SourceFrame(time_ns=r.time_ns, observations={f"{self.arm}/joint_states": q.copy()},
                                      control_source="human", action=tuple(float(v) for v in r.values)))
            q = np.asarray(r.values, dtype=np.float32)
        dev.disconnect()
        yield SourceEpisode(source="sim", frames=tuple(frames), action_names=names, task="teleop_demo",
                            rights={"license": "internal", "origin": "rplat teleop data source (simulated leader)"})

    def _from_files(self) -> Iterator[SourceEpisode]:
        import bisect

        import numpy as np

        from rplat.data.session import SessionReader, episode_spans, joint_topic

        for path in self.sessions:
            rd = SessionReader(path)
            if not rd.sealed:
                raise ValueError(f"{path}: not sealed, so not read as a data source")
            events = rd.events()
            if any(e["type"] == "record_failed" for e in events):
                raise ValueError(f"{path}: its recording failed, so it is not read as a data source")
            spans = episode_spans(events)
            by_ep: dict[str, list] = {}
            for fr in rd.frames():
                if fr.episode_id is not None:
                    by_ep.setdefault(fr.episode_id, []).append(fr)
            for ep_id, sp in sorted(spans.items(), key=lambda kv: kv[1]["start"]):
                frames = by_ep.get(ep_id)
                if sp["commit"] is None:
                    continue  # an episode without a commit is not complete
                if not frames:
                    raise ValueError(f"{path}: episode {ep_id} has a commit but no control steps")
                arm = frames[0].arm
                states = [(m.log_time_ns, tuple(m.data["position"])) for m in rd.messages([joint_topic(arm)])]
                times = [x[0] for x in states]
                out = []
                for fr in sorted(frames, key=lambda f: f.log_time_ns):
                    i = bisect.bisect_right(times, fr.log_time_ns) - 1
                    if i < 0:
                        raise ValueError(f"{path}: episode {ep_id} step {fr.step} has no joint state before it")
                    out.append(SourceFrame(time_ns=fr.log_time_ns,
                                           observations={f"{arm}/joint_states": np.asarray(states[i][1],
                                                                                                dtype="float32")},
                                           control_source=fr.control_source, action=tuple(fr.commanded)))
                if len({f.time_ns for f in out}) != len(out):
                    raise ValueError(f"{path}: episode {ep_id} repeats a capture time")
                joints = rd.streams()
                names = next((s.names for s in joints if s.topic == joint_topic(arm)), ())
                yield SourceEpisode(source=sp["start_data"].get("source", "sim"), frames=tuple(out),
                                    action_names=tuple(f"{arm}/{n}" for n in names), task=sp["start_data"].get(
                                        "task_id") or "",
                                    rights={"license": "internal", "origin": f"rplat session {rd.meta.session_id}"})
