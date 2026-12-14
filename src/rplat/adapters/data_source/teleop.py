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

        t = [1_000_000_000]
        dev = SimLeader(arm=self.arm, waypoints=[(0.3,) * 6], speed=0.5, clock_ns=lambda: t[0])
        joints = tuple(dev.action_spec().parts[0].components)  # the device states its joint names: used by name
        dev.connect()
        dev.begin((0.0,) * len(joints))
        q = np.zeros(len(joints), dtype=np.float32)
        frames = []
        last = None
        for _ in range(self.n_frames):
            t[0] += round(1e9 / self.rate_hz)
            r = dev.read()
            last = _time_ns(r.time_ns, last, "simulated leader")
            frames.append(SourceFrame(time_ns=last, observations={f"{self.arm}/joint_states": q.copy()},
                                      control_source="human", action=tuple(float(v) for v in r.values)))
            q = np.asarray(r.values, dtype=np.float32)
        dev.disconnect()
        yield SourceEpisode(source="sim", frames=tuple(frames), action_names=tuple(f"{self.arm}/{j}" for j in joints),
                            task="teleop_demo",
                            rights={"license": "internal", "origin": "rplat teleop data source (simulated leader)"})

    def _from_files(self) -> Iterator[SourceEpisode]:
        """Committed episodes of sealed files. A sample that came after its episode's commit is not part of it
        (ADR 0007): joint states are filtered with ``rplat.data.loader.after_commit``, the A03 loader's own check.
        Joints are matched by name: the observation is in the joint state message's own name order, and each
        action is the commanded action put into that same order by the commanded stream's names."""
        import bisect
        import math

        import numpy as np

        from rplat.data.loader import after_commit
        from rplat.data.session import SessionReader, commanded_topic, episode_spans, joint_topic

        for path in self.sessions:
            rd = SessionReader(path)
            if not rd.sealed:
                raise ValueError(f"{path}: not sealed, so not read as a data source")
            events = rd.events()
            if any(e["type"] == "record_failed" for e in events):
                raise ValueError(f"{path}: its recording failed, so it is not read as a data source")
            late = after_commit(rd)
            spans = episode_spans(events)
            infos = rd.streams()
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
                arms = sorted({f.arm for f in frames})
                if len(arms) != 1:
                    raise ValueError(f"{path}: episode {ep_id} has control steps for arms {arms}; the teleop import "
                                     "reads one arm per episode")
                arm = arms[0]
                jnames, states = None, []
                for m in rd.messages([joint_topic(arm)]):
                    if late(m.topic, m.log_time_ns, m.sequence):
                        continue  # captured inside an episode, written after its commit: not part of it
                    names = tuple(m.data["name"])
                    if jnames is None:
                        jnames = names
                    elif names != jnames:
                        raise ValueError(f"{path}: {arm} joint states change their joint names: {list(jnames)} "
                                         f"then {list(names)}")
                    pos = tuple(float(x) for x in m.data["position"])
                    if len(pos) != len(names) or not all(math.isfinite(x) for x in pos):
                        raise ValueError(f"{path}: {arm} joint state at {m.log_time_ns} is not {len(names)} finite "
                                         f"values: {list(pos)}")
                    states.append((m.log_time_ns, pos))
                cnames = next((tuple(i.names) for i in infos if i.topic == commanded_topic(arm)), ())
                if (jnames is None or len(set(jnames)) != len(jnames) or set(cnames) != set(jnames)
                        or len(cnames) != len(jnames)):
                    raise ValueError(f"{path}: {arm} joint names {list(jnames or ())} and commanded names "
                                     f"{list(cnames)} do not match one to one: joints are matched by name only")
                to_joint = [cnames.index(n) for n in jnames]
                times = [x[0] for x in states]
                out = []
                for fr in sorted(frames, key=lambda f: f.log_time_ns):
                    i = bisect.bisect_right(times, fr.log_time_ns) - 1
                    if i < 0:
                        raise ValueError(f"{path}: episode {ep_id} step {fr.step} has no joint state before it")
                    if len(fr.commanded) != len(cnames) or not all(math.isfinite(x) for x in fr.commanded):
                        raise ValueError(f"{path}: episode {ep_id} step {fr.step} commands {list(fr.commanded)}: "
                                         f"not {len(cnames)} finite values")
                    out.append(SourceFrame(time_ns=fr.log_time_ns,
                                           observations={f"{arm}/joint_states": np.asarray(states[i][1],
                                                                                                dtype="float32")},
                                           control_source=fr.control_source,
                                           action=tuple(float(fr.commanded[k]) for k in to_joint)))
                last = None
                for f in out:
                    last = _time_ns(f.time_ns, last, f"{path}: episode {ep_id}")
                yield SourceEpisode(source=sp["start_data"].get("source", "sim"), frames=tuple(out),
                                    action_names=tuple(f"{arm}/{n}" for n in jnames), task=sp["start_data"].get(
                                        "task_id") or "",
                                    rights={"license": "internal", "origin": f"rplat session {rd.meta.session_id}"})


def _time_ns(t, last: int | None, where: str) -> int:
    """A frame time as int ns: a finite whole number strictly after ``last``, or ValueError naming why."""
    import math

    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t != math.floor(t):
        raise ValueError(f"{where}: time {t!r} is not a finite whole number of ns")
    if last is not None and int(t) <= last:
        raise ValueError(f"{where}: time {int(t)} does not follow {last}: a capture time repeats or goes back")
    return int(t)
