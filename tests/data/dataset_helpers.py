"""Shared builders for the dataset tests: small raw sessions with a known motion, and a local platform to read them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from data_helpers import STEP, Clock, new_meta
from rplat.data.index import Index
from rplat.data.revision import Datasets
from rplat.data.session import SessionWriter
from rplat.platform import Platform
from rplat.schema import new_id

JOINTS = ("shoulder_pan", "elbow_flex", "gripper")
ARM = "follower"


@dataclass
class EpSpec:
    """One episode: ``lead`` still steps, ``move`` moving steps, ``trail`` still steps. ``phases`` maps a step
    number inside the episode to a takeover phase, ``source_at`` to a control source, ``latch`` steps carry the
    stop latch."""

    lead: int = 8
    move: int = 30
    trail: int = 8
    source: str = "sim"
    task_id: str | None = None
    phases: Mapping[int, str] = field(default_factory=dict)
    control: Mapping[int, str] = field(default_factory=dict)
    latch: Sequence[int] = ()
    skip_applied: Sequence[int] = ()  # steps System 0 recorded no applied action for


def record_session(
    path: Path,
    specs: Sequence[EpSpec],
    *,
    ws: str | None = None,
    station: str | None = None,
    role: str = ARM,
    step_ns: int = STEP,
    hz: float | None = None,
) -> tuple[Path, list[str]]:
    """A sealed raw session of ``specs`` with control steps ``step_ns`` apart, no cameras. The stated rate
    (``nominal_hz``) is ``hz``, else 30 Hz for the default step (33 ms, 30.3 Hz) and the step's own rate for any
    other, to the millihertz, as a station states its configured rate and stamps whole nanoseconds (33_333_333 ns
    steps state 30 Hz). Returns the path and the episode ids."""
    clock = Clock()
    meta = new_meta(workspace_id=ws or new_id("ws"), station_id=station or new_id("sta"), started_at_ns=clock.t)
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm(role, JOINTS, hz if hz is not None else (30.0 if step_ns == STEP else round(1e9 / step_ns, 3)))
    ids, step = [], 0
    for k, s in enumerate(specs):
        ep = new_id("ep")
        ids.append(ep)
        w.begin_episode(ep, t_ns=clock.t, source=s.source, task_id=s.task_id, initial_condition={"seed": k})
        n = s.lead + s.move + s.trail
        for i in range(n):
            t = clock.tick(step_ns)
            m = min(max(i - s.lead + 1, 0), s.move)  # steps of motion done so far
            pos = [0.02 * m * (1 + 0.1 * j) for j in range(len(JOINTS))]
            w.joint_states(role, t, pos, [0.0] * len(JOINTS))
            w.action_commanded(role, t, [p + 0.01 for p in pos])
            if i not in s.skip_applied:
                w.action_applied(role, t + 1000, pos)
            w.control_step(
                role,
                t,
                step + i,
                control_source=s.control.get(i, "human"),
                takeover_phase=s.phases.get(i, "autonomous"),
                applied_time_ns=None if i in s.skip_applied else t + 1000,
                flags=("stop_latch",) if i in s.latch else (),
            )
        w.end_episode(t_ns=clock.t)
        t = clock.tick(step_ns)
        w.joint_states(role, t, pos, [0.0] * len(JOINTS))
        w.poll()
        step += n
        clock.tick(step_ns * 3)
    w.close()
    return path, ids


class World:
    """A local platform (sqlite meta, local blobs) with an index, and ``add`` to put sessions in it."""

    def __init__(self, home: Path):
        self.home = home
        self.platform = Platform.ephemeral(home)
        self.index = Index(home / "index")
        self.ds = Datasets.from_platform(self.platform, index=self.index)
        self.task = new_id("task")
        self.member = new_id("mem")
        self.ws: str | None = None

    def add(
        self, specs: Sequence[EpSpec], name: str | None = None, step_ns: int = STEP, hz: float | None = None
    ) -> list[str]:
        path, ids = record_session(
            self.home / f"{name or new_id('ses')}.mcap", specs, ws=self.ws, step_ns=step_ns, hz=hz
        )
        from rplat.data.session import SessionReader

        meta = SessionReader(path).meta
        self.ws = self.ws or meta.workspace_id
        self.index.ingest(path)
        self.ds.paths[meta.session_id] = path
        self.ds.refresh()
        return ids

    def recipe(self, steps: Sequence[Mapping], **kw):
        from rplat.data.derive import RevisionRecipe

        sessions = kw.pop("sessions", None) or [s.id for s in self.index.sessions()]
        d = {"name": "rev", "task": self.task, "sessions": sessions, "steps": list(steps)} | kw
        return RevisionRecipe.from_dict(d)

    def revise(self, steps: Sequence[Mapping], **kw):
        from rplat.data.derive import revise

        member = kw.pop("member", None)
        return revise(self.ds, self.recipe(steps, **kw), member_id=member)
