"""Recorded sim6-like sessions for the judge and factory tests: sealed files, indexed, with the facts a sim6 collect
records at each episode's end (``outcome_evidence``), monitor alerts and takeovers.

Kinds of episode (``write_session(platform, kinds)``):

- ``success`` / ``failure``: the ball rests in the tray / lies outside it, with the station's ``in_tray`` flag.
- ``positions_only``: the ball rests in the tray but the flag is missing: sim truth calls it a success from the
  positions, the rule judge cannot call it (it needs the success signal).
- ``none``: no outcome facts recorded at all: no judge can call it.
"""

from __future__ import annotations

from pathlib import Path

from rplat.data.session import SessionMeta, SessionWriter
from rplat.schema import new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID

HZ = 50.0
PERIOD = round(1e9 / HZ)
JOINTS = ("j0", "j1")
TRAY = [0.141, 0.162, 0.0]
IN = {
    "ball_pos": [0.14, 0.16, 0.024],
    "tray_pos": TRAY,
    "ball_radius": 0.02,
    "ball_speed": 0.0,
    "settled_s": 0.5,
    "sim_time": 9.0,
}
OUT = {
    "ball_pos": [0.20, -0.08, 0.02],
    "tray_pos": TRAY,
    "ball_radius": 0.02,
    "ball_speed": 0.0,
    "settled_s": 0.0,
    "sim_time": 9.0,
}


def facts_for(kind: str) -> dict | None:
    if kind == "success":
        return {**IN, "in_tray": True, "outcome": "success"}
    if kind == "failure":
        return {**OUT, "in_tray": False, "outcome": "failure"}
    if kind == "positions_only":
        return dict(IN)
    if kind == "none":
        return None
    raise ValueError(kind)


class _Clock:
    def __init__(self, t: int):
        self.t = t

    def __call__(self) -> int:
        return self.t


def write_session(
    platform,
    kinds,
    *,
    workspace_id: str = LOCAL_WORKSPACE_ID,
    frames: int = 5,
    start_ns: int = 1_000_000_000_000,
    gap_ns: int = 0,
    alerts: dict | None = None,
    takeovers: dict | None = None,
    task_id: str | None = None,
    between: dict | None = None,
) -> tuple[str, list[str]]:
    """One sealed, indexed session with an episode per kind. ``alerts`` and ``takeovers``: episode number ->
    monitor names / number of takeovers reaching ``correcting``. ``gap_ns`` is idle time between episodes.
    ``between``: episode number -> takeovers reaching ``correcting`` in the idle gap after it, in no episode.
    Returns (session id, episode ids)."""
    from rplat.station.loop import index_session

    sid = new_id("ses")
    path = Path(platform.home) / "sessions" / f"{sid}.mcap"
    path.parent.mkdir(parents=True, exist_ok=True)
    clock = _Clock(start_ns)
    meta = SessionMeta(
        session_id=sid,
        workspace_id=workspace_id,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        started_at_ns=start_ns,
    )
    w = SessionWriter(path, meta, clock_ns=clock)
    ids = [new_id("ep") for _ in kinds]
    t = start_ns
    w.add_arm("follower", JOINTS, HZ)
    for n, (kind, eid) in enumerate(zip(kinds, ids)):
        t += PERIOD
        clock.t = t
        w.begin_episode(eid, t_ns=t, source="sim", task_id=task_id, task_version=1 if task_id else None)
        for i in range(frames):
            t += PERIOD
            clock.t = t
            w.joint_states("follower", t, [0.0, 0.0], [0.0, 0.0])
            w.action_commanded("follower", t, [0.0, 0.0])
            w.action_applied("follower", t, [0.0, 0.0])
            w.control_step(
                "follower", t, i, control_source="scripted_skill", takeover_phase="autonomous", applied_time_ns=t
            )
            if i == 1:
                for m in (alerts or {}).get(n, ()):
                    w.event("monitor_alert", {"monitor": m}, episode_id=eid, t_ns=t)
                for _ in range((takeovers or {}).get(n, 0)):
                    w.event(
                        "takeover_transition",
                        {"arm": "follower", "from": "takeover_start", "to": "correcting", "why": "test"},
                        episode_id=eid,
                        t_ns=t,
                    )
        facts = facts_for(kind)
        w.end_episode(t_ns=t, extra={"outcome_evidence": facts} if facts else None)
        t += PERIOD
        clock.t = t
        w.joint_states("follower", t, [0.0, 0.0], [0.0, 0.0])
        w.poll()
        for _ in range((between or {}).get(n, 0)):
            w.event(
                "takeover_transition",
                {"arm": "follower", "from": "takeover_start", "to": "correcting", "why": "test"},
                t_ns=t + max(gap_ns // 2, 1),
            )
        t += gap_ns
    w.close()
    index_session(platform, path)
    return sid, ids


def plan_session(platform, plan, success_of) -> tuple[str, list[str]]:
    """One session with an episode per trial spec of ``plan``, in index order, whose file records the outcome
    ``success_of(spec)`` gives: the simulator's own recorded outcome for each trial (C09 round 2)."""
    specs = sorted(plan.trials, key=lambda s: s.index)
    return write_session(platform, ["success" if success_of(s) else "failure" for s in specs])


def record_verdicts(platform, idx, judge_id, trials) -> None:
    """Record judge ``judge_id``'s verdict on each trial's episode as the trial states it (``record_verdict``)."""
    from rplat.eval.judge_validation import record_verdict
    from rplat.schema import Judge

    rec = platform.meta.get(Judge, judge_id)
    for t in trials:
        if t.episode_id is not None and t.success is not None:
            record_verdict(platform.meta, idx, rec, t.episode_id, "success" if t.success else "failure")


def sim_truth_id(meta, workspace_id: str) -> str:
    """A stored sim truth reference judge of ``workspace_id`` (made once). Fake trial runners name it: a trial with
    no episode has no record of its outcome to read, so it counts only on a reference judge it names (C09 round 2)."""
    from rplat.schema import Judge

    for j in meta.find(Judge, workspace_id=workspace_id):
        if j.adapter == "sim_truth" and j.kind == "ground_truth":
            return j.id
    return meta.put(Judge(workspace_id=workspace_id, name="sim_truth", kind="ground_truth", adapter="sim_truth")).id
