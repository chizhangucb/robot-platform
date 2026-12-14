"""Replay a failed episode's initial condition in the twin.

``failure_reproduction`` needs a twin at L2 or better (``rplat twin decide``). A lower twin is refused by that
name. The replay sends the episode's commanded actions through System 0 on sim6. It reproduces only when that
replay also fails. A success, a missing initial condition, an outcome that is not failure, or a non-finite
action is refused and nothing is called a reproduction.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rplat.twin.fidelity import Assessment

DECISION = "failure_reproduction"


class ReproduceRefused(ValueError):
    """The episode cannot be replayed. The reason names what is missing or wrong."""


def require_decision(scene: Any, state: Any, decision: str) -> Assessment:
    """The twin's assessment when it may take ``decision``. Otherwise ``VerdictRefused``, naming the decision
    and the level. Never a quieter fallback."""
    from rplat.twin import fidelity as fid

    need = fid.required_level(decision)
    assessment = fid.assess(scene, state)
    if assessment.level is None or fid.LEVELS.index(assessment.level) < fid.LEVELS.index(need):
        lacking = "; ".join(assessment.blockers.get(need, assessment.blockers.get("L1", ["a lower level first"])))
        raise fid.VerdictRefused(f"{decision} needs a twin at {need}; this twin of {assessment.twin_of} is at "
                                 f"{assessment.level_name}. {lacking}")
    return assessment


def _ic(episode: Any, scene_digest: str) -> dict[str, Any]:
    ic = episode.initial_condition
    if ic.seed is None and not dict(ic.objects):
        raise ReproduceRefused(f"episode {episode.id} has no initial condition: no seed and no object pose")
    if ic.lighting or ic.sku:
        raise ReproduceRefused(f"episode {episode.id} sets lighting or sku, which sim6 does not vary")
    tags = list(ic.tags or ())
    scenes = [t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("scene:")]
    if len(scenes) > 1:
        raise ReproduceRefused(f"episode {episode.id} names more than one scene")
    if scenes and scenes[0] != scene_digest:
        raise ReproduceRefused(f"episode {episode.id} was recorded on scene {scenes[0][:12]}, the twin scene is "
                               f"{scene_digest[:12]}")
    body: dict[str, Any] = {}
    if ic.seed is not None:
        if isinstance(ic.seed, bool) or not isinstance(ic.seed, int) or ic.seed < 0:
            raise ReproduceRefused(f"episode {episode.id} seed is {ic.seed!r}, not a whole number >= 0")
        body["seed"] = ic.seed
    if ic.objects:
        body["objects"] = {k: list(v) for k, v in ic.objects.items()}
    if ic.arm_start:
        body["arm_start"] = {k: list(v) for k, v in ic.arm_start.items()}
    return body


@dataclass(frozen=True)
class RecordedActions:
    """Commanded actions and the one rate they were recorded at."""

    actions: tuple[tuple[float, ...], ...]
    hz: float


def actions_of(episode: Any, path: Any, sha256: str) -> RecordedActions:
    """Commanded actions of one episode, from the bytes the index hashed. A changed file is refused.

    The rate is the gap between those actions. Uneven or missing gaps are refused: a replay at another
    rate is a different experiment."""
    import numpy as np

    from rplat.data.loader import RawFileChanged, cached_tracks

    if not isinstance(sha256, str) or len(sha256) != 64:
        raise ReproduceRefused(f"the index has no sha256 for the raw file of episode {episode.id}")
    try:
        tracks = cached_tracks(path, sha256)
    except RawFileChanged as e:
        raise ReproduceRefused(str(e)) from None
    if "follower" not in tracks.arms:
        raise ReproduceRefused(f"episode {episode.id} has no follower arm to replay")
    arm = tracks.arms["follower"]
    if episode.start_time_ns is None or episode.end_time_ns is None:
        raise ReproduceRefused(f"episode {episode.id} has no time window")
    if episode.end_time_ns < episode.start_time_ns:
        raise ReproduceRefused(f"episode {episode.id} ends before it starts")
    lo, hi = arm.window(episode.start_time_ns, episode.end_time_ns)
    rows = arm.action[lo:hi]
    if len(rows) == 0:
        raise ReproduceRefused(f"episode {episode.id} has no commanded actions in its window")
    if not np.isfinite(rows).all():
        raise ReproduceRefused(f"episode {episode.id} has a non-finite commanded action")
    if rows.shape[1] != 6:
        raise ReproduceRefused(f"episode {episode.id} actions have width {rows.shape[1]}, sim6 has 6 joints")
    times = np.asarray(arm.t[lo:hi])
    gaps = np.diff(times.astype(np.int64))
    if len(gaps) == 0 or int(gaps.min()) < 1:
        raise ReproduceRefused(f"episode {episode.id} has no positive time gap between commanded actions, "
                               "so the replay rate is unknown")
    if int(gaps.min()) != int(gaps.max()):
        raise ReproduceRefused(f"episode {episode.id} commanded actions are not evenly spaced "
                               f"({int(gaps.min())} to {int(gaps.max())} ns), so the replay rate is ambiguous")
    return RecordedActions(tuple(tuple(float(x) for x in row) for row in rows), 1e9 / int(gaps[0]))


@dataclass(frozen=True)
class Reproduction:
    episode_id: str
    twin_id: str
    scene_digest: str
    decision: str
    level: str
    seed: int | None
    steps: int
    replay_succeeded: bool
    reproduced: bool
    ball_m: tuple[float, float, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "twin_id": self.twin_id, "scene_digest": self.scene_digest,
                "decision": self.decision, "level": self.level, "seed": self.seed, "steps": self.steps,
                "replay_succeeded": self.replay_succeeded, "reproduced": self.reproduced,
                "ball_m": list(self.ball_m), "reason": self.reason}

    def text(self) -> str:
        head = "reproduced" if self.reproduced else "not reproduced"
        return (f"{self.decision}: {head} ({self.episode_id}, {self.steps} steps, ball "
                f"{', '.join(f'{x:.4f}' for x in self.ball_m)} m)"
                + (f"\n{self.reason}" if self.reason else ""))


def reproduce(scene: Any, state: Any, episode: Any, actions: Sequence[Sequence[float]], *, twin_id: str,
              hz: float | None = None) -> Reproduction:
    """Replay ``actions`` from the episode's initial condition. Refuses before any motion when the twin, the
    outcome or the initial condition cannot support a failure reproduction."""
    from rplat.adapters.data_source.sim_generator import SimGenError, replay_actions

    assessment = require_decision(scene, state, DECISION)
    if not isinstance(twin_id, str) or not twin_id.strip():
        raise ReproduceRefused(f"the twin has no id, got {twin_id!r}")
    if episode.outcome != "failure":
        raise ReproduceRefused(f"episode {episode.id} outcome is {episode.outcome!r}, not failure")
    ic = _ic(episode, assessment.scene_digest)
    if not actions:
        raise ReproduceRefused(f"episode {episode.id} has no actions to replay")
    if hz is None:
        raise ReproduceRefused(f"episode {episode.id} has no replay rate")
    try:
        rolled = replay_actions(ic, actions, hz=hz, scene=scene)
    except SimGenError as e:
        raise ReproduceRefused(str(e)) from None
    reproduced = not rolled.success
    reason = "" if reproduced else "the replay succeeded: the failure did not come back"
    return Reproduction(episode.id, twin_id.strip(), assessment.scene_digest, DECISION, assessment.level or "",
                       ic.get("seed"), len(rolled.frames), rolled.success, reproduced, rolled.ball, reason)
