"""Replay a failed episode's initial condition in the twin.

``failure_reproduction`` needs a twin at L2 or better (``rplat twin decide``). A lower twin is refused by that
name. The replay sends the episode's commanded actions through System 0 on sim6. It reproduces only when that
replay also fails and tracks the episode's recorded joint states: every joint of every step within
``TRACKING_LIMIT_RAD``. A success, a replay that drifts from the recorded joints, a missing initial condition or
joint state, an outcome that is not failure, or a non-finite action is refused, and nothing is called a
reproduction.

Timing. Each action is replayed at its recorded time, which is right for a real arm, and the first one a
nominal period after the reset, as it was recorded. A sim6 ``rplat run`` differs in one way: each control tick
steps a fixed ``1 / control_hz`` of sim time (1/30 s at 30 Hz) whatever the wall clock did, and the recorded times
are the wall clock's. So a sim6 run with late ticks, replayed at its recorded times, drifts a little from what it
recorded (0.008 rad on a 30 Hz run with a 97 ms tick, against 0.002 rad at one even step per tick). That drift is
in the tracking error every reproduction reports, and the limit leaves room for it.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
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


def _ic(episode: Any, scene_digest: str) -> tuple[dict[str, Any], str | None]:
    """The episode's recorded initial condition, and the scene it says it ran on (its ``scene:`` tag), if any."""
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
    return body, (scenes[0] if scenes else None)


#: how far a replayed joint may sit from the recorded one at any step (rad) for the replay to count as the episode
#: coming back. Measured on 30 Hz sim6 runs replayed at their recorded times: within 0.008 rad on the asset and
#: 0.025 rad on the stand-in L2 twin; a twin that drifts from the recording (a success on the asset that fails on
#: that twin) was 0.066 rad off.
TRACKING_LIMIT_RAD = 0.05

# Real ``rplat run`` episodes jitter (about 20 to 50 ms at 30 Hz). A gap past this is not a control tick.
MAX_COMMAND_GAP_NS = 200_000_000


@dataclass(frozen=True)
class RecordedActions:
    """Commanded actions at the times they were recorded. ``hz`` is the nominal rate from the median gap.
    ``states`` are the joint states the episode recorded at each action's time (the latest at or before it), in
    sim6's joint order: what a replay is checked against."""

    actions: tuple[tuple[float, ...], ...]
    hz: float
    times_ns: tuple[int, ...]
    states: tuple[tuple[float, ...], ...] = ()


def command_timeline(times: Any, episode_id: str) -> tuple[tuple[int, ...], float]:
    """Action times that can be replayed, and the nominal rate (median gap).

    Refuses non-finite times, times that do not strictly increase, a single sample (the rate is unknown), or a
    gap over ``MAX_COMMAND_GAP_NS``. Uneven gaps inside that limit are kept and replayed at those times.
    """
    import math

    import numpy as np

    arr = np.asarray(times)
    if arr.size == 0 or getattr(arr.dtype, "kind", "") not in "iuf":
        raise ReproduceRefused(f"episode {episode_id} commanded action times are not finite")
    floated = arr.astype(float)
    if not np.isfinite(floated).all():
        raise ReproduceRefused(f"episode {episode_id} commanded action times are not finite")
    as_int = arr.astype(np.int64)
    if arr.dtype.kind == "f" and not np.array_equal(as_int.astype(float), floated):
        raise ReproduceRefused(f"episode {episode_id} commanded action times are not whole nanoseconds")
    if len(as_int) < 2:
        raise ReproduceRefused(f"episode {episode_id} has no positive time gap between commanded actions, "
                               "so the replay timing is unknown")
    gaps = np.diff(as_int)
    if int(gaps.min()) < 1:
        raise ReproduceRefused(f"episode {episode_id} commanded action times are not increasing")
    widest = int(gaps.max())
    if widest > MAX_COMMAND_GAP_NS:
        raise ReproduceRefused(f"episode {episode_id} has a {widest} ns gap between commanded actions, "
                               f"over the limit of {MAX_COMMAND_GAP_NS} ns")
    med = float(np.median(gaps))
    if not math.isfinite(med) or med < 1:
        raise ReproduceRefused(f"episode {episode_id} commanded action times are not finite")
    return tuple(int(t) for t in as_int), 1e9 / med


def actions_of(episode: Any, path: Any, sha256: str) -> RecordedActions:
    """Commanded actions of one episode, from the bytes the index hashed. A changed file is refused.

    Each action keeps its recorded time. The nominal rate is the median gap, for the integrator. A replay
    uses the recorded times, not one even rate."""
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
    times_ns, hz = command_timeline(arm.t[lo:hi], episode.id)
    states = _recorded_states(arm, lo, hi, episode.id)
    return RecordedActions(tuple(tuple(float(x) for x in row) for row in rows), hz, times_ns, states)


def _recorded_states(arm: Any, lo: int, hi: int, episode_id: str) -> tuple[tuple[float, ...], ...]:
    """The follower's recorded joint states for rows ``lo:hi``, checked: named as sim6's joints in sim6's order,
    and finite at every action (a step with no joint state at or before it is refused, never skipped)."""
    import numpy as np

    from rplat.adapters.data_source.sim_generator import JOINTS, ROLE

    names = tuple(str(n) for n in arm.joint_names)
    bare = tuple(n[len(ROLE) + 1:] if n.startswith(f"{ROLE}/") else n for n in names)
    if bare != tuple(JOINTS):
        raise ReproduceRefused(f"episode {episode_id} joint states are named {list(names)}, sim6's joints are "
                               f"{list(JOINTS)}")
    rows = np.asarray(arm.state[lo:hi], dtype=float)
    if rows.ndim != 2 or rows.shape != (hi - lo, len(JOINTS)):
        raise ReproduceRefused(f"episode {episode_id} has no recorded joint state for every commanded action")
    bad = np.flatnonzero(~np.isfinite(rows).all(axis=1))
    if bad.size:
        raise ReproduceRefused(f"episode {episode_id} has no recorded joint state at or before commanded action "
                               f"{int(bad[0])}, so the replay cannot be checked against it")
    return tuple(tuple(float(x) for x in row) for row in rows)


@dataclass(frozen=True)
class Tracking:
    """How far the replay's joints sat from the recorded ones: the worst joint at the worst step, and the RMS over
    every joint and step (rad)."""

    max_rad: float
    rms_rad: float
    step: int
    joint: str
    limit_rad: float = TRACKING_LIMIT_RAD

    @property
    def ok(self) -> bool:
        return self.max_rad <= self.limit_rad

    def to_dict(self) -> dict[str, Any]:
        return {"max_rad": self.max_rad, "rms_rad": self.rms_rad, "step": self.step, "joint": self.joint,
                "limit_rad": self.limit_rad, "ok": self.ok}

    def text(self) -> str:
        return (f"tracking: max {self.max_rad:.4f} rad ({self.joint}, step {self.step}), rms {self.rms_rad:.4f} rad, "
                f"limit {self.limit_rad:g} rad")


def _checked_states(states: Any, n: int, episode_id: str) -> tuple[tuple[float, ...], ...]:
    """The recorded joint states a replay is checked against, one per action, each six finite numbers. Anything
    else is refused before motion."""
    import math

    from rplat.adapters.data_source.sim_generator import JOINTS

    if states is None or isinstance(states, (str, bytes)) or not hasattr(states, "__len__") or len(states) == 0:
        raise ReproduceRefused(f"episode {episode_id} has no recorded joint states, so the replay cannot be "
                               "checked against them")
    if len(states) != n:
        raise ReproduceRefused(f"episode {episode_id} has {len(states)} recorded joint states for {n} actions")
    out = []
    for i, row in enumerate(states):
        try:
            vals = tuple(float(x) for x in row)
        except (TypeError, ValueError):
            raise ReproduceRefused(f"episode {episode_id} recorded joint state {i} is not numbers") from None
        if len(vals) != len(JOINTS) or not all(math.isfinite(x) for x in vals):
            raise ReproduceRefused(f"episode {episode_id} recorded joint state {i} is not {len(JOINTS)} finite "
                                   f"numbers: {list(row)!r}")
        out.append(vals)
    return tuple(out)


def tracking(replayed: Sequence[Sequence[float]], recorded: Sequence[Sequence[float]]) -> Tracking:
    """The tracking error of ``replayed`` joint states against ``recorded`` ones, step by step."""
    import numpy as np

    from rplat.adapters.data_source.sim_generator import JOINTS

    got, want = np.asarray(replayed, dtype=float), np.asarray(recorded, dtype=float)
    if got.shape != want.shape or got.ndim != 2 or got.shape[1] != len(JOINTS) or got.shape[0] == 0:
        raise ReproduceRefused(f"the replay has {got.shape} joint states, the episode recorded {want.shape}")
    err = np.abs(got - want)
    if not np.isfinite(err).all():
        raise ReproduceRefused("the replay's joint states are not finite")
    step, joint = (int(x) for x in np.unravel_index(int(err.argmax()), err.shape))
    return Tracking(float(err[step, joint]), float(np.sqrt(np.mean(err ** 2))), step, JOINTS[joint])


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
    start: dict = field(default_factory=dict)  # the episode's own start (recorded, or drawn where it ran)
    applied_start: dict = field(default_factory=dict)  # what the twin held after the reset, read back
    # the assessed twin scene that was loaded; ``scene_digest`` is the scene that ran, which differs from it only
    # when the episode's own tray replaced the twin's (that value is sourced to the episode)
    twin_scene_digest: str = ""
    tracking: Tracking | None = None  # the replay's joints against the recorded ones

    def to_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "twin_id": self.twin_id, "scene_digest": self.scene_digest,
                "twin_scene_digest": self.twin_scene_digest,
                "decision": self.decision, "level": self.level, "seed": self.seed, "steps": self.steps,
                "replay_succeeded": self.replay_succeeded, "reproduced": self.reproduced,
                "ball_m": list(self.ball_m), "reason": self.reason, "start": self.start,
                "applied_start": self.applied_start,
                "tracking": self.tracking.to_dict() if self.tracking is not None else None}

    def text(self) -> str:
        head = "reproduced" if self.reproduced else "not reproduced"
        def pose(start: dict, name: str) -> str:
            xs = dict(start.get("objects") or {}).get(name, ())
            return "[" + ", ".join(f"{float(x):.4f}" for x in list(xs)[:3]) + "]"

        ran = self.scene_digest[:12] + ("" if self.scene_digest == self.twin_scene_digest or not self.twin_scene_digest
                                        else f" (twin {self.twin_scene_digest[:12]} with the episode's tray)")
        return (f"{self.decision}: {head} ({self.episode_id}, {self.steps} steps, ball "
                f"{', '.join(f'{x:.4f}' for x in self.ball_m)} m)\n"
                f"scene {ran}; start ball {pose(self.start, 'ball')} tray {pose(self.start, 'tray')}, applied ball "
                f"{pose(self.applied_start, 'ball')} tray {pose(self.applied_start, 'tray')}"
                + (f"\n{self.tracking.text()}" if self.tracking is not None else "")
                + (f"\n{self.reason}" if self.reason else ""))


def _same_station(episode: Any, station_id: str | None) -> None:
    """Refuse an episode recorded on a station other than the twin's, one that records no station, or a twin whose
    station was not given. Nothing passes unchecked."""
    eid = getattr(episode, "id", "?")
    ep_station = getattr(episode, "station_id", None)
    if not (isinstance(ep_station, str) and ep_station.strip()):
        raise ReproduceRefused(f"episode {eid} records no station ({ep_station!r}), so it cannot be matched to the "
                               "twin's station")
    if not (isinstance(station_id, str) and station_id.strip()):
        raise ReproduceRefused(f"episode {eid} was recorded on station {ep_station!r}, and the twin station was "
                               f"not given ({station_id!r})")
    if ep_station != station_id.strip():
        raise ReproduceRefused(f"episode {eid} was recorded on station {ep_station!r}, "
                               f"not the twin's station {station_id.strip()!r}")


def asset_pins_of(meta: Any, session: Any) -> dict[str, str] | None:
    """The sim6 asset pins the episode's station snapshot recorded for its follower arm, None when it recorded
    none (then a seed cannot be drawn where the episode ran, and ``reproduce`` refuses by name)."""
    from rplat.schema import StationSnapshot

    snap_id = getattr(session, "snapshot_id", None)
    if not snap_id or meta is None:
        return None
    snap = meta.try_get(StationSnapshot, snap_id)
    if snap is None or (getattr(session, "snapshot_digest", None) and snap.digest != session.snapshot_digest):
        return None
    arms = [d for d in snap.devices if d.kind == "arm" and d.role == "follower"]
    if len(arms) != 1:
        return None
    pins = dict(arms[0].params).get("asset_pins")
    return dict(pins) if isinstance(pins, dict) or hasattr(pins, "items") else None


def reproduce(scene: Any, state: Any, episode: Any, actions: Sequence[Sequence[float]], *, twin_id: str,
              hz: float | None = None, times_ns: Sequence[int] | None = None,
              station_id: str | None = None, asset_pins: Any = None,
              states: Sequence[Sequence[float]] | None = None) -> Reproduction:
    """Replay ``actions`` from the episode's initial condition. Refuses before any motion when the twin, the
    station, the outcome or the initial condition cannot support a failure reproduction.

    The start is the episode's own (``recorded_start``). Recorded poses are kept. A part the episode did not record
    is drawn from its seed on exactly the scene it recorded: its ``scene:`` tag (a generated episode: the twin
    scene, which must be that scene), or with no tag the station's sim6 asset, whose pin ``asset_pins`` (from the
    episode's station snapshot) must match this build. That start is applied to the twin and read back, and the
    replay counts only when what the twin held equals the episode's start (``same_start``). Anything that cannot
    be established exactly is refused by name.

    ``times_ns`` are the recorded action times. Each action is replayed at that time. ``hz`` is the nominal rate
    the integrator is opened at. ``states`` are the joint states the episode recorded at each action
    (``RecordedActions.states``); without them nothing is replayed. ``reproduced`` needs the replay to fail and to
    track them within ``TRACKING_LIMIT_RAD``; the tracking error is reported either way.
    """
    from rplat.adapters.data_source.sim_generator import SimGenError, recorded_start, replay_actions, same_start

    assessment = require_decision(scene, state, DECISION)
    if not isinstance(twin_id, str) or not twin_id.strip():
        raise ReproduceRefused(f"the twin has no id, got {twin_id!r}")
    _same_station(episode, station_id)
    if episode.outcome != "failure":
        raise ReproduceRefused(f"episode {episode.id} outcome is {episode.outcome!r}, not failure")
    ic, ran_on = _ic(episode, assessment.scene_digest)
    if not actions:
        raise ReproduceRefused(f"episode {episode.id} has no actions to replay")
    recorded = _checked_states(states, len(actions), episode.id)
    if hz is None and not times_ns:
        raise ReproduceRefused(f"episode {episode.id} has no replay timing")
    if hz is None:
        raise ReproduceRefused(f"episode {episode.id} has no replay rate")
    try:
        start = recorded_start(ic, scene=scene, scene_digest=ran_on, asset_pins=asset_pins)
        rolled = replay_actions(start, actions, hz=hz, scene=scene, times_ns=times_ns,
                                start_ref=f"episode:{episode.id}:start")
    except SimGenError as e:
        raise ReproduceRefused(f"episode {episode.id}: {e}") from None
    if rolled.loaded_scene_digest != assessment.scene_digest:
        raise ReproduceRefused(f"the replay loaded scene {rolled.loaded_scene_digest[:12]}, the assessed twin scene "
                               f"is {assessment.scene_digest[:12]}")
    off = same_start(rolled.start, start)
    if off:
        raise ReproduceRefused(f"episode {episode.id}: the replay did not start where the episode did: "
                               + "; ".join(off))
    tracked = tracking([f.state for f in rolled.frames], recorded)
    reasons = []
    if rolled.success:
        reasons.append("the replay succeeded: the failure did not come back")
    if not tracked.ok:
        reasons.append(f"the replay did not track the recorded joint states: {tracked.joint} was "
                       f"{tracked.max_rad:.4f} rad off at step {tracked.step} (limit {tracked.limit_rad:g} rad)")
    reproduced = not reasons
    return Reproduction(episode.id, twin_id.strip(), rolled.scene_digest, DECISION, assessment.level or "",
                        ic.get("seed"), len(rolled.frames), rolled.success, reproduced, rolled.ball,
                        "; ".join(reasons), start, rolled.start, assessment.scene_digest, tracked)
