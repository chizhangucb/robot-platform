"""Collect episodes with a teleop device: hands free, labels after, a coverage map of where each episode started.

A teleop device (keyboard, scripted expert, sim leader) is read by a ``TeleopDriver``, which gives the control loop
the same thing a policy does: an action chunk of the device's current target. So teleop runs through exactly the
loop A06 built: every command through System 0, the stop latch, the watchdog, the deadline checks and the holds are
unchanged, and the rows are recorded with control source ``human``. Nothing here writes to the robot.

A teleop source that fails or stalls ends the episode the way any fault does: ``read`` raising is a failed call (the
loop holds), and a source that stops answering for ``stall_s`` is caught by ``TeleopDriver.guard`` every tick (hold,
episode ``aborted``, ``TeleopStalled``). A reading the arm must not follow (a bad time, shape or value, a jump past
what System 0 can follow between two reads, a first reading away from the follower) is a ``TeleopRefused`` with a
named reason, the same way. The rows of a chunk that ran out are never run, so a dead or wrong source can only hold
the arm, never end an episode ``finished``.

Labels come after the episode. ``attach_label`` writes a label row into the index (``Index.label_committed``), a new
record that never touches the raw session. It refuses an episode whose recording is unsealed, failed or has no
commit, checked and written in one locked step.

A run ends the same way on every path, Ctrl-C included (``rplat.station.loop.end_session``): close the loop, mark the
recording whole (only when no write failed or was interrupted), seal the file, disconnect the device, close the
simulator, then put the sealed file in the blob store and index it (``finish_run``). A run stopped before its first
episode moved nothing and keeps no file. A Ctrl-C is raised after that as ``SessionInterrupted``, carrying where the
session is and what state it is in.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rplat.config import ConfigError
from rplat.data.index import LabelRefused
from rplat.slots import Policy, PolicyInput, check_input
from rplat.station.coverage import SIM6_BALL_GRID, Coverage, Grid
from rplat.station.executor import PolicyError
from rplat.station.loop import (
    FILE_NOT_ENDED,
    ControlLoop,
    EpisodeResult,
    LoopSettings,
    RealClock,
    RecordingFailed,
    SimClock,
    StationBlocked,
    Stopped,
    abandon_setup,
    end_session,
    ensure_task,
    finish_run,
    index_pending,
    jitter,
    own_store,
)
from rplat.station.startpose import StartPoseBlocked

PLACEMENTS = ("seeded", "spread")


class TeleopRefused(PolicyError):
    """A teleop reading the arm must not follow. ``reason`` names why: ``time_not_finite``, ``time_not_increasing``,
    ``wrong_shape``, ``not_finite``, ``off_pose`` (the first engaged reading is not where the arm is) or ``jump``
    (a reading too far from the last target). Raised from ``infer``, so the loop holds and the episode is aborted."""

    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(f"teleop reading refused ({reason}): {detail}")


class TeleopStalled(TeleopRefused):
    """The teleop source stopped answering during an episode."""

    def __init__(self, detail: str):
        super().__init__("stalled", detail)


def reading_time_ns(t: Any, last_ns: int | None) -> int:
    """A source's reading time as int ns, refused (``TeleopRefused``) unless it is a finite whole number that comes
    strictly after ``last_ns``. Every place that trusts a teleop source's time goes through here."""
    if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, float, np.integer, np.floating)):
        raise TeleopRefused("time_not_finite", f"reading time {t!r} is not a number")
    if not math.isfinite(float(t)) or float(t) != math.floor(float(t)):
        raise TeleopRefused("time_not_finite", f"reading time {t!r} is not a finite whole number of ns")
    ns = int(t)
    if last_ns is not None and ns <= last_ns:
        raise TeleopRefused("time_not_increasing", f"reading time {ns} does not follow {last_ns}: a source that "
                            "repeats or goes back in time is frozen")
    return ns


def reading_values(vals: Sequence[Any]) -> np.ndarray:
    """A reading's joint values as floats, refused (``TeleopRefused``, ``not_finite``) unless every one is a finite
    real number. A bool or a string is not a joint position, even where ``float`` would take it."""
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) for x in vals):
        raise TeleopRefused("not_finite", f"reading is not numbers: {list(vals)!r}")
    v = np.asarray([float(x) for x in vals], dtype=float)
    if not np.isfinite(v).all():
        raise TeleopRefused("not_finite", f"reading is not {len(v)} finite values: {list(vals)}")
    return v


def teleop_joints(spec: Any, arm: str, joints: Sequence[str]) -> tuple[str, ...]:
    """The joint names of a teleop device's action spec, in its own order, checked against the arm's ``joints``:
    one absolute joint position part (rad) for ``arm`` that names every joint of the arm exactly once. Anything else
    is refused (``LoadRefused``): a source whose joints cannot be matched by name never drives the arm."""
    from rplat.station.executor import LoadRefused

    parts = list(getattr(spec, "parts", None) or ())
    if len(parts) != 1:
        raise LoadRefused(f"teleop joint_names: the device's action spec has {len(parts)} parts, a teleop device "
                          "states exactly one")
    p = parts[0]
    if p.arm != arm or p.space != "joint_position" or p.reference != "absolute" or p.units != "rad":
        raise LoadRefused(f"teleop joint_names: the device drives {p.arm!r} as {p.space}/{p.reference} in "
                          f"{p.units!r}; this arm needs {arm!r} as joint_position/absolute in 'rad'")
    names = tuple(str(c) for c in p.components)
    if len(set(names)) != len(names) or set(names) != set(joints) or any(not n for n in names):
        raise LoadRefused(f"teleop joint_names: the device names {list(names)}, the arm's joints are "
                          f"{list(joints)}; joints are matched by name only")
    return names


def _per_joint(limit: Any, names: Sequence[str], what: str) -> np.ndarray:
    """One finite value > 0 per joint name, from a name -> value mapping; anything else refused (``ValueError``)."""
    out = []
    for j in names:
        s = limit.get(j) if isinstance(limit, Mapping) else None
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0:
            raise ValueError(f"{what} for joint {j!r} must be finite and > 0, got {s!r}")
        out.append(float(s))
    return np.asarray(out)


def motion_bound(max_speed: np.ndarray, max_step: np.ndarray, steps_per_call: int, call_s: float,
                 elapsed_s: float) -> np.ndarray:
    """How far a teleop target may move from the last accepted one, per joint (rad): the arm's max speed over the
    real time since that target, never more than one call (``call_s``) of it, and never more than System 0's max step
    over the ticks of one call. A gap that is not a finite number >= 0 counts as no time at all."""
    e = float(elapsed_s)
    e = min(e, float(call_s)) if math.isfinite(e) and e >= 0 else 0.0
    return np.minimum(max_speed * e, max_step * steps_per_call)


# ---------------------------------------------------------------- the driver


class TeleopDriver(Policy):
    """Reads a teleop device and gives the control loop its target as an action chunk, like a policy. Not a registered
    adapter: it wraps one.

    Each call reads the device once; every row of the chunk is that target, so the arm follows the device at the
    rate of the calls (``steps_per_call`` ticks apart). A device that is not engaged (a released deadman) repeats its
    last engaged target, or the arm's pose when it never was. The first call of an episode starts the take
    (``device.begin(pose)`` when the device has it, with the arm's pose from the observation).

    Joints are matched by name. The arm's joints (``joints``, equipment order) and the device's (its action spec's
    order) are mapped once, here; the pose given to ``begin``, the hold target and every chunk are in the device's
    order, and the executor maps the chunk to the robot by name.

    Every reading is checked before the arm may follow it. Its time is a finite whole number of ns, strictly after
    the last (``reading_time_ns``); it has one finite value per joint; and an engaged reading lies within the motion
    bound of the last accepted target on every joint j (rad, ``motion_bound``)::

        bound[j] = min(max_speed[j] * min(elapsed_s, call_s), max_step[j] * steps_per_call)

    ``max_speed`` and ``max_step`` are System 0's own limits. ``elapsed_s`` is the real time on the station clock
    since the last target was accepted, read after the device answered; ``call_s`` is ``steps_per_call * dt``, the
    time one target is followed for. So the target never runs ahead of what the arm's speed limit allows in the time
    that really passed: a bursty read (two reads close together) gets a smaller bound, and a late or stalled read
    gets no more than one call's worth, however long the gap. A step count alone never sets the bound. The first
    engaged reading of a take is held to one call's worth (``budget``) from the follower's pose at ``begin``, where
    the arm is at rest. Anything else is a ``TeleopRefused`` with a named reason: the call fails, the loop holds and
    the episode ends aborted, so it is never labelled a demo. System 0 still checks every row of every chunk.

    Slow drift is expected operator behaviour, not capped here: many small readings, each inside the bound, walk
    the arm anywhere inside its joint limits at up to its max speed, as a person's hand would. Only the joint limits
    (System 0) bound where it ends up.
    """

    CAPABILITIES = frozenset({"chunks"})

    def __init__(self, device: Any, *, arm: str, joints: Sequence[str], horizon: int, dt: float,
                 clock_ns: Callable[[], int], max_step: Mapping[str, float], max_speed: Mapping[str, float],
                 steps_per_call: int, stall_s: float = 0.5):
        if not (isinstance(stall_s, (int, float)) and math.isfinite(stall_s) and stall_s > 0):
            raise ValueError(f"stall_s must be finite and > 0, got {stall_s!r}")
        if isinstance(steps_per_call, bool) or not isinstance(steps_per_call, int) or steps_per_call < 1:
            raise ValueError(f"steps_per_call must be a whole number >= 1, got {steps_per_call!r}")
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be finite and > 0, got {dt!r}")
        self.device, self.arm, self.joints = device, arm, tuple(joints)
        self._spec = device.action_spec()  # read once: the names checked here are the names every chunk carries
        self.names = teleop_joints(self._spec, arm, self.joints)  # the device's joint order
        self.max_step = _per_joint(max_step, self.names, "max_step")  # rad per tick, device order
        self.max_speed = _per_joint(max_speed, self.names, "max_speed")  # rad/s, device order
        self.steps_per_call = steps_per_call
        self.call_s = steps_per_call * float(dt)  # how long one target is followed for
        #: the most one accepted target may move from the last, per joint: one call's worth (``motion_bound``)
        self.budget = motion_bound(self.max_speed, self.max_step, steps_per_call, self.call_s, self.call_s)
        self._to_device = np.asarray([self.joints.index(j) for j in self.names])  # equipment index per device joint
        self.horizon, self.dt = horizon, dt
        self.stall_s = float(stall_s)
        self._clock = clock_ns
        self._begun = False
        self._target = np.zeros(0)
        self._accepted_ns: int | None = None  # station time the last engaged target was accepted
        self._last_read_ns: int | None = None
        self._last_time_ns: int | None = None
        self.reads = 0
        self.reads_engaged = 0  # engaged readings accepted this take
        self._take = threading.Lock()  # a reset never lands inside a call (the worker thread's) and splits its take

    @property
    def state_key(self) -> str:
        return f"{self.arm}/joint_states"

    def observation_spec(self):
        from rplat.schema import ObservationPart

        return (ObservationPart(key=self.state_key, kind="joint_state", role=self.arm, shape=(len(self.joints),)),)

    def action_spec(self):
        return self._spec

    def load(self, artifact_path: str | None) -> None:
        if artifact_path is not None:
            raise ValueError("a teleop driver has no artifact")

    def reset(self) -> None:
        """Every episode starts a new take: nothing carries over. A collection run resets before each episode, so
        the episode's warm-up call (its first, before the loop's own reset) starts the take too and is never checked
        against the last episode's target, however far the device went in between (the scripted expert keeps
        moving)."""
        with self._take:
            self._begun, self._target, self._last_read_ns, self._last_time_ns = False, np.zeros(0), None, None
            self._accepted_ns = None
            self.reads_engaged = 0

    def infer(self, inp: PolicyInput):
        with self._take:
            return self._infer(inp)

    def _infer(self, inp: PolicyInput):
        from rplat.schema import ActionChunk

        check_input(self.observation_spec(), inp)
        q = np.asarray(inp.observations[self.state_key], dtype=float)
        pose = q[self._to_device]  # the follower's pose by name, in the device's order
        if not self._begun:
            begin = getattr(self.device, "begin", None)
            if begin is not None:
                begin([float(x) for x in pose])
            self._begun, self._target = True, pose.copy()
        r = self.device.read()
        t = reading_time_ns(r.time_ns, self._last_time_ns)
        vals = tuple(r.values) if isinstance(r.values, (tuple, list)) else None
        if vals is None or len(vals) != len(self.names):
            raise TeleopRefused("wrong_shape", f"reading is not {len(self.names)} values {list(self.names)}: "
                                f"{r.values!r}")
        v = reading_values(vals)
        if not isinstance(r.engaged, (bool, np.bool_)):
            raise TeleopRefused("wrong_shape", f"engaged is {r.engaged!r}, not a bool")
        now = int(self._clock())  # after the device answered: a slow read is time that really passed
        if self._accepted_ns is not None and now < self._accepted_ns:
            raise TeleopRefused("time_not_increasing", f"the station clock reads {now}, before the last accepted "
                                f"target at {self._accepted_ns}: no time can be counted as motion budget")
        if r.engaged:
            first = self.reads_engaged == 0 or self._accepted_ns is None
            elapsed_s = self.call_s if first else max(0, now - self._accepted_ns) / 1e9
            bound = motion_bound(self.max_speed, self.max_step, self.steps_per_call, self.call_s, elapsed_s)
            off = np.abs(v - self._target) - bound
            if (off > 1e-9).any():
                j = int(np.argmax(off))
                raise TeleopRefused(
                    "off_pose" if first else "jump",
                    f"{self.names[j]} {'is' if first else 'moves'} {abs(v[j] - self._target[j]):.4f} rad from "
                    f"{'the follower pose' if first else 'the last target'} (bound {bound[j]:.4f} rad: max speed "
                    f"{self.max_speed[j]:g} rad/s over {min(elapsed_s, self.call_s):.4f} s, at most max step x "
                    f"{self.steps_per_call} ticks)")
            self._target = v
            self._accepted_ns = now
            self.reads_engaged += 1
        self._last_time_ns = t
        self._last_read_ns = now
        self.reads += 1
        return ActionChunk(names=self._spec.names, horizon=self.horizon, dt=self.dt,
                           data=tuple(float(x) for _ in range(self.horizon) for x in self._target))

    def guard(self, now_ns: int) -> None:
        """Every tick of an open episode: a source that has not answered for ``stall_s`` ends the episode held."""
        last = self._last_read_ns
        if last is not None and now_ns - last > self.stall_s * 1e9:
            raise TeleopStalled(f"the teleop source has not answered for {(now_ns - last) / 1e9:.2f} s "
                                f"(limit {self.stall_s} s)")


# ---------------------------------------------------------------- labels after commit


def attach_label(index: Any, episode_id: str, key: str, value: str, *, member_id: str | None = None) -> None:
    """Attach a label to a committed episode of a sealed, unfailed recording, as a new row in the index. The raw
    session is never opened for writing. ``key`` and ``value`` are ``Index.add_label``'s. The check and the write are
    one locked step in the index (``Index.label_committed``): refused (``LabelRefused``) for an unknown episode, an
    unsealed or failed recording, or an episode with no commit, as the index stands at the write."""
    try:
        index.label_committed(episode_id, key, value, member_id=member_id)
    except KeyError:
        raise LabelRefused(f"no episode {episode_id} in the index") from None


# ---------------------------------------------------------------- a whole collection run


@dataclass
class CollectResult:
    session_id: str
    path: str
    station_id: str
    snapshot_id: str
    teleop: str
    rate_hz: float
    episodes: list[EpisodeResult] = field(default_factory=list)
    labels: dict[str, list[list[str]]] = field(default_factory=dict)  # episode id -> [[key, value], ...]
    coverage: dict[str, Any] = field(default_factory=dict)
    coverage_text: str = ""
    jitter: dict[str, Any] = field(default_factory=dict)
    stopped: str | None = None
    enrolled: bool = False
    committed: int = 0  # finished episodes with a commit in a sealed recording
    gate_passed: bool | None = None  # the integrity gate over the sealed file (None: not run, nothing sealed)
    file_state: str = FILE_NOT_ENDED  # what the session file is now (``rplat.station.loop.FILE_STATES``)
    caught_up: list[str] = field(default_factory=list)  # sealed sessions an earlier run left unindexed, indexed now
    catch_up_skipped: list[str] = field(default_factory=list)  # one line per file catch-up did not index, and why
    blob_key: str | None = None  # the blob store key the session is stored under, as indexed (``store_session``)
    blob_problem: str | None = None  # why an indexed session is not in the blob store as indexed

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "path": self.path, "station_id": self.station_id,
                "snapshot_id": self.snapshot_id, "teleop": self.teleop, "rate_hz": self.rate_hz,
                "stopped": self.stopped, "enrolled": self.enrolled, "committed": self.committed,
                "gate_passed": self.gate_passed, "file_state": self.file_state, "blob_key": self.blob_key,
                "blob_problem": self.blob_problem, "caught_up": self.caught_up,
                "catch_up_skipped": self.catch_up_skipped,
                "jitter": self.jitter, "coverage": self.coverage, "labels": self.labels,
                "episodes": [{"episode_id": e.episode_id, "index": e.index, "end_reason": e.end_reason,
                              "outcome": e.outcome, "ticks": e.ticks, "home_ticks": e.home_ticks, "flags": e.flags,
                              "skipped": e.skipped, "lateness_ms": e.lateness_ms} for e in self.episodes]}


def teleop_checkpoint(driver: TeleopDriver, name: str, steps_per_call: int, *, task_id: str, workspace_id: str) -> Any:
    """The execution settings the loop needs, as a checkpoint that is never stored (a person is not a checkpoint)."""
    from rplat.schema import Checkpoint, ExecutionSettings

    spec = driver.action_spec()
    ex = ExecutionSettings(action_spec=spec, action_spec_sha256=spec.sha256(), observation_spec=driver.observation_spec(),
                           horizon=driver.horizon, steps_per_call=steps_per_call, dt=driver.dt, norm_stats_id=None,
                           key_map={}, extra={"teleop": name})
    return Checkpoint(workspace_id=workspace_id, task_id=task_id, policy_adapter=f"teleop_{name}", execution=ex)


def collect_sim_session(platform: Any, wiring: Any, *, teleop: Any, episodes: int, workspace_id: str, seed: int = 0,
                        episode_s: float = 10.0, steps_per_call: int = 2, horizon: int = 4, stall_s: float = 0.5,
                        placement: str = "seeded", grid: Grid = SIM6_BALL_GRID, tags: Sequence[str] = (),
                        auto_home: bool = True, sim_time: bool = False, threaded: bool = True,
                        allow_fakes: bool = False, device_kwargs: Mapping[str, Any] | None = None,
                        on_episode: Callable[[EpisodeResult], None] | None = None) -> CollectResult:
    """Check the station, then collect ``episodes`` episodes with ``teleop`` (an adapter name or a built device) on a
    simulated station into one session, seal it, index it, label each committed episode (its outcome from the
    simulator, ``teleop:<name>``, and ``tags``) and map where the episodes started. Hands free: nothing waits for a
    person between episodes."""
    from rplat import slots
    from rplat.data.index import Index
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.safety import SafetyError, System0
    from rplat.safety.system0 import grant_sim_slack
    from rplat.schema import InitialCondition, new_id
    from rplat.station import calibration as cal
    from rplat.station import health
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation, require_allowed
    from rplat.station.folder import station_folder
    from rplat.station.limits import limits_from_profile

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a whole number >= 1")
    if placement not in PLACEMENTS:
        raise ValueError(f"placement is one of {PLACEMENTS}, got {placement!r}")
    require_allowed("robot", wiring.robot, allow_fakes)
    name = teleop if isinstance(teleop, str) else getattr(type(teleop), "ADAPTER_NAME", "") or type(teleop).__name__
    if isinstance(teleop, str):
        require_allowed("teleop", teleop, allow_fakes)
    elif slots.is_fake(teleop) and allow_fakes is not True:
        raise ConfigError(f"teleop: {name!r} is a fake (tests only); set allow_fakes to use it")
    meta, blob = platform.meta, platform.blob
    station = snap.ensure_station(meta, wiring.station, workspace_id, Index(platform.home / "index").locked())
    own_store(meta, station.id)
    folder = station_folder(platform, workspace_id, station.id)
    files = cal.CalibrationFile(folder / "calibration", station.id, workspace_id)
    device_cal = cal.SimCalibrationDevice(folder / "device")
    enrolled = snap.enroll_on_first_use(meta, blob, station, wiring, files, device_cal, allow_fakes,
                                        Index(platform.home / "index").locked())
    expected = snap.current_snapshot(meta, station)
    with SimStation(wiring, allow_fakes) as live:
        report = health.run_check(
            station=wiring.station, expected=expected, found=live.found(), sensors=live.sensors, blob=blob, files=files,
            device=device_cal, live_snapshot=lambda: snap.live_snapshot(
                meta, blob, station, live.found(), device_cal, wiring.control_hz, expected.version,
                safety_profile=live.safety_profile()))
    if not report.passed:
        raise StationBlocked(report)

    skipped: list[str] = []
    caught_up = index_pending(platform, skipped)  # sealed sessions an interrupted run left unindexed
    clock: RealClock | SimClock = SimClock() if sim_time else RealClock()
    now_ns = lambda: clock.mono_ns() + clock.offset_ns  # noqa: E731
    rate = float(expected.control_hz)
    sim, device, writer, loop = None, None, None, None
    try:  # whatever fails while building (Ctrl-C included) leaves no live sim, no connected device, no session file
        sim = SimStation(wiring, allow_fakes, clock=clock.seconds, camera_worker=clock.real).open()
        robot, sensors = sim.robot, sim.sensors
        limits = limits_from_profile(expected.safety_profile, robot.equipment())
        task = ensure_task(meta, workspace_id, Index(platform.home / "index").locked())
        arm = robot.equipment().arms[0]
        role = arm.role
        if isinstance(teleop, str):
            kw = {"arm": role, "clock_ns": now_ns, **dict(device_kwargs or {})}
            if teleop == "scripted_expert":
                kw["truth"] = robot.truth  # the expert reads simulator truth inside its own adapter, nowhere else
            device = slots.create("teleop", teleop, **kw)
        else:
            device = teleop
        device.connect()
        max_step, max_speed = ({n.split("/", 1)[1]: float(s) for n, s in zip(limits.joint_order, lim)
                                if n.startswith(f"{role}/")} for lim in (limits.max_step, limits.max_speed))
        driver = TeleopDriver(device, arm=role, joints=[j.name for j in arm.joints], horizon=horizon, dt=1.0 / rate,
                              clock_ns=now_ns, max_step=max_step, max_speed=max_speed, steps_per_call=steps_per_call,
                              stall_s=stall_s)  # System 0's own limits, by joint name
        ck = teleop_checkpoint(driver, name, steps_per_call, task_id=task.id, workspace_id=workspace_id)
        session_id = new_id("ses")
        path = platform.home / "sessions" / f"{session_id}.mcap"
        path.parent.mkdir(parents=True, exist_ok=True)
        smeta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station.id,
                            snapshot_id=expected.id, snapshot_digest=expected.digest, mode="teleop",
                            planner_adapter="none", started_at_ns=now_ns())
        writer = SessionWriter(path, smeta, clock_ns=now_ns)
        out = CollectResult(session_id, str(path), station.id, expected.id, name, rate, enrolled=enrolled,
                            caught_up=caught_up, catch_up_skipped=skipped)
        holder: dict[str, ControlLoop] = {}
        kw2: dict[str, Any] = {} if clock.real else {"clock_ns": clock.mono_ns}
        s0 = System0(robot, limits, station_id=station.id, workspace_id=workspace_id, session_id=session_id,
                     on_event=lambda e: holder["loop"].on_system0_event(e) if "loop" in holder else None, **kw2)
        grant_sim_slack(s0, (sensors, device))  # every other device on the station: the sim slack needs them all fake
        settings = LoopSettings(rate_hz=rate, steps_per_call=steps_per_call, episode_s=episode_s, auto_home=auto_home)

        def where() -> dict[str, list[float]]:
            t = robot.truth()
            return {"ball": t["ball_pos"], "tray": t["tray_pos"]}

        loop = ControlLoop(robot=robot, system0=s0, policy=driver, writer=writer, profile=expected.safety_profile,
                           settings=settings, clock=clock, checkpoint=ck, sensors=sensors, instruction=task.instruction,
                           threaded=threaded, control_source="human", record_checkpoint=False, placement=where,
                           tick_guard=driver.guard, judge=lambda: judge_sim6(robot))
        holder["loop"] = loop
        start = [x for r, x in zip(limits.joint_order, loop.start_pose.pose) if r.startswith(f"{role}/")]
        idx = Index(platform.home / "index")
        plan: list[tuple[float, float]] = []
        if placement == "spread":
            before = [e for e in idx.episodes() if e.station_id == station.id and e.source == "sim"]
            plan = Coverage.from_episodes(before, grid).next_placements(episodes)
    except BaseException:
        abandon_setup(writer, sim, [("disconnecting the teleop device failed",
                                     device.disconnect if device is not None else (lambda: None))], loop=loop)
        raise
    interrupt: BaseException | None = None
    try:
        loop.setup()
        for i in range(episodes):
            objects = {"ball": plan[i]} if plan else {}
            ic = InitialCondition(seed=seed + i, arm_start={role: start}, objects=objects)
            driver.reset()  # a new take, from the episode's warm-up call on (the loop resets after the warm-up)
            res = loop.run_episode(ic, source="sim", task_id=task.id, task_version=task.version)
            out.episodes.append(res)
            if on_episode is not None:
                on_episode(res)
    except (Stopped, StartPoseBlocked, SafetyError, PolicyError, RecordingFailed) as e:
        out.stopped = f"{type(e).__name__}: {e}"
    except BaseException as e:  # Ctrl-C or anything unexpected: the session is still sealed and indexed first
        interrupt = e
        out.stopped = f"interrupted: {type(e).__name__}: {e}".rstrip(": ")
    finally:
        ended = end_session(loop, writer, path, [("disconnecting the teleop device failed", device.disconnect),
                                                  ("closing the simulator failed", sim.close)], drop_if_nothing_ran=True)
    # a failed or unsealed recording is never stored, indexed or labelled
    finish_run(platform, out, ended, interrupt, lambda built: _label_and_map(out, idx, path, name, tags, grid))
    return out


def judge_sim6(robot: Any) -> tuple[bool, dict[str, Any]]:
    """The outcome of a sim6 episode and the facts it was read from, in one read of the simulator: the ball is in
    the tray and has stayed there at rest (``in_tray``), with the ball and tray positions, ball speed and time
    settled. Recorded in the episode's ``episode_end`` so the label can be checked from the raw file."""
    t = robot.truth()
    facts = {k: t[k] for k in ("in_tray", "ball_pos", "tray_pos", "ball_radius", "ball_speed", "settled_s",
                               "sim_time")}
    return bool(t["in_tray"]), facts


def _label_and_map(out: CollectResult, idx: Any, path: Any, name: str, tags: Sequence[str], grid: Grid) -> None:
    """Label each finished episode (outcome, ``teleop:<name>``, tags), count the committed ones, run the gate and
    map coverage. The labels already there are read and the missing ones written under one index lock: a label a
    catch-up already restored (another run indexed this file first) is never added twice, and an outcome already
    decided is never overridden. Each write is ``attach_label`` (checked and written in one locked step)."""
    from rplat.data.gate import gate_session

    with idx.locked():
        rows = idx.rows("label")
        for res in out.episodes:
            if not res.episode_id:
                continue
            mine: list[tuple[str, str]] = []
            if res.end_reason == "finished" and res.outcome != "unknown":
                mine.append(("outcome", res.outcome))
            if res.end_reason == "finished":
                mine += [("label", f"teleop:{name}"), *(("label", t) for t in tags)]
            there = [(r["key"], r["value"]) for r in rows if r["episode_id"] == res.episode_id]
            done = []
            for key, value in mine:
                if key == "outcome" and any(k == "outcome" for k, _ in there):
                    done += [[k, v] for k, v in there if k == "outcome"][-1:]  # decided already: never overridden
                    continue
                if (key, value) in there:
                    done.append([key, value])
                    continue
                try:
                    attach_label(idx, res.episode_id, key, value)
                    done.append([key, value])
                    there.append((key, value))
                except LabelRefused as e:
                    out.stopped = out.stopped or f"label refused: {e}"
            out.labels[res.episode_id] = done
    mine_eps = idx.episodes(out.session_id)
    out.committed = sum(1 for e in mine_eps if e.end_reason == "finished" and "incomplete" not in e.validity_flags)
    out.gate_passed = gate_session(path).passed
    cov = Coverage.from_episodes(mine_eps, grid)
    out.coverage, out.coverage_text = cov.summary(), cov.text()
    out.jitter = jitter(path)
