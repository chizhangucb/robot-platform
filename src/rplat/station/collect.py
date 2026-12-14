"""Collect episodes with a teleop device: hands free, labels after, a coverage map of where each episode started.

A teleop device (keyboard, scripted expert, sim leader) is read by a ``TeleopDriver``, which gives the control loop
the same thing a policy does: an action chunk of the device's current target. So teleop runs through exactly the
loop A06 built: every command through System 0, the stop latch, the watchdog, the deadline checks and the holds are
unchanged, and the rows are recorded with control source ``human``. Nothing here writes to the robot.

A teleop source that fails or stalls ends the episode the way any fault does: ``read`` raising is a failed call (the
loop holds), and a source that stops answering for ``stall_s`` is caught by ``TeleopDriver.guard`` every tick (hold,
episode ``aborted``, ``TeleopStalled``). The rows of a chunk that ran out are never run, so a dead source can only
hold the arm, never end an episode ``finished``.

Labels come after the episode. ``attach_label`` writes a label row into the index (``Index.add_label``), a new record
that never touches the raw session. It refuses an episode whose recording is unsealed, failed or has no commit.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rplat.config import ConfigError
from rplat.slots import Policy, PolicyInput, check_input
from rplat.station.coverage import SIM6_BALL_GRID, Coverage, Grid
from rplat.station.executor import PolicyError
from rplat.station.loop import (
    ControlLoop,
    EpisodeResult,
    LoopSettings,
    RealClock,
    RecordingFailed,
    SimClock,
    StationBlocked,
    Stopped,
    ensure_task,
    jitter,
    own_store,
)
from rplat.station.startpose import StartPoseBlocked

PLACEMENTS = ("seeded", "spread")


class TeleopStalled(PolicyError):
    """The teleop source stopped answering during an episode."""


class LabelRefused(ValueError):
    """A label that cannot be attached: the recording is unsealed, failed, or the episode is not committed."""


# ---------------------------------------------------------------- the driver


class TeleopDriver(Policy):
    """Reads a teleop device and gives the control loop its target as an action chunk, like a policy. Not a registered
    adapter: it wraps one.

    Each call reads the device once; every row of the chunk is that target, so the arm follows the device at the
    rate of the calls (``steps_per_call`` ticks apart). A device that is not engaged (a released deadman) repeats its
    last engaged target, or the arm's pose when it never was. The first call of an episode starts the take
    (``device.begin(pose)`` when the device has it, with the arm's pose from the observation).
    """

    CAPABILITIES = frozenset({"chunks"})

    def __init__(self, device: Any, *, arm: str, joints: Sequence[str], horizon: int, dt: float,
                 clock_ns: Callable[[], int], stall_s: float = 0.5):
        if not (isinstance(stall_s, (int, float)) and math.isfinite(stall_s) and stall_s > 0):
            raise ValueError(f"stall_s must be finite and > 0, got {stall_s!r}")
        self.device, self.arm, self.joints = device, arm, tuple(joints)
        self.horizon, self.dt = horizon, dt
        self.stall_s = float(stall_s)
        self._clock = clock_ns
        self._begun = False
        self._target: list[float] = []
        self._last_read_ns: int | None = None
        self._last_time_ns: int | None = None
        self.reads = 0

    @property
    def state_key(self) -> str:
        return f"{self.arm}/joint_states"

    def observation_spec(self):
        from rplat.schema import ObservationPart

        return (ObservationPart(key=self.state_key, kind="joint_state", role=self.arm, shape=(len(self.joints),)),)

    def action_spec(self):
        return self.device.action_spec()

    def load(self, artifact_path: str | None) -> None:
        if artifact_path is not None:
            raise ValueError("a teleop driver has no artifact")

    def reset(self) -> None:
        """Every episode starts a new take: nothing carries over."""
        self._begun, self._target, self._last_read_ns, self._last_time_ns = False, [], None, None

    def infer(self, inp: PolicyInput):
        from rplat.schema import ActionChunk

        check_input(self.observation_spec(), inp)
        q = [float(x) for x in np.asarray(inp.observations[self.state_key], dtype=float)]
        if not self._begun:
            begin = getattr(self.device, "begin", None)
            if begin is not None:
                begin(q)
            self._begun, self._target = True, q
        r = self.device.read()
        names = self.action_spec().names
        if len(r.values) != len(names) or not all(math.isfinite(v) for v in r.values):
            raise PolicyError(f"teleop reading is not {len(names)} finite values: {list(r.values)}")
        if self._last_time_ns is not None and r.time_ns <= self._last_time_ns:
            raise PolicyError(f"teleop reading time {r.time_ns} does not follow {self._last_time_ns}: a source that "
                              "repeats a reading is frozen")
        self._last_time_ns = r.time_ns
        self._last_read_ns = self._clock()
        self.reads += 1
        if r.engaged:
            self._target = [float(v) for v in r.values]
        return ActionChunk(names=names, horizon=self.horizon, dt=self.dt,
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
    session is never opened for writing. ``key`` and ``value`` are ``Index.add_label``'s. Refused (``LabelRefused``)
    for an unknown episode, an unsealed or failed recording, or an episode with no commit."""
    try:
        ep = index.episode(episode_id)
    except KeyError:
        raise LabelRefused(f"no episode {episode_id} in the index") from None
    session = index.session(ep.session_id)
    if not session.sealed:
        raise LabelRefused(f"episode {episode_id}: its recording is not sealed, so it is not labelled")
    if index.events(ep.session_id, type="record_failed"):
        raise LabelRefused(f"episode {episode_id}: its recording failed, so it is not labelled")
    if "incomplete" in ep.validity_flags or not index.events(ep.session_id, episode_id=episode_id,
                                                              type="episode_commit"):
        raise LabelRefused(f"episode {episode_id}: it has no commit, so it is not labelled")
    index.add_label(episode_id, key, value, member_id=member_id)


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

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "path": self.path, "station_id": self.station_id,
                "snapshot_id": self.snapshot_id, "teleop": self.teleop, "rate_hz": self.rate_hz,
                "stopped": self.stopped, "enrolled": self.enrolled, "committed": self.committed,
                "gate_passed": self.gate_passed,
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
    from rplat.data.session import SessionMeta, SessionReader, SessionWriter
    from rplat.safety import SafetyError, System0
    from rplat.schema import InitialCondition, new_id
    from rplat.station import calibration as cal
    from rplat.station import health
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation, require_allowed
    from rplat.station.limits import limits_from_profile

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a whole number >= 1")
    if placement not in PLACEMENTS:
        raise ValueError(f"placement is one of {PLACEMENTS}, got {placement!r}")
    require_allowed("robot", "sim6", allow_fakes)
    name = teleop if isinstance(teleop, str) else getattr(type(teleop), "ADAPTER_NAME", "") or type(teleop).__name__
    if isinstance(teleop, str):
        require_allowed("teleop", teleop, allow_fakes)
    elif slots.is_fake(type(teleop)) and allow_fakes is not True:
        raise ConfigError(f"teleop: {name!r} is a fake (tests only); set allow_fakes to use it")
    meta, blob = platform.meta, platform.blob
    station = snap.ensure_station(meta, wiring.station, workspace_id)
    own_store(meta, station.id)
    folder = platform.workdir("stations", wiring.station)
    files = cal.CalibrationFile(folder / "calibration", station.id, workspace_id)
    device_cal = cal.SimCalibrationDevice(folder / "device")
    enrolled = False
    if snap.current_snapshot(meta, station) is None:
        with SimStation(wiring.nominal(), allow_fakes) as live:
            snap.enroll(meta, blob, station, live.found(), live.sensors, files, device_cal, wiring.control_hz,
                        safety_profile=live.safety_profile())
        enrolled = True
    expected = snap.current_snapshot(meta, station)
    with SimStation(wiring, allow_fakes) as live:
        report = health.run_check(
            station=wiring.station, expected=expected, found=live.found(), sensors=live.sensors, blob=blob, files=files,
            device=device_cal, live_snapshot=lambda: snap.live_snapshot(
                meta, blob, station, live.found(), device_cal, wiring.control_hz, expected.version,
                safety_profile=live.safety_profile()))
    if not report.passed:
        raise StationBlocked(report)

    clock: RealClock | SimClock = SimClock() if sim_time else RealClock()
    now_ns = lambda: clock.mono_ns() + clock.offset_ns  # noqa: E731
    rate = float(expected.control_hz)
    sim, device, writer, path = None, None, None, None
    try:  # whatever fails while building (a refused loop, a bad device) leaves no live sim and no session file
        sim = SimStation(wiring, allow_fakes, clock=clock.seconds).open()
        robot, sensors = sim.robot, sim.sensors
        limits = limits_from_profile(expected.safety_profile, robot.equipment())
        task = ensure_task(meta, workspace_id)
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
        driver = TeleopDriver(device, arm=role, joints=[j.name for j in arm.joints], horizon=horizon, dt=1.0 / rate,
                              clock_ns=now_ns, stall_s=stall_s)
        ck = teleop_checkpoint(driver, name, steps_per_call, task_id=task.id, workspace_id=workspace_id)
        session_id = new_id("ses")
        path = platform.home / "sessions" / f"{session_id}.mcap"
        path.parent.mkdir(parents=True, exist_ok=True)
        smeta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station.id,
                            snapshot_id=expected.id, snapshot_digest=expected.digest, mode="teleop",
                            planner_adapter="none", started_at_ns=now_ns())
        writer = SessionWriter(path, smeta, clock_ns=now_ns)
        out = CollectResult(session_id, str(path), station.id, expected.id, name, rate, enrolled=enrolled)
        holder: dict[str, ControlLoop] = {}
        kw2: dict[str, Any] = {} if clock.real else {"clock_ns": clock.mono_ns}
        s0 = System0(robot, limits, station_id=station.id, workspace_id=workspace_id, session_id=session_id,
                     on_event=lambda e: holder["loop"].on_system0_event(e) if "loop" in holder else None, **kw2)
        settings = LoopSettings(rate_hz=rate, steps_per_call=steps_per_call, episode_s=episode_s, auto_home=auto_home)

        def where() -> dict[str, list[float]]:
            t = robot.truth()
            return {"ball": t["ball_pos"], "tray": t["tray_pos"]}

        loop = ControlLoop(robot=robot, system0=s0, policy=driver, writer=writer, profile=expected.safety_profile,
                           settings=settings, clock=clock, checkpoint=ck, sensors=sensors, instruction=task.instruction,
                           threaded=threaded, control_source="human", record_checkpoint=False, placement=where,
                           tick_guard=driver.guard)
        holder["loop"] = loop
        start = [x for r, x in zip(limits.joint_order, loop.start_pose.pose) if r.startswith(f"{role}/")]
        idx = Index(platform.home / "index")
        plan: list[tuple[float, float]] = []
        if placement == "spread":
            before = [e for e in idx.episodes() if e.station_id == station.id and e.source == "sim"]
            plan = Coverage.from_episodes(before, grid).next_placements(episodes)
    except BaseException:
        if device is not None:
            try:
                device.disconnect()
            except Exception:  # noqa: BLE001
                pass
        if writer is not None:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
            path.unlink(missing_ok=True)  # no episode was run: nothing to keep
        if sim is not None:
            sim.close()
        raise
    try:
        loop.setup()
        for i in range(episodes):
            objects = {"ball": plan[i]} if plan else {}
            ic = InitialCondition(seed=seed + i, arm_start={role: start}, objects=objects)
            res = loop.run_episode(ic, source="sim", task_id=task.id, task_version=task.version)
            out.episodes.append(res)
            if on_episode is not None:
                on_episode(res)
    except (Stopped, StartPoseBlocked, SafetyError, PolicyError, RecordingFailed) as e:
        out.stopped = f"{type(e).__name__}: {e}"
    finally:
        sealed = False
        try:
            closed = loop.close()
        finally:
            try:
                writer.close()  # seals what it can
                sealed = True
            except Exception as e:  # noqa: BLE001
                out.stopped = out.stopped or f"sealing the file failed: {type(e).__name__}: {e}"
            try:
                device.disconnect()
            finally:
                sim.close()
    if closed.record_failure is not None or closed.abandoned:
        out.stopped = out.stopped or f"recording failed: {closed.record_failure}; abandoned calls {closed.abandoned}"
    if not sealed or closed.record_failure is not None or not SessionReader(path).sealed:
        return out  # a failed or unsealed recording is never indexed or labelled
    built = idx.ingest(path, meta=meta)
    meta.put(built.session)
    for ep in built.episodes:
        meta.put(ep)
    for res in out.episodes:
        if not res.episode_id:
            continue
        mine: list[tuple[str, str]] = []
        if res.end_reason == "finished" and res.outcome != "unknown":
            mine.append(("outcome", res.outcome))
        if res.end_reason == "finished":
            mine += [("label", f"teleop:{name}"), *(("label", t) for t in tags)]
        done = []
        for key, value in mine:
            try:
                attach_label(idx, res.episode_id, key, value)
                done.append([key, value])
            except LabelRefused as e:
                out.stopped = out.stopped or f"label refused: {e}"
        out.labels[res.episode_id] = done
    mine_eps = idx.episodes(session_id)
    out.committed = sum(1 for e in mine_eps if e.end_reason == "finished" and "incomplete" not in e.validity_flags)
    from rplat.data.gate import gate_session

    out.gate_passed = gate_session(path).passed
    cov = Coverage.from_episodes(mine_eps, grid)
    out.coverage, out.coverage_text = cov.summary(), cov.text()
    out.jitter = jitter(path)
    return out
