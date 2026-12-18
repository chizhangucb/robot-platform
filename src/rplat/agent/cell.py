"""One cell as agents see it: its skills, its planner, and running a plan of skills on the station.

A plan is a list of ``{"skill", "args"}`` steps. It is checked against the cell's skills before anything moves:
every skill exists, its args are exactly its params, and a fresh skills instance accepts each start (``check_plan``).
A plan that fails any check is refused whole (``PlanRefused``); nothing is trimmed and nothing guessed.

Running a plan is one recorded session of one episode on the simulated station, through the same parts as
``rplat run``: the station check, System 0 for every command, the session file, the index. The control loop drives a
``PlanDriver`` where a policy would sit: each call it steps the running skill, starts the next when one finishes,
and once the plan is done, or a skill ends not ok or fails, holds at the last command System 0 let through (the
rest of the plan is skipped, never run past a failure). Never at a row a skill proposed: only some rows of each
chunk run, so a proposed row can be ahead of the arm. The driver steps each skill and decides that the plan has
ended under the loop's halt lock (``rplat.station.executor.Halt``) and sets the halt before letting it go, and the
loop writes a row only under that lock: from the instant a skill fails no row is written again, whichever thread
stalls where, and the loop holds the command it last applied itself. Frames are recorded with control source ``planner``; the episode and the ``planner_load``
event name the planner config, and no checkpoint (ADR 0011). The outcome is the station's own judgement (the sim's
success signal), never the planner's. What each skill did is returned and recorded as an ``agent_plan_result``
event.

One plan runs at a time per cell (``Cell.run``): a second is refused as busy, never queued behind the first.
"""
from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rplat.agent.permissions import Refused

STATIONS = ("sim6",)  # stations a cell runs on: simulated only (ADR 0005: agents never start real motion)
STEPS_PER_CALL = 5
HORIZON = 10
DEFAULT_EPISODE_S = 20.0
PLANNER_RECORD_VERSION = "1"  # the planner config record's version for the adapters built here (C06)
DEFAULT_INSTRUCTION = "sweep the ball into the tray, then retract"
#: the sim6 cell's rules for the rule planner: its two path skills by the words that name them
SIM6_RULES = ({"skill": "sweep", "when": ["sweep", "push the ball"]},
              {"skill": "retract", "when": ["retract", "lift"]},
              {"skill": "home", "when": ["go home", "home"]})


class PlanRefused(ValueError):
    """A plan that will not run, with why."""


class RunRecordFailed(RuntimeError):
    """A run that ended (its session sealed, maybe indexed) whose result could not all be recorded after. Carries
    the run, so the caller still names the session and episode it made."""

    def __init__(self, message: str, run: "PlanRun"):
        super().__init__(message)
        self.run = run


class CellBusy(Refused):
    """Another plan is running on this cell."""


def skills_config(robot_cls: type, role: str, rate_hz: float, horizon: int = HORIZON,
                  tol: float = 0.02) -> dict[str, Any]:
    """The scripted skills of a simulated arm, from what its class states: ``home`` (its rest pose), ``move_to``,
    and its scripted ball into tray path as two skills, ``sweep`` (behind the ball and round into the tray) and
    ``retract`` (the path's last two poses: lift clear, then rest). Refused when the class states no scripted path or
    the path does not end at its rest pose."""
    path = getattr(robot_cls, "SCRIPTED_PATH", None)
    speed = getattr(robot_cls, "SCRIPTED_PATH_SPEED", None)
    joints = getattr(robot_cls, "JOINTS", None)
    home = getattr(robot_cls, "HOME_POSE", None)
    if not path or speed is None or not joints or home is None:
        raise PlanRefused(f"robot {getattr(robot_cls, 'ADAPTER_NAME', robot_cls)!r} states no scripted path, joints "
                          "and rest pose: the cell has no skills to offer")
    if len(path) < 3 or tuple(path[-1]) != tuple(home):
        raise PlanRefused("the scripted path does not end at the rest pose: cannot split it into sweep and retract")
    return {"arm": role, "joints": tuple(joints), "home": tuple(home), "speed": float(speed), "tol": tol,
            "horizon": horizon, "dt": 1.0 / rate_hz,
            "paths": {"sweep": {"waypoints": [list(w) for w in path[:-2]], "speed": float(speed),
                                "description": "lower behind the ball and sweep it round into the tray"},
                      "retract": {"waypoints": [list(w) for w in path[-2:]], "speed": float(speed),
                                  "description": "lift clear of the tray and go to the rest pose"}}}


def tool_list(skills: Any) -> list[dict[str, Any]]:
    """What a planner is told about the skills: name, description, params."""
    return [{"name": s.name, "description": s.description, "params": list(s.params)} for s in skills.skills()]


def check_plan(steps: Any, make_skills: Callable[[], Any]) -> list[dict[str, Any]]:
    """The plan as ``[{"skill", "args"}]``, or ``PlanRefused`` naming the first fault. Each start is tried on a fresh
    skills instance, so the check never touches a running skill."""
    if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
        raise PlanRefused("a plan is a list of steps")
    if not steps:
        raise PlanRefused("the plan has no steps")
    from rplat.adapters.planner._plan import MAX_STEPS

    if len(steps) > MAX_STEPS:
        raise PlanRefused(f"the plan has {len(steps)} steps, more than {MAX_STEPS}")
    checker = make_skills()
    specs = {s.name: s for s in checker.skills()}
    out = []
    for i, st in enumerate(steps):
        skill = getattr(st, "skill", None) if not isinstance(st, Mapping) else st.get("skill")
        args = getattr(st, "args", None) if not isinstance(st, Mapping) else st.get("args", {})
        if isinstance(st, Mapping) and set(st) - {"skill", "args", "note"}:
            raise PlanRefused(f"step {i} has unknown keys {sorted(set(st) - {'skill', 'args', 'note'})}")
        if not isinstance(skill, str) or skill not in specs:
            raise PlanRefused(f"step {i}: no skill {skill!r} at this cell; skills: {sorted(specs)}")
        if args is None:
            args = {}
        if not isinstance(args, Mapping) or not all(isinstance(k, str) for k in args):
            raise PlanRefused(f"step {i}: args must be an object with string keys")
        want = set(specs[skill].params)
        if set(args) != want:
            raise PlanRefused(f"step {i}: skill {skill!r} takes {sorted(want) or 'no args'}, got {sorted(args)}")
        try:
            checker.start(skill, dict(args))
        except (KeyError, ValueError, TypeError) as e:
            raise PlanRefused(f"step {i}: skill {skill!r} refuses its args: {e}") from None
        out.append({"skill": skill, "args": dict(args)})
    return out


@dataclass
class StepResult:
    skill: str
    args: dict[str, Any]
    state: str = "not run"  # not run, running, ok, not ok, failed, stopped (the run ended while it ran)
    steps: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"skill": self.skill, "args": self.args, "state": self.state, "steps": self.steps,
                "error": self.error}


class PlanDriver:
    """Stands where a policy would in the control loop and runs a checked plan of skills. Not an adapter: it is
    built per run and never registered. Every skill of the plan must share one observation and action spec."""

    CAPABILITIES = frozenset({"chunks"})

    def __init__(self, skills: Any, plan: Sequence[Mapping[str, Any]], *, horizon: int, dt: float,
                 applied: Callable[[], Mapping[str, float] | None] | None = None, halt: Any = None):
        from rplat.station.executor import Halt

        self.skills, self.horizon, self.dt = skills, horizon, dt
        #: the last command System 0 let through, by joint name (``ControlLoop.applied``): what the hold reply records.
        #: The loop never runs that reply: once the plan ends it holds its own last applied command (``halt``)
        self.applied = applied
        #: the loop's halt (``ControlLoop.executor.halt``): taken around every skill start and step and the decision
        #: that the plan has ended, and set by that decision, so from the instant a skill fails (or the plan ends) no
        #: row is written again, whatever thread stalls where. Its own one when the driver runs outside a loop
        self.halt = halt if halt is not None else Halt()
        self.plan = [dict(s) for s in plan]
        if not self.plan:
            raise PlanRefused("the plan has no steps")
        first = self.plan[0]["skill"]
        self._obs, self._act = tuple(skills.observation_spec(first)), skills.action_spec(first)
        for s in self.plan[1:]:
            if tuple(skills.observation_spec(s["skill"])) != self._obs or \
                    skills.action_spec(s["skill"]).sha256() != self._act.sha256():
                raise PlanRefused(f"skill {s['skill']!r} reads or drives other joints than {first!r}: one plan runs "
                                  "one arm's skills")
        self._lock = threading.Lock()
        self.reset()

    def observation_spec(self):
        return self._obs

    def action_spec(self):
        return self._act

    def load(self, artifact_path: str | None) -> None:
        if artifact_path is not None:
            raise ValueError("a plan has no artifact")

    def reset(self) -> None:
        with self._lock:
            self.results = [StepResult(s["skill"], dict(s["args"])) for s in self.plan]
            self._i, self._started = 0, False

    @property
    def finished(self) -> bool:
        """Every step ran and ended ok."""
        return all(r.state == "ok" for r in self.results)

    def _hold(self, inp: Any):
        """The reply once the plan has ended: every row at the last applied command (what System 0 last let
        through), else, with none to read (nothing sent yet, or a driver run outside a loop), where the arm reads. A
        record only: the loop has halted (``halt``) and holds its own last applied command, never a row of this. A
        command that does not name every column, or a value that is not finite, raises (a failed call)."""
        from rplat.schema import ActionChunk

        names = self._act.names
        got = self.applied() if self.applied is not None else None
        if got is not None:
            missing = [n for n in names if n not in got]
            if missing:
                raise RuntimeError(f"the last applied command names no {missing}: no hold target")
            row = tuple(float(got[n]) for n in names)
        else:
            key = next(p.key for p in self._obs if p.kind == "joint_state")
            row = tuple(float(x) for x in inp.observations[key])
        if len(row) != len(names) or not all(math.isfinite(x) for x in row):
            raise RuntimeError("the hold target is not one finite value per column")
        return ActionChunk(names=names, horizon=self.horizon, dt=self.dt, data=row * self.horizon)

    def _fit(self, chunk: Any):
        """The skill's chunk in the shape the station runs: its names and dt, ``horizon`` rows (a shorter chunk is
        held at its last row, a longer one cut). A chunk with other columns or another dt is refused."""
        from rplat.schema import ActionChunk

        if list(chunk.names) != list(self._act.names):
            raise RuntimeError(f"a skill returned columns {list(chunk.names)}, its spec says {self._act.names}")
        if not math.isclose(chunk.dt, self.dt, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError(f"a skill returned dt {chunk.dt}, the station runs {self.dt}")
        rows = [tuple(chunk.row(i)) for i in range(min(chunk.horizon, self.horizon))]
        rows += [rows[-1]] * (self.horizon - len(rows))
        if not all(math.isfinite(x) for r in rows for x in r):
            raise RuntimeError("a skill returned a value that is not finite")
        return ActionChunk(names=chunk.names, horizon=self.horizon, dt=self.dt,
                           data=tuple(x for r in rows for x in r))

    def infer(self, inp: Any):
        """The next chunk of the running skill, or, once the plan has ended (every step ok, a skill not ok or
        failed), the hold reply. The skill's work and the decision run under the loop's halt lock, and an end sets
        the halt before the lock is let go: no row is being written while a skill decides, and none is written
        after it failed. Never call it from inside the loop's ``_send`` (the lock is not reentrant)."""
        with self._lock:
            halt = self.halt
            with halt.lock:
                try:
                    chunk = self._next(inp)
                except BaseException as e:  # the driver itself failed: the plan ends here all the same
                    halt.set(f"the plan driver failed: {type(e).__name__}: {e}")
                    raise
                if chunk is None:
                    halt.set(self._ended())
            return chunk if chunk is not None else self._hold(inp)

    def _ended(self) -> str:
        bad = next((r for r in self.results if r.state in ("failed", "not ok")), None)
        if bad is None:
            return "the plan finished" if self.finished else "the plan ended"
        return f"skill {bad.skill!r} {bad.state}" + (f": {bad.error}" if bad.error else "")

    def _next(self, inp: Any):
        """Step the plan: the running skill's next chunk in the station's shape, or None once the plan has ended
        (the rest of the plan is never run past a skill that ended not ok or failed). Caller holds the halt lock."""
        while self._i < len(self.plan):
            r = self.results[self._i]
            try:
                if not self._started:
                    self.skills.start(r.skill, dict(r.args))
                    self._started, r.state = True, "running"
                st = self.skills.step(inp)
            except Exception as e:  # a skill that raises ends the plan here, held
                r.state, r.error = "failed", f"{type(e).__name__}: {e}"
                self._i = len(self.plan)
                return None
            if st.done:
                r.state = "ok" if st.ok is True else "not ok"
                self._started = False
                self._i = self._i + 1 if r.state == "ok" else len(self.plan)
                continue
            r.steps += 1
            try:
                return self._fit(st.chunk)
            except Exception as e:  # a chunk the station cannot run: the plan ends here, held
                r.state, r.error = "failed", f"{type(e).__name__}: {e}"
                self._i = len(self.plan)
                return None
        return None


@dataclass
class PlanRun:
    """What one plan run did."""

    session: Any  # rplat.station.loop.SessionResult
    planner_config_id: str
    plan: list[dict[str, Any]]
    steps: list[StepResult] = field(default_factory=list)
    check: dict[str, Any] | None = None  # the planner's own check of the outcome, when asked

    @property
    def episode(self) -> Any:
        return self.session.episodes[0] if self.session.episodes else None

    @property
    def completed(self) -> bool:
        """The plan ran to its end, every skill ok, and the session ended normally."""
        return (self.session.stopped is None and self.episode is not None
                and self.episode.end_reason == "finished" and all(s.state == "ok" for s in self.steps))

    def to_dict(self) -> dict[str, Any]:
        ep = self.episode
        return {"completed": self.completed, "planner_config_id": self.planner_config_id, "plan": self.plan,
                "steps": [s.to_dict() for s in self.steps], "session_id": self.session.session_id,
                "file_state": self.session.file_state, "stopped": self.session.stopped,
                "episode_id": ep.episode_id if ep else None, "outcome": ep.outcome if ep else None,
                "end_reason": ep.end_reason if ep else None, "check": self.check}


def ensure_planner_config(meta: Any, task: Any, adapter: str, config: Mapping[str, Any], version: str,
                          lock: Any = None) -> Any:
    """The write-once planner config for this task, adapter, version and settings: the same reuses it, any change
    is a new one (switching planner is a new config plus a comparison)."""
    from rplat.schema import PlannerConfig

    want = PlannerConfig(workspace_id=task.workspace_id, task_id=task.id, adapter=adapter, version=version,
                         config=dict(config))
    with lock if lock is not None else contextlib.nullcontext():
        for p in meta.find(PlannerConfig, task_id=task.id):
            if (p.adapter, p.version, dict(p.config), tuple(p.skill_checkpoint_ids)) == (adapter, version,
                                                                                          dict(want.config), ()):
                return p
        return meta.put(want)


def ensure_enrolled(platform: Any, wiring: Any, workspace_id: str, allow_fakes: bool) -> tuple[Any, ...]:
    """The station, its current snapshot, its calibration file and device, and whether it was enrolled now: a
    simulated station never enrolled is enrolled with its nominal wiring first, as ``rplat run`` does."""
    from rplat.data.index import Index
    from rplat.station import calibration as cal
    from rplat.station import loop as L
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation
    from rplat.station.folder import station_folder

    meta = platform.meta
    station = snap.ensure_station(meta, wiring.station, workspace_id, Index(platform.home / "index").locked())
    L.own_store(meta, station.id)
    folder = station_folder(platform, workspace_id, station.id)
    files = cal.CalibrationFile(folder / "calibration", station.id, workspace_id)
    device = cal.SimCalibrationDevice(folder / "device")
    enrolled = False
    if snap.current_snapshot(meta, station) is None:
        with SimStation(wiring.nominal(), allow_fakes) as live:
            snap.enroll(meta, platform.blob, station, live.found(), live.sensors, files, device, wiring.control_hz,
                        safety_profile=live.safety_profile())
        enrolled = True
    return station, snap.current_snapshot(meta, station), files, device, enrolled


def run_plan_session(platform: Any, wiring: Any, *, plan: Sequence[Mapping[str, Any]], make_skills: Callable[[], Any],
                     planner_config: Any, task: Any, workspace_id: str, seed: int = 0,
                     episode_s: float = DEFAULT_EPISODE_S, sim_time: bool = True, allow_fakes: bool = False,
                     trial_plan_id: str | None = None, trial_index: int | None = None,
                     initial_condition: Any = None, tool_server_version: str = "",
                     instruction: str | None = None, on_armed: Callable[[Any], None] | None = None,
                     tick_guard: Callable[[int], None] | None = None) -> PlanRun:
    """Check the station, then run one checked plan as one episode of one recorded session, indexed, as
    ``rplat.station.loop.run_sim_session`` runs a policy. Only a simulated station: anything else is refused.

    ``on_armed(snapshot)``: called once System 0 has armed, before the scene reset and the first command, with the
    snapshot the station check passed (the loop's ``on_armed``). ``tick_guard(t_ns)``: called on each tick of the open
    episode before its command (the loop's ``tick_guard``). Either one stops the motion by setting the station's stop
    latch (the normal stop path: latched, the session sealed); whatever they raise ends the episode held."""
    from rplat import slots
    from rplat.data.index import Index
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.safety import SafetyError, System0
    from rplat.safety.system0 import grant_sim_slack
    from rplat.schema import Checkpoint, Event, ExecutionSettings, InitialCondition, new_id
    from rplat.station import health
    from rplat.station import loop as L
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation, require_allowed
    from rplat.station.executor import PolicyError
    from rplat.station.limits import limits_from_profile
    from rplat.station.startpose import StartPoseBlocked

    if wiring.station not in STATIONS:
        raise Refused(f"station {wiring.station!r} is not a simulated cell; agents run motion only on {STATIONS}")
    robot_cls = require_allowed("robot", wiring.robot, allow_fakes)
    if not slots.is_fake(robot_cls):
        raise Refused(f"robot {wiring.robot!r} is real: agents never start real motion (ADR 0005)")
    meta, blob = platform.meta, platform.blob
    station, expected, files, device, enrolled = ensure_enrolled(platform, wiring, workspace_id, allow_fakes)
    with SimStation(wiring, allow_fakes) as live:
        report = health.run_check(
            station=wiring.station, expected=expected, found=live.found(), sensors=live.sensors, blob=blob, files=files,
            device=device, live_snapshot=lambda: snap.live_snapshot(
                meta, blob, station, live.found(), device, wiring.control_hz, expected.version,
                safety_profile=live.safety_profile()))
    if not report.passed:
        raise L.StationBlocked(report)
    rate = float(expected.control_hz)
    skills = make_skills()
    driver = PlanDriver(skills, check_plan(plan, make_skills), horizon=HORIZON, dt=1.0 / rate)
    skipped: list[str] = []
    caught_up = L.index_pending(platform, skipped)
    clock: L.RealClock | L.SimClock = L.SimClock() if sim_time else L.RealClock()
    sim, writer = None, None
    try:  # whatever fails while building (Ctrl-C included) leaves no live sim and no session file
        sim = SimStation(wiring, allow_fakes, clock=clock.seconds).open()
        robot, sensors = sim.robot, sim.sensors
        limits = limits_from_profile(expected.safety_profile, robot.equipment())
        role = robot.equipment().arms[0].role
        spec = driver.action_spec()
        ex = ExecutionSettings(action_spec=spec, action_spec_sha256=spec.sha256(),
                               observation_spec=driver.observation_spec(), horizon=HORIZON,
                               steps_per_call=STEPS_PER_CALL, dt=1.0 / rate, norm_stats_id=None, key_map={},
                               extra={"planner_config_id": planner_config.id})
        # carries the execution settings to the loop only: never stored, never named by the episode (ADR 0011)
        carrier = Checkpoint(workspace_id=workspace_id, task_id=task.id, policy_adapter=planner_config.adapter,
                             execution=ex)
        session_id = new_id("ses")
        path = platform.home / "sessions" / f"{session_id}.mcap"
        path.parent.mkdir(parents=True, exist_ok=True)
        smeta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station.id,
                            snapshot_id=expected.id, snapshot_digest=expected.digest, mode="sim",
                            planner_adapter=planner_config.adapter, planner_version=planner_config.version,
                            tool_server_version=tool_server_version,
                            started_at_ns=clock.mono_ns() + clock.offset_ns)
        writer = SessionWriter(path, smeta, clock_ns=lambda: clock.mono_ns() + clock.offset_ns)
        out = L.SessionResult(session_id, str(path), station.id, expected.id, expected.digest, "", rate,
                              enrolled=enrolled, caught_up=caught_up, catch_up_skipped=skipped)
        holder: dict[str, Any] = {}
        kw: dict[str, Any] = {} if clock.real else {"clock_ns": clock.mono_ns}
        s0 = System0(robot, limits, station_id=station.id, workspace_id=workspace_id, session_id=session_id,
                     on_event=lambda e: holder["loop"].on_system0_event(e) if "loop" in holder else None, **kw)
        grant_sim_slack(s0, (sensors,))
        settings = L.LoopSettings(rate_hz=rate, steps_per_call=STEPS_PER_CALL, episode_s=episode_s)
        loop = L.ControlLoop(robot=robot, system0=s0, policy=driver, writer=writer, profile=expected.safety_profile,
                             settings=settings, clock=clock, checkpoint=carrier, sensors=sensors,
                             instruction=instruction or task.instruction, threaded=not sim_time,
                             control_source="planner",
                             record_checkpoint=False, planner_config_id=planner_config.id,
                             on_armed=None if on_armed is None else (lambda: on_armed(expected)),
                             tick_guard=tick_guard)
        holder["loop"] = loop
        driver.applied = loop.applied  # what the hold reply records
        driver.halt = loop.executor.halt  # a plan that ends halts the loop's rows at once (Halt)
        start = [x for r, x in zip(limits.joint_order, loop.start_pose.pose) if r.startswith(f"{role}/")]
        ic = initial_condition if initial_condition is not None else InitialCondition(seed=seed,
                                                                                     arm_start={role: start})
    except BaseException:
        L.abandon_setup(writer, sim)
        raise
    interrupt: BaseException | None = None
    try:
        meta.put(Event(workspace_id=workspace_id, station_id=station.id, type="planner_selected", data={
            "session_id": session_id, "planner_config_id": planner_config.id, "planner_adapter": planner_config.adapter,
            "plan": driver.plan, "tool_server_version": tool_server_version}))  # before anything moves
        loop.setup()
        res = loop.run_episode(ic, source="sim", task_id=task.id, task_version=task.version,
                               trial_plan_id=trial_plan_id, trial_index=trial_index)
        out.episodes.append(res)
    except (L.Stopped, StartPoseBlocked, SafetyError, PolicyError, L.RecordingFailed) as e:
        out.stopped = f"{type(e).__name__}: {e}"
    except BaseException as e:  # Ctrl-C or anything unexpected: the session is still sealed and indexed first
        interrupt = e
        out.stopped = f"interrupted: {type(e).__name__}: {e}".rstrip(": ")
    finally:
        last = loop.last_episode
        if not out.episodes and last is not None and last.episode_id is not None:
            out.episodes.append(last)  # an episode the stop ended is still the session's: the run names it
        ended = L.end_session(loop, writer, path, [("closing the simulator failed", sim.close)])
    interrupt = interrupt or ended.interrupt
    if ended.problems:
        out.stopped = out.stopped or "; ".join(ended.problems)
    closed = ended.closed
    if closed is not None and (closed.record_failure is not None or closed.abandoned):
        out.stopped = out.stopped or f"recording failed: {closed.record_failure}; abandoned calls {closed.abandoned}"
    out.file_state = L.FILE_NOT_INDEXED if ended.indexable else L.FILE_FAILED if ended.failed else L.FILE_UNSEALED
    for r in driver.results:  # a skill the run's end cut short never reads as still running
        if r.state == "running":
            r.state, r.error = "stopped", out.stopped or f"the episode ended ({ended_reason(out)}) while it ran"
    run = PlanRun(out, planner_config.id, driver.plan, list(driver.results))
    try:
        if ended.indexable:
            idx = Index(platform.home / "index")
            L.index_session(platform, path)
            out.file_state = L.FILE_INDEXED
            for r in out.episodes:
                if r.episode_id and r.outcome != "unknown":
                    idx.set_outcome(r.episode_id, r.outcome)
            out.jitter = L.jitter(path)
        meta.put(Event(workspace_id=workspace_id, station_id=station.id, session_id=session_id,
                       episode_id=run.episode.episode_id if run.episode else None, type="agent_plan_result",
                       data=run.to_dict()))
    except BaseException as e:
        if isinstance(e, Exception) and interrupt is None:
            raise RunRecordFailed(f"the run ended (session {out.session_id}, {out.file_state}) but recording its "
                                  f"result failed: {type(e).__name__}: {e}", run) from e
        interrupt = interrupt or e
    if interrupt is not None:
        L.raise_interrupt(interrupt, out)
    return run


def ended_reason(out: Any) -> str:
    """Why a run's episode ended, from its result: its end reason, else unknown."""
    ep = out.episodes[0] if out.episodes else None
    return getattr(ep, "end_reason", None) or "unknown"


class Cell:
    """A simulated station with its skills and planner, as the tool server serves it. Built once per serve.

    ``planner``: the planner slot's choice (adapter name and config). The planner config record it runs as is made
    (or reused) here, so every plan and every episode names exactly what planned it.
    """

    def __init__(self, platform: Any, *, wiring: Any, workspace_id: str, planner: str = "rule",
                 planner_config: Mapping[str, Any] | None = None, allow_fakes: bool = False,
                 episode_s: float = DEFAULT_EPISODE_S, sim_time: bool = True, tool_server_version: str = ""):
        from rplat import slots
        from rplat.data.index import Index
        from rplat.station import loop as L
        from rplat.station.discovery import require_allowed

        if wiring.station not in STATIONS:
            raise Refused(f"station {wiring.station!r} is not a simulated cell; agents serve only {STATIONS}")
        robot_cls = require_allowed("robot", wiring.robot, allow_fakes)
        if not slots.is_fake(robot_cls):
            raise Refused(f"robot {wiring.robot!r} is real: agents never start real motion (ADR 0005)")
        planner_cls = slots.adapters("planner").get(planner)
        if planner_cls is None:
            raise Refused(f"no planner {planner!r}; known: {sorted(slots.adapters('planner'))}")
        if slots.is_fake(planner_cls) and not allow_fakes:
            raise Refused(f"planner {planner!r} is a fake (tests only); set allow_fakes to use it")
        from rplat.slots.base import unmet

        missing = [why for r in getattr(planner_cls, "REQUIRES", ()) if (why := unmet(r))]
        if missing:
            raise Refused(f"planner {planner!r} cannot run here: needs {', '.join(missing)}")
        if planner_config is None:
            planner_config = {"rules": [dict(r) for r in SIM6_RULES]} if planner == "rule" else {}
        self.platform, self.wiring, self.workspace_id = platform, wiring, workspace_id
        self.allow_fakes, self.episode_s, self.sim_time = allow_fakes, float(episode_s), sim_time
        self.tool_server_version = tool_server_version
        self.robot_cls = robot_cls
        self._skills_config = skills_config(robot_cls, wiring.role, float(wiring.control_hz))
        self.planner = slots.create("planner", planner, **dict(planner_config))
        self.planner_name = planner
        from rplat.station import snapshot as snap

        self.station_id = snap.ensure_station(platform.meta, wiring.station, workspace_id,
                                              Index(platform.home / "index").locked()).id
        self.task = L.ensure_task(platform.meta, workspace_id, Index(platform.home / "index").locked())
        version = f"{planner}@{PLANNER_RECORD_VERSION}"
        self.planner_record = ensure_planner_config(platform.meta, self.task, planner, planner_config, version,
                                                    Index(platform.home / "index").locked())
        self._busy = threading.Lock()
        self.last_run: dict[str, Any] | None = None

    def make_skills(self) -> Any:
        from rplat import slots

        return slots.create("skills", "scripted", **self._skills_config)

    def skills(self) -> list[dict[str, Any]]:
        return tool_list(self.make_skills())

    @property
    def busy(self) -> bool:
        return self._busy.locked()

    def status(self) -> dict[str, Any]:
        return {"station": self.wiring.station, "robot": self.wiring.robot, "simulated": True,
                "busy": self.busy, "planner": {"adapter": self.planner_name, "tier": self.planner.tier,
                                              "planner_config_id": self.planner_record.id},
                "skills_adapter": "scripted", "task_id": self.task.id,
                "tool_server_version": self.tool_server_version, "last_run": self.last_run}

    def plan(self, instruction: str) -> dict[str, Any]:
        """Ask the planner, then check what it said against the skills. The planner is never trusted: a plan that
        fails the check is refused whole."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise PlanRefused("an instruction is needed")
        steps = self.planner.plan(instruction, {"station": self.wiring.station}, self.skills())
        if not steps:
            raise PlanRefused(f"the {self.planner_name} planner found no plan for {instruction!r}")
        checked = check_plan([{"skill": s.skill, "args": dict(s.args)} for s in steps], self.make_skills)
        return {"instruction": instruction, "planner_config_id": self.planner_record.id,
                "planner": self.planner_name, "tier": self.planner.tier, "plan": checked,
                "notes": [s.note for s in steps]}

    def agent_planner(self, grant: Any) -> Any:
        """The planner config of a run whose plan an agent chose itself (``run_skill_v1``): adapter ``agent``, the
        key id in its config, so the episode names who planned it."""
        from rplat.data.index import Index

        return ensure_planner_config(self.platform.meta, self.task, "agent", {"key_id": grant.key_id},
                                     f"agent@{PLANNER_RECORD_VERSION}", Index(self.platform.home / "index").locked())

    def run(self, plan: Sequence[Mapping[str, Any]], *, instruction: str, seed: int = 0,
            planner_record: Any = None) -> PlanRun:
        """Run a plan on the station: one at a time (a second is refused as busy, never queued), and only where a
        stop signal can latch the run's System 0."""
        from rplat import stop_signals

        checked = check_plan(plan, self.make_skills)
        if not self._busy.acquire(blocking=False):
            raise CellBusy(f"cell {self.wiring.station} is running another plan: try again when it is done")
        try:
            if threading.current_thread() is not threading.main_thread():
                stop_signals.off_this_thread()
                why = stop_signals.stop_path()
                if why is not None:
                    raise Refused(f"no stop path for a run off the main thread, nothing moved: {why}")
            run = run_plan_session(self.platform, self.wiring, plan=checked, make_skills=self.make_skills,
                                   planner_config=planner_record or self.planner_record, task=self.task,
                                   workspace_id=self.workspace_id, seed=seed, episode_s=self.episode_s,
                                   sim_time=self.sim_time, allow_fakes=self.allow_fakes,
                                   instruction=instruction, tool_server_version=self.tool_server_version)
            if planner_record is None:  # the cell's planner planned it: it checks the outcome too
                ok, why = self.planner.check(instruction, {"success": (run.episode.outcome == "success")
                                                           if run.episode is not None else None})
                run.check = {"ok": bool(ok), "reason": str(why)}
            out = run.to_dict()
            self.last_run = {k: out[k] for k in ("completed", "session_id", "episode_id", "outcome")}
            return run
        finally:
            self._busy.release()
