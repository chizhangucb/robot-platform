"""Walking skeleton (F11): the thinnest full loop, run once through the contracts before they freeze (ADR 0010).

A scripted policy drives a pure numpy arm, built by the kinematic simulator, through System 0. One session holds two
trial episodes. Every record goes through ``rplat.schema`` into the meta store and is read back: workspace, member,
site, station, snapshot, judge, task, checkpoint, trial plan, session, policy calls, events, streams, episodes and
trials. Frames carry the commanded and the applied action.

The raw MCAP file is A01's. Until it lands, this loop keeps the per-topic ``sequence`` counters ADR 0007 gives every
message, so each id derived from the raw file (events, streams) is the one A01 rebuilds, and the ``episode_commit``
lists the last sequence per topic as the writer will.

    uv run pytest tests/e2e/test_skeleton.py -s    # prints the session id, both episode ids and their outcomes
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

import rplat
from rplat import slots
from rplat.safety import SafetyLimits, System0, reset_stations
from rplat.schema import (
    ALL_RECORDS,
    PREFIXES,
    ActionSpec,
    Checkpoint,
    DeviceBinding,
    Episode,
    Event,
    ExecutionSettings,
    Frame,
    InitialCondition,
    Judge,
    Member,
    ObservationRef,
    PolicyCall,
    PolicyLoad,
    Record,
    Session,
    Site,
    Station,
    StationSnapshot,
    Stream,
    Task,
    Trial,
    TrialPlan,
    Workspace,
    event_id,
    is_id,
    new_id,
    stream_id,
)
from rplat.slots import PolicyInput

ARM = "follower"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HZ = 30.0
DT = 1 / HZ
GOAL = [0.4] * 6
MAX_STEPS = 30  # one second of sim time per episode
STEPS_PER_CALL = 5
HORIZON = 10
POLICY_SPEED = 2.0  # rad/s the script asks for
SAFE_SPEED = 1.0  # rad/s System 0 lets through: every step of model output is clamped
# Trial 0 starts 0.2 rad from the goal and arrives. Trial 1 starts 1.6 rad away: at 1 rad/s it cannot arrive in 1 s.
STARTS = ([0.2] * 6, [-1.2] * 6)
PERF_BUDGET_S = 5.0

TOPIC = {
    "joint_states": f"/arm/{ARM}/joint_states",
    "action_commanded": f"/arm/{ARM}/action/commanded",
    "action_applied": f"/arm/{ARM}/action/applied",
    "control_step": f"/arm/{ARM}/control_step",
    "chunk": "/policy/chunk",
    "events": "/session/events",
    "commits": "/session/commits",
}
SCHEMA = {  # ADR 0007, Topics
    "joint_states": "sensor_msgs/msg/JointState",
    "action_commanded": "sensor_msgs/msg/JointState",
    "action_applied": "sensor_msgs/msg/JointState",
    "control_step": "rplat_msgs/msg/ControlStep",
    "chunk": "rplat_msgs/msg/ActionChunk",
    "events": "rplat_msgs/msg/Event",
    "commits": "rplat_msgs/msg/Event",
}
CLS_BY_PREFIX = {PREFIXES[c.KIND]: c for c in ALL_RECORDS}


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


class SimClock:
    """The station monotonic clock on sim time: the control loop moves it one period per step. System 0 reads it in
    ns, the arm in seconds (``Observation.t``)."""

    def __init__(self, ns: int = 1_000_000_000):
        self.ns = ns

    def __call__(self) -> int:
        return self.ns

    def seconds(self) -> float:
        return self.ns / 1e9

    def tick(self, s: float) -> None:
        self.ns += round(s * 1e9)


@dataclass
class Topics:
    """Per-topic MCAP ``sequence`` counters and stream stats, as the A01 writer keeps them (ADR 0007)."""

    seq: dict[str, int] = field(default_factory=dict)
    first: dict[str, int] = field(default_factory=dict)
    last: dict[str, int] = field(default_factory=dict)

    def emit(self, kind: str, log_time_ns: int) -> int:
        topic = TOPIC[kind]
        s = self.seq.get(topic, 0)
        self.seq[topic] = s + 1
        self.first.setdefault(topic, log_time_ns)
        self.last[topic] = log_time_ns
        return s

    def last_sequence(self) -> dict[str, int]:
        return {t: n - 1 for t, n in self.seq.items()}


@dataclass
class Run:
    store: Any
    ws: Workspace
    session: Session
    snapshot: StationSnapshot
    checkpoint: Checkpoint
    plan: TrialPlan
    limits: SafetyLimits
    episodes: list[Episode]
    trials: list[Trial]
    frames: list[Frame]
    calls: list[PolicyCall]
    events: list[Event]
    streams: list[Stream]
    written: list[Record]
    elapsed_s: float
    robot: Any = None


def arm_columns(names: list[str], order: list[str]) -> list[int]:
    """For each joint in ``order`` (``<role>/<joint>``), its column among ``names``. A joint the chunk does not
    drive fails closed: the station never guesses a value for it."""
    missing = [n for n in order if n not in names]
    if missing:
        raise ValueError(f"the action chunk does not drive {missing}")
    return [names.index(n) for n in order]


def run_skeleton(tmp_path) -> Run:
    t_wall = time.perf_counter()
    store = slots.create("meta", "sqlite", path=str(tmp_path / "records.sqlite"))
    written: list[Record] = []

    def put(rec: Record) -> Record:
        store.put(rec)
        written.append(rec)
        return rec

    # ---- who, where, what
    ws = put(Workspace(workspace_id=new_id("ws"), name="skeleton"))
    w = {"workspace_id": ws.id}
    operator = put(Member(**w, kind="person", display_name="operator"))
    site = put(Site(**w, name="sim site"))
    clock = SimClock()
    sim = slots.create("simulator", "kinematic", clock=clock.seconds)
    robot = sim.build({"robot": "kinematic", "arm": ARM, "joints": list(JOINTS), "goal": GOAL})
    robot.connect()
    eq = robot.equipment()
    limits = SafetyLimits.from_equipment(eq, watchdog_s=0.5, max_step=0.1, max_speed=SAFE_SPEED)
    devices = [
        DeviceBinding(
            role=d["role"],
            kind=d["kind"],
            adapter=d["adapter"],
            serial=d["serial"],
            joint_names=d["joint_names"],
            command_space=d["command_space"],
        )
        for d in robot.devices()
    ]
    station = Station(**w, name="kinematic 1", site_id=site.id)
    snapshot = put(
        StationSnapshot(
            **w,
            station_id=station.id,
            version=1,
            devices=devices,
            control_hz=HZ,
            safety_profile={
                "joint_order": list(limits.joint_order),
                "lo": list(limits.lo),
                "hi": list(limits.hi),
                "max_step": list(limits.max_step),
                "max_speed": list(limits.max_speed),
                "watchdog_s": limits.watchdog_s,
            },
        )
    )
    station = put(station.model_copy(update={"current_snapshot_id": snapshot.id, "status": "improving"}))
    judge = put(
        Judge(
            **w,
            name="sim goal reached",
            kind="ground_truth",
            adapter="simulator:kinematic",
            validated=True,
            validation_evidence="the simulator's own success signal is the definition",
        )
    )
    task = put(
        Task(
            **w,
            key="reach_goal",
            name="reach the goal pose",
            success_criteria="every joint within 0.02 rad of the goal",
            judge_id=judge.id,
        )
    )

    # ---- the policy and its checkpoint: execution settings stated, verified at load
    policy = slots.create(
        "policy", "scripted", arm=ARM, joints=JOINTS, waypoints=[GOAL], speed=POLICY_SPEED, horizon=HORIZON, dt=DT
    )
    spec, obs_spec = policy.action_spec(), policy.observation_spec()
    execution = ExecutionSettings(
        action_spec=spec,
        action_spec_sha256=spec.sha256(),
        observation_spec=obs_spec,
        horizon=HORIZON,
        steps_per_call=STEPS_PER_CALL,
        dt=DT,
        norm_stats_id=None,
        key_map={p.key: p.key for p in obs_spec},
    )
    ck = put(Checkpoint(**w, task_id=task.id, policy_adapter="scripted", execution=execution))
    ics = [InitialCondition(arm_start={ARM: s}, seed=i) for i, s in enumerate(STARTS)]
    plan = put(
        TrialPlan(
            **w,
            task_id=task.id,
            task_version=task.version,
            checkpoint_ids=[ck.id],
            judge_id=judge.id,
            trials=[
                {"index": i, "checkpoint_id": ck.id, "station_id": station.id, "pair": i, "initial_condition": ic}
                for i, ic in enumerate(ics)
            ],
        )
    )

    # ---- the session
    offset_ns = time.time_ns() - clock()  # station clock = monotonic + an epoch offset measured at session start
    now = lambda: clock() + offset_ns  # noqa: E731
    session = put(
        Session(
            **w,
            station_id=station.id,
            snapshot_id=snapshot.id,
            snapshot_digest=snapshot.digest,
            mode="trial",
            operator_id=operator.id,
            format_version="1",
            rplat_version=rplat.__version__,
            planner_adapter="none",
            started_at_ns=now(),
        )
    )
    topics = Topics()
    events: list[Event] = []

    def event(type_: str, kind: str, data: dict[str, Any], episode_id: str | None = None) -> Event:
        t = now()
        ev = put(
            Event(
                **w,
                type=type_,
                station_id=station.id,
                session_id=session.id,
                episode_id=episode_id,
                topic=TOPIC[kind],
                sequence=topics.emit(kind, t),
                log_time_ns=t,
                data=data,
            )
        )
        events.append(ev)
        return ev

    event("clock_sync", "events", {"offset_ns": offset_ns})
    if (policy.action_spec().sha256(), tuple(policy.observation_spec())) != (
        execution.action_spec_sha256,
        execution.observation_spec,
    ):
        raise RuntimeError("the policy does not match its checkpoint's execution settings: it does not start")
    policy.load(None)
    load = event(
        "policy_load",
        "events",
        {
            "checkpoint_id": ck.id,
            "norm_stats_id": execution.norm_stats_id,
            "inference_config": {"steps_per_call": STEPS_PER_CALL},
            "action_spec": spec.canonical_json(),
            "action_spec_sha256": spec.sha256(),
        },
    )
    session = put(
        session.model_copy(
            update={
                "policy_loads": [
                    PolicyLoad(
                        checkpoint_id=ck.id,
                        norm_stats_id=execution.norm_stats_id,
                        inference_config=load.data["inference_config"],
                        action_spec=spec,
                        action_spec_sha256=spec.sha256(),
                        log_time_ns=load.log_time_ns,
                    )
                ]
            }
        )
    )

    arm_idx = [i for i, n in enumerate(eq.joint_order) if n.split("/", 1)[0] == ARM]
    cols = arm_columns(spec.names, eq.joint_order)
    s0 = System0(robot, limits, station_id=station.id, workspace_id=ws.id, session_id=session.id, clock_ns=clock)
    episodes: list[Episode] = []
    trials: list[Trial] = []
    frames: list[Frame] = []
    calls: list[PolicyCall] = []
    step_index = 0  # per arm, across the session (ADR 0007 ControlStep.step)

    with s0.running():
        for spec_t in plan.trials:
            ep_id = new_id("ep")
            policy.reset()  # policy state never crosses an episode
            s0.scene_reset(spec_t.initial_condition)
            start = event(
                "episode_start",
                "events",
                {
                    "episode_id": ep_id,
                    "task_id": task.id,
                    "task_version": task.version,
                    "trial_plan_id": plan.id,
                    "trial_index": spec_t.index,
                    "checkpoint_id": ck.id,
                    "planner_config_id": None,
                    "source": "sim",
                    "initial_condition": spec_t.initial_condition.model_dump(mode="json"),
                },
                episode_id=ep_id,
            )
            chunk, call, offset, n = None, None, 0, 0
            while n < MAX_STEPS:
                clock.tick(DT)
                obs = robot.observe()
                t_obs = round(obs.t * 1e9) + offset_ns
                js_seq = topics.emit("joint_states", t_obs)
                if chunk is None or offset >= STEPS_PER_CALL:
                    t_req = now()
                    inp = PolicyInput(observations={policy.state_key: np.asarray(obs.joints)[arm_idx]}, time_ns=t_obs)
                    chunk = policy.infer(inp)
                    if list(chunk.names) != spec.names or chunk.dt != DT or chunk.horizon != HORIZON:
                        raise RuntimeError("the chunk does not match the checkpoint's execution settings")
                    t_resp = now()
                    call = put(
                        PolicyCall(
                            **w,
                            session_id=session.id,
                            episode_id=ep_id,
                            checkpoint_id=ck.id,
                            action_spec_sha256=spec.sha256(),
                            horizon=chunk.horizon,
                            dt=chunk.dt,
                            request_time_ns=t_req,
                            response_time_ns=t_resp,
                            obs_capture_time_ns=t_obs,
                            observations=[
                                ObservationRef(topic=TOPIC["joint_states"], log_time_ns=t_obs, sequence=js_seq)
                            ],
                        )
                    )
                    calls.append(call)
                    topics.emit("chunk", t_resp)
                    offset = 0
                t_cmd = now()
                step = s0.command(np.asarray(chunk.row(offset))[cols])  # the only write to the arm
                t_applied = step.t_ns + offset_ns
                topics.emit("action_commanded", t_cmd)
                topics.emit("action_applied", t_applied)
                frames.append(
                    Frame(
                        **w,
                        session_id=session.id,
                        episode_id=ep_id,
                        arm=ARM,
                        step=step_index,
                        sequence=topics.emit("control_step", t_cmd),
                        log_time_ns=t_cmd,
                        publish_time_ns=t_cmd,
                        applied_time_ns=t_applied,
                        commanded=step.commanded[arm_idx].tolist(),
                        applied=step.applied[arm_idx].tolist(),
                        control_source="policy",
                        takeover_phase="autonomous",
                        policy_call_id=call.id,
                        chunk_offset=offset,
                        flags=["clamped"] if step.clamped else [],
                    )
                )
                step_index += 1
                offset += 1
                n += 1
                if robot.task_success():
                    break
            end = event("episode_end", "events", {"episode_id": ep_id, "reason": "finished"}, episode_id=ep_id)
            clock.tick(DT)  # every sensor stream delivers a sample captured after the end, then the commit
            topics.emit("joint_states", round(robot.observe().t * 1e9) + offset_ns)
            event(
                "episode_commit",
                "commits",
                {
                    "episode_id": ep_id,
                    "start_log_time_ns": start.log_time_ns,
                    "end_log_time_ns": end.log_time_ns,
                    "last_sequence": topics.last_sequence(),
                    "late_streams": [],
                },
                episode_id=ep_id,
            )
            success = bool(robot.task_success())  # the judge: sim ground truth
            ep = put(
                Episode(
                    **w,
                    id=ep_id,
                    session_id=session.id,
                    station_id=station.id,
                    index=spec_t.index,
                    task_id=task.id,
                    task_version=task.version,
                    trial_plan_id=plan.id,
                    trial_index=spec_t.index,
                    checkpoint_id=ck.id,
                    source="sim",
                    initial_condition=spec_t.initial_condition,
                    start_time_ns=start.log_time_ns,
                    end_time_ns=end.log_time_ns,
                    end_reason="finished",
                    arms=[ARM],
                    num_frames=n,
                    outcome="success" if success else "failure",
                    judge_id=judge.id,
                )
            )
            episodes.append(ep)
            trials.append(
                put(
                    Trial(
                        **w,
                        plan_id=plan.id,
                        index=spec_t.index,
                        checkpoint_id=ck.id,
                        station_id=station.id,
                        episode_id=ep.id,
                        initial_condition=spec_t.initial_condition,
                        success=success,
                        judge_id=judge.id,
                        cycle_time_s=(ep.end_time_ns - ep.start_time_ns) / 1e9,
                    )
                )
            )

    session = store.update(Session, session.id, ended_at_ns=now())
    written.append(session)
    streams = []
    for kind, topic in TOPIC.items():
        arm_topic = topic.startswith("/arm/")
        streams.append(
            put(
                Stream(
                    **w,
                    session_id=session.id,
                    topic=topic,
                    schema_name=SCHEMA[kind],
                    kind=kind,
                    role=ARM if arm_topic else None,
                    names=JOINTS if arm_topic else (),
                    nominal_hz=HZ if arm_topic else None,
                    message_count=topics.seq[topic],
                    first_log_time_ns=topics.first[topic],
                    last_log_time_ns=topics.last[topic],
                )
            )
        )
    return Run(
        store=store,
        ws=ws,
        session=session,
        snapshot=snapshot,
        checkpoint=ck,
        plan=plan,
        limits=limits,
        episodes=episodes,
        trials=trials,
        frames=frames,
        calls=calls,
        events=events,
        streams=streams,
        written=written,
        elapsed_s=time.perf_counter() - t_wall,
        robot=robot,
    )


@pytest.fixture
def run(tmp_path):
    return run_skeleton(tmp_path)


def final(run: Run) -> list[Record]:
    """The last version written of every record (a mutable record is put again as it fills in)."""
    return list({(type(r), r.id): r for r in run.written}.values())


# ---------------------------------------------------------------- the loop


def test_skeleton(run):
    """One session, two episodes, one trial result: printed for the live proof (``-s``)."""
    ses = run.store.reopen().get(Session, run.session.id)
    eps = sorted(run.store.reopen().find(Episode, session_id=ses.id), key=lambda e: e.index)
    trials = sorted(run.store.find(Trial, plan_id=run.plan.id), key=lambda t: t.index)
    assert [e.id for e in eps] == [e.id for e in run.episodes] and len(eps) == 2
    assert [t.episode_id for t in trials] == [e.id for e in eps]
    assert [e.outcome for e in eps] == ["success", "failure"]
    assert [t.success for t in trials] == [True, False]
    wins = sum(bool(t.success) for t in trials)
    print(f"\nsession {ses.id}")
    for e in eps:
        print(f"episode {e.id} trial {e.trial_index} outcome {e.outcome} frames {e.num_frames}")
    print(f"trial plan {run.plan.id} checkpoint {run.checkpoint.id}: {wins}/{len(trials)} success")
    print(f"skeleton took {run.elapsed_s:.3f} s")


def test_skeleton_runs_under_its_budget(run):
    assert run.elapsed_s < PERF_BUDGET_S


def test_every_record_reads_back_equal_from_a_second_store(run):
    other = run.store.reopen()
    for rec in final(run):
        assert other.get(type(rec), rec.id) == rec


def test_frames_round_trip_and_match_their_episode(run):
    for f in run.frames:
        assert Frame.model_validate_json(f.model_dump_json()) == f
    for e in run.episodes:
        mine = [f for f in run.frames if f.episode_id == e.id]
        assert len(mine) == e.num_frames > 0
        assert all(e.start_time_ns <= f.log_time_ns <= f.applied_time_ns <= e.end_time_ns for f in mine)
    steps = [f.step for f in run.frames]
    assert steps == list(range(len(steps)))  # per arm, across the whole session
    assert [f.sequence for f in run.frames] == steps  # one control step message per step on this arm


# ---------------------------------------------------------------- lineage

LINEAGE = {
    Station: ("site_id", "current_snapshot_id"),
    StationSnapshot: ("station_id", "digest"),
    Task: ("judge_id",),
    Checkpoint: ("task_id", "policy_adapter", "execution"),
    TrialPlan: ("task_id", "task_version", "checkpoint_ids", "judge_id"),
    Session: (
        "station_id",
        "snapshot_id",
        "snapshot_digest",
        "operator_id",
        "policy_loads",
        "started_at_ns",
        "ended_at_ns",
    ),
    PolicyCall: ("session_id", "episode_id", "checkpoint_id", "action_spec_sha256", "observations"),
    Event: ("session_id", "station_id", "topic", "sequence", "log_time_ns"),
    Stream: ("session_id", "topic", "message_count"),
    Episode: (
        "session_id",
        "station_id",
        "task_id",
        "task_version",
        "trial_plan_id",
        "trial_index",
        "checkpoint_id",
        "judge_id",
        "start_time_ns",
        "end_time_ns",
        "end_reason",
    ),
    Trial: ("plan_id", "checkpoint_id", "station_id", "episode_id", "judge_id", "success"),
    Frame: ("session_id", "episode_id", "policy_call_id", "chunk_offset", "applied", "applied_time_ns"),
}


def _ids(value: Any, own: str | None) -> set[str]:
    if isinstance(value, str):
        return {value} if is_id(value) and value != own else set()
    if isinstance(value, dict):
        return set().union(*(_ids(v, own) for v in value.values())) if value else set()
    if isinstance(value, (list, tuple)):
        return set().union(*(_ids(v, own) for v in value)) if value else set()
    return set()


def test_every_record_it_wrote_has_its_lineage_filled(run):
    seen = {type(r) for r in run.written} | {Frame}
    assert set(LINEAGE) <= seen
    for rec in [*final(run), *run.frames]:
        for name in LINEAGE.get(type(rec), ()):
            v = getattr(rec, name)
            assert v is not None and v != () and v != "", f"{type(rec).__name__}.{name} is empty"
    for ev in run.events:
        if ev.type.startswith("episode_"):
            assert ev.episode_id is not None


def test_every_id_a_record_names_resolves_to_a_stored_record(run):
    store = run.store.reopen()
    for rec in [*final(run), *run.frames]:
        for ref in _ids(rec.model_dump(mode="json"), getattr(rec, "id", None)):
            cls = CLS_BY_PREFIX[ref.split("_", 1)[0]]
            assert store.get(cls, ref).workspace_id == rec.workspace_id, f"{type(rec).__name__} -> {ref}"


def test_lineage_chain_from_a_trial_result_back_to_its_snapshot(run):
    s = run.store.reopen()
    trial = s.find(Trial, plan_id=run.plan.id)[0]
    ep = s.get(Episode, trial.episode_id)
    ses = s.get(Session, ep.session_id)
    snap = s.get(StationSnapshot, ses.snapshot_id)
    ck = s.get(Checkpoint, ep.checkpoint_id)
    plan = s.get(TrialPlan, ep.trial_plan_id)
    assert snap.digest == ses.snapshot_digest == snap.content_digest()
    assert trial.checkpoint_id == ck.id == plan.trials[trial.index].checkpoint_id
    assert ses.policy_loads[0].checkpoint_id == ck.id
    assert ses.policy_loads[0].action_spec_sha256 == ck.execution.action_spec_sha256
    calls = s.find(PolicyCall, session_id=ses.id)
    assert {c.checkpoint_id for c in calls} == {ck.id}
    assert SafetyLimits(**snap.safety_profile) == run.limits  # the snapshot pins the limits System 0 ran with


# ---------------------------------------------------------------- System 0 and the actions


def test_every_motor_write_went_through_system_0_inside_its_limits(run):
    lim = run.limits
    lo, hi = np.asarray(lim.lo), np.asarray(lim.hi)
    by_ep: dict[str, list[Frame]] = {}
    for f in run.frames:
        by_ep.setdefault(f.episode_id, []).append(f)
    for e in run.episodes:
        prev = np.asarray(e.initial_condition.arm_start[ARM])
        for f in by_ep[e.id]:
            a = np.asarray(f.applied)
            assert np.all(a >= lo) and np.all(a <= hi)
            assert np.all(np.abs(a - prev) <= np.asarray(lim.max_speed) * (1 / HZ) + 1e-9)
            prev = a


def test_commanded_and_applied_are_kept_apart(run):
    clamped = [f for f in run.frames if "clamped" in f.flags]
    assert clamped, "the script asks for twice the speed System 0 allows: model output is clamped"
    assert all(f.commanded != f.applied for f in clamped)
    assert all(f.commanded == f.applied for f in run.frames if "clamped" not in f.flags)
    assert all(f.trainable for f in run.frames)


def test_policy_calls_follow_the_execution_settings(run):
    es = run.checkpoint.execution
    for c in run.calls:
        frames = [f for f in run.frames if f.policy_call_id == c.id]
        assert 1 <= len(frames) <= es.steps_per_call
        assert [f.chunk_offset for f in frames] == list(range(len(frames)))
        assert c.horizon == es.horizon and c.dt == es.dt
        assert c.observations[0].log_time_ns == c.obs_capture_time_ns <= c.request_time_ns <= c.response_time_ns


# ---------------------------------------------------------------- ADR 0007: what the raw file alone rebuilds


def test_events_follow_adr_0007(run):
    types = [e.type for e in run.events]
    assert types[:2] == ["clock_sync", "policy_load"]
    assert types[2:] == ["episode_start", "episode_end", "episode_commit"] * 2
    for e in run.events:
        assert e.id == event_id(e.session_id, e.topic, e.sequence)
    load = run.events[1]
    spec = ActionSpec.model_validate_json(load.data["action_spec"])
    assert spec.sha256() == load.data["action_spec_sha256"] == run.checkpoint.execution.action_spec_sha256
    by_topic: dict[str, list[int]] = {}
    for e in run.events:
        by_topic.setdefault(e.topic, []).append(e.sequence)
    assert all(seqs == list(range(len(seqs))) for seqs in by_topic.values())


def test_each_commit_covers_its_episode(run):
    commits = [e for e in run.events if e.type == "episode_commit"]
    assert [c.topic for c in commits] == [TOPIC["commits"]] * 2
    for c, ep in zip(commits, run.episodes):
        assert c.data["episode_id"] == ep.id
        last = c.data["last_sequence"]
        mine = [f for f in run.frames if f.episode_id == ep.id]
        assert max(f.sequence for f in mine) <= last[TOPIC["control_step"]]
        assert (c.data["start_log_time_ns"], c.data["end_log_time_ns"]) == (ep.start_time_ns, ep.end_time_ns)


def test_index_rebuilt_from_the_same_facts_gives_the_same_ids(run):
    """A rebuild of events and streams from the raw file is a no-op, never a duplicate (ADR 0007, ADR 0009)."""
    s = run.store.reopen()
    before = {cls: len(s.all(cls)) for cls in (Event, Stream)}
    for e in run.events:
        again = Event(**e.model_dump(exclude={"id", "created_at"}), created_at=e.created_at)
        assert again.id == e.id
    for st in run.streams:
        again = Stream(**st.model_dump(exclude={"id", "created_at"}), created_at=st.created_at)
        assert again == st and again.id == stream_id(st.session_id, st.topic)
        s.put(again)
    assert {cls: len(s.all(cls)) for cls in (Event, Stream)} == before


# ---------------------------------------------------------------- contract gaps this loop found (ADR 0010)


def test_gap_a_scripted_checkpoint_states_no_norm_stats(run):
    """A policy that reads raw values has no norm stats to point at. The field is stated, never left out."""
    body = run.checkpoint.model_dump()
    assert body["execution"]["norm_stats_id"] is None
    del body["execution"]["norm_stats_id"]
    with pytest.raises(ValueError, match="norm_stats_id"):
        Checkpoint.model_validate(body)
    load = run.session.policy_loads[0].model_dump()
    del load["norm_stats_id"]
    with pytest.raises(ValueError, match="norm_stats_id"):
        PolicyLoad.model_validate(load)


def test_gap_b_a_stream_id_is_derived_from_session_and_topic(run):
    st = run.streams[0]
    with pytest.raises(ValueError, match="derived"):
        Stream(**st.model_dump(exclude={"id"}), id=new_id("strm"))


@pytest.mark.parametrize(
    "cls,field",
    [
        (Episode, "checkpoint_id"),
        (Episode, "session_id"),
        (Episode, "trial_plan_id"),
        (Episode, "task_id"),
        (Session, "snapshot_id"),
        (Session, "snapshot_digest"),
        (Trial, "checkpoint_id"),
        (Trial, "plan_id"),
        (Checkpoint, "execution"),
        (Checkpoint, "dataset_revision_id"),
        (PolicyCall, "checkpoint_id"),
        (Stream, "topic"),
        (Trial, "planner_config_id"),
        (Episode, "planner_config_id"),
    ],
)
def test_gap_c_lineage_is_never_repointed(run, cls, field):
    """A label changes after capture; what a result came from does not."""
    rec = next(r for r in final(run) if type(r) is cls)
    other = getattr(rec, field)
    if field.endswith("_id"):
        other = new_id(
            PREFIXES[
                {
                    "checkpoint_id": "checkpoint",
                    "session_id": "session",
                    "trial_plan_id": "trial_plan",
                    "task_id": "task",
                    "snapshot_id": "station_snapshot",
                    "plan_id": "trial_plan",
                    "dataset_revision_id": "dataset_revision",
                    "planner_config_id": "planner_config",
                }[field]
            ]
        )
    elif field == "snapshot_digest":
        other = "c" * 64
    with pytest.raises(TypeError, match="cannot change"):
        run.store.update(cls, rec.id, **{field: other})
    with pytest.raises(ValueError):
        setattr(rec, field, other)
    assert run.store.get(cls, rec.id) == rec


def test_gap_c_outcomes_and_labels_still_change(run):
    ep = run.episodes[1]
    relabeled = run.store.update(Episode, ep.id, labels=["too_far"], failure_label="did not arrive")
    assert relabeled.checkpoint_id == ep.checkpoint_id and relabeled.labels == ("too_far",)
    t = run.store.update(Trial, run.trials[0].id, interventions=0)
    assert t.checkpoint_id == run.trials[0].checkpoint_id


# ---------------------------------------------------------------- F11 review round 1: each probe is a test


def test_every_write_is_one_system_0_step_and_one_frame(tmp_path, monkeypatch):
    """The arm received exactly what System 0 returned as applied, once per frame, and nothing else."""
    steps: list[Any] = []
    resets: list[Any] = []
    command, scene_reset = System0.command, System0.scene_reset

    def command_spy(self, target):
        step = command(self, target)
        steps.append(step)
        return step

    def scene_reset_spy(self, initial_condition=None):
        resets.append(initial_condition)
        return scene_reset(self, initial_condition)

    monkeypatch.setattr(System0, "command", command_spy)
    monkeypatch.setattr(System0, "scene_reset", scene_reset_spy)
    r = run_skeleton(tmp_path)
    sent = r.robot.sent
    assert len(sent) == len(steps) == len(r.frames) == sum(e.num_frames for e in r.episodes)
    assert len(r.robot.resets) == len(resets) == len(r.trials) == len(r.episodes) == 2
    for write, step, frame in zip(sent, steps, r.frames):
        np.testing.assert_array_equal(write, step.applied)
        assert tuple(frame.applied) == tuple(step.applied.tolist())
        assert tuple(frame.commanded) == tuple(step.commanded.tolist())


@pytest.mark.parametrize("cls", [ExecutionSettings, PolicyLoad])
def test_norm_stats_is_required_but_may_be_none(run, cls):
    value = run.checkpoint.execution if cls is ExecutionSettings else run.session.policy_loads[0]
    body = value.model_dump()
    assert body["norm_stats_id"] is None and cls.model_validate(body).norm_stats_id is None
    body.pop("norm_stats_id")
    with pytest.raises(ValueError, match="norm_stats_id"):
        cls.model_validate(body)


def test_a_trained_checkpoint_states_its_norm_stats(run):
    body = run.checkpoint.model_dump(exclude={"id", "created_at"})
    with pytest.raises(ValueError, match="norm_stats_id"):
        Checkpoint(**{**body, "dataset_revision_id": new_id("ds")})
    stats = new_id("ns")
    trained = Checkpoint(
        **{**body, "dataset_revision_id": new_id("ds"), "execution": {**body["execution"], "norm_stats_id": stats}}
    )
    assert trained.execution.norm_stats_id == stats


def test_stream_ids_are_repeatable_and_kept_apart(run):
    sessions = [new_id("ses") for _ in range(40)]
    topics = [f"/arm/{i}/joint_states" for i in range(50)]
    assert len({stream_id(s, t) for s in sessions for t in topics}) == 2000
    assert stream_id(sessions[0], "/ab/c") != stream_id(sessions[0], "/a/bc")
    template = run.streams[0].model_dump(exclude={"id", "session_id", "topic"})
    for s in sessions[:5]:
        for t in topics[:5]:
            assert stream_id(s, t) == Stream(**template, session_id=s, topic=t).id
    with pytest.raises(ValueError, match="NUL"):
        stream_id(sessions[0], "/a\x00b")


def test_corrections_keep_lineage(run):
    ep, tr = run.episodes[0], run.trials[0]
    corrected = run.store.update(Episode, ep.id, outcome="failure", labels=["corrected"], failure_label="reviewed")
    assert corrected.checkpoint_id == ep.checkpoint_id and corrected.outcome == "failure"
    corrected_trial = run.store.update(Trial, tr.id, success=False)
    assert corrected_trial.success is False and corrected_trial.checkpoint_id == tr.checkpoint_id
    assert run.store.update(Stream, run.streams[0].id, message_count=100).message_count == 100


def test_put_cannot_repoint_lineage(run):
    ep = run.episodes[0]
    forged = Episode.model_validate({**ep.model_dump(), "checkpoint_id": new_id("ck")})
    with pytest.raises(ValueError, match="frozen"):
        run.store.put(forged)
    assert run.store.reopen().get(Episode, ep.id).checkpoint_id == ep.checkpoint_id


# ---------------------------------------------------------------- the scripted policy never goes back


def _drive(policy, start, rows_per_call, follow=1.0, calls=40, timed=False, clamp=None):
    """Run partial chunks: ``rows_per_call`` rows per call. The arm covers ``follow`` of each commanded step, or
    moves at most ``clamp`` per joint per row (as System 0's speed limit does). ``timed`` passes capture times.

    Returns, per call, the pose the policy saw, the rows that ran and the progress after the call, plus every pose
    the arm passed and the final pose.
    """
    from rplat.slots import PolicyInput

    q, runs, poses, t_ns = np.asarray(start, dtype=float), [], [], 1_000_000_000
    policy.reset()
    for i in range(calls):
        seen = q.copy()
        chunk = policy.infer(PolicyInput({policy.state_key: seen}, time_ns=t_ns if timed else 0))
        ran = [np.asarray(chunk.row(k)) for k in range(rows_per_call[i % len(rows_per_call)])]
        for target in ran:
            q = q + (np.clip(target - q, -clamp, clamp) if clamp else (target - q) * follow)
            poses.append(q.copy())
            t_ns += round(policy.dt * 1e9)
        runs.append((seen, np.asarray(ran), policy.progress))
    return runs, poses, q


def test_scripted_policy_keeps_its_progress_after_a_partial_chunk():
    from rplat.adapters.policy.scripted import ScriptedPolicy
    from rplat.slots import PolicyInput

    p = ScriptedPolicy(joints=("joint",), waypoints=((0.1,), (0.5,)), speed=1, dt=0.1, horizon=5)
    first = p.infer(PolicyInput({p.state_key: np.array([0.0])}))
    q = first.row(1)  # two rows ran: the first waypoint is behind the arm
    again = p.infer(PolicyInput({p.state_key: np.array(q)}))
    assert again.row(0)[0] >= q[0], "a partial chunk must not send the arm back to a waypoint it passed"


@pytest.mark.parametrize("rows", [(1,), (2,), (3, 1), (5,)])
@pytest.mark.parametrize("follow", [1.0, 0.5])  # 0.5: the arm lags, as when System 0 clamps
def test_scripted_policy_is_monotone_along_an_l_shaped_path(rows, follow):
    from rplat.adapters.policy.scripted import ScriptedPolicy

    p = ScriptedPolicy(joints=("x", "y"), waypoints=((0.5, 0.0), (0.5, 0.5)), speed=1, dt=0.1, horizon=5)
    runs, _, q = _drive(p, (0.0, 0.0), rows, follow)
    for seen, ran, _ in runs:  # the path only grows in x then y, so going back means either one shrinking
        steps = np.diff(np.vstack([seen, ran]), axis=0)
        assert np.all(steps >= -1e-12), f"from {seen} it commanded {ran.tolist()}"
    np.testing.assert_allclose(q, (0.5, 0.5), atol=0.02)  # and it still gets there


# ---------------------------------------------------------------- contract additions before the freeze (ADR 0011)


def test_a_planner_config_is_compared_like_a_checkpoint(run):
    """C06: switching planner is config plus a comparison. A trial runs a checkpoint or a planner config."""
    from rplat.schema import Comparison, PlannerConfig

    w = {"workspace_id": run.ws.id}
    s = run.store
    ck, old = run.checkpoint, run.plan
    station = run.trials[0].station_id
    plc = PlannerConfig(**w, task_id=old.task_id, adapter="rule", config={"max_steps": 3}, skill_checkpoint_ids=[ck.id])
    s.put(plc)
    ics = [t.initial_condition for t in old.trials]
    plan = TrialPlan(
        **w,
        task_id=old.task_id,
        task_version=old.task_version,
        checkpoint_ids=[ck.id],
        planner_config_ids=[plc.id],
        trials=[
            *(
                {"index": 2 * i, "checkpoint_id": ck.id, "station_id": station, "pair": i, "initial_condition": ic}
                for i, ic in enumerate(ics)
            ),
            *(
                {
                    "index": 2 * i + 1,
                    "planner_config_id": plc.id,
                    "station_id": station,
                    "pair": i,
                    "initial_condition": ic,
                }
                for i, ic in enumerate(ics)
            ),
        ],
    )
    s.put(plan)
    trials = [
        Trial(
            **w,
            plan_id=plan.id,
            index=t.index,
            checkpoint_id=t.checkpoint_id,
            planner_config_id=t.planner_config_id,
            station_id=station,
            initial_condition=t.initial_condition,
        )
        for t in plan.trials
    ]
    for t in trials:
        s.put(t)
    cmp = Comparison(
        **w,
        plan_id=plan.id,
        baseline_id=ck.id,
        candidate_id=plc.id,
        n_baseline=2,
        n_candidate=2,
        p_baseline=0.5,
        p_candidate=0.5,
        ci_diff=(-0.9, 0.9),
        p_value=1.0,
        decision="continue",
        exploratory=True,
    )
    s.put(cmp)
    back = s.reopen()
    assert back.get(Comparison, cmp.id) == cmp and back.get(PlannerConfig, plc.id) == plc
    assert {t.contender for t in back.find(Trial, plan_id=plan.id)} == {ck.id, plc.id}
    assert [t.contender for t in plan.trials].count(plc.id) == 2
    # the skeleton's own plan still names checkpoints only, and reads back unchanged
    assert back.get(TrialPlan, old.id) == old and old.planner_config_ids == ()


def test_a_trial_runs_exactly_one_contender(run):
    from rplat.schema import TrialSpec

    t = run.trials[0].model_dump(exclude={"id", "created_at"})
    for bad in ({"planner_config_id": new_id("plc")}, {"checkpoint_id": None}):
        with pytest.raises(ValueError, match="exactly one"):
            Trial(**{**t, **bad})
    spec = run.plan.trials[0].model_dump()
    with pytest.raises(ValueError, match="exactly one"):
        TrialSpec(**{**spec, "checkpoint_id": None})
    body = run.plan.model_dump(exclude={"id", "created_at"})
    with pytest.raises(ValueError, match="not in the plan"):
        TrialPlan(**{**body, "trials": [{**spec, "checkpoint_id": None, "planner_config_id": new_id("plc")}]})
    with pytest.raises(ValueError, match="at least one"):
        TrialPlan(**{**body, "checkpoint_ids": []})


def test_a_policy_may_return_predicted_futures_stored_with_its_call(run):
    """B01: predicted states and frames ride on the chunk; the policy call names the raw topics holding them."""
    from rplat.schema import ActionChunk, PredictedFrame, PredictedStates
    from rplat.slots import Policy

    assert {"language", "predicted_futures", "history"} <= Policy.KNOWN_CAPABILITIES
    names = ("follower/elbow_flex",)
    chunk = ActionChunk(
        names=names,
        horizon=2,
        dt=DT,
        data=(0.0, 0.1),
        predicted_states=PredictedStates(names=names, horizon=2, dt=DT, data=(0.0, 0.1)),
        predicted_frames=[PredictedFrame(role="cam_top", offset=1, format="png", data=b"\x89PNG")],
    )
    assert ActionChunk.model_validate_json(chunk.model_dump_json()) == chunk
    assert ActionChunk(names=names, horizon=1, dt=DT, data=(0.0,), predicted_frames=[]).predicted_states is None
    with pytest.raises(ValueError, match="horizon x names"):
        PredictedStates(names=names, horizon=2, dt=DT, data=(0.0,))
    call = run.calls[0]
    assert call.predicted_topics == ()  # the scripted policy predicts nothing
    stored = call.model_copy(
        update={"predicted_topics": ("/policy/predicted_states", "/policy/predicted/cam_top/image")}
    )
    run.store.put(stored)
    assert run.store.reopen().get(PolicyCall, call.id).predicted_topics == stored.predicted_topics


def test_an_observation_part_states_its_history():
    from rplat.schema import ObservationPart
    from rplat.slots import PolicyInput, check_input

    one = ObservationPart(key="follower/joint_states", kind="joint_state", role="follower", shape=(6,))
    assert one.history == 1
    two = ObservationPart(key="follower/joint_states", kind="joint_state", role="follower", shape=(6,), history=2)
    check_input([two], PolicyInput({two.key: np.zeros((2, 6))}))
    with pytest.raises(ValueError, match="shape"):
        check_input([two], PolicyInput({two.key: np.zeros(6)}))
    with pytest.raises(ValueError):
        ObservationPart(key="x", kind="joint_state", history=0)


DOUBLED_BACK = ((0.1,), (0.0,), (0.5,))


def test_scripted_policy_does_not_repeat_a_finished_return_leg():
    """Codex round 2: three rows ran (0.1, 0, 0.1), so both turns are done; 0.5 is ahead."""
    from rplat.adapters.policy.scripted import ScriptedPolicy
    from rplat.slots import PolicyInput

    p = ScriptedPolicy(joints=("joint",), waypoints=DOUBLED_BACK, speed=1, dt=0.1, horizon=5)
    first = p.infer(PolicyInput({p.state_key: np.array([0.0])}))
    q = first.row(2)
    again = p.infer(PolicyInput({p.state_key: np.array(q)}))
    assert again.row(0)[0] > q[0]


def test_scripted_policy_with_two_rows_a_call_does_not_loop_on_the_return():
    from rplat.adapters.policy.scripted import ScriptedPolicy
    from rplat.slots import PolicyInput

    p = ScriptedPolicy(joints=("joint",), waypoints=DOUBLED_BACK, speed=1, dt=0.1, horizon=5)
    q = np.array([0.0])
    for _ in range(10):
        q = np.array(p.infer(PolicyInput({p.state_key: q})).row(1))
    assert q[0] == 0.5


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("rows", [(1,), (2,), (3,)])
def test_scripted_policy_finishes_a_path_that_doubles_back(rows, timed):
    from rplat.adapters.policy.scripted import ScriptedPolicy

    p = ScriptedPolicy(joints=("joint",), waypoints=DOUBLED_BACK, speed=1, dt=0.1, horizon=5)
    runs, poses, q = _drive(p, (0.0,), rows, calls=20, timed=timed)
    progress = [r[2] for r in runs]
    assert progress == sorted(progress)  # never decreases
    assert q[0] == 0.5
    if timed:  # capture times say how many rows ran, so every turn is made, none cut short
        for w in DOUBLED_BACK:
            assert min(abs(x[0] - w[0]) for x in poses) <= p.tol


L_PATHS = [
    (((0.5, 0.0), (0.5, 0.5)), 1, 5),
    (((0.5, 0.0), (0.5, 0.5)), 2, 10),
    (((0.1, 0.0), (0.1, 0.1), (0.6, 0.1), (0.6, 0.6)), 1, 10),
]


@pytest.mark.parametrize("wps,speed,horizon", L_PATHS)
@pytest.mark.parametrize("follow", [1.0, 0.5, 0.3, 0.1, 0.05])
@pytest.mark.parametrize("rows", [(1,), (2,), (5,), (3, 1)])
def test_scripted_policy_with_a_lagging_arm_keeps_progress_and_arrives(wps, speed, horizon, follow, rows):
    """Opus round 2 (lag): progress never decreases and the arm reaches the last waypoint."""
    from rplat.adapters.policy.scripted import ScriptedPolicy

    p = ScriptedPolicy(joints=("x", "y"), waypoints=wps, speed=speed, dt=0.1, horizon=horizon)
    runs, _, q = _drive(p, (0.0, 0.0), rows, follow, calls=400)
    progress = [r[2] for r in runs]
    assert progress == sorted(progress)
    assert np.max(np.abs(q - np.asarray(wps[-1]))) <= 0.02
    if follow == 1.0:  # an arm on the path is never sent back along it
        for seen, ran, _ in runs:
            assert np.all(np.diff(np.vstack([seen, ran]), axis=0) >= -1e-12)


@pytest.mark.parametrize("ratio", [1, 2, 4, 10, 30])
@pytest.mark.parametrize("rows", [(1,), (2,), (5,), (3, 1), (10,)])
def test_scripted_policy_under_a_speed_clamp_keeps_progress_and_arrives(ratio, rows):
    """Opus round 2 (clamp): the policy asks ``ratio`` times what System 0 lets through, per joint."""
    from rplat.adapters.policy.scripted import ScriptedPolicy

    p = ScriptedPolicy(joints=("x", "y"), waypoints=((0.5, 0.0), (0.5, 0.5)), speed=ratio, dt=0.1, horizon=10)
    runs, poses, q = _drive(p, (0.0, 0.0), rows, clamp=0.1, calls=400)
    progress = [r[2] for r in runs]
    assert progress == sorted(progress)
    np.testing.assert_allclose(q, (0.5, 0.5), atol=1e-9)
    steps = np.diff(np.vstack([(0.0, 0.0), *poses]), axis=0)
    assert np.all(steps[:, 0] >= -1e-12)  # the first leg's joint never goes back
    # a per-joint clamp can bend the arm off the path before the corner; pulling it back costs at most one step
    assert -steps[:, 1].clip(max=0).sum() <= 0.1 + 1e-9


def test_episode_start_carries_what_the_episode_ran(run):
    """A01 rebuilds Episode.checkpoint_id and planner_config_id from the episode_start event (ADR 0007)."""
    starts = {e.episode_id: e.data for e in run.events if e.type == "episode_start"}
    for ep in run.episodes:
        assert (starts[ep.id]["checkpoint_id"], starts[ep.id]["planner_config_id"]) == (
            ep.checkpoint_id,
            ep.planner_config_id,
        )


@pytest.mark.parametrize("contenders", [{"planner_config_id": "plc"}, {"checkpoint_id": None}])
def test_a_trial_episode_runs_exactly_one_contender(run, contenders):
    body = run.episodes[0].model_dump(exclude={"id", "created_at"})
    body.update({k: new_id(v) if v else None for k, v in contenders.items()})
    with pytest.raises(ValueError, match="exactly one"):
        Episode(**body)
    free = {**body, "trial_plan_id": None, "trial_index": None, "checkpoint_id": None, "planner_config_id": None}
    assert Episode(**free).checkpoint_id is None  # outside a trial plan an episode may name neither
    with pytest.raises(ValueError, match="not both"):
        Episode(**{**free, "checkpoint_id": new_id("ck"), "planner_config_id": new_id("plc")})
