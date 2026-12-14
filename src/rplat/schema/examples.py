"""One filled-in example of every record, in one workspace. For tests, docs and fakes."""
from __future__ import annotations

from decimal import Decimal

from rplat.schema import (
    ActionPart,
    ActionSpec,
    CheckException,
    Checkpoint,
    Comparison,
    CostEntry,
    DatasetRevision,
    Derivation,
    DeviceBinding,
    Episode,
    Event,
    ExecutionSettings,
    Experiment,
    FeatureStatus,
    Frame,
    HeldOutSet,
    InitialCondition,
    Judge,
    Member,
    NormStats,
    ObservationPart,
    PlannerConfig,
    PolicyCall,
    Promotion,
    Recipe,
    Record,
    Role,
    Rollout,
    Round,
    Session,
    Site,
    StartToken,
    Station,
    StationSnapshot,
    Stream,
    Takeover,
    Task,
    Template,
    TrainingJob,
    Trial,
    TrialPlan,
    Twin,
    Workspace,
    new_id,
)

SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
T0 = 1_765_000_000_000_000_000  # ns


def example_action_spec(arm: str = "follower_left") -> ActionSpec:
    return ActionSpec(parts=[
        ActionPart(arm=arm, space="joint_position", reference="absolute", units="rad", components=SO101_JOINTS[:5]),
        ActionPart(arm=arm, space="gripper", reference="absolute", units="normalized", components=["gripper"]),
    ])


def example_execution_settings() -> ExecutionSettings:
    spec = example_action_spec()
    return ExecutionSettings(
        action_spec=spec, action_spec_sha256=spec.sha256(),
        observation_spec=[ObservationPart(key="cam_top", kind="image", role="cam_top", shape=[480, 640, 3]),
                          ObservationPart(key="follower_left/joint_states", kind="joint_state", role="follower_left",
                                          shape=[6])],
        horizon=50, steps_per_call=25, dt=1 / 30, norm_stats_id=new_id("ns"),
        key_map={"cam_top": "observation.images.top", "follower_left/joint_states": "observation.state"},
    )


def example_frame(workspace_id: str | None = None, session_id: str | None = None) -> Frame:
    return Frame(
        workspace_id=workspace_id or new_id("ws"), session_id=session_id or new_id("ses"), episode_id=new_id("ep"),
        arm="follower_left", step=12, sequence=12, log_time_ns=T0 + 400_000_000, publish_time_ns=T0 + 400_000_000,
        write_time_ns=T0 + 401_200_000, applied_time_ns=T0 + 400_300_000,
        commanded=[0.0, 0.5, -0.3, 0.2, 0.0, 0.8], applied=[0.0, 0.45, -0.3, 0.2, 0.0, 0.8],
        control_source="policy", takeover_phase="autonomous", policy_call_id=new_id("pc"), chunk_offset=2,
        flags=["clamped"],
    )


def one_of_each() -> list[Record]:
    """One record of every type in ``ALL_RECORDS``, linked to each other in one workspace."""
    ws = Workspace(workspace_id=new_id("ws"), name="bench")
    w = {"workspace_id": ws.id}
    admin = Member(**w, kind="person", display_name="admin")
    agent = Member(**w, kind="agent", display_name="experimenter", login_subject="key_1")
    site = Site(**w, name="arm lab")
    arm = DeviceBinding(role="follower_left", kind="arm", adapter="so101", serial="SN123", joint_names=SO101_JOINTS,
                        command_space="joint_position")
    cam = DeviceBinding(role="cam_top", kind="camera", adapter="opencv_cam", serial="CAM9",
                        reference_image="refs/cam_top.jpg")
    tpl = Template(**w, name="so101 cell", devices=[arm, cam])
    station = Station(**w, name="bench 1", site_id=site.id, template_id=tpl.id)
    snap = StationSnapshot(**w, station_id=station.id, version=1, devices=[arm, cam])
    role = Role(**w, member_id=admin.id, name="operator", station_ids=[station.id], granted_by=admin.id)
    twin = Twin(**w, station_id=station.id, snapshot_id=snap.id, fidelity_level="L1")
    judge = Judge(**w, name="ball in tray", kind="rule", adapter="rule")
    task = Task(**w, key="ball_into_tray", name="ball into tray", instruction="put the ball in the tray",
                success_criteria="ball rests in the tray", judge_id=judge.id)
    es = example_execution_settings()
    ck = Checkpoint(**w, task_id=task.id, policy_adapter="act", execution=es)
    ck2 = Checkpoint(**w, task_id=task.id, policy_adapter="act", execution=es, parent_id=ck.id)
    session = Session(
        **w, station_id=station.id, snapshot_id=snap.id, snapshot_digest=snap.digest, mode="trial",
        operator_id=admin.id, format_version="1", rplat_version="0.1.0", planner_adapter="none",
        policy_loads=[{"checkpoint_id": ck.id, "norm_stats_id": es.norm_stats_id, "action_spec": es.action_spec,
                       "action_spec_sha256": es.action_spec_sha256, "inference_config": {"steps_per_call": 25},
                       "log_time_ns": T0}],
        started_at_ns=T0, raw_log_key="raw/ses.mcap", raw_sha256="a" * 64, sealed=True,
    )
    ic = InitialCondition(objects={"ball": [0.2, 0.1, 0.02]}, seed=7)
    plc = PlannerConfig(**w, task_id=task.id, adapter="rule", config={"max_steps": 4},
                        skill_checkpoint_ids=[ck.id])
    plan = TrialPlan(**w, task_id=task.id, task_version=task.version, checkpoint_ids=[ck.id, ck2.id],
                     planner_config_ids=[plc.id],
                     trials=[{"index": 0, "checkpoint_id": ck.id, "station_id": station.id, "pair": 0,
                              "initial_condition": ic},
                             {"index": 1, "checkpoint_id": ck2.id, "station_id": station.id, "pair": 0,
                              "initial_condition": ic},
                             {"index": 2, "planner_config_id": plc.id, "station_id": station.id, "pair": 0,
                              "initial_condition": ic}])
    ep = Episode(**w, session_id=session.id, station_id=station.id, index=0, task_id=task.id,
                 task_version=task.version, trial_plan_id=plan.id, trial_index=0, checkpoint_id=ck.id,
                 initial_condition=ic, start_time_ns=T0, end_time_ns=T0 + 9_000_000_000, end_reason="finished",
                 arms=["follower_left"], num_frames=270, outcome="success", judge_id=judge.id,
                 validity_flags=["late_sample_dropped"], allowed_exports=["lerobot"])
    stream = Stream(**w, session_id=session.id, topic="/arm/follower_left/joint_states",
                    schema_name="sensor_msgs/msg/JointState", kind="joint_states", role="follower_left",
                    names=SO101_JOINTS, nominal_hz=30.0, message_count=270)
    event = Event(**w, type="episode_start", session_id=session.id, topic="/session/events", sequence=0,
                  episode_id=ep.id, station_id=station.id, log_time_ns=T0, data={"task_id": task.id})
    tko = Takeover(**w, session_id=session.id, episode_id=ep.id, arm="follower_left", member_id=admin.id,
                   start_time_ns=T0 + 1_000, end_time_ns=T0 + 2_000_000_000)
    pc = PolicyCall(**w, session_id=session.id, episode_id=ep.id, checkpoint_id=ck.id,
                    action_spec_sha256=es.action_spec_sha256, horizon=50, dt=1 / 30, request_time_ns=T0 + 10,
                    response_time_ns=T0 + 40_000_000, obs_capture_time_ns=T0,
                    observations=[{"topic": "/arm/follower_left/joint_states", "log_time_ns": T0, "sequence": 0}])
    ho = HeldOutSet(**w, name="eval placements", task_id=task.id, initial_conditions=[ic], locked_by=admin.id)
    ds = DatasetRevision(**w, name="r1", task_id=task.id, task_version=1, episode_ids=[ep.id],
                         splits=[{"name": "train", "role": "train", "episode_ids": [ep.id]}], held_out_set_id=ho.id)
    ds2 = DatasetRevision(**w, name="r1 trimmed", task_id=task.id, episode_ids=[ep.id], parent_id=ds.id)
    drv = Derivation(**w, operation="trim_idle", params={"idle_s": 1.0}, source_ids=[ds.id], output_id=ds2.id)
    ns = NormStats(**w, dataset_revision_id=ds.id, episode_ids=[ep.id], names=SO101_JOINTS, digest="b" * 64)
    recipe = Recipe(**w, key="act_baseline", name="act baseline", rung="act", trainer="lerobot",
                    config={"steps": 20_000})
    job = TrainingJob(**w, task_id=task.id, trainer="lerobot", compute="local", recipe_id=recipe.id,
                      dataset_revision_id=ds.id, requested_by=agent.id)
    trial = Trial(**w, plan_id=plan.id, index=0, checkpoint_id=ck.id, station_id=station.id, episode_id=ep.id,
                  initial_condition=ic, in_coverage=True, success=True, judge_id=judge.id)
    cmp = Comparison(**w, plan_id=plan.id, baseline_id=ck.id, candidate_id=ck2.id, n_baseline=20, n_candidate=20,
                     p_baseline=0.5, p_candidate=0.7, ci_diff=(-0.05, 0.45), p_value=0.2, decision="continue",
                     exploratory=True)
    rnd = Round(**w, task_id=task.id, station_id=station.id, index=0, rung="act", comparison_id=cmp.id)
    pro = Promotion(**w, station_id=station.id, checkpoint_id=ck2.id, previous_checkpoint_id=ck.id,
                    comparison_id=cmp.id, approved_by=admin.id)
    ro = Rollout(**w, checkpoint_id=ck2.id, station_ids=[station.id], stages=[[station.id]])
    exp = Experiment(**w, task_id=task.id, proposed_by=agent.id, hypothesis="more data helps",
                     budget_usd=Decimal("5.00"))
    tok = StartToken(**w, station_id=station.id, member_id=admin.id, session_id=session.id, method="station_button",
                     issued_at_ns=T0, expires_at_ns=T0 + 60_000_000_000)
    exc = CheckException(**w, check="camera_reference", skipped_by=admin.id, reason="reference being retaken",
                         session_id=session.id)
    cost = CostEntry(**w, kind="estimate", amount=Decimal("0.42"), provider="runpod", resource="pod/abc",
                     basis="measured throughput", training_job_id=job.id, recorded_by=agent.id)
    fs = FeatureStatus(**w, feature="F06 schema v1", sim_proven={"evidence": "CI on PR", "by": admin.id})
    return [ws, admin, role, site, station, snap, tpl, twin, task, session, ep, stream, event, tko, pc, ds, drv, ho,
            ns, ck, plc, recipe, job, rnd, pro, ro, exp, judge, plan, trial, cmp, tok, exc, cost, fs]
