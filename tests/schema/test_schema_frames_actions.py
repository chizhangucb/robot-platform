"""Frames (one arm, one control step, ADR 0007) and action specs (ADR 0008)."""

import hashlib

import pytest
from pydantic import ValidationError

from rplat.schema import (
    CONTROL_SOURCES,
    NON_TRAINING_PHASES,
    TAKEOVER_PHASES,
    ActionChunk,
    ActionPart,
    ActionSpec,
    Frame,
    PolicyCall,
    Session,
    new_id,
)

WS = new_id("ws")
SES = new_id("ses")


def frame(**kw):
    base = dict(
        workspace_id=WS,
        session_id=SES,
        arm="follower_left",
        step=0,
        log_time_ns=1,
        publish_time_ns=1,
        commanded=[0.0, 0.1],
        control_source="human",
        takeover_phase="autonomous",
    )
    return Frame(**(base | kw))


def test_vocabularies_match_adr_0007():
    assert CONTROL_SOURCES == {"policy", "human", "scripted_skill", "planner", "safety_override"}
    assert TAKEOVER_PHASES == {
        "autonomous",
        "takeover_start",
        "correcting",
        "handback",
        "pause",
        "sync",
        "blend",
        "rewind",
    }
    assert NON_TRAINING_PHASES == {"pause", "sync", "blend", "rewind"}


def test_frame_carries_three_times_both_actions_source_phase_and_chunk_provenance():
    pc = new_id("pc")
    f = frame(
        log_time_ns=100,
        publish_time_ns=100,
        write_time_ns=150,
        applied_time_ns=120,
        commanded=[0.5, 0.2],
        applied=[0.4, 0.2],
        control_source="policy",
        takeover_phase="autonomous",
        policy_call_id=pc,
        chunk_offset=3,
        flags=["clamped"],
    )
    assert (f.log_time_ns, f.publish_time_ns, f.write_time_ns) == (100, 100, 150)
    assert f.commanded != f.applied
    assert (f.policy_call_id, f.chunk_offset) == (pc, 3)
    assert f.trainable


def test_non_training_phases_are_not_trainable():
    for phase in NON_TRAINING_PHASES:
        assert not frame(takeover_phase=phase).trainable


def test_unknown_control_source_or_phase_is_refused():
    with pytest.raises(ValidationError, match="control source"):
        frame(control_source="auto")
    with pytest.raises(ValidationError, match="takeover phase"):
        frame(takeover_phase="intervention")
    with pytest.raises(ValidationError, match="frame flag"):
        frame(flags=["latee"])


def test_applied_must_match_commanded_length():
    with pytest.raises(ValidationError, match="applied"):
        frame(commanded=[0.0, 0.1], applied=[0.0], applied_time_ns=2)


def test_applied_action_and_its_time_come_together():
    with pytest.raises(ValidationError, match="applied_time_ns"):
        frame(applied=[0.0, 0.1])
    with pytest.raises(ValidationError, match="applied_time_ns"):
        frame(applied_time_ns=5)


def test_policy_steps_name_their_policy_call_and_offset():
    with pytest.raises(ValidationError, match="policy_call_id"):
        frame(control_source="policy")
    with pytest.raises(ValidationError, match="chunk_offset"):
        frame(control_source="policy", policy_call_id=new_id("pc"))
    with pytest.raises(ValidationError, match="chunk_offset"):
        frame(chunk_offset=2)


def test_stop_latch_frames_are_safety_override():
    with pytest.raises(ValidationError, match="stop_latch"):
        frame(flags=["stop_latch"], control_source="human")
    frame(flags=["stop_latch"], control_source="safety_override")


def test_negative_times_are_refused():
    with pytest.raises(ValidationError):
        frame(log_time_ns=-1)


# ---- action spec ----


def so101_spec():
    return ActionSpec(
        parts=[
            ActionPart(
                arm="follower_left",
                space="joint_position",
                reference="absolute",
                units="rad",
                components=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
            ),
            ActionPart(
                arm="follower_left", space="gripper", reference="absolute", units="normalized", components=["gripper"]
            ),
        ]
    )


def test_component_names_are_role_slash_name_in_order():
    s = so101_spec()
    assert s.names[0] == "follower_left/shoulder_pan" and s.names[-1] == "follower_left/gripper"
    assert s.dim == 6
    assert s.arms == ["follower_left"]


def test_canonical_json_and_sha256():
    s = so101_spec()
    text = s.canonical_json()
    assert " " not in text and text.startswith("{")
    assert s.sha256() == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert ActionSpec.model_validate_json(text) == s
    assert ActionSpec.model_validate_json(text).sha256() == s.sha256()


def test_ee_pose_needs_rotation_form_frame_and_the_right_width():
    with pytest.raises(ValidationError, match="rotation_form"):
        ActionPart(arm="a", space="ee_pose", reference="absolute", units="m", components=list("xyzwijk"))
    with pytest.raises(ValidationError, match="frame"):
        ActionPart(
            arm="a",
            space="ee_pose",
            reference="absolute",
            units="m",
            rotation_form="quat_wxyz",
            components=list("xyzwijk"),
        )
    with pytest.raises(ValidationError, match="7"):
        ActionPart(
            arm="a",
            space="ee_pose",
            reference="delta",
            units="m",
            rotation_form="quat_wxyz",
            frame="a/base",
            components=list("xyzwij"),
        )
    p = ActionPart(
        arm="a",
        space="ee_pose",
        reference="delta",
        units="m",
        rotation_form="rot6d",
        frame="a/base",
        components=["x", "y", "z", "r0", "r1", "r2", "r3", "r4", "r5"],
    )
    assert len(p.components) == 9


def test_rotation_form_only_on_ee_pose():
    with pytest.raises(ValidationError, match="rotation_form"):
        ActionPart(
            arm="a", space="joint_position", reference="absolute", units="rad", rotation_form="rot6d", components=["j"]
        )


def test_unknown_space_or_reference_is_refused():
    with pytest.raises(ValidationError, match="action space"):
        ActionPart(arm="a", space="torque", reference="absolute", units="Nm", components=["j"])
    with pytest.raises(ValidationError, match="reference"):
        ActionPart(arm="a", space="joint_position", reference="relative", units="rad", components=["j"])


def test_duplicate_component_names_are_refused():
    with pytest.raises(ValidationError, match="duplicate"):
        ActionSpec(
            parts=[
                ActionPart(arm="a", space="joint_position", reference="absolute", units="rad", components=["j"]),
                ActionPart(arm="a", space="joint_velocity", reference="absolute", units="rad/s", components=["j"]),
            ]
        )


def test_action_chunk_shape_is_checked():
    s = so101_spec()
    c = ActionChunk(names=s.names, horizon=2, dt=1 / 30, data=[0.0] * 12)
    assert c.row(1) == (0.0,) * 6
    with pytest.raises(ValidationError, match="horizon"):
        ActionChunk(names=s.names, horizon=2, dt=1 / 30, data=[0.0] * 11)
    with pytest.raises(ValidationError):
        ActionChunk(names=s.names, horizon=1, dt=0, data=[0.0] * 6)


def test_policy_call_records_spec_hash_timing_and_observations():
    s = so101_spec()
    pc = PolicyCall(
        workspace_id=WS,
        session_id=SES,
        checkpoint_id=new_id("ck"),
        action_spec_sha256=s.sha256(),
        horizon=50,
        dt=0.02,
        request_time_ns=10,
        response_time_ns=40,
        obs_capture_time_ns=5,
        observations=[{"topic": "/arm/follower_left/joint_states", "log_time_ns": 5, "sequence": 9}],
    )
    assert pc.observations[0].sequence == 9
    with pytest.raises(ValidationError, match="response"):
        PolicyCall(
            workspace_id=WS,
            session_id=SES,
            checkpoint_id=new_id("ck"),
            action_spec_sha256=s.sha256(),
            horizon=1,
            dt=0.02,
            request_time_ns=40,
            response_time_ns=10,
            obs_capture_time_ns=5,
        )


def test_session_lists_policy_loads_with_norm_stats_and_inference_config():
    s = so101_spec()
    ses = Session(
        workspace_id=WS,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="d" * 64,
        mode="trial",
        operator_id=new_id("mem"),
        format_version="1",
        rplat_version="0.1.0",
        planner_adapter="none",
        planner_version="",
        tool_server_version="",
        policy_loads=[
            {
                "checkpoint_id": new_id("ck"),
                "norm_stats_id": new_id("ns"),
                "inference_config": {"steps_per_call": 10},
                "action_spec": s,
                "action_spec_sha256": s.sha256(),
                "log_time_ns": 1,
            }
        ],
    )
    assert ses.policy_loads[0].norm_stats_id.startswith("ns_")
    with pytest.raises(ValidationError, match="sha256"):
        Session.model_validate(
            ses.model_dump() | {"policy_loads": [ses.policy_loads[0].model_dump() | {"action_spec_sha256": "0" * 64}]}
        )
    with pytest.raises(ValidationError, match="session mode"):
        Session.model_validate(ses.model_dump() | {"mode": "play"})


# ---- review round 1 ----


def test_frame_times_are_ordered():
    with pytest.raises(ValidationError, match="publish_time_ns"):
        frame(log_time_ns=10, publish_time_ns=9)
    with pytest.raises(ValidationError, match="write_time_ns"):
        frame(log_time_ns=10, publish_time_ns=12, write_time_ns=11)
    with pytest.raises(ValidationError, match="applied_time_ns"):
        frame(log_time_ns=10, publish_time_ns=10, applied=[0.0, 0.1], applied_time_ns=9)
    frame(log_time_ns=10, publish_time_ns=10, write_time_ns=10, applied=[0.0, 0.1], applied_time_ns=10)


def test_roles_cannot_contain_a_slash():
    with pytest.raises(ValidationError):
        frame(arm="a/b")
    with pytest.raises(ValidationError):
        ActionPart(arm="a/b", space="joint_position", reference="absolute", units="rad", components=["j"])


def test_action_chunk_refuses_duplicate_names():
    with pytest.raises(ValidationError, match="duplicate"):
        ActionChunk(names=["a/x", "a/x"], horizon=1, dt=0.01, data=[0.0, 0.0])


PINNED_JSON = (
    '{"parts":[{"arm":"follower_left","components":["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex",'
    '"wrist_roll"],"reference":"absolute","space":"joint_position","units":"rad"},{"arm":"follower_left",'
    '"components":["gripper"],"reference":"absolute","space":"gripper","units":"normalized"}]}'
)
PINNED_SHA256 = "14e62f4257ba586895e0ba162ef7168bc037490beeba229d9adc2fd6c86e0df2"


def test_action_spec_hash_is_pinned():
    """Changing this hash breaks every session file and checkpoint written before. Do not update it lightly."""
    s = so101_spec()
    assert s.canonical_json() == PINNED_JSON
    assert hashlib.sha256(PINNED_JSON.encode("utf-8")).hexdigest() == PINNED_SHA256
    assert s.sha256() == PINNED_SHA256


def test_canonical_json_leaves_out_unset_and_null_fields():
    text = so101_spec().canonical_json()
    assert "rotation_form" not in text and "frame" not in text and "null" not in text
    explicit = ActionSpec(parts=[p.model_dump() | {"rotation_form": None, "frame": None} for p in so101_spec().parts])
    assert explicit.sha256() == PINNED_SHA256
