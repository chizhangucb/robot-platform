"""Nothing about one arm, one rate or one station is assumed (PLAN.md section 6, Generality)."""

import pytest

from rplat.schema import (
    ActionPart,
    ActionSpec,
    DeviceBinding,
    Episode,
    Frame,
    Session,
    StationSnapshot,
    Stream,
    Task,
    Trial,
    TrialPlan,
    new_id,
)

WS = new_id("ws")


def arm(role, joints):
    return DeviceBinding(
        role=role,
        kind="arm",
        adapter="sim",
        serial=f"sn-{role}",
        joint_names=[f"j{i}" for i in range(joints)],
        command_space="joint_position",
    )


@pytest.mark.parametrize("hz", [1.0, 7.5, 15, 29.97, 30, 50, 200, 1000])
def test_any_rate(hz):
    snap = StationSnapshot(workspace_id=WS, station_id=new_id("sta"), version=1, devices=[arm("a", 6)], control_hz=hz)
    st = Stream(
        workspace_id=WS,
        session_id=new_id("ses"),
        topic="/camera/cam_top/image/compressed",
        schema_name="foxglove.CompressedImage",
        kind="camera",
        role="cam_top",
        nominal_hz=hz,
    )
    assert snap.control_hz == hz and st.nominal_hz == hz


@pytest.mark.parametrize("joints", [1, 2, 5, 6, 7, 14, 30])
def test_any_joint_count(joints):
    snap = StationSnapshot(workspace_id=WS, station_id=new_id("sta"), version=1, devices=[arm("a", joints)])
    spec = ActionSpec(
        parts=[
            ActionPart(
                arm="a",
                space="joint_position",
                reference="absolute",
                units="rad",
                components=snap.devices[0].joint_names,
            )
        ]
    )
    f = Frame(
        workspace_id=WS,
        session_id=new_id("ses"),
        arm="a",
        step=0,
        log_time_ns=1,
        publish_time_ns=1,
        commanded=[0.0] * joints,
        applied=[0.0] * joints,
        applied_time_ns=1,
        control_source="human",
        takeover_phase="autonomous",
    )
    assert spec.dim == joints == len(f.commanded)


def test_several_arms_per_station_with_one_under_takeover():
    snap = StationSnapshot(
        workspace_id=WS,
        station_id=new_id("sta"),
        version=1,
        devices=[
            arm("follower_left", 6),
            arm("follower_right", 7),
            DeviceBinding(role="cam_top", kind="camera", adapter="sim", serial="c1"),
        ],
    )
    assert snap.arm_roles == ["follower_left", "follower_right"]
    ses, pc = new_id("ses"), new_id("pc")
    left = Frame(
        workspace_id=WS,
        session_id=ses,
        arm="follower_left",
        step=4,
        log_time_ns=9,
        publish_time_ns=9,
        commanded=[0.0] * 6,
        control_source="human",
        takeover_phase="correcting",
    )
    right = Frame(
        workspace_id=WS,
        session_id=ses,
        arm="follower_right",
        step=4,
        log_time_ns=9,
        publish_time_ns=9,
        commanded=[0.0] * 7,
        control_source="policy",
        takeover_phase="autonomous",
        policy_call_id=pc,
        chunk_offset=4,
    )
    assert (left.control_source, right.control_source) == ("human", "policy")
    spec = ActionSpec(
        parts=[
            ActionPart(arm=d.role, space="joint_position", reference="delta", units="rad", components=d.joint_names)
            for d in snap.devices
            if d.kind == "arm"
        ]
    )
    assert spec.arms == ["follower_left", "follower_right"] and spec.dim == 13


def test_duplicate_device_roles_are_refused():
    with pytest.raises(ValueError, match="role"):
        StationSnapshot(workspace_id=WS, station_id=new_id("sta"), version=1, devices=[arm("a", 6), arm("a", 6)])


def test_arm_without_joint_names_is_refused():
    with pytest.raises(ValueError, match="joint_names"):
        DeviceBinding(role="a", kind="arm", adapter="sim", serial="x", command_space="joint_position")


def test_several_stations_per_task():
    task = Task(
        workspace_id=WS,
        key="ball_into_tray",
        name="ball into tray",
        instruction="put the ball in the tray",
        success_criteria="ball in tray",
    )
    stations = [new_id("sta"), new_id("sta"), new_id("sta")]
    sessions = [
        Session(
            workspace_id=WS,
            station_id=s,
            snapshot_id=new_id("snap"),
            snapshot_digest="0" * 64,
            mode="teleop",
            format_version="1",
            rplat_version="0.1.0",
        )
        for s in stations
    ]
    eps = [
        Episode(
            workspace_id=WS,
            session_id=s.id,
            station_id=s.station_id,
            index=0,
            task_id=task.id,
            task_version=task.version,
        )
        for s in sessions
    ]
    assert {e.station_id for e in eps} == set(stations)
    ck = [new_id("ck"), new_id("ck")]
    plan = TrialPlan(
        workspace_id=WS,
        task_id=task.id,
        task_version=1,
        checkpoint_ids=ck,
        trials=[
            {
                "index": i,
                "checkpoint_id": ck[i % 2],
                "station_id": stations[i % 3],
                "pair": i // 2,
                "initial_condition": {"seed": i // 2},
            }
            for i in range(6)
        ],
    )
    assert {t.station_id for t in plan.trials} == set(stations)
    tr = Trial(workspace_id=WS, plan_id=plan.id, index=0, checkpoint_id=ck[0], station_id=stations[0])
    assert tr.station_id in stations


def test_snapshot_digest_must_match_its_content():
    snap = StationSnapshot(workspace_id=WS, station_id=new_id("sta"), version=1, devices=[arm("a", 6)])
    assert snap.digest == snap.content_digest()
    assert StationSnapshot.model_validate_json(snap.model_dump_json()) == snap
    with pytest.raises(ValueError, match="digest"):
        StationSnapshot(workspace_id=WS, station_id=snap.station_id, version=1, devices=[arm("a", 6)], digest="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        StationSnapshot.model_validate(snap.model_dump() | {"control_hz": 60.0})


def test_device_roles_and_joint_names_cannot_contain_a_slash():
    with pytest.raises(ValueError):
        arm("follower/left", 6)
    with pytest.raises(ValueError, match="bare"):
        DeviceBinding(
            role="a", kind="arm", adapter="sim", serial="x", joint_names=["j/0"], command_space="joint_position"
        )


def test_only_arms_have_a_command_space():
    with pytest.raises(ValueError, match="command_space"):
        DeviceBinding(role="cam", kind="camera", adapter="uvc", serial="c", command_space="joint_position")
