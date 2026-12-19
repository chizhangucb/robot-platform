"""sim6 robot: determinism under seeds, scene resets, physics sanity, the sim watchdog, System 0 as the writer."""

import numpy as np
import pytest
from sim6_loop import make_station

from rplat import slots
from rplat.adapters.robot.sim6 import BALL_JITTER, HOME, NOMINAL_BALL, Sim6Arm, Sim6Fault, ball_in_tray
from rplat.safety import GateRefused, System0, reset_stations
from rplat.schema import InitialCondition


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


def drive(s0, robot, targets, ic=None):
    """Reset through System 0, then one command per target. Returns the joint states and ball positions."""
    out = []
    with s0.running():
        s0.scene_reset(ic)
        for t in targets:
            s0.command(t)
            o = robot.observe()
            out.append((o.joints.copy(), o.extra["ball"].copy()))
    return out


def wiggle(n=60):
    return [np.array(HOME) + 0.1 * np.sin(np.arange(6) + i / 5.0) * np.array([1, 1, 1, 1, 1, 0]) for i in range(n)]


def test_registered_as_a_fake_robot_and_built_by_the_mujoco_simulator():
    cls = slots.get("robot", "sim6")
    assert slots.is_fake(cls) and cls.__dict__.get("FAKE") is True  # stated on the class itself
    assert cls.manifest().fake and cls.manifest().has("reset_scene") and cls.manifest().has("success_signal")
    built = slots.create("simulator", "mujoco").build({"robot": "sim6", "arm": "follower"})
    assert type(built) is cls


def test_the_simulator_refuses_other_scenes():
    sim = slots.create("simulator", "mujoco")
    with pytest.raises(ValueError):
        sim.build({"robot": "kinematic"})
    with pytest.raises(ValueError, match="unknown scene keys"):
        sim.build({"robot": "sim6", "gravity": 0})


def test_equipment_is_a_six_joint_so101_like_arm():
    r = Sim6Arm()
    eq = r.equipment()
    assert eq.joint_order == [
        f"follower/{n}" for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    ]
    assert eq.dof == 6 and all(j.max_velocity for j in eq.arms[0].joints)
    assert eq.arms[0].serial == "sim6-follower" and r.devices()[0]["serial"] == "sim6-follower"


def test_same_seed_same_episode_bit_for_bit():
    runs = []
    for _ in range(2):
        clock, robot, s0, _ = make_station()
        runs.append(drive(s0, robot, wiggle(), {"seed": 7}))
        reset_stations()
    for (qa, ba), (qb, bb) in zip(*runs):
        assert np.array_equal(qa, qb) and np.array_equal(ba, bb)


def test_seed_moves_the_ball_within_the_jitter_and_no_seed_is_nominal():
    balls = {}
    for seed in (None, 0, 1, 2):
        clock, robot, s0, _ = make_station()
        with s0.running():
            s0.scene_reset({"seed": seed} if seed is not None else None)
        balls[seed] = robot.observe().extra["ball"]
        reset_stations()
    assert np.allclose(balls[None][:2], NOMINAL_BALL)
    for seed in (0, 1, 2):
        assert np.all(np.abs(balls[seed][:2] - NOMINAL_BALL) <= BALL_JITTER + 1e-12)
    assert len({tuple(balls[s][:2]) for s in (0, 1, 2)}) == 3


def test_an_initial_condition_record_is_accepted_and_poses_are_honoured():
    clock, robot, s0, _ = make_station()
    ic = InitialCondition(
        objects={"ball": [0.18, -0.05], "tray": [0.15, 0.17]}, arm_start={"follower": list(HOME)}, seed=3
    )
    with s0.running():
        s0.scene_reset(ic)
    o = robot.observe()
    assert np.allclose(o.extra["ball"][:2], [0.18, -0.05]) and np.allclose(o.joints, HOME)
    assert np.allclose(robot.truth()["tray_pos"][:2], [0.15, 0.17])


@pytest.mark.parametrize(
    "bad",
    [
        {"arm_start": {"follower": [9.0] * 6}},
        {"arm_start": {"follower": [0.0] * 5}},
        {"objects": {"cube": [0.1, 0.1]}},
        {"objects": {"ball": [0.1]}},
        {"objects": {"ball": [float("nan"), 0.0]}},
        {"lighting": "dim"},
        {"sku": "A-1"},
    ],
)
def test_a_bad_initial_condition_is_refused_and_changes_nothing(bad):
    clock, robot, s0, _ = make_station()
    before = (robot.observe().joints.copy(), robot.observe().extra["ball"].copy())
    with pytest.raises(ValueError):
        with s0.running():
            s0.scene_reset(bad)
    assert np.array_equal(robot.observe().joints, before[0]) and np.array_equal(
        robot.observe().extra["ball"], before[1]
    )


def test_the_ball_rests_on_the_table_and_the_arm_holds_its_target():
    clock, robot, s0, _ = make_station()
    goal = np.array([0.2, 0.3, 1.2, 0.5, 0.0, 0.2])
    with s0.running():
        s0.scene_reset(None)
        for i in range(120):
            clock.tick(0.02)
            s0.command(np.array(HOME) + (goal - HOME) * min(1.0, (i + 1) / 40))
    o = robot.observe()
    assert abs(o.extra["ball"][2] - 0.02) < 1e-3  # on the table, not through it
    assert np.max(np.abs(o.joints - goal)) < 0.05  # position servos track under gravity


def test_sim_watchdog_latches_a_diverged_simulation_until_reset():
    clock, robot, s0, _ = make_station()
    with s0.running():
        s0.scene_reset(None)
        s0.command(np.array(HOME))
        robot.data.qpos[2] = float("nan")  # the physics state diverges
        clock.tick(0.02)
        with pytest.raises(Sim6Fault):
            s0.command(np.array(HOME))
    assert robot.fault and s0.latched  # System 0 holds on the failed write, the sim refuses to go on
    with pytest.raises(Sim6Fault):
        robot.observe()


def test_a_faulted_sim_cannot_be_started_again_and_a_fresh_one_can():
    clock, robot, s0, _ = make_station()
    with pytest.raises(Sim6Fault):
        with s0.running():
            s0.scene_reset(None)
            robot.data.qvel[0] = 1e6  # runaway speed
            clock.tick(0.02)
            s0.command(np.array(HOME))
    assert robot.fault and s0.latched
    # the motion gate refuses an arm it cannot read, so a faulted sim never runs on: a station builds a new one
    s1 = System0(robot, s0.limits, clock_ns=clock)
    with pytest.raises(GateRefused, match="cannot read the arm"):
        s1.start()
    _, fresh, s2, _ = make_station()
    with s2.running():
        s2.scene_reset(None)
    assert fresh.fault is None and fresh.observe().joints.shape == (6,)


def test_observation_carries_the_sim_state_a_judge_needs():
    clock, robot, s0, _ = make_station()
    o = robot.observe()
    assert set(o.extra) >= {"ball", "sim_time", "in_tray"} and o.extra["in_tray"] is False
    assert abs(o.t - clock.seconds()) < 1e-9  # the station clock it was built with


def test_every_write_is_a_system_0_step():
    clock, robot, s0, _ = make_station()
    with s0.running():
        s0.scene_reset(None)
        for _ in range(25):
            clock.tick(0.02)
            s0.command(np.array(HOME))
    assert len(robot.sent) == s0.counts["commands"] == 25


def test_a_slower_station_rate_keeps_the_period():
    robot = Sim6Arm(control_hz=30.0)
    assert robot.equipment().arms[0].rate_hz == 30.0
    assert abs(robot._substeps * robot.model.opt.timestep - 1 / 30) < 1e-12
    assert robot.model.opt.timestep <= 0.002 + 1e-12


def test_ball_in_tray_rule():
    tray = (0.14, 0.16, 0.0)
    assert ball_in_tray((0.14, 0.16, 0.024), tray)
    assert not ball_in_tray((0.14, 0.16, 0.06), tray)  # held above it
    assert not ball_in_tray((0.25, 0.16, 0.024), tray)  # beside it
    assert not ball_in_tray((0.14 + 0.07, 0.16, 0.024), tray)  # on the wall line
