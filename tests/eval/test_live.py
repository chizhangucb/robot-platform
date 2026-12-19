"""Live: two scripted policies of known success rates on the kinematic sim, 100 paired trials.

The scene puts the arm ``u`` rad from the goal, ``u`` uniform on [0, 1). A scripted policy moving at ``s`` rad/s for the
episode's one second (30 steps) arrives when ``u <= s`` (plus the goal tolerance). So the true success rate of a policy
at speed ``s`` is ``s`` and the true difference between speed 0.7 and 0.4 is 0.3. Initial conditions come from a seeded
generator, shared by both policies in a pair.

    uv run pytest tests/eval/test_live.py -s
"""

import numpy as np
import pytest

from rplat import slots
from rplat.eval import plan as P
from rplat.eval.compare import compare
from rplat.safety import SafetyLimits, System0, reset_stations
from rplat.schema import InitialCondition, Trial
from rplat.slots import PolicyInput

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
GOAL, HZ, STEPS, SPEEDS = 0.4, 30.0, 30, {"fast": 0.7, "slow": 0.4}


class SimClock:
    """Station monotonic clock on sim time: one control period per step. System 0 reads ns, the arm seconds."""

    def __init__(self):
        self.ns = 1_000_000_000

    def __call__(self) -> int:
        return self.ns

    def seconds(self) -> float:
        return self.ns / 1e9


def run_episode(speed: float, ic: InitialCondition) -> bool:
    """One episode through System 0, the only motor writer (limits above what the policies ask, so it never clamps)."""
    reset_stations()
    clock = SimClock()
    robot = slots.create("simulator", "kinematic", clock=clock.seconds).build(
        {"robot": "kinematic", "arm": "follower", "joints": list(JOINTS), "goal": [GOAL] * 6}
    )
    robot.connect()
    limits = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=0.5, max_step=0.5, max_speed=3.0)
    s0 = System0(robot, limits, station_id="sta_live", workspace_id="ws_live", session_id="ses_live", clock_ns=clock)
    policy = slots.create(
        "policy", "scripted", arm="follower", joints=JOINTS, waypoints=[[GOAL] * 6], speed=speed, horizon=10, dt=1 / HZ
    )
    policy.load(None)
    policy.reset()
    chunk, row = None, 0
    with s0.running():
        s0.scene_reset(ic)
        for _ in range(STEPS):
            clock.ns += round(1e9 / HZ)
            if chunk is None or row >= 5:
                obs = robot.observe()
                chunk = policy.infer(
                    PolicyInput(observations={policy.state_key: np.asarray(obs.joints)}, time_ns=clock.ns)
                )
                row = 0
            s0.command(np.asarray(chunk.row(row)))
            row += 1
            if robot.task_success():
                break
    ok = bool(robot.task_success())
    reset_stations()
    return ok


def run_plan(world, plan, ck_speed):
    return [
        Trial(
            workspace_id=world.ws,
            plan_id=plan.id,
            index=s.index,
            checkpoint_id=s.checkpoint_id,
            station_id=s.station_id,
            initial_condition=s.initial_condition,
            success=run_episode(ck_speed[s.contender], s.initial_condition),
            judge_id=plan.judge_id,
        )
        for s in plan.trials
    ]


def ics(seed, n=100):
    u = np.random.default_rng(seed).uniform(0, 1, n)
    return [InitialCondition(arm_start={"follower": [GOAL - x] * 6}, seed=i) for i, x in enumerate(u)]


def test_the_simulated_policies_have_the_rates_we_say():
    for name, s in SPEEDS.items():
        wins = [
            run_episode(s, InitialCondition(arm_start={"follower": [GOAL - u] * 6}))
            for u in np.linspace(0.005, 0.995, 100)
        ]
        assert abs(sum(wins) / 100 - s) <= 0.03, (name, sum(wins))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 6, 7])
def test_true_difference_is_inside_the_interval(world, seed):
    plan = P.build_plan(
        workspace_id=world.ws,
        task_id=world.task,
        task_version=1,
        station_id=world.station,
        initial_conditions=ics(seed),
        checkpoint_ids=[world.a, world.b],
        judge_id=world.judge,
        sequential=False,
    )
    trials = run_plan(world, plan, {world.a: SPEEDS["slow"], world.b: SPEEDS["fast"]})
    r = compare(plan, trials, world.a, world.b, meta=world.meta)
    lo, hi = r.comparison.ci_diff
    true_diff = SPEEDS["fast"] - SPEEDS["slow"]
    print(
        f"seed {seed}: {r.pairs.n} pairs, slow {r.comparison.p_baseline:.2f}, fast {r.comparison.p_candidate:.2f}, "
        f"diff {r.pairs.diff:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}], true {true_diff:+.2f}, {r.comparison.decision}"
        f"{' (exploratory)' if r.comparison.exploratory else ''}"
    )
    assert r.pairs.n == 100
    assert lo <= true_diff <= hi
    assert r.comparison.decision == "candidate_better"
