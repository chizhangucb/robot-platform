"""Skills (scripted, policy_skill), plan checks and the plan driver that stands where a policy would."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rplat import slots
from rplat.slots import PolicyInput, SkillStep

J = ("a", "b")


def obs(q, arm="follower"):
    return PolicyInput(observations={f"{arm}/joint_states": np.asarray(q, dtype=float)})


def drive(sk, skill, args, q, limit=500):
    """Step a skill, feeding each chunk's last row back as the arm's reading, until done."""
    sk.start(skill, args)
    q = np.asarray(q, dtype=float)
    for i in range(limit):
        st = sk.step(obs(q))
        if st.done:
            return st, q, i
        q = np.asarray(st.chunk.row(st.chunk.horizon - 1))
    raise AssertionError("never done")


def scripted(**kw):
    base = dict(
        joints=J,
        home=[0, 0],
        speed=1.0,
        horizon=4,
        dt=0.05,
        tol=1e-3,
        paths={"there": {"waypoints": [[0.5, 0.0], [0.5, 0.5]], "description": "out and up"}},
    )
    return slots.create("skills", "scripted", **{**base, **kw})


def test_scripted_skills_list_and_reach_their_goal():
    sk = scripted()
    assert [s.name for s in sk.skills()] == ["home", "move_to", "there"]
    st, q, _ = drive(sk, "there", {}, [0, 0])
    assert st.ok is True and st.chunk is None and np.allclose(q, [0.5, 0.5], atol=1e-3)
    st, q, _ = drive(sk, "move_to", {"target": [0.1, -0.2]}, q)
    assert st.ok is True and np.allclose(q, [0.1, -0.2], atol=1e-3)


def test_scripted_skill_out_of_steps_is_done_and_not_ok():
    sk = scripted(max_steps=2)
    sk.start("there", {})
    sk.step(obs([0, 0]))
    sk.step(obs([0, 0]))
    st = sk.step(obs([0, 0]))  # the arm never moved
    assert st == SkillStep(chunk=None, done=True, ok=False)
    with pytest.raises(RuntimeError):
        sk.step(obs([0, 0]))


@pytest.mark.parametrize(
    "skill, args, err",
    [
        ("move_to", {}, ValueError),
        ("move_to", {"target": [1.0]}, ValueError),
        ("move_to", {"target": [math.nan, 0]}, ValueError),
        ("home", {"x": 1}, ValueError),
        ("fly", {}, KeyError),
    ],
)
def test_scripted_refuses_bad_starts(skill, args, err):
    with pytest.raises(err):
        scripted().start(skill, args)


@pytest.mark.parametrize(
    "bad",
    [
        {"paths": {"home": {"waypoints": [[0, 0]]}}},
        {"paths": {"p": {"waypoints": []}}},
        {"paths": {"p": {"waypoints": [[0, 0]], "colour": 1}}},
        {"speed": 0},
        {"home": [0]},
        {"horizon": 0},
        {"joints": ("a", "a")},
    ],
)
def test_scripted_refuses_bad_settings(bad):
    with pytest.raises(ValueError):
        scripted(**bad)


def test_policy_skill_runs_a_policy_until_the_arm_settles():
    sk = slots.create(
        "skills",
        "policy_skill",
        skill="reach",
        policy_config={
            "arm": "follower",
            "joints": J,
            "waypoints": [[0.3, 0.3]],
            "speed": 1.0,
            "horizon": 4,
            "dt": 0.05,
        },
    )
    assert [s.name for s in sk.skills()] == ["reach"] and "policy_backed" in sk.CAPABILITIES
    st, q, _ = drive(sk, "reach", {}, [0, 0])
    assert st.ok is True and np.allclose(q, [0.3, 0.3], atol=1e-2)
    with pytest.raises(ValueError):
        sk.start("reach", {"x": 1})
    with pytest.raises(KeyError):
        sk.start("other", {})


def test_policy_skill_out_of_budget_is_not_ok():
    sk = slots.create(
        "skills",
        "policy_skill",
        max_steps=3,
        policy_config={
            "arm": "follower",
            "joints": J,
            "waypoints": [[3.0, 3.0]],
            "speed": 0.1,
            "horizon": 4,
            "dt": 0.05,
        },
    )
    st, _, _ = drive(sk, "policy", {}, [0, 0])
    assert st.done and st.ok is False


# ---- plan checks


def make():
    return scripted()


@pytest.mark.parametrize(
    "plan, why",
    [
        ([], "no steps"),
        ("sweep", "list"),
        ([{"skill": "fly"}], "no skill 'fly'"),
        ([{"skill": "move_to", "args": {}}], "takes"),
        ([{"skill": "home", "args": {"x": 1}}], "takes"),
        ([{"skill": "move_to", "args": {"target": [1.0]}}], "refuses"),
        ([{"skill": "home", "more": 1}], "unknown keys"),
        ([{"skill": "home", "args": [1]}], "object"),
    ],
)
def test_check_plan_refuses_the_whole_plan(plan, why):
    from rplat.agent.cell import PlanRefused, check_plan

    with pytest.raises(PlanRefused, match=why):
        check_plan(plan, make)


def test_check_plan_never_starts_the_running_skills():
    from rplat.agent.cell import check_plan

    running = make()
    running.start("there", {})
    out = check_plan([{"skill": "home"}, {"skill": "move_to", "args": {"target": [0.2, 0.2]}}], make)
    assert out == [{"skill": "home", "args": {}}, {"skill": "move_to", "args": {"target": [0.2, 0.2]}}]
    assert running.step(obs([0, 0])).done is False  # still running 'there'


# ---- the plan driver


def driver(plan, skills=None, horizon=6, dt=0.05):
    from rplat.agent.cell import PlanDriver

    return PlanDriver(skills or make(), plan, horizon=horizon, dt=dt)


def run_driver(d, q, ticks=400):
    q = np.asarray(q, dtype=float)
    for _ in range(ticks):
        c = d.infer(obs(q))
        assert c.horizon == d.horizon and math.isclose(c.dt, d.dt)
        q = np.asarray(c.row(c.horizon - 1))
    return q


def test_driver_runs_each_skill_in_turn_then_holds():
    d = driver([{"skill": "there", "args": {}}, {"skill": "home", "args": {}}])
    q = run_driver(d, [0, 0])
    assert [r.state for r in d.results] == ["ok", "ok"] and d.finished
    assert np.allclose(q, [0, 0], atol=1e-3)


def test_driver_pads_a_short_chunk_with_its_last_row():
    d = driver([{"skill": "there", "args": {}}], horizon=7)  # the skill gives 4 rows
    c = d.infer(obs([0, 0]))
    rows = [c.row(i) for i in range(7)]
    assert rows[3] == rows[4] == rows[6]


def test_driver_holds_and_fails_the_plan_on_a_chunk_with_another_dt():
    d = driver([{"skill": "there", "args": {}}, {"skill": "home", "args": {}}], dt=0.1)
    c = d.infer(obs([0.2, 0.1]))
    assert [c.row(i) for i in range(c.horizon)] == [(0.2, 0.1)] * c.horizon  # held where the arm reads
    assert d.results[0].state == "failed" and "dt" in d.results[0].error
    assert d.results[1].state == "not run" and not d.finished


def test_driver_stops_the_plan_at_a_skill_that_ends_not_ok():
    d = driver([{"skill": "there", "args": {}}, {"skill": "home", "args": {}}], skills=scripted(max_steps=1))
    q = np.asarray([0.0, 0.0])
    for _ in range(5):
        d.infer(obs(q))  # the arm never moves
    assert [r.state for r in d.results] == ["not ok", "not run"]


def test_driver_refuses_skills_of_different_arms():
    from rplat.agent.cell import PlanRefused

    class TwoArms:
        def __init__(self):
            self.a, self.b = scripted(), scripted(arm="other")

        def observation_spec(self, s):
            return (self.a if s == "there" else self.b).observation_spec("home")

        def action_spec(self, s):
            return (self.a if s == "there" else self.b).action_spec("home")

    with pytest.raises(PlanRefused, match="one arm"):
        driver([{"skill": "there", "args": {}}, {"skill": "home", "args": {}}], skills=TwoArms())


def test_sim6_skills_split_its_scripted_path():
    from rplat.adapters.robot.sim6 import HOME, SCRIPTED_WAYPOINTS, Sim6Arm
    from rplat.agent.cell import skills_config

    cfg = skills_config(Sim6Arm, "follower", 30.0)
    assert cfg["paths"]["sweep"]["waypoints"] + cfg["paths"]["retract"]["waypoints"] == [
        list(w) for w in SCRIPTED_WAYPOINTS
    ]
    assert tuple(cfg["paths"]["retract"]["waypoints"][-1]) == tuple(HOME)


def test_driver_holds_and_fails_the_plan_on_a_skill_step_with_no_chunk():
    class NoChunk:
        def __init__(self):
            self.inner = scripted()

        def observation_spec(self, s):
            return self.inner.observation_spec(s)

        def action_spec(self, s):
            return self.inner.action_spec(s)

        def start(self, s, a):
            pass

        def step(self, inp):
            return SkillStep(chunk=None, done=False)

    d = driver([{"skill": "there", "args": {}}], skills=NoChunk())
    c = d.infer(obs([0.1, 0.2]))
    assert c.row(0) == (0.1, 0.2) and d.results[0].state == "failed" and not d.finished


# ---- where the plan holds (C06 round 1): at what System 0 last let through, never a proposed row


def test_driver_holds_at_the_last_applied_command_not_its_last_proposed_row():
    """Only some rows of a chunk run. A skill that ends not ok after five of ten rows ran holds at the fifth row
    (the last one applied), never at the tenth it proposed: holding there moved the arm on after the failure."""
    from rplat.agent.cell import PlanDriver

    sk = slots.create(
        "skills",
        "scripted",
        joints=("a",),
        home=[0],
        horizon=10,
        dt=0.05,
        speed=1,
        max_steps=1,
        paths={"reach": {"waypoints": [[1.0]]}},
    )
    applied: dict[str, float] = {}
    d = PlanDriver(sk, [{"skill": "reach", "args": {}}], horizon=10, dt=0.05, applied=lambda: dict(applied) or None)
    first = d.infer(obs([0.0]))
    applied["follower/a"] = first.row(4)[0]  # rows 0 to 4 ran, then the loop asked again
    held = d.infer(obs(first.row(4)))
    assert d.results[0].state == "not ok"
    assert first.row(9) != first.row(4)
    assert all(held.row(i) == first.row(4) for i in range(held.horizon))


def test_driver_holds_at_the_last_applied_command_when_a_skill_raises():
    from rplat.agent.cell import PlanDriver

    class Raises:
        def __init__(self):
            self.inner, self.n = scripted(), 0

        def observation_spec(self, s):
            return self.inner.observation_spec(s)

        def action_spec(self, s):
            return self.inner.action_spec(s)

        def start(self, s, a):
            self.inner.start(s, a)

        def step(self, inp):
            self.n += 1
            if self.n > 1:
                raise RuntimeError("skill fault")
            return self.inner.step(inp)

    d = PlanDriver(
        Raises(),
        [{"skill": "there", "args": {}}],
        horizon=6,
        dt=0.05,
        applied=lambda: {"follower/a": 0.11, "follower/b": 0.02},
    )
    d.infer(obs([0, 0]))
    held = d.infer(obs([0.3, 0.3]))  # the reading is not the hold target either: the applied command is
    assert d.results[0].state == "failed"
    assert all(held.row(i) == (0.11, 0.02) for i in range(held.horizon))


@pytest.mark.parametrize(
    "applied, why", [({"follower/a": 0.1}, "names no"), ({"follower/a": 0.1, "follower/b": math.nan}, "finite")]
)
def test_driver_refuses_to_hold_at_an_applied_command_it_cannot_read(applied, why):
    from rplat.agent.cell import PlanDriver

    d = PlanDriver(scripted(max_steps=1), [{"skill": "there", "args": {}}], horizon=6, dt=0.05, applied=lambda: applied)
    d.infer(obs([0, 0]))
    with pytest.raises(RuntimeError, match=why):  # the loop holds through System 0 (PolicyError), never guesses
        d.infer(obs([0, 0]))
