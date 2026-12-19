import pytest

from rplat import slots
from rplat.eval import plan as P
from rplat.schema import InitialCondition, TrialPlan, new_id


def test_plan_is_paired_interleaved_and_alternating(world):
    plan = world.plan(6)
    assert len(plan.trials) == 12
    assert [t.index for t in plan.trials] == list(range(12))
    leads = []
    for pair, specs in P.pairs_of(plan):
        assert {s.contender for s in specs} == {world.a, world.b}
        assert specs[0].initial_condition == specs[1].initial_condition
        assert specs[0].station_id == specs[1].station_id
        leads.append(specs[0].contender)
    assert leads == [world.a, world.b] * 3


def test_each_pair_has_its_own_initial_condition(world):
    plan = world.plan(5)
    seeds = [specs[0].initial_condition.seed for _, specs in P.pairs_of(plan)]
    assert seeds == [0, 1, 2, 3, 4]


def test_three_contenders_alternate_for_every_two_and_can_be_compared(world):
    c = new_id("ck")
    plan = P.build_plan(
        workspace_id=world.ws,
        task_id=world.task,
        task_version=1,
        station_id=world.station,
        initial_conditions=world.ics(6),
        checkpoint_ids=[world.a, world.b, c],
    )
    orders = [[s.contender for s in specs] for _, specs in P.pairs_of(plan)]
    assert orders[0] == [world.a, world.b, c] and orders[1] == orders[0][::-1]
    for x, y in ((world.a, world.b), (world.a, c), (world.b, c), (c, world.a)):
        assert P.check_spec(plan, x, y) == 6


def test_check_design_refuses_whatever_check_spec_would(world):
    """A plan the design check accepts can always be compared: the two cannot disagree."""
    a, b = world.a, world.b
    c = new_id("ck")
    ok = [(0, a), (0, b), (0, c), (1, c), (1, b), (1, a), (2, a), (2, b), (2, c)]
    stuck = [(0, a), (0, b), (0, c), (1, a), (1, b), (1, c)]  # a before b in both pairs: the old rotation's fault

    def plan_of(rows):
        specs = [spec(world, i, pair, who) for i, (pair, who) in enumerate(rows)]
        return TrialPlan(
            workspace_id=world.ws, task_id=world.task, task_version=1, checkpoint_ids=[a, b, c], trials=specs
        )

    P.check_design(plan_of(ok))
    assert P.check_spec(plan_of(ok), a, c) == 3
    with pytest.raises(ValueError, match="must alternate"):
        P.check_design(plan_of(stuck))
    with pytest.raises(ValueError, match="must alternate"):
        P.check_spec(plan_of(stuck), a, b)


def test_statistical_settings_are_checked_before_the_run(world):
    for kw in ({"alpha": 0.0}, {"alpha": 1.0}, {"min_effect": 0.0}, {"min_effect": 1.0}, {"min_effect": 2.0}):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            world.plan(2, **kw)  # build refuses
        bad = TrialPlan.model_validate({**world.plan(2).model_dump(), **kw}) if kw.get("min_effect", 0.5) <= 1 else None
        if bad is not None:
            with pytest.raises(ValueError, match="strictly between 0 and 1"):
                P.check_spec(bad, world.a, world.b)  # a hand-made plan is refused too, before any trial runs
            with pytest.raises(ValueError, match="strictly between 0 and 1"):
                P.check_design(bad)
    for kw in ({"beta": 0.0}, {"beta": 1.0}, {"discordance": 0.0}, {"discordance": 1.5}):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            P.check_settings(alpha=0.05, min_effect=0.1, **kw)
    P.check_settings(alpha=0.05, min_effect=0.1, discordance=1.0)


def test_planner_configs_and_checkpoints_mix(world):
    plc = new_id("plc")
    plan = P.build_plan(
        workspace_id=world.ws,
        task_id=world.task,
        task_version=1,
        station_id=world.station,
        initial_conditions=world.ics(4),
        checkpoint_ids=[world.a],
        planner_config_ids=[plc],
    )
    kinds = {(s.checkpoint_id is not None, s.planner_config_id is not None) for s in plan.trials}
    assert kinds == {(True, False), (False, True)}
    assert P.check_spec(plan, world.a, plc) == 4


def test_build_refuses_a_plan_of_one(world):
    with pytest.raises(ValueError, match="two contenders"):
        P.build_plan(
            workspace_id=world.ws,
            task_id=world.task,
            task_version=1,
            station_id=world.station,
            initial_conditions=world.ics(3),
            checkpoint_ids=[world.a],
        )
    with pytest.raises(ValueError, match="listed twice"):
        P.build_plan(
            workspace_id=world.ws,
            task_id=world.task,
            task_version=1,
            station_id=world.station,
            initial_conditions=world.ics(3),
            checkpoint_ids=[world.a, world.a],
        )


def hand_plan(world, specs):
    return TrialPlan(
        workspace_id=world.ws, task_id=world.task, task_version=1, checkpoint_ids=[world.a, world.b], trials=specs
    )


def spec(world, index, pair, who, ic=None, station=None):
    return {
        "index": index,
        "pair": pair,
        "checkpoint_id": who,
        "station_id": station or world.station,
        "initial_condition": ic or InitialCondition(seed=pair),
    }


def test_design_check_refuses_each_fault(world):
    a, b = world.a, world.b
    other = new_id("sta")
    cases = {
        "does not share one initial condition": [
            spec(world, 0, 0, a),
            spec(world, 1, 0, b, ic=InitialCondition(seed=9)),
        ],
        "more than one station": [spec(world, 0, 0, a), spec(world, 1, 0, b, station=other)],
        "exactly once": [spec(world, 0, 0, a), spec(world, 1, 0, a)],
        "back to back": [spec(world, 0, 0, a), spec(world, 1, 1, a), spec(world, 2, 0, b), spec(world, 3, 1, b)],
        "not interleaved": [spec(world, 0, 1, a), spec(world, 1, 1, b), spec(world, 2, 0, b), spec(world, 3, 0, a)],
        "alternate": [spec(world, 0, 0, a), spec(world, 1, 0, b), spec(world, 2, 1, a), spec(world, 3, 1, b)],
    }
    for msg, specs in cases.items():
        with pytest.raises(ValueError, match=msg):
            P.check_design(hand_plan(world, specs))


def test_comparison_spec_refuses_same_id_on_both_sides(world):
    plan = world.plan(4)
    with pytest.raises(ValueError, match="same id is on both sides"):
        P.check_spec(plan, world.a, world.a)


def test_comparison_spec_refuses_a_side_the_plan_does_not_run(world):
    plan = world.plan(4)
    with pytest.raises(ValueError, match="not run by plan"):
        P.check_spec(plan, world.a, new_id("ck"))
    with pytest.raises(ValueError, match="not run by plan"):
        P.check_spec(plan, new_id("plc"), world.b)


def test_a_plan_cannot_change_after_freeze(world, tmp_path):
    meta = slots.create("meta", "sqlite", path=str(tmp_path / "m.sqlite"))
    plan = P.freeze(meta, world.plan(4))
    assert meta.get(TrialPlan, plan.id) == plan
    assert P.freeze(meta, plan) == plan  # the same plan again is a no-op
    with pytest.raises(Exception):  # a field cannot be assigned
        plan.alpha = 0.5
    with pytest.raises(TypeError, match="write-once"):
        plan.model_copy(update={"min_effect": 0.5})
    changed = TrialPlan.model_validate({**plan.model_dump(), "alpha": 0.2})  # same id, different content
    with pytest.raises(ValueError, match="write-once"):
        meta.put(changed)
    assert meta.get(TrialPlan, plan.id).alpha == 0.05


def test_freeze_checks_the_design_first(world, tmp_path):
    meta = slots.create("meta", "sqlite", path=str(tmp_path / "m.sqlite"))
    bad = hand_plan(world, [spec(world, 0, 0, world.a), spec(world, 1, 0, world.a)])
    with pytest.raises(ValueError):
        P.freeze(meta, bad)
    assert meta.all(TrialPlan) == []


def test_coverage_tags_in_and_out_of_support(world):
    train = [InitialCondition(arm_start={"follower": [0.0] * 6}), InitialCondition(arm_start={"follower": [0.5] * 6})]
    cov = P.Coverage.from_placements(train, radius=0.05)
    inside = InitialCondition(arm_start={"follower": [0.03] * 6})
    outside = InitialCondition(arm_start={"follower": [0.3] * 6})
    unlike = InitialCondition(objects={"cube": (0.1, 0.1, 0.0)})  # names different things: not covered
    assert [cov.contains(x) for x in (inside, outside, unlike)] == [True, False, False]
    obj = P.Coverage.from_placements([InitialCondition(objects={"cube": (0.1, 0.2, 0.0, 1, 0, 0, 0)})], 0.02)
    assert obj.contains(InitialCondition(objects={"cube": (0.11, 0.19, 0.0)}))  # position only
    assert not obj.contains(InitialCondition(objects={"cube": (0.2, 0.2, 0.0)}))


def test_plan_and_trials_get_tagged(world):
    plan = world.plan(6)
    cov = P.Coverage.from_placements(world.ics(3), radius=0.001)  # pairs 0..2 covered
    tags = P.tag_plan_coverage(plan, cov)
    assert [tags[s.index] for s in plan.trials] == [True] * 6 + [False] * 6
    tagged = P.tag_trials(world.trials(plan, lambda c, p: True), cov)
    assert [t.in_coverage for t in tagged] == [True] * 6 + [False] * 6
    assert P.Coverage.of(lambda ic: ic.seed == 1).contains(InitialCondition(seed=1))
