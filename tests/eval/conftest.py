import pytest

from rplat.eval.plan import build_plan
from rplat.schema import InitialCondition, Judge, Trial, new_id


class World:
    """Ids and builders shared by the eval tests."""

    def __init__(self):
        from rplat.adapters.meta.fake import FakeMetaStore

        self.ws = new_id("ws")
        self.task = new_id("task")
        self.station = new_id("sta")
        self.meta = FakeMetaStore()  # where compare reads the judge's standing (C09)
        # a real, stored judge: sim truth is a reference, so its verdicts count as they are
        self.judge = self.meta.put(
            Judge(workspace_id=self.ws, name="sim_truth", kind="ground_truth", adapter="sim_truth")
        ).id
        self.a = new_id("ck")
        self.b = new_id("ck")

    def ics(self, n):
        return [InitialCondition(arm_start={"follower": [0.01 * i] * 6}, seed=i) for i in range(n)]

    def plan(self, n=20, **kw):
        kw.setdefault("judge_id", self.judge)
        return build_plan(
            workspace_id=self.ws,
            task_id=self.task,
            task_version=1,
            station_id=self.station,
            initial_conditions=self.ics(n),
            checkpoint_ids=[self.a, self.b],
            **kw,
        )

    def trials(self, plan, outcome):
        """One judged trial per spec; ``outcome(contender, pair)`` gives success."""
        return [
            Trial(
                workspace_id=self.ws,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=outcome(s.contender, s.pair),
                judge_id=plan.judge_id,
            )
            for s in plan.trials
        ]


@pytest.fixture
def world():
    return World()
