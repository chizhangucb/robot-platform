"""Task and recipe versions: each version is its own write-once record, so an old version stays loadable."""

import pytest
from pydantic import ValidationError

from rplat.schema import Episode, Recipe, Task, TrialPlan, new_id
from rplat.adapters.meta.sqlite import SQLiteStore

WS = new_id("ws")


def test_a_new_task_version_does_not_replace_the_old_one():
    s = SQLiteStore()
    v1 = Task(workspace_id=WS, key="pick", name="pick", success_criteria="ball in tray")
    v2 = Task(
        workspace_id=WS,
        key="pick",
        name="pick",
        version=2,
        previous_id=v1.id,
        success_criteria="ball in tray within 10 s",
    )
    s.put(v1)
    s.put(v2)
    assert v1.id != v2.id
    assert s.get(Task, v1.id).success_criteria == "ball in tray"
    assert s.get(Task, v2.id).success_criteria == "ball in tray within 10 s"
    assert sorted(t.version for t in s.find(Task, key="pick")) == [1, 2]


def test_records_pinning_a_task_version_load_that_rule():
    s = SQLiteStore()
    v1 = Task(workspace_id=WS, key="pick", name="pick", success_criteria="rule one")
    v2 = Task(workspace_id=WS, key="pick", name="pick", version=2, previous_id=v1.id, success_criteria="rule two")
    s.put(v1)
    s.put(v2)
    ck = new_id("ck")
    plan = TrialPlan(
        workspace_id=WS,
        task_id=v1.id,
        task_version=1,
        checkpoint_ids=[ck],
        trials=[{"index": 0, "checkpoint_id": ck, "station_id": new_id("sta"), "pair": 0}],
    )
    ep = Episode(
        workspace_id=WS, session_id=new_id("ses"), station_id=new_id("sta"), index=0, task_id=v1.id, task_version=1
    )
    assert s.get(Task, plan.task_id).success_criteria == "rule one"
    assert s.get(Task, ep.task_id).version == ep.task_version


def test_version_chain_rules():
    with pytest.raises(ValidationError, match="previous_id"):
        Task(workspace_id=WS, key="pick", name="pick", version=2, success_criteria="x")
    with pytest.raises(ValidationError, match="previous_id"):
        Task(workspace_id=WS, key="pick", name="pick", previous_id=new_id("task"), success_criteria="x")
    with pytest.raises(ValidationError):
        Task(workspace_id=WS, key="Pick Up", name="pick", success_criteria="x")


def test_task_versions_are_write_once():
    t = Task(workspace_id=WS, key="pick", name="pick", success_criteria="x")
    with pytest.raises(ValidationError):
        t.success_criteria = "y"
    with pytest.raises(TypeError, match="write-once"):
        t.model_copy(update={"version": 2})


def test_recipe_versions_work_the_same_way():
    s = SQLiteStore()
    r1 = Recipe(workspace_id=WS, key="act", name="act", rung="act", trainer="lerobot", config={"steps": 1000})
    r2 = Recipe(
        workspace_id=WS,
        key="act",
        name="act",
        rung="act",
        trainer="lerobot",
        version=2,
        previous_id=r1.id,
        config={"steps": 2000},
    )
    s.put(r1)
    s.put(r2)
    assert s.get(Recipe, r1.id).config["steps"] == 1000
    assert s.get(Recipe, r2.id).config["steps"] == 2000
    with pytest.raises(ValidationError):
        r1.config = {"steps": 5}
    with pytest.raises(ValidationError, match="previous_id"):
        Recipe(workspace_id=WS, key="act", name="act", rung="act", trainer="lerobot", version=3)
