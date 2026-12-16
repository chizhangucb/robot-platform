"""A plan run on sim6: a recorded episode that names its planner config, never a checkpoint, judged by the station."""
from __future__ import annotations

import pytest

from rplat import stop_signals

TWO_SKILLS = "sweep the ball into the tray, then retract"


@pytest.fixture
def ran(server, issue):
    with stop_signals.watching():
        return server.call(issue("R2"), "run_task_v1", {"instruction": TWO_SKILLS})


def test_the_two_skill_task_completes_and_is_recorded_as_the_planners(ran, server, platform, call_log):
    from rplat.data.session import SessionReader
    from rplat.schema import Episode, Event, PlannerConfig

    assert ran["completed"] is True and ran["outcome_of_episode"] == "success"
    assert [s["skill"] for s in ran["steps"]] == ["sweep", "retract"]
    assert all(s["state"] == "ok" for s in ran["steps"]) and ran["check"]["ok"] is True
    ep = platform.meta.get(Episode, ran["episode_id"])
    plc = platform.meta.get(PlannerConfig, ep.planner_config_id)
    assert ep.checkpoint_id is None and plc.adapter == "rule" and plc.id == server.cell.planner_record.id
    path = platform.home / "sessions" / f"{ran['session_id']}.mcap"
    rd = SessionReader(path)
    sources = {f.control_source for f in rd.frames()}
    assert "planner" in sources and "policy" not in sources
    types = [e["type"] for e in rd.events()]
    assert "planner_load" in types and "policy_load" not in types and "teleop_load" not in types
    assert next(e for e in rd.events() if e["type"] == "episode_start")["data"]["planner_config_id"] == plc.id
    assert all(m.data["checkpoint_id"] == "" for m in rd.messages(["/policy/chunk"]))
    result = [e for e in platform.meta.find(Event, type="agent_plan_result")]
    assert result and result[0].data["episode_id"] == ep.id
    start, end = call_log(ran["call_id"])
    assert end.data["session_id"] == ran["session_id"] and end.data["episode_id"] == ep.id


def test_a_skill_the_agent_chose_names_the_agents_key_as_planner(server, issue, platform):
    from rplat.schema import Episode, PlannerConfig

    k = issue("R2")
    with stop_signals.watching():
        r = server.call(k, "run_skill_v1", {"skill": "home"})
    assert r["steps"][0]["state"] == "ok" and r["check"] is None
    plc = platform.meta.get(PlannerConfig, platform.meta.get(Episode, r["episode_id"]).planner_config_id)
    assert plc.adapter == "agent" and plc.config["key_id"] == k[len("rplat_ak_"):].split(".")[0]


def test_control_loop_takes_a_planner_only_with_its_config_and_no_checkpoint():
    from rplat.station.loop import ControlLoop

    for kw in ({"control_source": "planner"}, {"control_source": "policy", "planner_config_id": "plc_x"},
               {"control_source": "planner", "planner_config_id": "plc_x", "record_checkpoint": True}):
        with pytest.raises(ValueError, match="planner"):
            ControlLoop(robot=None, system0=None, policy=None, writer=None, profile={}, settings=None, clock=None,
                        checkpoint=None, **kw)
