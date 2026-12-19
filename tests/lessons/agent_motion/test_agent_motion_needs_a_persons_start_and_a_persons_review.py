"""Lesson: motion needs a person's start at the bench, and agent motion a person's review.

An artifact runs only on a simulated cell, through System 0, on the cell's own path: there is no new path to an arm.
A real arm is refused before anything moves (a real start is a person's, with a start token at the station, ADR
0005), the agent's own channel gains no verb for motion, and the agent never reviews its own motion."""

import inspect
from dataclasses import replace

import pytest
from _helpers.agent_motion_kit import NO_AGENT, sessions

from rplat.agent import motion as M
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


def test_a_real_arm_is_refused_before_anything_moves(platform, wiring, approved, run, motion_watch):
    with pytest.raises(M.MotionRefused, match="real"):
        run(approved, w=replace(wiring, robot="so101"))
    assert motion_watch.starts == 0 and sessions(platform) == []


def test_no_start_token_reaches_agent_motion():
    """Nothing here can carry a person's start: a run of agent motion takes no token, so on a real device System 0
    would refuse it at its gate even if every check above were bypassed."""
    for fn in (M.run_motion, M.ready, M.submit, M.review):
        assert "token" not in inspect.signature(fn).parameters


def test_the_agents_channel_gains_no_motion_verb():
    from rplat.agent.server import TOOLS

    assert set(TOOLS) == {"cell_status_v1", "list_skills_v1", "plan_task_v1", "run_task_v1", "run_skill_v1"}
    assert not [n for n in TOOLS if "motion" in n]


def test_the_agent_never_reviews_its_own_motion(platform, submit, owner):
    sha = submit()
    with pytest.raises(M.MotionRefused, match="a review is a person's"):
        M.review(platform, sha, member_id=owner, workspace_id=WS, approve=True, env={"RPLAT_AGENT_KEY": "k"})
    with pytest.raises(M.MotionRefused, match="no member"):
        M.review(platform, sha, member_id=None, workspace_id=WS, approve=True, env=NO_AGENT)
