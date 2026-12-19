"""The grid: every point in product order, or ``budget`` points spread evenly; deterministic; claims its best."""

from __future__ import annotations

import json

import pytest

from rplat.agent.grid import GridArm, plan, points

S = {"steps": [100, 400, 1600], "lr": [0.001, 0.003]}


def test_points_and_plan():
    pts = points(S)
    assert len(pts) == 6 and pts[0] == {"steps": 100, "lr": 0.001} and pts[-1] == {"steps": 1600, "lr": 0.003}
    assert plan(S, 6) == pts and plan(S, 50) == pts
    assert plan(S, 1) == [pts[2]]
    assert plan(S, 2) == [pts[0], pts[5]] and plan(S, 3) == [pts[0], pts[2], pts[5]]
    assert plan(S, 4) == plan(S, 4)
    for bad in (0, -1, True, 2.0, None):
        with pytest.raises(ValueError):
            plan(S, bad)


def status(rounds, left, base=0.5):
    return {"rounds": rounds, "budget": {"left": left}, "baseline": {"rate": base}}


def test_the_grid_arm_runs_its_plan_then_claims_its_best_or_stops():
    arm = GridArm(S, 2)
    first = json.loads(arm.turn(status([], 2)))
    assert first == {"tool": "run_round_v1", "args": {"config": plan(S, 2)[0], "hypothesis": "grid point 1 of 2"}}
    done = [
        {"index": 0, "config": plan(S, 2)[0], "status": "done", "selection": {"rate": 0.75}},
        {"index": 1, "config": plan(S, 2)[1], "status": "done", "selection": {"rate": 0.75}},
    ]
    assert json.loads(arm.turn(status(done[:1], 1)))["args"]["config"] == plan(S, 2)[1]
    claim = json.loads(arm.turn(status(done, 0)))
    assert claim["tool"] == "claim_gain_v1" and claim["args"]["round"] == 0  # ties: the earliest
    assert json.loads(arm.turn(status(done, 0, base=0.75)))["tool"] == "stop_v1"
    blocked = [{**done[0], "status": "blocked", "selection": None}]
    assert json.loads(arm.turn(status(blocked, 0)))["tool"] == "stop_v1"
