"""Lesson: a sim number is only good inside the scope it was earned in (PLAN.md section 6, sim).

Levels, gates and flags in one place, so a change that loosens any of them fails here by name.
"""

import pytest

from rplat.twin import fidelity as fid
from rplat.twin.gates import GateOrderError, TwinState, contact_gate
from rplat.twin.scene import Scene, SceneError, scene_from_sim6


def test_a_value_nobody_can_trace_is_not_a_scene_value():
    with pytest.raises(SceneError):
        Scene.build("sim6", {"physics.ball.mass_kg": {"value": 0.02}})


def test_a_contact_result_on_unchecked_geometry_is_not_allowed():
    scene = scene_from_sim6()
    with pytest.raises(GateOrderError):
        TwinState().record(contact_gate(scene, [0.1] * 6, [0.1] * 6, 0.05), scene.digest())


def test_a_default_physics_twin_cannot_rank_policies():
    with pytest.raises(fid.VerdictRefused):
        fid.issue_verdict(
            scene_from_sim6(), TwinState(), "state_policy_ranking", task="ball_into_tray", successes=9, n=10, hard=False
        )


def test_a_perfect_score_on_a_hard_task_is_not_accepted():
    with pytest.raises(fid.TooGoodToBeTrue):
        fid.issue_verdict(
            scene_from_sim6(),
            TwinState(),
            "scripted_baseline_smoke",
            task="ball_into_tray",
            successes=30,
            n=30,
            reference_rate=0.5,
        )
