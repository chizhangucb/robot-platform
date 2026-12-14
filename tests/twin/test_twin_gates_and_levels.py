"""B08: gates in order, fidelity computed from evidence, verdicts scoped to the level."""
import numpy as np
import pytest
from b08_helpers import upgrade

from rplat.twin import fidelity as fid
from rplat.twin import gates
from rplat.twin.gates import GateOrderError, TwinState

GOOD_GEOM = {"geometry.ball.radius_m": 0.0205}


def run_all(scene, state, image=True):
    d = scene.digest()
    state.record(gates.geometry_gate(scene, GOOD_GEOM, 0.002), d)
    state.record(gates.contact_gate([0.1] * 6, [0.101] * 6, 0.01), d)
    if image:
        img = np.full((4, 4, 3), 100, np.uint8)
        state.record(gates.image_gate({"overhead": (img, img + 2)}, 0.05, ["overhead"]), d)


def test_gates_cannot_be_skipped_out_of_order(sim6_scene):
    s, d = TwinState(), sim6_scene.digest()
    with pytest.raises(GateOrderError, match="contact gate needs the geometry gate"):
        s.record(gates.contact_gate([1] * 6, [1] * 6, 0.1), d)
    with pytest.raises(GateOrderError, match="image gate needs the geometry"):
        s.can_run("image", d)
    s.record(gates.geometry_gate(sim6_scene, GOOD_GEOM, 0.002), d)
    with pytest.raises(GateOrderError, match="image gate needs the contact"):
        s.can_run("image", d)
    assert s.passed_gates(d) == ("geometry",)


def test_a_failed_gate_blocks_the_next_and_a_rerun_drops_later_gates(sim6_scene):
    s, d = TwinState(), sim6_scene.digest()
    s.record(gates.geometry_gate(sim6_scene, {"geometry.ball.radius_m": 0.05}, 0.002), d)
    assert not s.passed("geometry", d)
    with pytest.raises(GateOrderError):
        s.can_run("contact", d)
    run_all(sim6_scene, s, image=False)
    assert s.passed_gates(d) == ("geometry", "contact")
    s.record(gates.geometry_gate(sim6_scene, GOOD_GEOM, 0.002), d)  # re-run drops contact
    assert s.passed_gates(d) == ("geometry",)


def test_a_changed_scene_makes_every_gate_stale(sim6_scene):
    s = TwinState()
    run_all(sim6_scene, s)
    changed = sim6_scene.with_value("geometry.ball.radius_m", 0.0205, "measured", "ruler")
    assert s.passed_gates(changed.digest()) == ()
    assert s.stale_gates(changed.digest()) == ("geometry", "contact", "image")


def test_gate_evidence_is_checked():
    with pytest.raises(gates.GateError):
        gates.contact_gate([1, 2], [1], 0.1)
    with pytest.raises(gates.GateError):
        gates.contact_gate([1.0], [float("nan")], 0.1)
    with pytest.raises(gates.GateError):
        gates.geometry_gate(None, {}, 0.1)
    assert not gates.contact_gate([1] * 3, [1] * 3, 0.1).passed  # too few samples
    img = np.zeros((4, 4, 3), np.uint8)
    assert not gates.image_gate({"overhead": (img, img)}, 0.1, ["overhead", "wrist"]).passed  # wrist view missing
    assert not gates.image_gate({"overhead": (img, img + 200)}, 0.1).passed


def test_sim6_scene_is_l1_and_what_each_level_needs(sim6_scene):
    a = fid.assess(sim6_scene, TwinState())
    assert a.level == "L1" and a.gates_passed == ()
    assert any("geometry gate not passed" in x for x in a.blockers["L2"])


def test_l2_needs_both_the_evidence_and_the_gates(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    assert fid.assess(l2, TwinState()).level == "L1"  # sources are good, gates not run
    s = TwinState()
    run_all(l2, s, image=False)
    # the geometry reference key exists in the upgraded scene
    assert fid.assess(l2, s).level == "L2"
    assert fid.assess(sim6_scene, s).level == "L1"  # gates belong to the other scene


def test_l3_needs_identified_physics_visuals_and_the_image_gate(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    s = TwinState()
    run_all(l2, s)
    assert fid.assess(l2, s).level == "L2"  # image gate passed but no visual values, physics not identified
    l3 = upgrade(sim6_scene, "L3")
    s3 = TwinState()
    run_all(l3, s3)
    assert fid.assess(l3, s3).level == "L3"
    s3b = TwinState()
    run_all(l3, s3b, image=False)
    assert fid.assess(l3, s3b).level == "L2"


def test_a_verdict_above_the_twins_level_is_refused(sim6_scene):
    a = fid.assess(sim6_scene, TwinState())
    v = fid.issue_verdict(a, "scripted_baseline_smoke", task="ball_into_tray", successes=5, n=10, hard=True)
    assert v.twin_level == "L1" and v.accepted and "L1" in v.scope and "not valid for promotion" in v.scope
    with pytest.raises(fid.VerdictRefused, match="needs a twin at L2"):
        fid.issue_verdict(a, "contact_outcome", task="ball_into_tray", successes=5, n=10)
    with pytest.raises(fid.VerdictRefused, match="no twin level"):
        fid.issue_verdict(a, "promotion", task="t", successes=5, n=10)
    with pytest.raises(fid.VerdictRefused, match="unknown decision"):
        fid.issue_verdict(a, "vibes", task="t", successes=5, n=10)


def test_no_level_may_promote(sim6_scene):
    l3 = upgrade(sim6_scene, "L3")
    s = TwinState()
    run_all(l3, s)
    a = fid.assess(l3, s)
    assert a.level == "L3" and fid.issue_verdict(a, "image_policy_ranking", task="t", successes=3, n=10).accepted
    for d in fid.NEEDS_REAL_TRIALS:
        with pytest.raises(fid.VerdictRefused):
            fid.issue_verdict(a, d, task="t", successes=3, n=10)
    assert not any(fid.may_decide("L3")[d] for d in fid.NEEDS_REAL_TRIALS)


def test_perfect_result_on_a_hard_task_is_flagged(sim6_scene):
    a = fid.assess(sim6_scene, TwinState())
    v = fid.issue_verdict(a, "scripted_baseline_smoke", task="t", successes=20, n=20, hard=True)
    assert v.flags == ("perfect_on_hard_task",) and not v.accepted
    v = fid.issue_verdict(a, "scripted_baseline_smoke", task="t", successes=20, n=20, reference_rate=0.55)
    assert "perfect_on_hard_task" in v.flags and "far_above_reference" in v.flags
    v = fid.issue_verdict(a, "scripted_baseline_smoke", task="t", successes=20, n=20)
    assert v.flags == ("perfect_hardness_unknown",)
    easy = fid.issue_verdict(a, "scripted_baseline_smoke", task="t", successes=20, n=20, hard=False)
    assert easy.accepted
    assert fid.issue_verdict(a, "scripted_baseline_smoke", task="t", successes=19, n=20, hard=True).accepted
    assert fid.issue_verdict(a, "scripted_baseline_smoke", task="t", successes=3, n=3, hard=True).accepted  # too few to say
