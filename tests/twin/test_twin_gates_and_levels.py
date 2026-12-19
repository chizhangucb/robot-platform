"""B08: gates in order, fidelity computed from evidence, verdicts scoped to the level."""

import numpy as np
import pytest
from b08_helpers import good_geom, run_all, upgrade

from rplat.twin import fidelity as fid
from rplat.twin import gates
from rplat.twin.gates import GateOrderError, TwinState


def test_gates_cannot_be_skipped_out_of_order(sim6_scene):
    s, d = TwinState(), sim6_scene.digest()
    with pytest.raises(GateOrderError, match="contact gate needs the geometry gate"):
        s.record(gates.contact_gate(sim6_scene, [1] * 6, [1] * 6, 0.05), d)
    with pytest.raises(GateOrderError, match="image gate needs the geometry"):
        s.can_run("image", d)
    s.record(gates.geometry_gate(sim6_scene, good_geom(sim6_scene), 0.002), d)
    with pytest.raises(GateOrderError, match="image gate needs the contact"):
        s.can_run("image", d)
    assert s.passed_gates(d) == ("geometry",)


def test_a_failed_gate_blocks_the_next_and_a_rerun_drops_later_gates(sim6_scene):
    s, d = TwinState(), sim6_scene.digest()
    s.record(gates.geometry_gate(sim6_scene, good_geom(sim6_scene, 0.05), 0.002), d)
    assert not s.passed("geometry", d)
    with pytest.raises(GateOrderError):
        s.can_run("contact", d)
    run_all(sim6_scene, s, image=False)
    assert s.passed_gates(d) == ("geometry", "contact")
    s.record(gates.geometry_gate(sim6_scene, good_geom(sim6_scene), 0.002), d)  # re-run drops contact
    assert s.passed_gates(d) == ("geometry",)


def test_a_changed_scene_makes_every_gate_stale(sim6_scene):
    s = TwinState()
    run_all(sim6_scene, s)
    changed = sim6_scene.with_value("geometry.ball.radius_m", 0.0205, "asset", "ruler")
    assert s.passed_gates(changed.digest()) == ()
    assert s.stale_gates(changed.digest()) == ("geometry", "contact", "image")


def test_gate_evidence_is_checked(sim6_scene):
    with pytest.raises(gates.GateError):
        gates.contact_gate(sim6_scene, [1, 2], [1], 0.05)
    with pytest.raises(gates.GateError):
        gates.contact_gate(sim6_scene, [1.0], [float("nan")], 0.05)
    with pytest.raises(gates.GateError):
        gates.geometry_gate(sim6_scene, {}, 0.001)
    assert not gates.contact_gate(sim6_scene, [1] * 3, [1] * 3, 0.05).passed  # too few samples
    img = np.zeros((4, 4, 3), np.uint8)
    assert not gates.image_gate(
        sim6_scene, {"overhead": (img, img)}, 0.1, ["overhead", "wrist"]
    ).passed  # wrist missing
    assert not gates.image_gate(sim6_scene, {"overhead": (img, img + 200)}, 0.1, ["overhead"]).passed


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
    st = TwinState()
    v = fid.issue_verdict(
        sim6_scene, st, "scripted_baseline_smoke", task="ball_into_tray", successes=5, n=10, hard=True
    )
    assert v.twin_level == "L1" and "L1" in v.scope and "not valid for promotion" in v.scope
    with pytest.raises(fid.VerdictRefused, match="needs a twin at L2"):
        fid.issue_verdict(sim6_scene, st, "contact_outcome", task="ball_into_tray", successes=5, n=10)
    with pytest.raises(fid.VerdictRefused, match="no twin level"):
        fid.issue_verdict(sim6_scene, st, "promotion", task="t", successes=5, n=10)
    with pytest.raises(fid.VerdictRefused, match="unknown decision"):
        fid.issue_verdict(sim6_scene, st, "vibes", task="t", successes=5, n=10)


def test_no_level_may_promote(sim6_scene):
    l3 = upgrade(sim6_scene, "L3")
    s = TwinState()
    run_all(l3, s)
    v = fid.issue_verdict(l3, s, "image_policy_ranking", task="t", successes=3, n=10, hard=True)
    assert v.twin_level == "L3"
    for d in fid.NEEDS_REAL_TRIALS:
        with pytest.raises(fid.VerdictRefused):
            fid.issue_verdict(l3, s, d, task="t", successes=3, n=10)
    assert not any(fid.may_decide("L3")[d] for d in fid.NEEDS_REAL_TRIALS)


def test_a_flagged_result_is_refused_not_just_marked(sim6_scene):
    st = TwinState()
    kw = dict(task="t", successes=20, n=20)
    with pytest.raises(fid.TooGoodToBeTrue, match="perfect_on_hard_task"):
        fid.issue_verdict(sim6_scene, st, "scripted_baseline_smoke", hard=True, **kw)
    with pytest.raises(fid.TooGoodToBeTrue, match="far_above_reference"):
        fid.issue_verdict(sim6_scene, st, "scripted_baseline_smoke", reference_rate=0.55, **kw)
    # leaving out the reference rate does not silence it, and hard=False alone does not either
    with pytest.raises(fid.TooGoodToBeTrue, match="perfect_hardness_unknown"):
        fid.issue_verdict(sim6_scene, st, "scripted_baseline_smoke", **kw)
    with pytest.raises(fid.TooGoodToBeTrue, match="perfect_hardness_unknown"):
        fid.issue_verdict(sim6_scene, st, "scripted_baseline_smoke", hard=False, **kw)
    # saying "not hard" against a low reference rate is a contradiction the reference wins
    with pytest.raises(fid.TooGoodToBeTrue):
        fid.issue_verdict(sim6_scene, st, "scripted_baseline_smoke", hard=False, reference_rate=0.1, **kw)
    assert fid.issue_verdict(sim6_scene, st, "scripted_baseline_smoke", reference_rate=0.97, **kw).flags == ()
    assert fid.issue_verdict(sim6_scene, st, "scripted_baseline_smoke", task="t", successes=19, n=20, hard=True)
    assert fid.too_good_flags(4, 4, hard=True) == ("perfect_on_hard_task",)
    assert fid.too_good_flags(2, 2, hard=True) == ("perfect_on_hard_task",)  # few trials do not excuse it


def test_the_verdict_assesses_the_scene_itself(sim6_scene):
    """A caller cannot hand in a level: it is recomputed from the scene and the gate record."""
    with pytest.raises(fid.VerdictRefused, match="needs a twin at L3"):
        fid.issue_verdict(sim6_scene, TwinState(), "cotraining_data", task="t", successes=5, n=9, hard=True)
