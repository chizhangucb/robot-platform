"""B08 PR 29 round 4: each reviewer repro is a test, then the rest of its class.

Coverage is derived from the scene and the base manifest, never read from a stored result; image elements are checked
before conversion; NumPy numbers are numbers everywhere (one shared check); blank names are refused.
"""

import json

import numpy as np
import pytest
from b08_helpers import good_geom, run_all, upgrade

from rplat.twin import _num
from rplat.twin import fidelity as fid
from rplat.twin import gates
from rplat.twin.gates import GateError, GateResult, TwinState
from rplat.twin.scene import Scene, SceneError

CAMS = ("front", "overhead", "wrist")


def _l3(sim6_scene):
    l3 = upgrade(sim6_scene, "L3")
    st = TwinState()
    run_all(l3, st)
    assert fid.assess(l3, st).level == "L3"
    return l3, json.loads(st.to_json())


def _cut(rec, gate, keep):
    """Cut a saved result down to ``keep`` compared items, with every aggregate made to match."""
    r = rec["results"][gate]["result"]
    errors = {k: r["detail"]["errors"][k] for k in keep}
    r["detail"]["errors"] = errors
    r["n"] = len(errors)
    r["value"] = max(errors.values())
    return rec


# ------------------------------------------------------------ 1. coverage is derived


def test_repro1_cut_geometry_and_image_records_do_not_reach_l3(sim6_scene):
    l3, rec = _l3(sim6_scene)
    _cut(rec, "geometry", ["geometry.ball.radius_m"])
    _cut(rec, "image", ["overhead"])
    loaded = TwinState.from_json(json.dumps(rec))  # self-consistent, so it loads
    assert loaded.passed_gates(l3.digest()) == gates.GATES  # stored passes say all three
    a = fid.assess(l3, loaded)
    assert a.level == "L1" and a.gates_passed == ()
    with pytest.raises(fid.VerdictRefused):
        fid.issue_verdict(l3, loaded, "image_policy_ranking", task="t", successes=1, n=2)


def test_repro1_one_missing_camera_drops_only_the_image_gate(sim6_scene):
    l3, rec = _l3(sim6_scene)
    _cut(rec, "image", ["overhead", "front"])
    loaded = TwinState.from_json(json.dumps(rec))
    a = fid.assess(l3, loaded)
    assert a.gates_passed == ("geometry", "contact") and a.level == "L2"


def test_coverage_comes_from_the_manifest_and_the_scene(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    assert gates.required("geometry", sim6_scene) == {k for k in sim6_scene.values if k.startswith("geometry.")}
    assert gates.required("image", sim6_scene) == set(CAMS)
    extra = l2.with_value("geometry.shelf.pos_m", [0.1, 0.2, 0.3], "measured", "tape")
    assert "geometry.shelf.pos_m" in gates.required("geometry", extra)
    cam = l2.with_value("cameras.side.fovy_deg", 60.0, "calibration", "cal")
    assert "side" in gates.required("image", cam)


def test_an_l1_geometry_gate_still_covers_the_manifest(sim6_scene):
    """Rank 1 values are compared too when the manifest names them: one key does not pass the gate."""
    r = gates.geometry_gate(sim6_scene, {"geometry.ball.radius_m": 0.02}, 0.001)
    assert not r.passed and len(r.detail["uncovered"]) == len(sim6_scene.section("geometry")) - 1
    assert gates.geometry_gate(sim6_scene, good_geom(sim6_scene, off=0), 0.001).passed


def test_a_hand_built_result_that_covers_too_little_does_not_hold(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    d = l2.digest()
    thin = GateResult(
        "geometry",
        d,
        True,
        "max abs error",
        0.0,
        0.001,
        1,
        {"errors": {"geometry.ball.radius_m": 0.0}, "missing": [], "uncovered": []},
    )
    st = TwinState()
    st.record(thin, d)
    st.record(gates.contact_gate(l2, [0] * 5, [0] * 5, 0.01), d)
    assert st.held_gates(l2) == () and fid.assess(l2, st).level == "L1"


def test_a_compared_key_the_scene_lacks_does_not_count(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    st = TwinState()
    run_all(l2, st, image=False)
    rec = json.loads(st.to_json())
    rec["results"]["geometry"]["result"]["detail"]["errors"]["geometry.ghost.pos_m"] = 0.0
    rec["results"]["geometry"]["result"]["n"] += 1
    assert TwinState.from_json(json.dumps(rec)).held_gates(l2) == ()


# ------------------------------------------------------------ 2. image elements


@pytest.mark.parametrize(
    "bad",
    [
        [[False, 0.0]],
        [[0.0, np.bool_(True)]],
        [[0.0, "0"]],
        np.array([[0.0, True]], dtype=object),
        np.array([[0.0, 0.5]], dtype=object),
        np.zeros((2, 2), bool),
        np.array([["a", "b"]]),
    ],
)
def test_repro2_boolean_and_text_pixels_are_refused(sim6_scene, bad):
    with pytest.raises(GateError, match="must be numbers"):
        gates.image_gate(sim6_scene, {c: (bad, bad) for c in CAMS}, 0.05)


def test_plain_number_lists_and_float_images_are_still_pixels(sim6_scene):
    assert gates.image_gate(sim6_scene, {c: ([[0.0, 0.5]], [[0.0, 0.5]]) for c in CAMS}, 0.05).passed
    for dt in (np.float16, np.float32, np.float64):
        a = np.linspace(0, 1, 20, dtype=dt).reshape(4, 5)
        assert gates.image_gate(sim6_scene, {c: (a, a) for c in CAMS}, 0.05).passed


# ------------------------------------------------------------ 3. one shared number check


def test_repro3_numpy_numbers_are_accepted(sim6_scene):
    r = gates.contact_gate(sim6_scene, [0] * 5, [0] * 5, np.float32(0.01))
    assert r.passed and type(r.tolerance) is float
    r = gates.contact_gate(sim6_scene, [0] * 5, [0] * 5, 0.01, np.int64(5))
    assert r.passed and type(r.detail["min_samples"]) is int
    v = fid.issue_verdict(
        sim6_scene,
        TwinState(),
        "reachability",
        task="t",
        successes=np.int64(1),
        n=np.int64(2),
        reference_rate=np.float32(0.5),
    )
    assert v.accepted and type(v.successes) is int and type(v.n) is int
    json.dumps(v.to_dict())
    assert fid.too_good_flags(np.int32(1), np.uint8(2), reference_rate=np.float64(0.5)) == ()
    assert gates.geometry_gate(sim6_scene, good_geom(sim6_scene, off=0), np.float64(0.001)).passed


@pytest.mark.parametrize("x", [True, False, np.bool_(True), "1", "0.5", None, [1], 1 + 0j])
def test_the_shared_check_refuses_bools_text_and_others(x):
    assert not _num.is_number(x) and not _num.is_whole(x) and _num.finite(x) is None


@pytest.mark.parametrize("x", [1, 1.5, np.int8(1), np.uint64(1), np.float16(0.5), np.float32(0.5), np.float64(0.5)])
def test_the_shared_check_accepts_python_and_numpy_numbers(x):
    assert _num.is_number(x) and _num.finite(x) is not None and type(_num.finite(x)) is float


def test_whole_numbers_take_ints_only(sim6_scene):
    for x in (np.float64(5.0), 5.0, np.bool_(True)):
        with pytest.raises(GateError, match="min_samples"):
            gates.contact_gate(sim6_scene, [0] * 5, [0] * 5, 0.01, x)
        with pytest.raises(fid.VerdictRefused, match="whole numbers"):
            fid.too_good_flags(1, x)
    for x in (np.bool_(False), "0.01"):
        with pytest.raises(GateError, match="tolerance"):
            gates.contact_gate(sim6_scene, [0] * 5, [0] * 5, x)
        with pytest.raises(fid.VerdictRefused, match="reference rate"):
            fid.too_good_flags(1, 2, reference_rate=x)


def test_a_result_with_numpy_numbers_saves_as_json(sim6_scene):
    d = sim6_scene.digest()
    r = GateResult(
        "contact",
        d,
        True,
        "rms residual",
        np.float32(0.0),
        np.float32(0.01),
        np.int64(5),
        {"min_samples": np.int64(5), "enough_samples": True},
    )
    st = TwinState()
    st.record(gates.geometry_gate(sim6_scene, good_geom(sim6_scene, off=0), 0.001), d)
    st.record(r, d)
    assert TwinState.from_json(st.to_json()).passed_gates(d) == ("geometry", "contact")


# ------------------------------------------------------------ 4. names


@pytest.mark.parametrize(
    "field,value",
    [("twin_of", "   "), ("twin_of", ""), ("twin_of", None), ("task", " \t"), ("twin_id", "  "), ("twin_id", "")],
)
def test_repro4_blank_names_are_refused(field, value):
    base = dict(
        decision="pipeline_check",
        required_level="L1",
        twin_id=None,
        twin_of="sim6",
        twin_level="L1",
        scene_digest="a" * 64,
        gates_passed=(),
        task="t",
        successes=1,
        n=2,
    )
    with pytest.raises(fid.VerdictRefused):
        fid.SimVerdict(**{**base, field: value})


def test_names_are_stored_stripped(sim6_scene):
    v = fid.issue_verdict(sim6_scene, TwinState(), "reachability", task="  reach  ", successes=1, n=2)
    assert v.task == "reach"
    v = fid.SimVerdict("pipeline_check", "L1", None, " sim6 ", "L1", "a" * 64, [], "t", 1, 2)
    assert v.twin_of == "sim6" and v.gates_passed == ()
    with pytest.raises(SceneError):
        Scene.build("   ", {})
