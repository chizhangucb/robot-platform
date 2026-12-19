"""B08 PR 29 round 3: each reviewer repro is a test, then the rest of its class.

A saved gate pass is re-derived from its per-item numbers; types are checked before anything converts them; each
base key keeps its pinned shape; a verdict carries the digest and gates its level needs; dark 16-bit images are valid.
"""

import json

import numpy as np
import pytest
from b08_helpers import good_geom, run_all, upgrade
from PIL import Image

from rplat.cli.twin import _load_png
from rplat.twin import fidelity as fid
from rplat.twin import gates
from rplat.twin.gates import GateError, TwinState
from rplat.twin.scene import Scene, SceneError, base_shapes, scene_from_sim6

NAN = float("nan")
CAMS = ("overhead", "front", "wrist")


def _at_l2(scene):
    st, d = TwinState(), scene.digest()
    st.record(gates.geometry_gate(scene, good_geom(scene, off=0), 0.001), d)
    st.record(gates.contact_gate(scene, [0] * 5, [0] * 5, 0.01), d)
    return st


# ------------------------------------------------------------ 1. saved per-item errors


def _l3_record(sim6_scene):
    l3 = upgrade(sim6_scene, "L3")
    st = TwinState()
    run_all(l3, st)
    assert fid.assess(l3, st).level == "L3"
    return l3, json.loads(st.to_json())


def _load(rec):
    return TwinState.from_json(json.dumps(rec))


def test_repro1_corrupt_per_view_errors_cannot_pass_a_saved_image_gate(sim6_scene):
    l3, rec = _l3_record(sim6_scene)
    rec["results"]["image"]["result"]["detail"]["errors"]["front"] = NAN
    rec["results"]["image"]["result"]["detail"]["errors"]["wrist"] = 1.0
    with pytest.raises(GateError):
        _load(rec)


@pytest.mark.parametrize(
    "gate,path,value",
    [
        ("image", ("errors", "wrist"), 1.0),  # over tolerance, value left alone
        ("image", ("errors", "wrist"), NAN),
        ("image", ("errors", "wrist"), -0.1),
        ("image", ("errors", "wrist"), True),
        ("image", ("errors",), {}),
        ("image", ("missing",), ["side"]),
        ("geometry", ("errors", "geometry.ball.radius_m"), 0.5),
        ("geometry", ("errors", "geometry.ball.radius_m"), "0"),
        ("geometry", ("uncovered",), ["geometry.ball.radius_m"]),
        ("geometry", ("missing",), ["geometry.extra"]),
        ("contact", ("enough_samples",), False),
        ("contact", ("min_samples",), 1),
        ("contact", ("min_samples",), 100),
    ],
)
def test_a_saved_pass_is_re_derived_from_its_detail(sim6_scene, gate, path, value):
    _, rec = _l3_record(sim6_scene)
    target = rec["results"][gate]["result"]["detail"]
    for p in path[:-1]:
        target = target[p]
    target[path[-1]] = value
    with pytest.raises(GateError):
        _load(rec)


@pytest.mark.parametrize("field,value", [("value", 0.0), ("n", 7), ("passed", False), ("metric", "vibes")])
def test_a_saved_result_must_match_its_detail_either_way(sim6_scene, field, value):
    _, rec = _l3_record(sim6_scene)
    rec["results"]["geometry"]["result"][field] = value
    with pytest.raises(GateError, match="does not match|metric"):
        _load(rec)


def test_extra_detail_keys_are_refused(sim6_scene):
    _, rec = _l3_record(sim6_scene)
    rec["results"]["image"]["result"]["detail"]["override"] = True
    with pytest.raises(GateError, match="exactly"):
        _load(rec)


def test_a_record_written_by_the_gates_loads_unchanged(sim6_scene):
    l3, rec = _l3_record(sim6_scene)
    assert fid.assess(l3, _load(rec)).level == "L3"


# ------------------------------------------------------------ 2. dark native 16-bit images


@pytest.mark.parametrize("pixel", [0, 100, 255])
def test_repro2_dark_16_bit_pngs_are_valid(tmp_path, sim6_scene, pixel):
    path = tmp_path / "dark16.png"
    Image.fromarray(np.full((4, 4), pixel, np.uint16)).save(path)
    px = _load_png(str(path))
    assert px.dtype == np.uint16
    assert gates.image_gate(sim6_scene, {c: (px, px) for c in CAMS}, 0.05).passed


# ------------------------------------------------------------ 3. types before conversion


@pytest.mark.parametrize(
    "key,value",
    [
        ("physics.gravity_mps2", [True, False, True]),
        ("cameras.front.pos_m", ["0", "0", "0"]),
        ("cameras.front.pos_m", [0.0, "0", 0.0]),
        ("geometry.table.pos_m", [0.1, np.bool_(True), 0.0]),
        ("geometry.ball.radius_m", np.bool_(True)),
        ("geometry.ball.radius_m", True),
        ("visual.splat.digest", True),
    ],
)
def test_repro3_booleans_and_text_are_refused_before_conversion(sim6_scene, key, value):
    with pytest.raises(SceneError):
        upgrade(sim6_scene, "L2").with_value(key, value, "measured", "x")


def test_numpy_numbers_are_numbers(sim6_scene):
    s = sim6_scene.with_value(
        "geometry.table.pos_m", [np.float32(0.15), np.int64(0), np.float64(-0.01)], "measured", "x"
    )
    assert s.get("geometry.table.pos_m") == pytest.approx((0.15, 0, -0.01))


def test_repro3_mixed_boolean_contact_evidence_is_refused(sim6_scene):
    for p in (
        [False, 0, 0, 0, 0],
        [0, 0, 0, 0, np.bool_(False)],
        np.array([0, 0, 0, 0, True], dtype=object),
        [0, 0, 0, 0, "0"],
        np.array([0, 0, 0, 0, "0"], dtype=object),
        np.zeros(5, bool),
    ):
        with pytest.raises(GateError, match="must be numbers"):
            gates.contact_gate(sim6_scene, p, [0] * 5, 0.01)
    assert gates.contact_gate(sim6_scene, np.zeros(5, np.int32), np.zeros(5), 0.01).passed


def test_geometry_measurements_refuse_booleans_and_text(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    ref = good_geom(l2, off=0)
    for bad in ([True, 0.05, -0.01], ["0.15", "0.05", "-0.01"], np.array([0.15, True, -0.01], dtype=object)):
        with pytest.raises(GateError):
            gates.geometry_gate(l2, {**ref, "geometry.table.pos_m": bad}, 0.001)


# ------------------------------------------------------------ 4. pinned shapes


def test_the_manifest_pins_each_keys_shape_from_the_station_scene(sim6_scene):
    want = {k: (len(v.value) if isinstance(v.value, tuple) else 0) for k, v in sim6_scene.values.items()}
    assert base_shapes("sim6") == want


@pytest.mark.parametrize(
    "key,value",
    [
        ("geometry.table.pos_m", 0),  # 3-vector cut to a scalar
        ("geometry.table.pos_m", [0.15, 0.05]),  # 3-vector cut to two
        ("geometry.table.pos_m", [0.15, 0.05, 0.0, 1.0]),  # one too many
        ("geometry.ball.radius_m", [0.02]),  # scalar made a list
        ("physics.gravity_mps2", -9.81),
    ],
)
def test_repro4_a_base_key_keeps_its_shape(sim6_scene, key, value):
    with pytest.raises(SceneError, match="expected"):
        upgrade(sim6_scene, "L2").with_value(key, value, "measured", "x")


def test_a_shape_change_in_scene_yaml_is_refused_on_load(sim6_scene, tmp_path):
    text = sim6_scene.to_yaml().replace(
        "geometry.table.pos_m:\n    value:\n    - 0.15\n    - 0.05\n    - -0.01\n",
        "geometry.table.pos_m:\n    value: 0\n",
    )
    assert "geometry.table.pos_m:\n    value: 0\n" in text
    with pytest.raises(SceneError, match="expected a list of 3 numbers"):
        Scene.from_yaml(text)


# ------------------------------------------------------------ 5. verdict evidence


def test_repro5_a_hand_built_verdict_needs_its_digest_and_gates():
    with pytest.raises(fid.VerdictRefused):
        fid.SimVerdict("image_policy_ranking", "L3", None, "sim6", "L3", "", (), "t", 1, 2)


def test_a_verdict_carries_the_gates_its_level_requires(sim6_scene):
    d = sim6_scene.digest()
    base = dict(
        decision="contact_outcome",
        required_level="L2",
        twin_id=None,
        twin_of="sim6",
        twin_level="L2",
        scene_digest=d,
        gates_passed=("geometry", "contact"),
        task="t",
        successes=1,
        n=2,
    )
    fid.SimVerdict(**base)
    for bad in (
        dict(gates_passed=()),
        dict(gates_passed=("geometry",)),
        dict(gates_passed=("contact", "geometry")),
        dict(gates_passed=("geometry", "image")),
        dict(gates_passed="geometry,contact"),
        dict(scene_digest=""),
        dict(scene_digest="x" * 64),
        dict(twin_of=""),
        dict(twin_level="L3", gates_passed=("geometry", "contact")),
    ):
        with pytest.raises(fid.VerdictRefused):
            fid.SimVerdict(**{**base, **bad})
    fid.SimVerdict(
        **{**base, "decision": "pipeline_check", "required_level": "L1", "twin_level": "L1", "gates_passed": ()}
    )


def test_issued_verdicts_still_build(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    v = fid.issue_verdict(l2, _at_l2(l2), "contact_outcome", task="t", successes=1, n=2)
    assert v.accepted and v.gates_passed == ("geometry", "contact")
    assert fid.assess(scene_from_sim6(), TwinState()).level == "L1"
