"""B09 review round 1: measured values get into the scene with a source, through the shared number check."""

import numpy as np
import pytest

from rplat.twin.measure import MEASURE_TAGS, MeasureError, measure
from rplat.twin.scene import Scene, SceneError

FRIC, MASS, RAD = "physics.ball.friction", "physics.ball.mass_kg", "geometry.ball.radius_m"


def test_measured_values_carry_their_source(sim6_scene):
    new = measure(sim6_scene, {RAD: 0.021, MASS: 0.03}, "ruler-2026-12-14")
    assert (
        new.get(RAD) == 0.021
        and new.values[RAD].source.tag == "measured"
        and new.values[RAD].source.ref == "ruler-2026-12-14"
    )
    assert new.values[MASS].source.rank == 2
    assert sim6_scene.get(RAD) == 0.02  # the original is untouched


def test_one_element_keeps_its_own_source_and_the_value_is_the_weakest(sim6_scene):
    new = measure(sim6_scene, {f"{FRIC}[0]": 1.1, f"{FRIC}[1]": 0.004}, "bench")
    v = new.values[FRIC]
    assert v.value[0] == 1.1 and v.value[2] == sim6_scene.get(FRIC)[2]
    assert v.element_source(0).tag == "measured" and v.element_source(2).tag == "default" and v.source.tag == "default"
    both = measure(new, {f"{FRIC}[2]": 0.015}, "bench")
    assert both.values[FRIC].source.tag == "measured" and both.values[FRIC].source.rank == 2


def test_numpy_numbers_are_numbers(sim6_scene):
    new = measure(
        sim6_scene, {RAD: np.float64(0.021), "geometry.table.pos_m": np.array([0.15, 0.05, -0.01]).tolist()}, "r"
    )
    assert new.get(RAD) == 0.021


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, np.bool_(True), "0.02", None, [0.02], -0.02, 0.0])
def test_a_bad_number_is_refused(sim6_scene, bad):
    with pytest.raises(MeasureError):
        measure(sim6_scene, {RAD: bad}, "r")


def test_bad_keys_shapes_tags_refs_are_refused(sim6_scene):
    for vals in (
        {"geometry.nope": 1.0},
        {"geometry.table.pos_m": 0.1},
        {RAD: [0.02, 0.03]},
        {f"{FRIC}[9]": 1.0},
        {f"{RAD}[0]": 1.0},
        {f"{FRIC}[x]": 1.0},
        {"": 1.0},
        {5: 1.0},
        {},
        [],
        None,
        {FRIC: 1.0},
        {FRIC: (1.0, True, 0.1)},
        {"geometry.table.pos_m": (0.1, float("nan"), 0.0)},
    ):
        with pytest.raises(MeasureError):
            measure(sim6_scene, vals, "r")
    for ref in ("", "  ", None, 5):
        with pytest.raises(MeasureError):
            measure(sim6_scene, {RAD: 0.02}, ref)
    for tag in ("identified", "default", "capture", "nope", None):
        with pytest.raises(MeasureError):
            measure(sim6_scene, {RAD: 0.02}, "r", tag)
    assert set(MEASURE_TAGS) == {"measured", "scan", "calibration"}


def test_a_value_listed_twice_is_refused(sim6_scene):
    with pytest.raises(MeasureError, match="twice"):
        measure(sim6_scene, {f"{FRIC}[0]": 1.0, FRIC: (1.0, 0.005, 0.01)}, "r")


def test_it_does_not_overwrite_a_fitted_value(sim6_scene):
    fitted = sim6_scene.with_value(MASS, 0.034, "identified", "sysid:sysid-aaaaaaaaaaaa")
    with pytest.raises(MeasureError, match="identified"):
        measure(fitted, {MASS: 0.03}, "r")
    el = sim6_scene.with_element(FRIC, 2, 0.02, "identified", "sysid:sysid-aaaaaaaaaaaa")
    with pytest.raises(MeasureError, match="identified"):
        measure(el, {f"{FRIC}[2]": 0.02}, "r")
    with pytest.raises(MeasureError, match="identified"):
        measure(el, {FRIC: (1.0, 0.005, 0.02)}, "r")
    assert (
        measure(el, {f"{FRIC}[0]": 1.1}, "r").values[FRIC].element_source(2).tag == "identified"
    )  # the neighbour is fine


def test_all_or_nothing(sim6_scene):
    with pytest.raises(MeasureError):
        measure(sim6_scene, {RAD: 0.021, "geometry.nope": 1.0}, "r")
    assert sim6_scene.get(RAD) == 0.02


def test_with_element_checks(sim6_scene):
    for args in ((MASS, 0, 1.0), (FRIC, 5, 1.0), (FRIC, True, 1.0), (FRIC, "1", 1.0), ("physics.nope", 0, 1.0)):
        with pytest.raises(SceneError):
            sim6_scene.with_element(*args, "measured", "r")
    with pytest.raises(SceneError):
        sim6_scene.with_element(FRIC, 0, 1.0, "nope", "r")
    with pytest.raises(SceneError):
        sim6_scene.with_element(FRIC, 0, 1.0, "measured", "")
    with pytest.raises(SceneError):
        sim6_scene.with_element(FRIC, 0, float("nan"), "measured", "r")
    with pytest.raises(SceneError):
        sim6_scene.with_element(FRIC, 0, -1.0, "measured", "r")  # a friction under 0


def test_elements_must_agree_with_the_value_and_its_weakest_source():
    base = {"value": [1.0, 0.1, 0.1], "source": {"tag": "measured", "ref": "a"}}
    good = {
        **base,
        "source": {"tag": "default", "ref": "b"},
        "elements": [{"tag": "measured", "ref": "a"}, {"tag": "default", "ref": "b"}, {"tag": "measured", "ref": "a"}],
    }
    Scene.build("sim6", {"physics.ball.friction": good})
    for bad in (
        {**good, "elements": good["elements"][:2]},  # wrong length
        {**good, "source": {"tag": "measured", "ref": "a"}},  # the source is not the weakest element
        {**good, "value": 1.0},
    ):  # a scalar with elements
        with pytest.raises(SceneError):
            Scene.build("sim6", {"physics.ball.friction": bad})
