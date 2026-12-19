"""B08: scene.yaml, where every value has a source."""

import pytest

from rplat.twin.scene import SOURCE_TAGS, Scene, SceneError


def test_sim6_scene_has_a_source_on_every_value(sim6_scene):
    assert len(sim6_scene.values) > 30
    assert all(v.source.tag in SOURCE_TAGS and v.source.ref for v in sim6_scene.values.values())
    assert {k.split(".")[0] for k in sim6_scene.values} == {"geometry", "physics", "cameras"}


def test_a_value_with_no_source_is_refused():
    with pytest.raises(SceneError, match=r"geometry\.ball\.radius_m.*no source"):
        Scene.build("sim6", {"geometry.ball.radius_m": {"value": 0.02}})
    with pytest.raises(SceneError, match="no source"):
        Scene.build("sim6", {"geometry.ball.radius_m": {"value": 0.02, "source": None}})
    with pytest.raises(SceneError, match="needs a value and a source"):
        Scene.build("sim6", {"geometry.ball.radius_m": 0.02})


def test_a_source_needs_a_known_tag_and_a_ref():
    with pytest.raises(SceneError, match="unknown source tag"):
        Scene.build("sim6", {"geometry.a": {"value": 1, "source": {"tag": "guess", "ref": "x"}}})
    with pytest.raises(SceneError):
        Scene.build("sim6", {"geometry.a": {"value": 1, "source": {"tag": "asset", "ref": "  "}}})
    with pytest.raises(SceneError, match="finite"):
        Scene.build("sim6", {"geometry.a": {"value": float("nan"), "source": {"tag": "asset", "ref": "x"}}})


def test_keys_need_a_known_section():
    with pytest.raises(SceneError, match="section"):
        Scene.build("sim6", {"ball.radius": {"value": 1, "source": {"tag": "asset", "ref": "x"}}})


def test_yaml_with_a_missing_source_is_refused_on_load(tmp_path):
    p = tmp_path / "scene.yaml"
    p.write_text("twin_of: sim6\nvalues:\n  geometry.ball.radius_m:\n    value: 0.02\n", encoding="utf-8")
    with pytest.raises(SceneError, match="no source"):
        Scene.load(p)


def test_yaml_round_trip_keeps_the_digest(sim6_scene, tmp_path):
    sim6_scene.save(tmp_path / "scene.yaml")
    assert Scene.load(tmp_path / "scene.yaml").digest() == sim6_scene.digest()


def test_changing_a_value_or_its_source_changes_the_digest(sim6_scene):
    a = sim6_scene.with_value("geometry.ball.radius_m", 0.021, "measured", "ruler-1")
    b = sim6_scene.with_value("geometry.ball.radius_m", 0.02, "measured", "ruler-1")
    assert len({sim6_scene.digest(), a.digest(), b.digest()}) == 3
    with pytest.raises(SceneError, match="no source ref"):
        sim6_scene.with_value("geometry.ball.radius_m", 0.021, "measured", "")
