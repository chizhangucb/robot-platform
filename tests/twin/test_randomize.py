"""B09: domain randomization is validated config with a seed; the same seed gives the same samples."""

import numpy as np
import pytest

from rplat.twin.randomize import Randomization, RandomizationError, Range
from rplat.twin.scene import check_value

MASS, FRIC = "physics.ball.mass_kg", "physics.ball.friction"


def cfg(seed=7, **over):
    raw = {
        "seed": seed,
        "ranges": [
            {"key": MASS, "low": 0.8, "high": 1.2, "mode": "scale"},
            {"key": FRIC, "index": 2, "low": 0.01, "high": 0.03},
        ],
    }
    raw.update(over)
    return Randomization.build(raw)


def test_the_same_seed_gives_the_same_samples(sim6_scene):
    assert cfg(7).samples(sim6_scene, 20) == cfg(7).samples(sim6_scene, 20)
    assert cfg(7).samples(sim6_scene, 20) != cfg(8).samples(sim6_scene, 20)


def test_a_sample_does_not_depend_on_how_many_were_asked_for(sim6_scene):
    assert cfg().samples(sim6_scene, 5) == cfg().samples(sim6_scene, 50)[:5]
    assert cfg().sample(sim6_scene, 3) == cfg().samples(sim6_scene, 5)[3]


def test_the_order_ranges_are_written_in_changes_nothing(sim6_scene):
    a = cfg()
    b = Randomization.build({"seed": 7, "ranges": list(reversed(a.to_dict()["ranges"]))})
    assert a == b and a.samples(sim6_scene, 10) == b.samples(sim6_scene, 10)


def test_samples_stay_inside_their_ranges_and_pass_the_scenes_own_checks(sim6_scene):
    base_mass, base_fric = sim6_scene.get(MASS), sim6_scene.get(FRIC)
    for s in cfg().samples(sim6_scene, 200):
        assert base_mass * 0.8 <= s[MASS] <= base_mass * 1.2
        assert 0.01 <= s[FRIC][2] <= 0.03
        assert s[FRIC][:2] == base_fric[:2]  # the other elements are the scene's own
        for k, v in s.items():
            check_value(k, v)
    assert set(s) == {MASS, FRIC}


def test_sampling_does_not_touch_the_scene(sim6_scene):
    d = sim6_scene.digest()
    cfg().samples(sim6_scene, 10)
    assert sim6_scene.digest() == d


def test_two_elements_of_one_list_can_vary_together(sim6_scene):
    c = Randomization.build(
        {
            "seed": 1,
            "ranges": [
                {"key": FRIC, "index": 0, "low": 0.8, "high": 1.5},
                {"key": FRIC, "index": 2, "low": 0.01, "high": 0.03},
            ],
        }
    )
    s = c.sample(sim6_scene, 0)
    assert 0.8 <= s[FRIC][0] <= 1.5 and 0.01 <= s[FRIC][2] <= 0.03 and s[FRIC][1] == sim6_scene.get(FRIC)[1]


def test_yaml_round_trip(sim6_scene, tmp_path):
    c = cfg()
    c.save(tmp_path / "r.yaml")
    assert Randomization.load(tmp_path / "r.yaml") == c
    assert Randomization.from_yaml(c.to_yaml()).samples(sim6_scene, 5) == c.samples(sim6_scene, 5)


def test_numpy_numbers_are_numbers(sim6_scene):
    c = Randomization.build(
        {
            "seed": np.int64(3),
            "ranges": [{"key": MASS, "low": np.float64(0.9), "high": np.float32(1.1), "mode": "scale"}],
        }
    )
    assert len(c.samples(sim6_scene, 3)) == 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, np.bool_(False), "1.0", None])
def test_a_bad_bound_is_refused(bad):
    with pytest.raises(RandomizationError):
        Range(MASS, bad, 2.0, "scale")
    with pytest.raises(RandomizationError):
        Range(MASS, 0.5, bad, "scale")


@pytest.mark.parametrize("seed", [True, np.bool_(True), -1, 1.5, "7", None, float("nan")])
def test_a_bad_seed_is_refused(seed):
    with pytest.raises(RandomizationError, match="seed"):
        Randomization(seed, (Range(MASS, 0.9, 1.1, "scale"),))


@pytest.mark.parametrize(
    "kw",
    [
        {"key": MASS, "low": 1.2, "high": 0.8, "mode": "scale"},  # empty
        {"key": MASS, "low": 1.0, "high": 1.0, "mode": "scale"},
        {"key": MASS, "low": 0.0, "high": 1.0, "mode": "scale"},  # a scale of 0
        {"key": MASS, "low": -0.5, "high": 1.0, "mode": "scale"},
        {"key": MASS, "low": 0.0, "high": 0.1},  # a mass of 0
        {"key": MASS, "low": -0.1, "high": 0.1},
        {"key": FRIC, "low": -0.1, "high": 0.1, "index": 2},
        {"key": "geometry.ball.radius_m", "low": 0.01, "high": 0.03},  # measured, not randomized
        {"key": "visual.splat.digest", "low": 0.0, "high": 1.0},
        {"key": "physics", "low": 0.0, "high": 1.0},
        {"key": MASS, "low": 0.5, "high": 1.0, "mode": "banana"},
        {"key": FRIC, "low": 0.0, "high": 1.0, "index": -1},
        {"key": FRIC, "low": 0.0, "high": 1.0, "index": True},
        {"key": 5, "low": 0.0, "high": 1.0},
    ],
)
def test_a_bad_range_is_refused(kw):
    with pytest.raises(RandomizationError):
        Range(**kw)


def test_a_bad_config_is_refused():
    for raw in (
        {"seed": 1},
        {"seed": 1, "ranges": []},
        {"seed": 1, "ranges": "x"},
        {"seed": 1, "ranges": [{"key": MASS}]},
        {"seed": 1, "ranges": [{"key": MASS, "low": 0.9, "high": 1.1, "extra": 1}]},
        [],
        None,
        {"seed": 1, "ranges": [{"key": MASS, "low": 0.9, "high": 1.1}] * 2},
        {"seed": 1, "ranges": [], "more": 1},
    ):
        with pytest.raises(RandomizationError):
            Randomization.build(raw)
    with pytest.raises(RandomizationError):
        Randomization.from_yaml("seed: [1")
    with pytest.raises(RandomizationError):
        Randomization.load("/nonexistent/r.yaml")


def test_a_range_the_scene_cannot_use_is_refused_when_checked(sim6_scene):
    with pytest.raises(RandomizationError, match="no physics.ball.nope"):
        Randomization.build({"seed": 1, "ranges": [{"key": "physics.ball.nope", "low": 0.0, "high": 1.0}]}).samples(
            sim6_scene, 1
        )
    with pytest.raises(RandomizationError, match="list"):
        Randomization.build({"seed": 1, "ranges": [{"key": FRIC, "low": 0.0, "high": 1.0}]}).samples(sim6_scene, 1)
    with pytest.raises(RandomizationError, match="no element"):
        Randomization.build({"seed": 1, "ranges": [{"key": FRIC, "index": 9, "low": 0.0, "high": 1.0}]}).samples(
            sim6_scene, 1
        )
    with pytest.raises(RandomizationError, match="no element"):
        Randomization.build({"seed": 1, "ranges": [{"key": MASS, "index": 0, "low": 0.01, "high": 1.0}]}).samples(
            sim6_scene, 1
        )


def test_a_bad_sample_request_is_refused(sim6_scene):
    for n in (0, -1, 1.5, True, "3", float("nan"), 10**9):
        with pytest.raises(RandomizationError):
            cfg().samples(sim6_scene, n)
    for i in (-1, 1.5, True, None):
        with pytest.raises(RandomizationError):
            cfg().sample(sim6_scene, i)
