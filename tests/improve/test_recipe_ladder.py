"""A11 recipes as config on rungs 1 to 6 (3 to 6 from C04): a recipe file names its rung, fits its bounds, and is
stored as write-once versions."""

from __future__ import annotations

import copy

import pytest
from a10_kit import WS

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.improve.ladder import PLANNED, RUNGS, UnknownRung, next_rung, rung
from rplat.improve.recipe import RecipeConfig, RecipeRefused, config_of, recipe_id, store_recipe, versions
from rplat.schema import Recipe


def rung1(**over):
    d = copy.deepcopy(dict(RUNGS[0].default_recipe))
    for k, v in over.items():
        if k in d["train"]:
            d["train"][k] = v
        else:
            d[k] = v
    return d


def test_the_ladder_has_rungs_one_to_six_cheapest_first():
    assert [(r.number, r.name) for r in RUNGS] == [
        (1, "bc"),
        (2, "bc_large"),
        (3, "dagger_weighted"),
        (4, "recap_lite"),
        (5, "residual_rl"),
        (6, "distill"),
    ]
    assert RUNGS[0].max_hidden < RUNGS[1].max_hidden and RUNGS[0].max_steps < RUNGS[1].max_steps
    assert [next_rung(r) for r in RUNGS] == [*RUNGS[1:], None]
    assert rung(1) is rung("1") is rung("bc") is RUNGS[0]
    assert rung("recap_lite") is rung(4) is RUNGS[3]
    assert [r.number for r in RUNGS if r.needs_base] == [5, 6]


@pytest.mark.parametrize("which", [0, 7, "dagger", "", None, True, 1.0, "BC", "lerobot policies (ACT first)"])
def test_an_unbuilt_or_unknown_rung_is_refused_by_name(which):
    with pytest.raises(UnknownRung):
        rung(which)


def test_a_planned_rung_names_the_pr_that_builds_it():
    with pytest.raises(UnknownRung, match="B02"):
        rung("lerobot policies (ACT first)")
    assert dict(PLANNED) == {"lerobot policies (ACT first)": "B02"}


def test_each_default_recipe_loads_on_its_rung():
    for r in RUNGS:
        cfg = RecipeConfig.from_dict(dict(r.default_recipe))
        assert cfg.rung is r and cfg.train.trainer == r.trainer


@pytest.mark.parametrize(
    "over,word",
    [
        ({"hidden": [256, 256]}, "layers up to 128"),
        ({"steps": 6000}, "up to 5000 training steps"),
        ({"max_seconds": 301}, "time cap up to 300"),
        ({"rung": 9}, "no rung"),
        ({"rung": "lerobot policies (ACT first)"}, "planned"),
        ({"rung": "recap_lite"}, "runs trainer recap_lite"),
        ({"key": "Bad Key"}, "lowercase"),
        ({"compute": "skypilot"}, "compute"),
        ({"lr": 0.0}, "lr"),
    ],
)
def test_a_recipe_that_does_not_fit_its_rung_or_a10_is_refused(over, word):
    with pytest.raises(RecipeRefused, match=word):
        RecipeConfig.from_dict(rung1(**over))


@pytest.mark.parametrize("drop", ["key", "rung", "train", "execution", "max_seconds"])
def test_every_key_is_stated(drop):
    d = rung1()
    del d[drop]
    with pytest.raises(RecipeRefused):
        RecipeConfig.from_dict(d)


def test_unknown_keys_are_refused():
    with pytest.raises(RecipeRefused, match="unknown"):
        RecipeConfig.from_dict({**rung1(), "approve_spend": True})


def test_the_same_recipe_on_rung_two_is_allowed_bigger():
    cfg = RecipeConfig.from_dict(rung1(rung=2, hidden=[256, 256], steps=12000, max_seconds=600))
    assert cfg.rung.number == 2


def test_load_from_yaml(tmp_path):
    import yaml

    p = tmp_path / "r.yaml"
    p.write_text(yaml.safe_dump(rung1()))
    assert RecipeConfig.load(p).key == "bc-sim6"
    (tmp_path / "bad.yaml").write_text("key: [unclosed")
    with pytest.raises(RecipeRefused, match="bad.yaml"):
        RecipeConfig.load(tmp_path / "bad.yaml")


def test_storing_makes_versions_and_reuses_the_same_settings():
    meta = FakeMetaStore()
    a, made = store_recipe(meta, WS, RecipeConfig.from_dict(rung1()))
    assert made and a.version == 1 and a.id == recipe_id(WS, "bc-sim6", 1) and a.rung == "bc"
    again, made = store_recipe(meta, WS, RecipeConfig.from_dict(rung1()))
    assert (again.id, made) == (a.id, False)
    b, made = store_recipe(meta, WS, RecipeConfig.from_dict(rung1(steps=2000)))
    assert made and b.version == 2 and b.previous_id == a.id
    assert [r.version for r in versions(meta, WS, "bc-sim6")] == [1, 2]
    assert config_of(b).train.train["steps"] == 2000


def test_two_writers_of_different_settings_cannot_both_be_version_one():
    """Interleaving: the other writer stores version 1 between this one's read and its put. The store refuses a
    second record at the same key and version; this writer reads again and becomes version 2."""
    meta = FakeMetaStore()
    other = RecipeConfig.from_dict(rung1(steps=100))
    real_put = meta.put
    fired = []

    def put(rec):
        if isinstance(rec, Recipe) and not fired:
            fired.append(store_recipe(meta.reopen(), WS, other))
        return real_put(rec)

    meta.put = put
    mine, made = store_recipe(meta, WS, RecipeConfig.from_dict(rung1(steps=200)))
    assert made and mine.version == 2 and mine.previous_id == fired[0][0].id
    assert {r.config["train"]["steps"] for r in versions(meta, WS, "bc-sim6")} == {100, 200}
