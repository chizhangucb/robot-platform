import json

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.eval import plan as P
from rplat.platform import Platform
from rplat.schema import Comparison

runner = CliRunner()


def _reference_judge(meta, world):
    """The plan's judge as a stored record: sim ground truth, a reference, so it counts without validation (C09)."""
    from rplat.schema import Judge

    meta.put(Judge(id=world.judge, workspace_id=world.ws, name="sim truth", kind="ground_truth", adapter="sim_truth"))


@pytest.fixture
def home(world, tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    meta = Platform().meta
    _reference_judge(meta, world)
    plan = P.freeze(meta, world.plan(40))
    for t in world.trials(plan, lambda c, p: c == world.b or p % 2 == 0):
        meta.put(t)
    return plan, meta


def test_compare_prints_difference_and_interval(world, home):
    plan, _ = home
    r = runner.invoke(build_app(), ["eval", "compare", world.a, world.b, "--plan", plan.id])
    assert r.exit_code == 0, r.output
    assert "difference +0.500" in r.output and "95% interval [+" in r.output
    assert "decision: candidate_better" in r.output and "exploratory" not in r.output


def test_compare_json_and_save(world, home):
    plan, meta = home
    r = runner.invoke(build_app(), ["--json", "eval", "compare", world.a, world.b, "--plan", plan.id, "--save"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["comparison"]["decision"] == "candidate_better" and data["saved"] is True
    assert data["pairs"]["n01"] == 20
    stored = meta.all(Comparison)
    assert len(stored) == 1 and stored[0].id == data["comparison"]["id"]


def test_compare_does_not_save_unless_asked(world, home):
    plan, meta = home
    runner.invoke(build_app(), ["eval", "compare", world.a, world.b, "--plan", plan.id])
    assert meta.all(Comparison) == []


def test_compare_refuses_the_same_id_twice(world, home):
    plan, _ = home
    r = runner.invoke(build_app(), ["eval", "compare", world.a, world.a, "--plan", plan.id])
    assert r.exit_code == 2 and "same id is on both sides" in r.output


def test_compare_refuses_an_unknown_plan(world, home):
    r = runner.invoke(build_app(), ["eval", "compare", world.a, world.b, "--plan", "tp_nope"])
    assert r.exit_code != 0


def test_text_output_shows_excluded_pairs_and_the_no_difference_assumption(world, tmp_path, monkeypatch):
    from rplat.schema import new_id

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home2"))
    meta = Platform().meta
    _reference_judge(meta, world)
    plan = P.freeze(meta, world.plan(400))
    for t in world.trials(plan, lambda c, p: p % 4 == 0 if c == world.a else p % 4 == 2):
        meta.put(t.model_copy(update={"exception_ids": (new_id("exc"),)}) if t.index == 0 else t)
    r = runner.invoke(build_app(), ["eval", "compare", world.a, world.b, "--plan", plan.id])
    assert r.exit_code == 0, r.output
    assert "1 excluded" in r.output
    assert "decision: no_difference" in r.output
    assert "assuming 0.5 of pairs differ" in r.output and "less power" in r.output


def test_saved_comparison_keeps_its_settings(world, home):
    from rplat.eval.compare import settings_of

    plan, meta = home
    r = runner.invoke(
        build_app(),
        [
            "--json",
            "eval",
            "compare",
            world.a,
            world.b,
            "--plan",
            plan.id,
            "--save",
            "--discordance",
            "0.8",
            "--beta",
            "0.1",
        ],
    )
    assert r.exit_code == 0, r.output
    cid = json.loads(r.output)["comparison"]["id"]
    assert settings_of(meta, cid) == {"discordance": 0.8, "beta": 0.1}
