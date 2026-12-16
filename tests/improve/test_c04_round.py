"""C04 upper rungs as rounds on sim6 by config: each recipe file under ``recipes/`` runs a round, the base rungs start
from the round's baseline, and a scripted baseline and a simpler rung sit beside every result on the same initial
conditions."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from rplat.improve.recipe import RecipeConfig
from rplat.improve.round import STEP_EVENT, RoundSettings, run_round, scripted_numbers
from rplat.platform import Platform
from rplat.schema import Checkpoint, Comparison, Episode, Event, Trial, TrialPlan
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

RECIPES = Path(__file__).resolve().parents[2] / "recipes"
UPPER = ("dagger_weighted", "recap_lite", "residual_rl", "distill")


def quick(name: str) -> RecipeConfig:
    """The recipe file as stored under ``recipes/``, with short training runs for a test."""
    import yaml

    d = yaml.safe_load((RECIPES / f"{name}.yaml").read_text())
    d["train"] = {**d["train"], "steps": 150, **({"value_steps": 50} if "value_steps" in d["train"] else {})}
    return RecipeConfig.from_dict(d)


@pytest.fixture(scope="module")
def started(tmp_path_factory):
    """A home whose sim6 has a promoted starting checkpoint (the demo's starting point, two takes)."""
    from rplat.api.local_owner import ensure_local_owner
    from rplat.cli.demo import starter_recipe
    from rplat.data.index import Index
    from rplat.improve.round import start_station
    from rplat.safety import reset_stations

    home = tmp_path_factory.mktemp("c04") / "home"
    plat = Platform.ephemeral(home)
    with Index(plat.home / "index").locked():
        member = ensure_local_owner(plat.meta)
    reset_stations()
    try:
        start = start_station(plat, member_id=member, workspace_id=WS, recipe=starter_recipe(), episodes=2,
                              allow_fakes=True)
    finally:
        reset_stations()
    return home, member, start.checkpoint_id


def test_every_recipe_file_loads_on_its_upper_rung():
    for name in UPPER:
        cfg = RecipeConfig.load(RECIPES / f"{name}.yaml")
        assert cfg.rung.name == name and cfg.rung.number >= 3 and cfg.train.trainer == name
    assert sorted(p.stem for p in RECIPES.glob("*.yaml")) == sorted(UPPER)


@pytest.mark.parametrize("name", UPPER)
def test_each_upper_recipe_runs_a_round_on_sim6_with_a_scripted_baseline_and_a_simpler_rung_beside(
        started, tmp_path, name):
    from rplat.safety import reset_stations

    src, member, baseline = started
    home = tmp_path / "home"
    shutil.copytree(src, home)
    p = Platform.ephemeral(home)
    recipe = quick(name)
    reset_stations()
    try:
        rep = run_round(p, member_id=member, workspace_id=WS, allow_fakes=True,
                        settings=RoundSettings(episodes=3, pairs=2, recipe=recipe))
    finally:
        reset_stations()
    meta = p.meta
    assert rep.status in ("promoted", "not_promoted") and rep.rung == recipe.rung.number
    assert rep.baseline_id == baseline
    ck = meta.get(Checkpoint, rep.checkpoint_id)
    assert ck.execution.extra["recipe"]["trainer"] == name
    assert ck.parent_id == (baseline if recipe.rung.needs_base else None)

    # the simpler rung: rung 1's own recipe on the same revision
    simple = meta.get(Checkpoint, rep.simpler_checkpoint_id)
    assert simple.dataset_revision_id == ck.dataset_revision_id == rep.revision_id
    assert simple.execution.extra["recipe"]["trainer"] == "bc" and simple.id not in (ck.id, baseline)

    # the same initial conditions: the main plan's seeds, the beside plan's seeds and the scripted episodes' seeds
    main = meta.get(TrialPlan, rep.plan_id)
    beside = meta.get(TrialPlan, rep.beside_plan_id)
    ran = {t.initial_condition.seed for t in meta.find(Trial, plan_id=main.id)}
    scripted = [e for e in meta.find(Episode, session_id=rep.scripted_session_id)]
    assert {t.initial_condition.seed for t in meta.find(Trial, plan_id=beside.id)} <= ran
    assert {e.initial_condition.seed for e in scripted} == ran
    assert {t.initial_condition.arm_start["follower"] == main.trials[0].initial_condition.arm_start["follower"]
            for t in meta.find(Trial, plan_id=beside.id)} == {True}
    c = meta.get(Comparison, rep.beside_comparison_id)
    assert (c.baseline_id, c.candidate_id) == (simple.id, ck.id)

    # every beside number names the record it was read from
    nums = {n.name: n for n in rep.numbers}
    for k in ("episodes", "successes", "rate", "ci_low", "ci_high"):
        assert nums[f"beside.scripted.{k}"].source_id == rep.scripted_session_id
    for k in ("pairs", "p_baseline", "p_candidate", "difference", "ci_low", "ci_high"):
        assert nums[f"beside.simpler.{k}"].source_id == c.id
    assert 0 <= nums["beside.scripted.ci_low"].value <= nums["beside.scripted.rate"].value \
        <= nums["beside.scripted.ci_high"].value <= 1
    text = rep.render()
    assert "scripted baseline" in text and "simpler rung 1" in text and rep.scripted_session_id in text

    # the step events name what the round made, so lineage finds them
    ev = {e.data["step"]: e.data for e in meta.find(Event, type=STEP_EVENT) if e.data.get("round_id") == rep.round_id}
    assert ev["train"]["simpler_checkpoint_id"] == simple.id
    assert ev["train"]["base_checkpoint_id"] == (baseline if recipe.rung.needs_base else None)
    assert ev["compare"]["beside_comparison_id"] == c.id and ev["compare"]["scripted_session_id"] == \
        rep.scripted_session_id
    assert set(ev) == {"baseline", "collect", "gate", "revise", "train", "compare", "advise", "promote"}


def test_a_scripted_session_with_an_unjudged_episode_is_refused(started):
    src, _, _ = started
    p = Platform.ephemeral(src)
    with pytest.raises(RuntimeError, match="needs every episode judged"):
        scripted_numbers(p.meta, "ses_0000000000000001", WS)
    from rplat.data.index import Index

    ses = next(e.session_id for e in p.meta.find(Episode) if e.derived_from is None)
    with pytest.raises(RuntimeError, match="needs every episode judged"):
        scripted_numbers(p.meta, ses, WS, _Unjudged(Index(p.home / "index")))


class _Unjudged:
    """An index whose episodes carry no verdict."""

    def __init__(self, inner):
        self.inner = inner

    def episode(self, eid):
        return self.inner.episode(eid).model_copy(update={"outcome": "unknown"})


# ---------------------------------------------------------------- review round 1 (PR 126)


def _round(started, tmp_path, name="dagger_weighted"):
    from rplat.safety import reset_stations

    src, member, baseline = started
    home = tmp_path / "home"
    shutil.copytree(src, home)
    p = Platform.ephemeral(home)
    reset_stations()
    try:
        rep = run_round(p, member_id=member, workspace_id=WS, allow_fakes=True,
                        settings=RoundSettings(episodes=3, pairs=2, recipe=quick(name)))
    finally:
        reset_stations()
    return p, member, baseline, rep


def test_the_beside_comparison_is_marked_and_never_backs_a_promotion(started, tmp_path):
    """Codex and the live lane: ``rplat promote --comparison <beside>`` wrote a promotion whose replaced checkpoint was
    not the comparison's baseline, and the compare screen showed the beside comparison as made by no round."""
    from types import SimpleNamespace

    from rplat.api.routes.comparisons import comparison_list, comparison_view
    from rplat.improve.promote import PromotionRefused, history, promote
    from rplat.improve.round import BESIDE_EVENT, beside_mark
    from rplat.schema import Promotion, Station, new_id

    p, member, baseline, rep = _round(started, tmp_path)
    meta = p.meta
    beside, main = meta.get(Comparison, rep.beside_comparison_id), meta.get(Comparison, rep.comparison_id)
    mark = beside_mark(meta, beside)
    assert mark is not None and mark.type == BESIDE_EVENT and beside_mark(meta, main) is None
    assert mark.data["round_id"] == rep.round_id and mark.data["decides_promotion"] is False
    assert mark.data["plan_id"] == rep.beside_plan_id == beside.plan_id

    st = next(s for s in meta.find(Station, name="sim6") if s.workspace_id == WS)
    rows = len(history(meta, WS, st.id).rows)
    kw = dict(member_id=member, workspace_id=WS, allow_fakes=True)
    with pytest.raises(PromotionRefused, match="simpler rung set beside round"):
        promote(p, rep.checkpoint_id, comparison_id=beside.id, **kw)
    # the same numbers on an unmarked plan: still refused, its baseline is not what the station runs
    d = beside.model_dump()
    d.update(id=new_id("cmp"), plan_id=new_id("tp"))
    loose = meta.put(Comparison.model_validate(d))
    assert beside_mark(meta, loose) is None
    with pytest.raises(PromotionRefused, match=f"is against {rep.simpler_checkpoint_id}, but station sim6 runs "
                                               f"{baseline}"):
        promote(p, rep.checkpoint_id, comparison_id=loose.id, **kw)
    assert len(history(meta, WS, st.id).rows) == rows

    # the stored and shown record says beside, with its round
    req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(platform=p)))
    who = SimpleNamespace(workspace_id=WS)
    view = comparison_view(req, who, beside.id)
    assert view["beside"]["round_id"] == rep.round_id and view["beside"]["role"] == "simpler_rung"
    assert [(r["id"], r["beside"]) for r in view["rounds"]] == [(rep.round_id, True)]
    assert comparison_view(req, who, main.id)["beside"] is None
    listed = {c["id"]: c["beside"] for c in comparison_list(req, who)}
    assert listed[beside.id]["round_id"] == rep.round_id and listed[main.id] is None

    # the round's own comparison still backs a promotion: its baseline is what the station runs
    if rep.status == "not_promoted":
        pro = promote(p, rep.checkpoint_id, comparison_id=main.id, **kw)
        assert meta.get(Promotion, pro.id).comparison_id == main.id


@pytest.mark.parametrize("part", ["simpler", "beside"])
def test_a_failed_beside_result_never_stops_the_round(started, tmp_path, monkeypatch, part):
    """A failed beside step (or simpler rung training) stopped the whole round even when the main comparison would
    promote. The beside results are informational: the failure is recorded and the round decides on its own
    comparison."""
    from rplat.improve import round as rnd

    def boom(*a, **k):
        raise RuntimeError(f"{part} broke in a test")

    monkeypatch.setattr(rnd, "simpler_recipe" if part == "simpler" else "beside_step", boom)
    monkeypatch.setattr(rnd, "promotion_problem", lambda c: None)  # the main comparison would promote
    monkeypatch.setattr(rnd, "rests_on_every_pair", lambda meta, c: None)
    p, _, baseline, rep = _round(started, tmp_path)
    assert rep.status == "promoted" and rep.stopped_at is None, rep.reason
    assert f"{part} broke in a test" in rep.beside_error
    assert rep.beside_comparison_id is None and rep.scripted_session_id is None
    ev = {e.data["step"]: e.data for e in p.meta.find(Event, type=STEP_EVENT) if e.data.get("round_id") == rep.round_id}
    assert set(ev) == {"baseline", "collect", "gate", "revise", "train", "compare", "advise", "promote"}
    assert f"{part} broke in a test" in ev["compare"]["beside_error"]
    if part == "simpler":
        assert f"{part} broke in a test" in ev["train"]["beside_error"]
    assert "beside    not complete" in rep.render()
