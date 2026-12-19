"""Lesson: a judge's verdicts count only after validation against human labels (spec, Judge; build plan C09).

A learned judge (a value model, a VLM) that was never checked against a person is refused by a comparison; the
trivial rule detector beside it gets no pass either; a reference (a person, sim ground truth) is what they are
checked against."""

import pytest

from rplat.data.index import Index
from rplat.eval import judge_validation as jv
from rplat.eval.compare import ResultError, compare
from rplat.platform import Platform
from rplat.schema import Judge


@pytest.mark.parametrize("adapter,kind", [("value", "model"), ("fake_vlm", "model"), ("rule", "rule")])
def test_an_unvalidated_judge_is_refused_by_a_comparison(world, tmp_path, monkeypatch, adapter, kind):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    plat = Platform()
    plat.meta.put(Judge(id=world.judge, workspace_id=world.ws, name=adapter, kind=kind, adapter=adapter))
    plan = world.plan(10)
    trials = world.trials(plan, lambda c, p: c == world.b)
    idx = Index(plat.home / "index")
    assert not jv.standing(plat.meta, idx, world.judge, trials).counts
    with pytest.raises(ResultError, match="does not count"):
        compare(plan, trials, world.a, world.b, meta=plat.meta, index=idx)
    with pytest.raises(ResultError, match="no meta store"):  # every path: the library call with no store too
        compare(plan, trials, world.a, world.b)


@pytest.mark.parametrize("adapter,kind", [("human", "person"), ("sim_truth", "ground_truth")])
def test_a_reference_counts_as_it_is(world, tmp_path, monkeypatch, adapter, kind):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    plat = Platform()
    plat.meta.put(Judge(id=world.judge, workspace_id=world.ws, name=adapter, kind=kind, adapter=adapter))
    assert jv.standing(plat.meta, Index(plat.home / "index"), world.judge).counts
