"""C04 review round 1 (PR 126): the use check over the data a base checkpoint rests on, bc keeping the v1 export (so
rung 1 and 2 checkpoint ids stay what main gives), and preflight refusing a base rung with no base. Each test fails
on 8fa3c23."""

from __future__ import annotations

from pathlib import Path

import pytest
from a10_kit import build_revision
from test_c04_train_path import run

from rplat.improve.checkpoint import TrainingRefused
from rplat.schema import Checkpoint, Episode, TrainingJob

RECIPES = Path(__file__).resolve().parents[2] / "recipes"


def only_base_episode(t) -> tuple[object, str]:
    """A revision of the first session only, and an episode the base (trained on all three) saw that it does not."""
    small = build_revision(t.platform, [t.sessions[0].session_id], name="c04-r1-one")
    eid = sorted(set(t.revised.revision.episode_ids) - set(small.revision.episode_ids))[0]
    return small, eid


def set_licence(meta, eid: str, word: str) -> None:
    ep = meta.get(Episode, eid)
    meta.update(Episode, eid, rights=ep.rights.model_copy(update={"license": word}))


def flag(meta, eid: str, word: str = "invalid") -> None:
    ep = meta.get(Episode, eid)
    meta.update(Episode, eid, validity_flags=(*ep.validity_flags, word))


@pytest.mark.parametrize(
    "how, match",
    [
        (lambda m, e: set_licence(m, e, "NOASSERTION"), "licen"),
        (lambda m, e: set_licence(m, e, "CC-BY-4.0"), "licen"),  # a licence written to a copy with no decision
        (lambda m, e: flag(m, e, "invalid"), "flagged invalid"),
        (lambda m, e: flag(m, e, "test_only"), "flagged test_only"),
    ],
    ids=["noassertion", "undecided_copy", "invalid", "test_only"],
)
@pytest.mark.parametrize("name", ["residual_rl", "distill"])
def test_data_only_the_base_trained_on_gets_the_use_check(trained, name, how, match):
    """Codex and the live lane: a base episode the new revision does not hold got only the restriction check, so a
    licence nobody decided or a refusing flag still let a residual or a distilled student be saved."""
    meta = trained.platform.meta
    small, eid = only_base_episode(trained)
    how(meta, eid)
    n = (len(meta.find(Checkpoint)), len(meta.find(TrainingJob)))
    with pytest.raises(TrainingRefused, match=match) as e:
        run(trained, name, trained.outcome.checkpoint.id, revision=small.revision.id)
    assert eid in str(e.value) and "base checkpoint was trained on" in str(e.value)
    assert (len(meta.find(Checkpoint)), len(meta.find(TrainingJob))) == n
    # a rung with no base on the same revision is not touched by it
    assert run(trained, "dagger_weighted", revision=small.revision.id).checkpoint.parent_id is None


def test_a_held_out_lock_on_data_only_the_base_saw_refuses(trained):
    from a10_kit import datasets

    from rplat.data.revision import lock_held_out

    meta = trained.platform.meta
    small, eid = only_base_episode(trained)
    ep = meta.get(Episode, eid)
    lock_held_out(
        datasets(trained.platform),
        workspace_id=ep.workspace_id,
        task_id=ep.task_id,
        episode_ids=[eid],
        member_id=trained.member,
    )
    with pytest.raises(TrainingRefused, match="held out") as e:
        run(trained, "residual_rl", trained.outcome.checkpoint.id, revision=small.revision.id)
    assert eid in str(e.value)


def test_data_only_an_ancestor_of_the_base_saw_gets_the_use_check(trained):
    """The base's own base (its parent) rests on data neither the base's revision nor the new one holds: checked too."""
    meta = trained.platform.meta
    s = [x.session_id for x in trained.sessions]
    two = build_revision(trained.platform, s[:2], name="c04-r1-two")
    one = build_revision(trained.platform, s[:1], name="c04-r1-one")
    mid = run(trained, "residual_rl", trained.outcome.checkpoint.id, revision=two.revision.id).checkpoint
    eid = sorted(set(trained.revised.revision.episode_ids) - set(two.revision.episode_ids))[0]
    flag(meta, eid)
    with pytest.raises(TrainingRefused, match="flagged invalid") as e:
        run(trained, "distill", mid.id, revision=one.revision.id)
    assert eid in str(e.value)


def test_bc_exports_the_v1_dataset_as_on_main(trained, monkeypatch):
    """Every trainer exported the labeled v2 dataset, so bc's artifact (it records the dataset.json digest) and so rung
    1 and 2 checkpoint ids changed against main for the same input. bc keeps the v1 export; the upper rungs get v2."""
    from rplat.adapters.trainer import bc
    from rplat.improve.checkpoint import TrainRecipe, train_checkpoint

    seen = []
    real = bc.write_dataset

    def spy(path, info, arrays):
        seen.append((dict(info), set(arrays)))
        return real(path, info, arrays)

    monkeypatch.setattr(bc, "write_dataset", spy)
    from a10_kit import recipe_dict

    out = train_checkpoint(
        trained.platform,
        revision_id=trained.revised.revision.id,
        recipe=TrainRecipe.from_dict(recipe_dict(steps=20)),
        member_id=trained.member,
    )
    info, arrays = seen[-1]
    assert info["version"] == bc.DATASET_VERSION and "labels" not in info and arrays == set(bc.ARRAYS)
    assert set(info) == bc.DATASET_KEYS - {"arrays"}
    assert out.checkpoint.policy_adapter == "bc_mlp"
    run(trained, "dagger_weighted")
    info, arrays = seen[-1]
    assert info["version"] == bc.LABELED_VERSION and info["labels"] == bc.LABELS
    assert arrays == set(bc.ARRAYS) | set(bc.LABEL_ARRAYS)


def test_bc_trains_on_frames_whose_label_words_are_unknown(trained, monkeypatch):
    """The label word check belongs to the labeled export: bc never read the labels, so it never refuses them."""
    from rplat.data import loader
    from rplat.improve.checkpoint import TrainRecipe, train_checkpoint

    import dataclasses

    real = loader.TrainingView.episode_frames

    def odd(self, ep):
        return [dataclasses.replace(f, control_source="teleop_v9") for f in real(self, ep)]

    monkeypatch.setattr(loader.TrainingView, "episode_frames", odd)
    from a10_kit import recipe_dict

    out = train_checkpoint(
        trained.platform,
        revision_id=trained.revised.revision.id,
        recipe=TrainRecipe.from_dict(recipe_dict(steps=20)),
        member_id=trained.member,
    )
    assert out.checkpoint.policy_adapter == "bc_mlp"
    with pytest.raises(TrainingRefused, match="not a known word"):
        run(trained, "dagger_weighted")


# ---------------------------------------------------------------- preflight


def _cfg(name: str):
    from rplat.improve.recipe import RecipeConfig

    return RecipeConfig.load(RECIPES / f"{name}.yaml")


def _checks(pf) -> dict[str, tuple[bool, str]]:
    return {c.name: (c.ok, c.detail) for c in pf.checks}


@pytest.mark.parametrize("name", ["residual_rl", "distill"])
def test_preflight_refuses_a_base_rung_with_no_base_by_name(trained, name):
    from rplat.improve.preflight import preflight

    ws = trained.revised.revision.workspace_id
    pf = preflight(trained.platform, _cfg(name), trained.revised.revision.id, workspace_id=ws)
    ok, detail = _checks(pf)["base"]
    assert not pf.ok and not ok and "starts from a base checkpoint and none was given" in detail
    assert any(p.startswith("base: ") for p in pf.problems)
    pf = preflight(
        trained.platform,
        _cfg(name),
        trained.revised.revision.id,
        workspace_id=ws,
        base_checkpoint_id="ck_0000000000000001",
    )
    ok, detail = _checks(pf)["base"]
    assert not ok and "ck_0000000000000001" in detail
    pf = preflight(
        trained.platform,
        _cfg(name),
        trained.revised.revision.id,
        workspace_id=ws,
        base_checkpoint_id=trained.outcome.checkpoint.id,
    )
    assert _checks(pf)["base"][0], _checks(pf)["base"]


def test_preflight_refuses_a_base_for_a_scratch_rung(trained):
    from rplat.improve.preflight import preflight

    ws = trained.revised.revision.workspace_id
    pf = preflight(
        trained.platform,
        _cfg("dagger_weighted"),
        trained.revised.revision.id,
        workspace_id=ws,
        base_checkpoint_id=trained.outcome.checkpoint.id,
    )
    ok, detail = _checks(pf)["base"]
    assert not ok and "trains from scratch" in detail
    pf = preflight(trained.platform, _cfg("dagger_weighted"), trained.revised.revision.id, workspace_id=ws)
    assert _checks(pf)["base"][0]


def test_the_queue_refuses_a_base_rung_with_no_base_at_preflight(trained):
    """Nothing reaches the ledger: refused before any estimate is recorded."""
    from rplat.improve.queue import JobRefused, submit
    from rplat.schema import CostEntry

    meta = trained.platform.meta
    ws = trained.revised.revision.workspace_id
    n = len(meta.find(CostEntry))
    with pytest.raises(JobRefused, match="base: .*none was given"):
        submit(
            trained.platform,
            _cfg("residual_rl"),
            revision_id=trained.revised.revision.id,
            member_id=trained.member,
            workspace_id=ws,
        )
    assert len(meta.find(CostEntry)) == n


# ---------------------------------------------------------------- promotion evidence


def test_a_promotion_refuses_a_comparison_whose_baseline_is_not_what_it_replaces(pair, monkeypatch):
    """Loose on main: ``promote`` checked only the comparison's candidate, so a comparison against any baseline backed
    a promotion over the station's default. Its baseline must be the checkpoint the promotion replaces."""
    from a10_kit import WS

    from rplat.eval import compare as compare_mod
    from rplat.improve.promote import PromotionRefused, promote
    from rplat.schema import Comparison, Promotion, new_id

    # these hand-made comparisons have no stored plan; whether one stands (C09) is tested in tests/eval
    monkeypatch.setattr(
        compare_mod, "comparison_standing", lambda meta, idx, c: {"counts": True, "reason": "", "judging": []}
    )

    p, pr = pair
    kw = dict(member_id=pr.member, workspace_id=WS, allow_fakes=True)

    def cmp(baseline: str) -> str:
        return p.meta.put(
            Comparison(
                workspace_id=WS,
                plan_id=new_id("tp"),
                baseline_id=baseline,
                candidate_id=pr.worse,
                n_baseline=8,
                n_candidate=8,
                p_baseline=0.2,
                p_candidate=0.9,
                ci_diff=(0.3, 0.9),
                ci_level=0.95,
                p_value=0.01,
                decision="candidate_better",
            )
        ).id

    with pytest.raises(PromotionRefused, match="does not speak for this promotion"):
        promote(p, pr.worse, comparison_id=cmp(pr.good), **kw)  # nothing promoted yet: nothing it replaces
    promote(p, pr.good, **kw)
    other = new_id("ck")
    with pytest.raises(PromotionRefused, match=f"is against {other}, but station sim6 runs {pr.good}"):
        promote(p, pr.worse, comparison_id=cmp(other), **kw)
    assert [r.checkpoint_id for r in p.meta.find(Promotion)] == [pr.good]
    row = promote(p, pr.worse, comparison_id=cmp(pr.good), **kw)
    assert row.checkpoint_id == pr.worse and row.previous_checkpoint_id == pr.good
