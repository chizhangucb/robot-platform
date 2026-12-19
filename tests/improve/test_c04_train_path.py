"""C04 upper rungs through the one training path (``train_checkpoint``): labeled export, base checkpoints, rights of
the data a base rests on, and the artifact checked against what was asked."""

from __future__ import annotations

import pytest
from a10_kit import build_revision, recipe_dict
from test_train import compute_for

from rplat.improve.checkpoint import TrainingFailed, TrainingRefused, TrainRecipe, open_checkpoint, train_checkpoint
from rplat.schema import Checkpoint, Episode, TrainingJob

EXTRA = {
    "dagger_weighted": {"correction_weight": 4.0, "policy_weight": 0.5, "pre_takeover_steps": 15},
    "recap_lite": {"gamma": 0.99, "beta": 0.3, "max_weight": 10.0, "value_hidden": [16], "value_steps": 50},
    "residual_rl": {"gamma": 0.99, "beta": 0.3, "max_weight": 10.0, "value_hidden": [16], "value_steps": 50},
    "distill": {"teacher_weight": 1.0},
}


def upper(name: str, **train) -> TrainRecipe:
    d = recipe_dict(trainer=name, name=f"{name}-test", steps=60)
    d["train"] = {**d["train"], "hidden": [8, 8], **EXTRA[name], **train}
    return TrainRecipe.from_dict(d)


def run(t, name: str, base: str | None = None, revision: str | None = None, **kw):
    return train_checkpoint(
        t.platform,
        revision_id=revision or t.revised.revision.id,
        recipe=upper(name),
        member_id=t.member,
        base_checkpoint_id=base,
        **kw,
    )


@pytest.mark.parametrize("name", ["dagger_weighted", "recap_lite", "residual_rl", "distill"])
def test_each_upper_rung_trains_a_checkpoint_the_station_can_open(trained, name):
    base = trained.outcome.checkpoint.id if name in ("residual_rl", "distill") else None
    out = run(trained, name, base)
    meta = trained.platform.meta
    ck = meta.get(Checkpoint, out.checkpoint.id)
    job = meta.get(TrainingJob, ck.training_job_id)
    assert ck.policy_adapter == "bc_mlp" and job.trainer == name and job.status == "succeeded"
    assert ck.parent_id == base and job.base_checkpoint_id == base
    ex = ck.execution.extra
    assert ex["recipe"]["trainer"] == name
    if base is None:
        assert "base_checkpoint_id" not in ex and "base_artifact_sha256" not in ex
    else:
        bck = meta.get(Checkpoint, base)
        assert ex["base_checkpoint_id"] == base and ex["base_artifact_sha256"] == bck.execution.extra["artifact_sha256"]
        assert set(bck.execution.extra["data_provenance"]) <= set(ex["data_provenance"])
    op = open_checkpoint(meta, trained.platform.blob, ck.id)
    assert op.policy.header["meta"]["trainer"] == name
    assert op.policy.header["meta"]["base_artifact_sha256"] == ex.get("base_artifact_sha256")


def test_the_export_is_labeled_with_source_phase_and_outcome(trained, monkeypatch):
    from rplat.adapters.trainer import bc

    seen = {}
    real = bc.write_dataset

    def spy(path, info, arrays):
        seen.update(info=dict(info), arrays={k: v.copy() for k, v in arrays.items()})
        return real(path, info, arrays)

    monkeypatch.setattr(bc, "write_dataset", spy)
    run(trained, "dagger_weighted")
    info, arrays = seen["info"], seen["arrays"]
    assert info["version"] == bc.LABELED_VERSION and info["labels"] == bc.LABELS
    eps = {trained.platform.meta.get(Episode, e).outcome for e in info["episodes"]}
    assert {bc.LABELS["outcome"][i] for i in set(arrays["outcome"].tolist())} == eps
    assert {bc.LABELS["phase"][i] for i in set(arrays["phase"].tolist())} <= {"autonomous"}


def test_a_base_rung_needs_a_base_and_a_scratch_rung_refuses_one(trained):
    meta = trained.platform.meta
    n_jobs, n_ck = len(meta.find(TrainingJob)), len(meta.find(Checkpoint))
    with pytest.raises(TrainingRefused, match="starts from a base checkpoint and none was given"):
        run(trained, "residual_rl")
    with pytest.raises(TrainingRefused, match="trains from scratch"):
        run(trained, "dagger_weighted", trained.outcome.checkpoint.id)
    with pytest.raises(TrainingRefused, match="not a checkpoint id"):
        run(trained, "distill", "job_0000000000000001")
    with pytest.raises(TrainingRefused, match="base checkpoint ck_0000000000000001"):
        run(trained, "distill", "ck_0000000000000001")
    assert (len(meta.find(TrainingJob)), len(meta.find(Checkpoint))) == (n_jobs, n_ck)


def test_a_base_whose_artifact_changed_is_refused(trained):
    ck = trained.outcome.checkpoint
    blob = trained.platform.blob
    data = bytearray(blob.get(ck.artifact_key))
    data[-1] ^= 1
    blob.put(ck.artifact_key, bytes(data))
    with pytest.raises(TrainingRefused, match=f"base checkpoint {ck.id}"):
        run(trained, "residual_rl", ck.id)


def test_a_restriction_on_data_only_the_base_trained_on_refuses_the_residual(trained):
    """The new revision holds one session; the base was trained on all three. An episode only the base saw is
    restricted: the residual carries the base, so it is refused; a rung with no base on the same revision is not."""
    meta = trained.platform.meta
    small = build_revision(trained.platform, [trained.sessions[0].session_id], name="c04-one")
    only_base = sorted(set(trained.revised.revision.episode_ids) - set(small.revision.episode_ids))
    ep = meta.get(Episode, only_base[0])
    meta.update(Episode, ep.id, rights=ep.rights.model_copy(update={"restrictions": ("no_commercial",)}))
    with pytest.raises(TrainingRefused, match="no_commercial"):
        run(trained, "residual_rl", trained.outcome.checkpoint.id, revision=small.revision.id)
    with pytest.raises(TrainingRefused, match="no_commercial"):
        run(trained, "distill", trained.outcome.checkpoint.id, revision=small.revision.id)
    assert run(trained, "dagger_weighted", revision=small.revision.id).checkpoint.parent_id is None


def test_a_rights_write_to_base_data_while_the_job_runs_fails_it(trained, monkeypatch):
    """A rights write on an episode only the base trained on, landing while the job runs: no checkpoint."""
    from rplat.improve import checkpoint as ckm

    meta = trained.platform.meta
    small = build_revision(trained.platform, [trained.sessions[0].session_id], name="c04-one")
    only_base = sorted(set(trained.revised.revision.episode_ids) - set(small.revision.episode_ids))[0]
    c = compute_for(trained)
    real_wait = c.wait

    def wait(cid, timeout=None):
        st = real_wait(cid, timeout=timeout)
        ep = meta.get(Episode, only_base)
        meta.update(Episode, only_base, rights=ep.rights.model_copy(update={"provenance": "edited during job"}))
        return st

    c.wait = wait
    n_ck = len(meta.find(Checkpoint))
    with pytest.raises(TrainingFailed, match=only_base):
        run(trained, "residual_rl", trained.outcome.checkpoint.id, revision=small.revision.id, compute=c)
    assert len(meta.find(Checkpoint)) == n_ck
    assert ckm  # the module under test


def test_a_job_that_ignores_its_base_is_caught_by_the_artifact_check(trained):
    """The job runs residual_rl without the --base it was given: its artifact names no base, so no checkpoint."""
    skip_base = (
        "import sys; from rplat.adapters.trainer.residual_rl import main; a = sys.argv[1:]; "
        "i = a.index('--base'); del a[i:i + 2]; sys.exit(main(a))"
    )
    n_ck = len(trained.platform.meta.find(Checkpoint))
    with pytest.raises(TrainingFailed, match="base_artifact_sha256"):
        run(trained, "residual_rl", trained.outcome.checkpoint.id, compute=compute_for(trained, skip_base))
    assert len(trained.platform.meta.find(Checkpoint)) == n_ck


def test_a_job_that_runs_another_method_is_caught_by_the_artifact_check(trained):
    other = "import sys; from rplat.adapters.trainer.recap_lite import main; sys.exit(main(sys.argv[1:]))"
    d = recipe_dict(trainer="dagger_weighted", name="x", steps=20)
    d["train"] = {**d["train"], "hidden": [8, 8], **EXTRA["dagger_weighted"]}
    # the recap job refuses dagger's keys, so the job fails; either way nothing is recorded
    with pytest.raises(TrainingFailed):
        train_checkpoint(
            trained.platform,
            revision_id=trained.revised.revision.id,
            recipe=TrainRecipe.from_dict(d),
            member_id=trained.member,
            compute=compute_for(trained, other),
        )


@pytest.mark.parametrize(
    "name, drop",
    [("dagger_weighted", "correction_weight"), ("recap_lite", "value_steps"), ("distill", "teacher_weight")],
)
def test_an_upper_recipe_states_every_key_of_its_trainer(name, drop):
    d = recipe_dict(trainer=name)
    d["train"] = {**d["train"], **{k: v for k, v in EXTRA[name].items() if k != drop}}
    with pytest.raises(ValueError, match=f"missing \\['{drop}'\\]"):
        TrainRecipe.from_dict(d)
    with pytest.raises(ValueError, match="trainer must be one of"):
        TrainRecipe.from_dict(recipe_dict(trainer="dagger"))


def test_an_outcome_the_copies_disagree_on_is_unknown_and_refuses_an_outcome_rung(trained):
    """The view pins no outcome, so it is read from every copy. Index says success, meta says failure: unknown, which
    recap_lite refuses by name; dagger, which reads no outcome, still trains."""
    from a10_kit import datasets

    eid = trained.revised.revision.episode_ids[0]
    ds = datasets(trained.platform)
    assert trained.platform.meta.get(Episode, eid).outcome == "failure"
    ds.index.set_outcome(eid, "success", member_id=trained.member)
    with pytest.raises(TrainingFailed, match="no known outcome"):
        run(trained, "recap_lite")
    assert run(trained, "dagger_weighted").checkpoint.policy_adapter == "bc_mlp"


def test_a_base_that_records_no_provenance_is_refused(trained):
    """Grok self-check: an empty ``data_provenance`` on the base passed (an empty list is a list of strings)."""

    meta = trained.platform.meta
    ck = meta.get(Checkpoint, trained.outcome.checkpoint.id)
    from rplat.improve.checkpoint import checkpoint_id_for

    d = ck.model_dump(mode="json")
    d["execution"]["extra"]["data_provenance"] = []
    ex = Checkpoint.model_validate(d).execution
    d["id"] = checkpoint_id_for(ck.workspace_id, ck.task_id, ck.dataset_revision_id, ex)
    bare = meta.put(Checkpoint.model_validate(d))  # a record consistent with itself, naming no provenance
    with pytest.raises(TrainingRefused, match="records no data provenance"):
        run(trained, "residual_rl", bare.id)


def test_the_provenance_of_data_only_the_base_saw_is_read_from_every_copy(trained):
    """Grok self-check: provenance written to the meta copy of an episode only the base trained on (after the base
    was made) reaches the residual's data_provenance, read with its rights."""
    meta = trained.platform.meta
    small = build_revision(trained.platform, [trained.sessions[0].session_id], name="c04-one")
    only_base = sorted(set(trained.revised.revision.episode_ids) - set(small.revision.episode_ids))[0]
    ep = meta.get(Episode, only_base)
    meta.update(Episode, only_base, rights=ep.rights.model_copy(update={"provenance": "bought from vendor x"}))
    out = run(trained, "residual_rl", trained.outcome.checkpoint.id, revision=small.revision.id)
    assert "bought from vendor x" in out.checkpoint.execution.extra["data_provenance"]
