"""PR 35 round 2 finding: training on data whose rights say no. Every test here was red at 197266c.

Rights were read again after the frames were read, but not after the export was written. A ``no_train`` stored
while ``write_dataset`` ran still gave a ``succeeded`` job and a checkpoint. The ruling: the decision to train rests
on rights read after the bytes it trains on are final. So rights are read once more right before the job is
submitted (a change refuses it by name), and once more after the job finishes and before the checkpoint record is
stored (a change ends the job ``failed`` by name, with no checkpoint record).
"""

from typing import Any

import pytest
from a10_kit import datasets, recipe

from rplat import slots
from rplat.adapters.trainer import bc
from rplat.data.index import Index
from rplat.data.loader import training_view
from rplat.improve.checkpoint import TrainingFailed, TrainingRefused, train_checkpoint
from rplat.schema import Checkpoint, Episode, TrainingJob

CHANGES = ["meta_no_train", "meta_owner", "index_no_train"]


def change_rights(trained: Any, episode_id: str, how: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Change one episode's rights in one copy: a ``no_train`` restriction, or a field that restricts nothing."""
    meta = trained.platform.meta
    ep = meta.get(Episode, episode_id)
    if how == "meta_no_train":
        meta.update(Episode, ep.id, rights=ep.rights.model_copy(update={"restrictions": ("no_train",)}))
    elif how == "meta_owner":
        meta.update(Episode, ep.id, rights=ep.rights.model_copy(update={"owner": "someone-else"}))
    else:  # the index copy only: the meta copy still says yes
        real = Index.episode

        def episode(self, eid):
            got = real(self, eid)
            if eid != episode_id:
                return got
            return got.model_copy(update={"rights": got.rights.model_copy(update={"restrictions": ("no_train",)})})

        monkeypatch.setattr(Index, "episode", episode)


class Compute:
    """The local compute slot, with a hook on ``submit`` and one on ``wait`` (the job is running by then)."""

    def __init__(self, root, on_wait=None):
        self.real = slots.create("compute", "local", root=root)
        self.on_wait = on_wait
        self.submitted = []

    def submit(self, spec):
        self.submitted.append(spec)
        return self.real.submit(spec)

    def wait(self, cid, timeout=None):
        if self.on_wait is not None:
            self.on_wait()
        return self.real.wait(cid, timeout=timeout)

    def __getattr__(self, name):
        return getattr(self.real, name)


def new_jobs(meta, before: set[str]) -> list[Any]:
    return [j for j in meta.find(TrainingJob) if j.id not in before]


@pytest.mark.parametrize("how", CHANGES)
def test_rights_changed_while_the_export_is_written_refuse_the_job_before_it_is_submitted(
    trained, monkeypatch, tmp_path, how
):
    """Codex's probe: the change lands inside ``write_dataset``, after every earlier rights read."""
    meta = trained.platform.meta
    before_jobs = {j.id for j in meta.find(TrainingJob)}
    before_cks = {c.id for c in meta.find(Checkpoint)}
    real = bc.write_dataset
    changed = []

    def write(dest, info, arrays):
        out = real(dest, info, arrays)
        change_rights(trained, info["episodes"][0], how, monkeypatch)
        changed.append(info["episodes"][0])
        return out

    monkeypatch.setattr(bc, "write_dataset", write)
    compute = Compute(tmp_path / "jobs")
    with pytest.raises(TrainingRefused, match="before the job was submitted") as e:
        train_checkpoint(
            trained.platform,
            revision_id=trained.revised.revision.id,
            recipe=recipe(seed=138),
            member_id=trained.member,
            compute=compute,
        )
    assert changed
    assert any(changed[0] in r for r in e.value.reasons), e.value.reasons
    assert compute.submitted == []
    assert {c.id for c in meta.find(Checkpoint)} == before_cks
    jobs = new_jobs(meta, before_jobs)
    assert [j.status for j in jobs] == ["failed"] and jobs[0].output_checkpoint_id is None
    assert changed[0] in jobs[0].log


@pytest.mark.parametrize("how", CHANGES)
def test_rights_changed_while_the_job_runs_fail_it_with_no_checkpoint_record(trained, monkeypatch, tmp_path, how):
    """The change lands after the job was submitted and before it finished."""
    meta = trained.platform.meta
    before_jobs = {j.id for j in meta.find(TrainingJob)}
    before_cks = {c.id for c in meta.find(Checkpoint)}
    ep_id = training_view(datasets(trained.platform), trained.revised.revision).episodes[0].id
    compute = Compute(tmp_path / "jobs", on_wait=lambda: change_rights(trained, ep_id, how, monkeypatch))
    with pytest.raises(TrainingFailed, match="after the job finished") as e:
        train_checkpoint(
            trained.platform,
            revision_id=trained.revised.revision.id,
            recipe=recipe(seed=139),
            member_id=trained.member,
            compute=compute,
        )
    assert ep_id in str(e.value)
    assert len(compute.submitted) == 1
    assert {c.id for c in meta.find(Checkpoint)} == before_cks
    jobs = new_jobs(meta, before_jobs)
    assert [j.id for j in jobs] == [e.value.job_id]
    assert jobs[0].status == "failed" and jobs[0].output_checkpoint_id is None
    assert ep_id in jobs[0].log


def test_unchanged_rights_still_train(trained, tmp_path):
    """The new reads refuse nothing on their own: with rights left alone the same run succeeds."""
    compute = Compute(tmp_path / "jobs")
    out = train_checkpoint(
        trained.platform,
        revision_id=trained.revised.revision.id,
        recipe=recipe(seed=140),
        member_id=trained.member,
        compute=compute,
    )
    assert out.job.status == "succeeded" and len(compute.submitted) == 1
    assert trained.platform.meta.get(Checkpoint, out.checkpoint.id).training_job_id == out.job.id
