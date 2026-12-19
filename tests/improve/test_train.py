"""Training a checkpoint from a revision: deterministic, checked reads only, nothing left behind by a failed job."""

import json
import sys

import pytest
import yaml
from a10_kit import WS, build_revision, recipe, recipe_dict
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.improve import checkpoint as ckm
from rplat.improve.checkpoint import TrainingFailed, TrainingRefused, train_checkpoint
from rplat.schema import Checkpoint, Episode, NormStats, TrainingJob, new_id


def train(t, **over):
    return train_checkpoint(t.platform, revision_id=t.revised.revision.id, recipe=recipe(**over), member_id=t.member)


def nothing_stored(t, before_ck: int):
    assert len(t.platform.meta.find(Checkpoint)) == before_ck
    assert [k for k in t.platform.blob.list("checkpoints/")] == [t.outcome.checkpoint.artifact_key]
    assert list((t.platform.home / "work" / "training").iterdir()) == []


# ---------------------------------------------------------------- what a checkpoint records


def test_the_checkpoint_records_lineage_and_execution_settings(trained):
    ck = trained.platform.meta.get(Checkpoint, trained.outcome.checkpoint.id)
    rev = trained.revised.revision
    ex = ck.execution
    assert ck.dataset_revision_id == rev.id and ck.training_job_id == trained.outcome.job.id
    assert (
        ex.norm_stats_id == trained.revised.stats.id and ex.extra["norm_stats_digest"] == trained.revised.stats.digest
    )
    assert ex.extra["revision_digest"] == rev.digest and ex.extra["seed"] == 0
    stated = ck.model_dump(mode="json")["execution"]["extra"]
    assert stated["recipe"] == recipe().to_dict() and ex.extra["recipe_sha256"] == recipe().digest()
    assert ex.extra["rate_hz"] == 30.0 and abs(ex.dt - 1 / 30) < 1e-12
    assert (ex.horizon, ex.steps_per_call) == (10, 5)
    assert ex.extra["command_space"] == "joint_position" and ex.action_spec.parts[0].space == "joint_position"
    assert stated["joint_order"] == [f"follower/{j}" for j in stated["joints"]]
    assert ck.artifact_key == ckm.artifact_key(WS, ex.extra["artifact_sha256"])
    job = trained.platform.meta.get(TrainingJob, ck.training_job_id)
    assert job.status == "succeeded" and job.output_checkpoint_id == ck.id and "exit status 0" in job.log


def test_training_is_deterministic_and_the_checkpoint_content_addressed(trained):
    again = train(trained)
    assert again.artifact_sha256 == trained.outcome.artifact_sha256
    assert again.checkpoint.id == trained.outcome.checkpoint.id and again.reused
    assert again.job.id != trained.outcome.job.id and again.job.output_checkpoint_id == again.checkpoint.id
    other = train(trained, seed=1)
    assert other.artifact_sha256 != trained.outcome.artifact_sha256 and other.checkpoint.id != again.checkpoint.id
    assert len(trained.platform.blob.list("checkpoints/")) == 2


def test_the_artifact_blob_is_write_once(trained):
    key = trained.outcome.checkpoint.artifact_key
    trained.platform.blob.put(key, b"other bytes")
    with pytest.raises(TrainingFailed, match="other bytes"):
        train(trained)
    assert trained.platform.blob.get(key) == b"other bytes"  # refused, not overwritten


# ---------------------------------------------------------------- what training reads


def test_eval_and_held_out_episodes_never_reach_training(trained, monkeypatch):
    from rplat.adapters.trainer import bc

    p = trained.platform
    sids = [r.session_id for r in trained.sessions]
    member = new_id("mem")
    rev = build_revision(
        p,
        sids,
        name="split",
        member=member,
        held_out={"episodes": [p.meta.find(Episode, session_id=sids[0])[0].id]},
        steps=[
            {"step": "integrity"},
            {"step": "split", "params": {"eval_fraction": 0.5, "seed": 3}},
            {"step": "stats"},
        ],
    )
    seen = {}
    real = bc.write_dataset

    def spy(path, info, arrays):
        seen["episodes"] = list(info["episodes"])
        return real(path, info, arrays)

    monkeypatch.setattr(bc, "write_dataset", spy)
    out = train_checkpoint(p, revision_id=rev.revision.id, recipe=recipe(), member_id=member)
    ev = set(rev.revision.episodes_in("eval"))
    assert ev and seen["episodes"] and not ev & set(seen["episodes"])
    assert set(seen["episodes"]) == set(rev.revision.episodes_in("train")) and out.episodes == len(seen["episodes"])


def test_an_episode_held_out_after_the_revision_was_made_refuses_training(trained):
    from rplat.data.revision import lock_held_out

    rev = trained.revised.revision
    ds = ckm_ds(trained)
    lock_held_out(
        ds,
        workspace_id=WS,
        task_id=rev.task_id,
        member_id=trained.member,
        episode_ids=[rev.episode_ids[0]],
        fraction=0.0,
        seed=0,
        candidates=list(rev.episode_ids),
    )
    n = len(trained.platform.meta.find(Checkpoint))
    with pytest.raises(TrainingRefused, match="held"):
        train(trained)
    nothing_stored(trained, n)


def ckm_ds(t):
    from a10_kit import datasets

    return datasets(t.platform)


def test_no_norm_stats_refuses_training(trained):
    p = trained.platform
    rev = build_revision(p, [r.session_id for r in trained.sessions], name="nostats", steps=[{"step": "integrity"}])
    with pytest.raises(TrainingRefused, match="no norm stats"):
        train_checkpoint(p, revision_id=rev.revision.id, recipe=recipe(), member_id=trained.member)


def test_stats_whose_artifact_changed_refuse_training(trained):
    ns = trained.revised.stats
    trained.platform.blob.put(ns.artifact_key, trained.platform.blob.get(ns.artifact_key) + b" ")
    with pytest.raises(TrainingRefused, match="not fresh"):
        train(trained)


def test_a_rights_restriction_on_either_copy_refuses_training(trained):
    meta = trained.platform.meta
    eid = trained.revised.revision.episode_ids[0]
    ep = meta.get(Episode, eid)
    meta.update(Episode, eid, rights=ep.rights.model_copy(update={"restrictions": ("no_commercial",)}))
    with pytest.raises(TrainingRefused, match="no_commercial"):
        train(trained)


# ---------------------------------------------------------------- failed jobs leave nothing


class Rewired:
    """Local compute whose job runs ``code`` instead of the trainer (with the trainer's arguments)."""

    def __init__(self, inner, code):
        self.inner, self.code = inner, code

    def submit(self, job):
        import dataclasses

        args = job.command[3:]
        return self.inner.submit(dataclasses.replace(job, command=(sys.executable, "-c", self.code, *args)))

    def __getattr__(self, name):
        return getattr(self.inner, name)


CRASH = (
    "import sys, pathlib; a = sys.argv[1:]; out = pathlib.Path(a[a.index('--out') + 1]); "
    "out.mkdir(parents=True); (out / 'model.bcmlp').write_bytes(b'RPLATBC1 partial'); sys.exit(7)"
)


def compute_for(t, code=None):
    from rplat import slots

    c = slots.create("compute", "local", root=t.platform.workdir("jobs"))
    return Rewired(c, code) if code else c


def test_a_crashed_job_yields_no_checkpoint_and_no_artifact(trained):
    n = len(trained.platform.meta.find(Checkpoint))
    with pytest.raises(TrainingFailed, match="exit status 7") as e:
        train_checkpoint(
            trained.platform,
            revision_id=trained.revised.revision.id,
            recipe=recipe(),
            member_id=trained.member,
            compute=compute_for(trained, CRASH),
        )
    job = trained.platform.meta.get(TrainingJob, e.value.job_id)
    assert job.status == "failed" and "exit status 7" in job.log and job.output_checkpoint_id is None
    nothing_stored(trained, n)


def test_a_timed_out_job_yields_no_checkpoint_and_no_artifact(trained):
    n = len(trained.platform.meta.find(Checkpoint))
    slow = "import time; time.sleep(60)"
    with pytest.raises(TrainingFailed, match="timed out") as e:
        train_checkpoint(
            trained.platform,
            revision_id=trained.revised.revision.id,
            recipe=recipe(max_seconds=0.5),
            member_id=trained.member,
            compute=compute_for(trained, slow),
        )
    assert trained.platform.meta.get(TrainingJob, e.value.job_id).status == "failed"
    nothing_stored(trained, n)


def test_an_exit_0_with_a_wrong_artifact_yields_nothing(trained):
    n = len(trained.platform.meta.find(Checkpoint))
    liar = (
        "import sys, pathlib; a = sys.argv[1:]; out = pathlib.Path(a[a.index('--out') + 1]); "
        "out.mkdir(parents=True); (out / 'model.bcmlp').write_bytes(b'not an artifact')"
    )
    with pytest.raises(TrainingFailed, match="does not load"):
        train_checkpoint(
            trained.platform,
            revision_id=trained.revised.revision.id,
            recipe=recipe(),
            member_id=trained.member,
            compute=compute_for(trained, liar),
        )
    nothing_stored(trained, n)


def test_an_interrupt_while_waiting_stops_the_job_and_records_it(trained, monkeypatch):
    c = compute_for(trained, "import time; time.sleep(60)")

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(c.inner, "wait", boom)
    n = len(trained.platform.meta.find(Checkpoint))
    with pytest.raises(KeyboardInterrupt):
        train_checkpoint(
            trained.platform,
            revision_id=trained.revised.revision.id,
            recipe=recipe(),
            member_id=trained.member,
            compute=c,
        )
    assert c.inner.active() == ()
    jobs = [j for j in trained.platform.meta.find(TrainingJob) if j.status == "failed"]
    assert jobs and "KeyboardInterrupt" in jobs[-1].log
    nothing_stored(trained, n)


def test_a_failure_after_the_commit_stores_no_checkpoint_and_keeps_the_content_addressed_blob(trained, monkeypatch):
    """Round 1: cleanup never deletes a committed, content-addressed blob (a twin job may hold it). The failed job
    leaves no checkpoint and no staging; its bytes stay unreferenced, and the same training later reuses them."""
    meta, blob = trained.platform.meta, trained.platform.blob
    real_put = meta.put_if_unmoved  # the checkpoint record's one write (round 3: under the rights locks)

    def put(rec, expect):
        if isinstance(rec, Checkpoint):
            raise OSError("disk full")
        return real_put(rec, expect)

    monkeypatch.setattr(meta, "put_if_unmoved", put)
    n, jobs = len(meta.find(Checkpoint)), {j.id for j in meta.find(TrainingJob)}
    with pytest.raises(OSError):
        train(trained, seed=11)
    monkeypatch.undo()
    assert len(meta.find(Checkpoint)) == n
    assert list((trained.platform.home / "work" / "training").iterdir()) == []
    failed = [j for j in meta.find(TrainingJob) if j.id not in jobs]
    assert [(j.status, j.output_checkpoint_id) for j in failed] == [("failed", None)]
    left = [k for k in blob.list("checkpoints/") if k != trained.outcome.checkpoint.artifact_key]
    assert len(left) == 1 and meta.find(Checkpoint, artifact_key=left[0]) == []  # unreferenced: nothing opens it
    out = train(trained, seed=11)
    assert out.checkpoint.artifact_key == left[0] and out.job.status == "succeeded"


# ---------------------------------------------------------------- the recipe and the command line


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda d: d["train"].pop("seed"), "missing"),
        (lambda d: d.update(trainer="lerobot"), "trainer"),
        (lambda d: d["execution"].update(steps_per_call=10), "steps_per_call"),
        (lambda d: d.update(max_seconds=0), "max_seconds"),
        (lambda d: d.update(extra=1), "unknown"),
    ],
)
def test_a_recipe_must_state_everything(change, why):
    d = recipe_dict()
    change(d)
    with pytest.raises(ValueError, match=why):
        ckm.TrainRecipe.from_dict(d)


def test_rplat_train_gives_a_checkpoint_id(trained, tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(trained.platform.home))
    f = tmp_path / "bc.yaml"
    f.write_text(yaml.safe_dump(recipe_dict(seed=4)))
    r = CliRunner().invoke(
        build_app(),
        ["train", "--revision", trained.revised.revision.id, "--recipe", str(f), "--member", trained.member],
    )
    assert r.exit_code == 0, r.output
    ck_id = r.output.split()[0]
    assert ck_id.startswith("ck_") and trained.platform.meta.get(Checkpoint, ck_id).execution.extra["seed"] == 4
    r = CliRunner().invoke(
        build_app(),
        ["--json", "train", "--revision", "ds_0000000000000000", "--recipe", str(f), "--member", trained.member],
    )
    assert r.exit_code == 2 and "no dataset revision" in r.output
    r = CliRunner().invoke(build_app(), ["checkpoint", "show", ck_id, "--json"])
    assert r.exit_code == 0 and json.loads(r.output)["id"] == ck_id
    assert NormStats  # the stats record type the checkpoint names


def test_a_failed_retrain_never_deletes_an_artifact_a_checkpoint_uses(trained, monkeypatch):
    key = trained.outcome.checkpoint.artifact_key
    trained.platform.blob.delete(key)  # so this run writes it again and owns the write
    meta = trained.platform.meta
    real = meta.update

    def update(cls, id, **fields):
        if cls is TrainingJob and fields.get("status") == "succeeded":
            raise OSError("store went away")
        return real(cls, id, **fields)

    monkeypatch.setattr(meta, "update", update)
    with pytest.raises(OSError):
        train(trained)
    assert trained.platform.blob.exists(key)  # checkpoint ck_... names it: kept


def test_bytes_removed_by_a_twin_before_the_record_lands_are_put_back(trained, monkeypatch):
    meta, blob = trained.platform.meta, trained.platform.blob
    real = meta.put_if_unmoved  # the checkpoint record's one write (round 3: under the rights locks)
    hit = []

    def put(rec, expect):
        if isinstance(rec, Checkpoint):  # the twin's failure path deletes the shared bytes right here
            blob.delete(rec.artifact_key)
            hit.append(rec.id)
        return real(rec, expect)

    monkeypatch.setattr(meta, "put_if_unmoved", put)
    out = train(trained, seed=12)
    monkeypatch.undo()
    assert hit == [out.checkpoint.id]
    from rplat.improve.checkpoint import open_checkpoint

    assert open_checkpoint(meta, blob, out.checkpoint.id).policy.artifact_sha256 == out.artifact_sha256


def test_a_twin_jobs_checkpoint_landing_first_is_reused_and_keeps_its_latency(trained, monkeypatch):
    from rplat.improve import latency as lat

    meta = trained.platform.meta
    ck_id = trained.outcome.checkpoint.id
    r = lat.LatencyResult(
        host=lat.host_id(),
        artifact_sha256=trained.outcome.artifact_sha256,
        calls=500,
        p50_ms=0.1,
        p99_ms=0.2,
        max_ms=0.3,
        load1=1.0,
        measured_at=1.0,
    )
    lat.record(meta, ck_id, r)
    real = meta.try_get
    seen = {"n": 0}

    def try_get(cls, id):
        if cls is Checkpoint and id == ck_id and seen["n"] == 0:
            seen["n"] = 1
            return None  # this job looked before the twin's record landed
        return real(cls, id)

    monkeypatch.setattr(meta, "try_get", try_get)
    out = train(trained)
    monkeypatch.undo()
    assert out.reused and out.checkpoint.id == ck_id and seen["n"] == 1
    assert meta.get(Checkpoint, ck_id).metrics == {**trained.outcome.checkpoint.metrics, **r.metrics()}
