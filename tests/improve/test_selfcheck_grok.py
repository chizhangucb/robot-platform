"""The Grok self-check pass found these; each probe is kept here as a test."""

import time

import pytest
from a10_kit import RATE, recipe

from rplat import slots
from rplat.improve import latency as lat
from rplat.improve.checkpoint import TrainingFailed, open_checkpoint, train_checkpoint
from rplat.schema import Checkpoint, TrainingJob


def train(t, **over):
    return train_checkpoint(t.platform, revision_id=t.revised.revision.id, recipe=recipe(**over), member_id=t.member)


# 1. a latency result that is not a measurement never passes the start gate


@pytest.mark.parametrize("p50, p99, mx", [(0.0, 0.0, 0.0), (-1.0, -1.0, -1.0), (0.1, 0.05, 0.2), (0.1, 0.2, 0.15)])
def test_a_zero_negative_or_disordered_result_is_not_stored_and_not_accepted(trained, p50, p99, mx):
    ck_id = trained.outcome.checkpoint.id
    r = lat.LatencyResult(
        host=lat.host_id(),
        artifact_sha256=trained.outcome.artifact_sha256,
        calls=1000,
        p50_ms=p50,
        p99_ms=p99,
        max_ms=mx,
        load1=1.0,
        measured_at=time.time(),
    )
    with pytest.raises(ValueError, match="not a measurement"):
        lat.record(trained.platform.meta, ck_id, r)
    meta = trained.platform.meta  # written behind record's back: the gate still refuses it
    meta.update(Checkpoint, ck_id, metrics={**meta.get(Checkpoint, ck_id).metrics, **r.metrics()})
    assert "not a measurement" in lat.latency_problem(meta.get(Checkpoint, ck_id), rate_hz=RATE)


@pytest.mark.parametrize("clock", ["stuck", "backwards"])
def test_a_clock_that_does_not_move_forward_measures_nothing(trained, clock):
    op = open_checkpoint(trained.platform.meta, trained.platform.blob, trained.outcome.checkpoint.id)
    ticks = iter(range(10**6, 0, -1)) if clock == "backwards" else None
    fake = (lambda: 5) if clock == "stuck" else (lambda: next(ticks))
    with pytest.raises(lat.LatencyRefused, match="clock"):
        lat.benchmark(
            op.policy, artifact_sha256=trained.outcome.artifact_sha256, calls=lat.MIN_CALLS, warmup=1, clock=fake
        )


# 2. a failed save keeps the artifact that was there


def test_a_failed_save_keeps_the_previous_artifact(tmp_path, monkeypatch):
    import os

    p = slots.create("policy", "bc_mlp", seed=1)
    p.load(None)
    path = tmp_path / "m.bcmlp"
    p.save(str(path))
    before = path.read_bytes()
    q = slots.create("policy", "bc_mlp", seed=2)
    q.load(None)
    real = os.fsync

    def boom(fd):
        raise OSError("disk full mid-save")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError, match="disk full"):
        q.save(str(path))
    monkeypatch.setattr(os, "fsync", real)
    assert path.read_bytes() == before and [f.name for f in tmp_path.iterdir()] == ["m.bcmlp"]


# 3. a stored checkpoint is never reported as a job with no output


def test_a_success_record_that_fails_once_is_tried_again(trained, monkeypatch):
    meta = trained.platform.meta
    real = meta.update
    n = {"k": 0}

    def update(cls, id, **fields):
        if cls is TrainingJob and fields.get("status") == "succeeded" and n["k"] == 0:
            n["k"] = 1
            raise OSError("store blinked")
        return real(cls, id, **fields)

    monkeypatch.setattr(meta, "update", update)
    out = train(trained, seed=21)
    assert out.job.status == "succeeded" and out.job.output_checkpoint_id == out.checkpoint.id


def test_a_success_record_that_never_lands_still_names_the_checkpoint(trained, monkeypatch):
    meta = trained.platform.meta
    real = meta.update

    def update(cls, id, **fields):
        if cls is TrainingJob and fields.get("status") == "succeeded":
            raise OSError("could not record success")
        return real(cls, id, **fields)

    monkeypatch.setattr(meta, "update", update)
    before = {c.id for c in meta.find(Checkpoint)}
    with pytest.raises(OSError):
        train(trained, seed=22)
    monkeypatch.undo()
    (new,) = [c for c in meta.find(Checkpoint) if c.id not in before]
    job = meta.get(TrainingJob, new.training_job_id)
    assert job.output_checkpoint_id == new.id and new.id in job.log
    assert open_checkpoint(meta, trained.platform.blob, new.id).policy.artifact_sha256 is not None


# 4. every TrainingFailed names its job


def test_a_blob_conflict_names_the_failed_job(trained):
    key = trained.outcome.checkpoint.artifact_key
    trained.platform.blob.put(key, b"other bytes")
    with pytest.raises(TrainingFailed) as e:
        train(trained)
    assert e.value.job_id is not None
    assert trained.platform.meta.get(TrainingJob, e.value.job_id).status == "failed"


# 5. status while a cancel stops the job: never terminal before the group is gone; then it names the exit status
#    (round 1: a terminal "cancelled" with no exit status was readable while the group was still being stopped)


def test_status_read_while_a_cancel_reaps_is_not_terminal_until_the_group_is_gone(tmp_path, monkeypatch):
    import sys
    import threading

    from rplat.adapters.compute import local
    from rplat.slots import JobSpec

    c = slots.create("compute", "local", root=tmp_path / "jobs")
    jid = c.submit(
        JobSpec(
            name="t", command=(sys.executable, "-c", "import time; time.sleep(60)"), max_cost_usd=0.0, max_seconds=60.0
        )
    )
    stopping, go = threading.Event(), threading.Event()
    real = local._stop_group

    def slow_stop(proc):
        stopping.set()
        go.wait(10)  # status is read here: the cancel has asked, the group is not stopped yet
        return real(proc)

    monkeypatch.setattr(local, "_stop_group", slow_stop)
    got = {}
    t = threading.Thread(target=lambda: got.update(st=c.cancel(jid)))
    t.start()
    assert stopping.wait(10)
    during = c.status(jid)
    assert not during.done and during.state == "running"
    assert during.detail == "cancel requested: stopping its process group"
    assert jid in c.active()
    go.set()
    t.join(20)
    after = c.status(jid)
    assert got["st"] == after
    assert after.state == "cancelled" and "process group stopped, exit status" in after.detail
    assert c.exit_status(jid) is not None
