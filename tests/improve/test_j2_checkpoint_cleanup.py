"""CHI-1001: unreferenced checkpoint artifacts are cleaned up, never one still referenced, and a blob put that fails
leaves nothing behind."""
import errno
import hashlib
import json
import os
import threading
from pathlib import Path

import pytest
from a10_kit import WS, recipe
from typer.testing import CliRunner

from rplat.adapters.blob import local as local_blob
from rplat.adapters.blob.local import LocalBlobStore
from rplat.cli import build_app
from rplat.improve import checkpoint as ckm
from rplat.improve.checkpoint import (
    ARTIFACT_PREFIX,
    TrainingFailed,
    artifact_key,
    artifact_lock,
    collect_artifacts,
    open_checkpoint,
    train_checkpoint,
)
from rplat.schema import Event

OLD = 10 * 24 * 3600  # seconds: well past the minimum age


def _orphan(platform, data: bytes = b"orphan artifact bytes", *, age_s: float = OLD, ws: str = WS) -> str:
    key = artifact_key(ws, hashlib.sha256(data).hexdigest())
    platform.blob.put(key, data)
    t = os.stat(platform.blob.path(key)).st_mtime - age_s
    os.utime(platform.blob.path(key), (t, t))
    return key


def _tmp_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.name.endswith(".rplat-tmp")]


# ---------------------------------------------------------------- a failed blob put leaves no temp file


@pytest.mark.parametrize("how", ["full_disk", "rename_fails", "ctrl_c"])
def test_a_failed_put_removes_its_temp_file(tmp_path, monkeypatch, how):
    store = LocalBlobStore(str(tmp_path / "blobs"))
    store.put("a/b.bin", b"before")
    real_write = Path.write_bytes

    def full_disk(self, data):
        if self.name.endswith(".rplat-tmp"):
            real_write(self, bytes(data)[:3])  # part of it reached the disk
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, data)

    def rename_fails(src, dst):
        raise OSError(errno.EIO, "I/O error")

    def ctrl_c(self, data):
        real_write(self, bytes(data)[:3])
        raise KeyboardInterrupt

    if how == "rename_fails":
        monkeypatch.setattr(local_blob.os, "replace", rename_fails)
    else:
        monkeypatch.setattr(Path, "write_bytes", full_disk if how == "full_disk" else ctrl_c)
    with pytest.raises((OSError, KeyboardInterrupt)):
        store.put("a/b.bin", b"after, longer than before")
    monkeypatch.undo()
    assert _tmp_files(tmp_path / "blobs") == []
    assert store.get("a/b.bin") == b"before"  # the key holds what it held
    assert store.list() == ["a/b.bin"]


# ---------------------------------------------------------------- the cleanup


def test_an_orphan_is_listed_then_deleted_and_a_referenced_artifact_stays(trained):
    p = trained.platform
    ck = trained.outcome.checkpoint
    orphan = _orphan(p)
    dry = collect_artifacts(p)
    assert dry.refused is None and dry.deletable == [orphan] and dry.deleted == []
    assert p.blob.exists(orphan)  # a dry run deletes nothing
    assert dry.kept[ck.artifact_key] == f"referenced by checkpoint {ck.id}"
    done = collect_artifacts(p, apply=True)
    assert done.deleted == [orphan] and not p.blob.exists(orphan)
    assert p.blob.exists(ck.artifact_key)
    open_checkpoint(p.meta, p.blob, ck.id)  # still opens


def test_a_young_orphan_stays(trained):
    p = trained.platform
    young = _orphan(p, age_s=5)
    rep = collect_artifacts(p, apply=True)
    assert rep.deleted == [] and p.blob.exists(young)
    assert "minimum age" in rep.kept[young]
    assert collect_artifacts(p, apply=True, min_age_s=0).deleted == [young]


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True, "1"])
def test_a_bad_minimum_age_refuses(trained, bad):
    orphan = _orphan(trained.platform)
    rep = collect_artifacts(trained.platform, apply=True, min_age_s=bad)
    assert rep.refused and "min_age_s" in rep.refused and trained.platform.blob.exists(orphan)


def test_any_record_that_names_a_key_keeps_it_even_in_free_text(trained):
    p = trained.platform
    orphan = _orphan(p)
    p.event("note", workspace_id=WS, message=f"kept for the audit: {orphan}, see the log")
    rep = collect_artifacts(p, apply=True)
    assert rep.deleted == [] and p.blob.exists(orphan)
    assert rep.kept[orphan].startswith("referenced by event ")


def test_a_key_not_named_like_an_artifact_stays(trained):
    p = trained.platform
    odd = [f"{ARTIFACT_PREFIX}/{WS}/notes.txt", f"{ARTIFACT_PREFIX}/{WS}/{'0' * 64}.bcmlp.bak",
           f"{ARTIFACT_PREFIX}/{WS}/{'A' * 64}.bcmlp", f"{ARTIFACT_PREFIX}/{WS}/x/{'0' * 64}.bcmlp"]
    for k in odd:
        p.blob.put(k, b"hand written")
        t = os.stat(p.blob.path(k)).st_mtime - OLD
        os.utime(p.blob.path(k), (t, t))
    rep = collect_artifacts(p, apply=True)
    assert rep.deleted == [] and all(p.blob.exists(k) for k in odd)
    assert all("not named like" in rep.kept[k] for k in odd)


def test_a_reference_that_cannot_be_read_refuses_the_whole_run(trained, monkeypatch):
    p = trained.platform
    orphan = _orphan(p)
    real = p.meta.find

    def find(cls, **where):
        if cls is Event:
            raise ValueError("a record that does not parse")
        return real(cls, **where)

    monkeypatch.setattr(p.meta, "find", find)
    rep = collect_artifacts(p, apply=True)
    assert rep.refused and "cannot be read" in rep.refused and rep.deleted == []
    assert p.blob.exists(orphan)


def test_a_shared_blob_store_refuses(trained, monkeypatch):
    p = trained.platform
    orphan = _orphan(p)
    monkeypatch.setattr(LocalBlobStore, "REMOTE", True)
    rep = collect_artifacts(p, apply=True)
    assert rep.refused and "shared" in rep.refused and p.blob.exists(orphan)


def test_a_store_with_no_local_path_refuses(tmp_path):
    from rplat.adapters.blob.fake import FakeBlobStore
    from rplat.adapters.meta.fake import FakeMetaStore

    class P:
        meta, blob, home = FakeMetaStore(), FakeBlobStore(), tmp_path

    P.blob.put(artifact_key(WS, "a" * 64), b"x")
    rep = collect_artifacts(P(), apply=True)
    assert rep.refused and "no local path" in rep.refused and P.blob.exists(artifact_key(WS, "a" * 64))


def test_a_file_a_station_has_not_synced_stays_and_a_running_sync_refuses(trained):
    from rplat.station.buffer import BLOB, Item, Outbox, outbox_path

    p = trained.platform
    orphan = _orphan(p)
    box = Outbox(outbox_path(p.home))
    try:
        box.offer("srv-1", [Item(BLOB, orphan, "d" * 64, 3)])
        rep = collect_artifacts(p, apply=True)
        assert rep.deleted == [] and rep.kept[orphan] == "queued for sync to srv-1 (pending)"
        with box.lock():  # a sync runs now
            rep = collect_artifacts(p, apply=True)
        assert rep.refused and "sync" in rep.refused and p.blob.exists(orphan)
    finally:
        box.close()


def test_the_cleanup_waits_for_the_artifact_lock(trained):
    """Check then act is one step: while anyone holds the artifact lock (training between its commit and its record),
    the cleanup does not list, read or delete."""
    p = trained.platform
    orphan = _orphan(p)
    got: dict = {}
    with artifact_lock(p.blob) as held:
        assert held
        t = threading.Thread(target=lambda: got.update(rep=collect_artifacts(p, apply=True)))
        t.start()
        t.join(1.0)
        assert t.is_alive() and p.blob.exists(orphan)  # it waits
    t.join(20)
    assert got["rep"].deleted == [orphan]


# ---------------------------------------------------------------- the race the review found


def test_a_retrain_that_reuses_an_orphan_never_loses_it_to_a_cleanup(trained, monkeypatch):
    """A training fails after its commit and leaves an orphan; a retrain makes the same bytes and reuses the key. A
    cleanup that runs while the retrain is between its commit and its record waits for the record, then keeps the
    artifact: the checkpoint opens."""
    p = trained.platform
    rev = trained.revised.revision.id
    real_put = p.meta.put_if_unmoved

    def fails_once(rec, expect):
        monkeypatch.setattr(p.meta, "put_if_unmoved", real_put)
        raise ValueError("the store went away")

    monkeypatch.setattr(p.meta, "put_if_unmoved", fails_once)
    before = set(p.blob.list(ARTIFACT_PREFIX + "/"))
    with pytest.raises((TrainingFailed, ValueError)):
        train_checkpoint(p, revision_id=rev, recipe=recipe(seed=7), member_id=trained.member)
    orphans = sorted(set(p.blob.list(ARTIFACT_PREFIX + "/")) - before)
    assert len(orphans) == 1  # the failure after the commit left one
    assert collect_artifacts(p, min_age_s=0).deletable == orphans

    real_commit = ckm._commit_artifact
    seen: dict = {}

    def commit_then_race(blob, key, data, sha):
        real_commit(blob, key, data, sha)
        assert key == orphans[0]  # the retrain made the same bytes: it reuses the orphan's key
        t = threading.Thread(target=lambda: seen.update(rep=collect_artifacts(p, apply=True, min_age_s=0)))
        t.start()
        t.join(1.0)
        seen["waited"] = t.is_alive()  # the cleanup cannot run between the commit and the record
        seen["thread"] = t

    monkeypatch.setattr(ckm, "_commit_artifact", commit_then_race)
    out = train_checkpoint(p, revision_id=rev, recipe=recipe(seed=7), member_id=trained.member)
    seen["thread"].join(30)
    assert seen["waited"]
    rep = seen["rep"]
    assert rep.deleted == [] and rep.kept[orphans[0]] == f"referenced by checkpoint {out.checkpoint.id}"
    assert out.checkpoint.artifact_key == orphans[0] and p.blob.exists(orphans[0])
    open_checkpoint(p.meta, p.blob, out.checkpoint.id)


def test_training_commits_the_artifact_under_the_artifact_lock(trained, monkeypatch):
    import fcntl

    p = trained.platform
    real_commit = ckm._commit_artifact
    held: list[bool] = []

    def probe(blob, key, data, sha):
        fd = os.open(p.blob.path(ARTIFACT_PREFIX), os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append(False)
        except BlockingIOError:
            held.append(True)
        finally:
            os.close(fd)
        real_commit(blob, key, data, sha)

    monkeypatch.setattr(ckm, "_commit_artifact", probe)
    train_checkpoint(p, revision_id=trained.revised.revision.id, recipe=recipe(seed=3), member_id=trained.member)
    assert held == [True]


def test_a_rights_change_after_the_job_commits_nothing(trained, monkeypatch):
    """The rights read after the job finished refuses before the commit: no orphan is made at all."""
    p = trained.platform
    calls = {"n": 0}
    real = ckm._rights_again

    def changed_after_job(ds, eps, decided, when):
        calls["n"] += 1
        if when == "after the job finished":
            return [f"{when}: the rights of episode {eps[0]} were written since training was decided"]
        return real(ds, eps, decided, when)

    monkeypatch.setattr(ckm, "_rights_again", changed_after_job)
    before = set(p.blob.list(ARTIFACT_PREFIX + "/"))
    with pytest.raises(TrainingFailed, match="after the job finished"):
        train_checkpoint(p, revision_id=trained.revised.revision.id, recipe=recipe(seed=5), member_id=trained.member)
    assert set(p.blob.list(ARTIFACT_PREFIX + "/")) == before


# ---------------------------------------------------------------- the command


def test_the_gc_command(trained, monkeypatch):
    p = trained.platform
    orphan = _orphan(p)
    monkeypatch.setenv("RPLAT_HOME", str(p.home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    run = CliRunner().invoke
    r = run(build_app(), ["checkpoint", "gc"])
    assert r.exit_code == 0, r.output
    assert f"unreferenced {orphan}" in r.output and "dry run" in r.output and p.blob.exists(orphan)
    r = run(build_app(), ["checkpoint", "gc", "--apply", "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["deleted"] == [orphan] and not p.blob.exists(orphan)
    r = run(build_app(), ["checkpoint", "gc", "--min-age-s", "-1"])
    assert r.exit_code == 2 and "refused" in r.output
