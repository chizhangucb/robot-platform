"""CHI-1001: unreferenced checkpoint artifacts are cleaned up, never one still referenced, and a blob put that fails
leaves nothing behind."""
import errno
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from a10_kit import WS, recipe
from typer.testing import CliRunner

from rplat.adapters.blob import local as local_blob
from rplat.adapters.blob.local import USERS_FILE, LocalBlobStore, Users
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
from rplat.config import Config
from rplat.platform import Platform
from rplat.schema import Event
from rplat.store.integrity import HoldUnsupported

OLD = 10 * 24 * 3600  # seconds: well past the minimum age


def _sole_user(p) -> None:
    """The golden home is copied for each test, list of users included, so the copy's list names the golden home's
    meta store as well as its own. A home that was never copied names itself alone: make the copy say so."""
    p.blob._inner._write_users(Users(frozenset({p.meta.store_key}), None))


@pytest.fixture
def trained(trained):
    _sole_user(trained.platform)
    return trained


def _pause() -> None:
    threading.Event().wait(0.02)


def _db(p) -> str:
    return p.meta.store_key.removeprefix("sqlite:")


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
    used = p.blob.status()["used_bytes"]
    done = collect_artifacts(p, apply=True)
    assert done.deleted == [orphan] and not p.blob.exists(orphan)
    assert p.blob.status()["used_bytes"] == used - len(b"orphan artifact bytes")  # the storage cap counts it gone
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


def test_a_reference_that_cannot_be_read_refuses_the_whole_run(trained):
    p = trained.platform
    orphan = _orphan(p)
    e = p.event("note", workspace_id=WS, message="soon unreadable")
    with sqlite3.connect(_db(p)) as db:
        db.execute("UPDATE records SET body = ? WHERE kind = 'event' AND id = ?", ('{"id": "' + e.id, e.id))
    rep = collect_artifacts(p, apply=True)
    assert rep.refused and "cannot be read" in rep.refused and f"event {e.id} does not read" in rep.refused
    assert rep.deleted == [] and p.blob.exists(orphan)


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
    the cleanup does not list, read or delete. It waits for it, up to its lock timeout."""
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


def test_an_artifact_lock_held_past_the_timeout_refuses_and_never_waits_for_ever(trained):
    p = trained.platform
    orphan = _orphan(p)
    got: dict = {}
    with artifact_lock(p.blob):
        t = threading.Thread(target=lambda: got.update(rep=collect_artifacts(p, apply=True, lock_timeout_s=0.3)))
        t.start()
        t.join(10)
        assert not t.is_alive(), "the cleanup still waits for the artifact lock"
    rep = got["rep"]
    assert rep.refused and rep.refused.startswith("the artifact lock cannot be taken (TimeoutError")
    assert rep.deleted == [] and p.blob.exists(orphan)


# ---------------------------------------------------------------- round 1: no record lands between read and delete

WRITER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    Path(sys.argv[4]).write_text("ready")
    from rplat.adapters.meta.sqlite import SQLiteStore
    from rplat.schema import Event
    SQLiteStore(sys.argv[1]).put(Event(workspace_id=sys.argv[2], type="note", data={"artifact": sys.argv[3]}))
    Path(sys.argv[5]).write_text(repr(time.time()))
""")


def test_a_record_another_process_commits_after_the_read_lands_only_after_the_deletes(trained, tmp_path,
                                                                                        monkeypatch):
    """Codex B1: a separate process (its own SQLite connection, no artifact lock) writes a record naming an orphan
    right after the cleanup read every record. The read and the deletes are one exclusive transaction on the meta
    store, so the record cannot be committed before the cleanup's last delete: the writer waits, then lands."""
    p = trained.platform
    orphan = _orphan(p)
    ready, committed = tmp_path / "ready", tmp_path / "committed"
    real_refs, real_delete = ckm.artifact_references, LocalBlobStore.delete
    seen: dict = {}

    def refs_then_write(*a, **k):
        out = real_refs(*a, **k)
        seen["writer"] = subprocess.Popen([sys.executable, "-c", WRITER, _db(p), WS, orphan, str(ready),
                                           str(committed)])
        end = time.time() + 30
        while not ready.exists() and time.time() < end:
            _pause()
        try:
            seen["writer"].wait(5)  # a writer the cleanup does not hold off commits well within this
        except subprocess.TimeoutExpired:
            pass
        return out

    def delete(store, key):
        seen.setdefault("deleted_at", time.time())
        real_delete(store, key)

    monkeypatch.setattr(ckm, "artifact_references", refs_then_write)
    monkeypatch.setattr(LocalBlobStore, "delete", delete)
    rep = collect_artifacts(p, apply=True)
    assert seen["writer"].wait(60) == 0
    assert rep.refused is None and rep.deleted == [orphan]
    assert float(committed.read_text()) > seen["deleted_at"], "a record naming the key was committed before its delete"
    assert [e for e in p.meta.find(Event) if e.data.get("artifact") == orphan]  # the writer did land, afterwards


def test_a_writer_that_holds_the_meta_store_refuses_the_run(trained):
    """The cleanup's hold on the meta store is taken within its lock timeout or the run is refused, by name."""
    p = trained.platform
    orphan = _orphan(p)
    db = sqlite3.connect(_db(p), isolation_level=None)
    try:
        db.execute("BEGIN IMMEDIATE")  # another process mid-write
        rep = collect_artifacts(p, apply=True, lock_timeout_s=0.3)
    finally:
        db.execute("ROLLBACK")
        db.close()
    assert rep.refused and rep.refused.startswith("the meta store's writers cannot be held off (WritesBusy")
    assert rep.deleted == [] and p.blob.exists(orphan)
    assert collect_artifacts(p, apply=True).deleted == [orphan]  # free again: it runs


def test_a_meta_store_that_cannot_hold_its_writers_refuses(trained, monkeypatch):
    p = trained.platform
    orphan = _orphan(p)

    def postgres(timeout_s):
        raise HoldUnsupported("postgresql meta store: holding every writer off is not built for it")

    monkeypatch.setattr(p.meta, "hold_writes", postgres)
    rep = collect_artifacts(p, apply=True)
    assert rep.refused and "HoldUnsupported: postgresql meta store" in rep.refused and p.blob.exists(orphan)

    class NoHold:
        store_key = p.meta.store_key

    class P:
        meta, blob, home = NoHold(), p.blob, p.home

    rep = collect_artifacts(P(), apply=True)
    assert rep.refused and "cannot name itself or hold its writers off" in rep.refused and p.blob.exists(orphan)


# ---------------------------------------------------------------- round 1: who uses the blob directory


def test_another_home_on_the_same_blob_directory_refuses(trained, tmp_path):
    """Live B2: a second home whose blob directory is this one's. Its records are in its own meta store, which this
    home's cleanup does not read: the run is refused and its artifact stays."""
    a = trained.platform
    root = Path(a.blob.path(ARTIFACT_PREFIX)).parent
    (tmp_path / "B").mkdir()
    b = Platform(Config(home=tmp_path / "B"), blob=LocalBlobStore(str(root)))
    key = _orphan(b, b"home B's artifact")
    b.event("note", workspace_id=WS, artifact=key)
    rep = collect_artifacts(a, apply=True)
    assert rep.refused and f"is also used by ['{b.meta.store_key}']" in rep.refused
    assert rep.deleted == [] and b.blob.exists(key)


@pytest.mark.parametrize("how", ["used_before_the_list", "unreadable", "missing", "a_store_with_no_name"])
def test_a_blob_directory_whose_users_are_not_known_refuses(trained, how):
    p = trained.platform
    orphan = _orphan(p)
    raw = p.blob._inner
    users = raw.root / USERS_FILE
    if how == "used_before_the_list":  # files there before any build recorded its users
        users.unlink()
        p = Platform.ephemeral(p.home)
        want = "the directory held files before rplat recorded who uses it"
    elif how == "unreadable":
        users.write_text("{not json")
        want = "cannot be read"
    elif how == "missing":
        users.unlink()
        want = "no list of users is recorded"
    else:
        raw.add_user(None)
        want = "a meta store with no name used it"
    rep = collect_artifacts(p, apply=True)
    assert rep.refused and "are not known" in rep.refused and want in rep.refused, rep.refused
    assert rep.deleted == [] and p.blob.exists(orphan)


def test_this_home_alone_runs_and_a_home_that_joins_waits_for_the_run(trained):
    p = trained.platform
    raw = p.blob._inner
    with raw.users(1.0) as users:
        assert users == Users(frozenset({p.meta.store_key}), None)
        t = threading.Thread(target=raw.add_user, args=("sqlite:/elsewhere/meta.db",))
        t.start()
        t.join(0.5)
        assert t.is_alive()  # a new home is not added while a cleanup holds the list
    t.join(10)
    with raw.users(1.0) as users:
        assert users.stores == {p.meta.store_key, "sqlite:/elsewhere/meta.db"}
    assert USERS_FILE not in raw.list() and all(not k.endswith(USERS_FILE) for k in raw.list())
    with pytest.raises(ValueError, match="reserved"):
        raw.put(USERS_FILE.upper(), b"x")


def test_a_new_home_names_itself_alone(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    with p.blob._inner.users(1.0) as users:
        assert users == Users(frozenset({p.meta.store_key}), None)
    Platform.ephemeral(tmp_path / "home")  # opened again: the same meta store, nothing new
    with p.blob._inner.users(1.0) as users:
        assert users == Users(frozenset({p.meta.store_key}), None)


# ---------------------------------------------------------------- round 1: any spelling, any kind


@pytest.mark.parametrize("spell", ["upper", "upper_digest", "mixed_prefix", "double_slash", "digest_only"])
def test_a_reference_by_any_spelling_keeps_the_artifact(trained, spell):
    """Codex and live: the same file by another spelling (this disk ignores case; a path with an empty part). A
    record names an artifact when its sha256 appears in it in any case."""
    p = trained.platform
    orphan = _orphan(p)
    digest = orphan.rsplit("/", 1)[1].removesuffix(".bcmlp")
    text = {"upper": orphan.upper(), "upper_digest": orphan.replace(digest, digest.upper()),
            "mixed_prefix": orphan.replace("checkpoints/", "Checkpoints/"),
            "double_slash": orphan.replace("/", "//"), "digest_only": f"artifact sha256 {digest.upper()}"}[spell]
    p.event("note", workspace_id=WS, message=f"see {text}")
    rep = collect_artifacts(p, apply=True)
    assert rep.deleted == [] and p.blob.exists(orphan)
    assert rep.kept[orphan].startswith("referenced by event ")


def test_a_record_of_a_kind_this_build_does_not_know_refuses(trained):
    p = trained.platform
    orphan = _orphan(p)
    with sqlite3.connect(_db(p)) as db:
        db.execute("INSERT INTO records (kind, id, workspace_id, body, version) VALUES (?, ?, ?, ?, 1)",
                   ("future_kind", "fk_1", WS, json.dumps({"id": "fk_1", "artifact": orphan})))
    rep = collect_artifacts(p, apply=True)
    assert rep.refused and "future_kind fk_1 is of a kind this build does not know" in rep.refused
    assert rep.deleted == [] and p.blob.exists(orphan)


# ---------------------------------------------------------------- round 1: a put killed by SIGTERM

KILLED_PUT = textwrap.dedent("""
    import sys, threading
    from pathlib import Path
    from rplat.adapters.blob.local import LocalBlobStore
    real = Path.write_bytes
    def stall(self, data):
        n = real(self, bytes(data)[:3])
        Path(sys.argv[2]).write_text("ready")
        threading.Event().wait(120)
        return n
    Path.write_bytes = stall
    LocalBlobStore(sys.argv[1]).put("sessions/target.bin", b"replacement bytes")
""")


def test_a_put_killed_by_sigterm_leaves_a_partial_file_the_cleanup_removes(trained, tmp_path):
    """Codex and live: SIGTERM ends the process without Python's cleanup, so ``put`` cannot remove its temp file.
    The cleanup removes it once its process is gone and it is past the minimum age; the key keeps what it held, and
    a temp file whose process lives stays."""
    p = trained.platform
    root = Path(p.blob.path(ARTIFACT_PREFIX)).parent
    p.blob.put("sessions/target.bin", b"original")
    ready = tmp_path / "ready"
    w = subprocess.Popen([sys.executable, "-c", KILLED_PUT, str(root), str(ready)])
    end = time.time() + 30
    while not ready.exists() and time.time() < end:
        _pause()
    w.send_signal(signal.SIGTERM)
    w.wait(30)
    left = _tmp_files(root)
    assert len(left) == 1 and f".{w.pid}." in left[0].name
    live = root / "sessions" / f".other.bin.{os.getpid()}.0123abcd.rplat-tmp"  # this process: still writing
    live.write_bytes(b"in progress")
    rel = left[0].relative_to(root).as_posix()
    young = collect_artifacts(p, apply=True)
    assert young.stale_temp == [] and left[0].exists()  # under the minimum age
    odd = [root / "sessions" / f".x.bin.{n}.0123abcd.rplat-tmp" for n in ("0", "99999999999999999999999", "4294967297")]
    for f in odd:  # no pid a put could have written (Grok self-check: a huge one raised OverflowError): kept
        f.write_bytes(b"?")
        os.utime(f, (1, 1))
    rep = collect_artifacts(p, apply=True, min_age_s=0)
    assert rep.refused is None and rep.stale_temp == [rel] and rep.temp_deleted == [rel]
    assert sorted(_tmp_files(root)) == sorted([live, *odd])
    assert p.blob.get("sessions/target.bin") == b"original"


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


def test_a_sweep_that_fails_after_the_deletes_says_so_and_never_says_refused(trained, monkeypatch):
    """Failure paths end honestly: artifacts were deleted, so a later error is a failure, not a refusal."""
    p = trained.platform
    orphan = _orphan(p)

    def broken(*a, **k):
        raise OSError("the blob directory cannot be walked")

    monkeypatch.setattr(ckm, "_stale_temp", broken)
    rep = collect_artifacts(p, apply=True)
    assert rep.refused is None and rep.deleted == [orphan] and not p.blob.exists(orphan)
    assert rep.failed == {"partial-write files": "OSError: the blob directory cannot be walked"}


# ---------------------------------------------------------------- round 2: a put never lands between look and delete

PUTTER = textwrap.dedent("""
    import sys
    from pathlib import Path
    from rplat.adapters.blob.local import LocalBlobStore
    root, key, ready = sys.argv[1:4]
    store = LocalBlobStore(root)
    Path(ready).write_text("ready")
    store.put(key, b"orphan artifact bytes")
""")


@pytest.mark.parametrize("spelling", ["same", "upper_top"])
def test_a_put_of_an_artifact_never_lands_between_the_cleanups_look_and_its_delete(trained, tmp_path, monkeypatch,
                                                                                   spelling):
    """Round 2 (Codex): another process (a sync push or pull) rewrites an old unreferenced artifact while the cleanup
    runs. Its put lands before the cleanup looks (a fresh file, kept by age) or after its last delete, never between
    the two: the bytes are there afterwards, so a record it commits next names a file that exists."""
    p = trained.platform
    orphan = _orphan(p)
    path = Path(p.blob.path(orphan))
    root = path.parents[len(Path(orphan).parts) - 1]
    put_key = orphan if spelling == "same" else "CHECKPOINTS" + orphan[len("checkpoints"):]
    if spelling != "same" and not (root / "CHECKPOINTS").is_dir():
        pytest.skip("a case-sensitive disk: another spelling is another directory")
    ready = tmp_path / "ready"
    real_delete = LocalBlobStore.delete
    seen: dict = {}

    def delete(store, key):
        if key == orphan and "putter" not in seen:  # after the cleanup's look, before its delete
            seen["putter"] = subprocess.Popen([sys.executable, "-c", PUTTER, str(root), put_key, str(ready)])
            end = time.time() + 60
            while not ready.exists() and time.time() < end and seen["putter"].poll() is None:
                _pause()
            try:
                seen["putter"].wait(3)  # an unheld put lands well within this
            except subprocess.TimeoutExpired:
                pass
        real_delete(store, key)

    monkeypatch.setattr(LocalBlobStore, "delete", delete)
    rep = collect_artifacts(p, apply=True)
    assert seen["putter"].wait(60) == 0
    assert rep.refused is None and rep.deleted == [orphan]
    assert path.read_bytes() == b"orphan artifact bytes", "the put landed between the cleanup's look and its delete"


def test_a_put_under_the_artifact_lock_on_the_same_thread_does_not_wait_on_itself(tmp_path):
    """Training holds the artifact lock and puts the artifact on the same thread: the put does not deadlock."""
    store = LocalBlobStore(str(tmp_path))
    with local_blob.artifact_lock(tmp_path / "checkpoints", timeout_s=1):
        store.put("checkpoints/ws/a.bin", b"x")
    assert store.get("checkpoints/ws/a.bin") == b"x"
