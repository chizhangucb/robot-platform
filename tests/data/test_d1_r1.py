"""D1 round 1 fixes. F1: every retention or retraction delete is bound to what it decided on (an export's identity,
a blob key's recorded bytes, a lease file's inode), compared again right before the delete; anything else there is
left. F2: a session's raw key names bytes that hash to its raw_sha256, and its recovered key names bytes that exist.
F3: a permission change after an export's check voids it at the next ``retention run --apply``. Each test here
failed on d3a8714."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from dataset_helpers import World
from export_helpers import admin_of, allow, pattern_specs, revision

from rplat.data import retention, retention_lease
from rplat.data.export import ExportRefused, base, export_revision
from rplat.data.export.base import CANCELLED_EVENT, EXPORT_EVENT, MANIFEST, RETRACTION_FAILED, RetractionFailed
from rplat.data.retention_lease import Lease
from rplat.schema import Derivation, Episode, Event

NOW = 1_800_000_000_000_000_000 + 100 * 86400 * 10**9
RULE = retention.Rule(older_than_days=30)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def holder(path):
    return json.loads((path / MANIFEST).read_text())["export_id"]


def second_export(world, tmp_path, name="b"):
    """Another export, of another session, still allowed: published at ``tmp_path / staged-<name>``."""
    ids = world.add(pattern_specs(1), name=name)
    allow(world, ids)
    rev = world.revise([{"step": "curate"}], sessions=[world.ds.episode(ids[0]).session_id]).revision
    return export_revision(world.ds, rev, "lerobot", tmp_path / f"staged-{name}")


def publish_at(world, exported, path):
    """What another process publishing ``exported`` at ``path`` leaves: the directory there, its event naming it."""
    exported.path.rename(path)
    ev = world.ds.meta.get(Event, exported.export_id)
    world.ds.meta.update(Event, ev.id, data={**ev.data, "path": str(path)})


# ---------------------------------------------------------------- F1: exports


def test_a_retention_re_check_never_retracts_an_export_published_at_its_path_after_the_check(world, tmp_path,
                                                                                             monkeypatch):
    """Codex probe_export_recheck_swap: retention decides export A must go. Meanwhile another process retracts A and
    publishes a permitted export B at the same path. Retention used to move B out of place, delete it and report A
    retracted."""
    rev, ids = revision(world, pattern_specs(1))
    a = export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    for ev in world.ds.meta.find(Event, type=base.CHECKED_EVENT):  # killed before its check (d3a8714 re-checks
        world.ds.meta.update(Event, ev.id, type="probe_old_checked")  # only those)
    b = second_export(world, tmp_path)
    world.ds.meta.update(Episode, ids[0], allowed_exports=())
    real = base._recheck_problems

    def interleave(ds, event, path, **kw):
        problems = real(ds, event, path, **kw)
        if event.id == a.export_id:
            shutil.rmtree(path)  # another process finished A's retraction ...
            ds.meta.update(Event, a.export_id, type=CANCELLED_EVENT)
            publish_at(world, b, path)  # ... and B was published at the freed name
        return problems

    monkeypatch.setattr(base, "_recheck_problems", interleave)
    done = retention.apply(world.ds, RULE, now_ns=NOW)
    assert a.path.exists() and holder(a.path) == b.export_id  # B is still published, untouched
    assert world.ds.meta.get(Event, b.export_id).type == EXPORT_EVENT
    got = {r["export_id"]: r for r in done.retractions}
    assert got[a.export_id]["state"] == "changed" and b.export_id in got[a.export_id]["detail"]


def test_an_export_rolling_itself_back_never_takes_an_export_published_at_its_path(world, tmp_path, monkeypatch):
    """The export's own rollback: its read after the rename refuses, but in between another process retracted it and
    published B there. The rollback used to move B out of place and delete it."""
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    b = second_export(world, tmp_path)
    real = base.settle

    def settle(ds, data, bound=None):
        if bound is not None and out.exists() and holder(out) != b.export_id:
            shutil.rmtree(out)  # another process retracted this export ...
            publish_at(world, b, out)  # ... and published B at the freed name
            world.ds.meta.update(Episode, ids[0], allowed_exports=())  # this read refuses
        return real(ds, data, bound=bound)

    monkeypatch.setattr(base, "settle", settle)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", out)
    assert not isinstance(e.value, RetractionFailed)
    assert out.exists() and holder(out) == b.export_id
    assert world.ds.meta.get(Event, b.export_id).type == EXPORT_EVENT


def test_a_retried_retraction_never_takes_an_export_published_at_its_path_after_its_check(world, tmp_path,
                                                                                          monkeypatch):
    """``retry_retractions`` read A's manifest at the path, then moved whatever was there: an export B published
    between the read and the move went, reported as A retracted."""
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    b = second_export(world, tmp_path)
    real_replace = base.os.replace

    def fail_retraction(src, dst):
        if Path(src) == out:
            raise OSError(5, "I/O error")
        got = real_replace(src, dst)
        if Path(dst) == out:
            world.ds.meta.update(Episode, ids[0], allowed_exports=())
        return got

    monkeypatch.setattr(base.os, "replace", fail_retraction)
    with pytest.raises(RetractionFailed):
        export_revision(world.ds, rev, "lerobot", out)
    monkeypatch.undo()
    failed = world.ds.meta.find(Event, type=RETRACTION_FAILED)[0]
    swapped = []

    def read_then_swap(real):
        def read(path):
            got = real(path)
            if Path(path) == out and not swapped:
                swapped.append(True)
                real_replace(out, tmp_path / "a-taken")  # another process took A away ...
                publish_at(world, b, out)  # ... and B was published there
            return got
        return read

    for name in ("_identity", "_holder"):  # whichever reads the path first (d3a8714 had no _identity)
        if hasattr(base, name):
            monkeypatch.setattr(base, name, read_then_swap(getattr(base, name)))
    got = base.retry_retractions(world.ds)
    assert out.exists() and holder(out) == b.export_id
    assert world.ds.meta.get(Event, b.export_id).type == EXPORT_EVENT
    assert [(r["export_id"], r["state"]) for r in got] == [(failed.id, "changed")]


def test_a_hidden_copy_holding_another_export_is_not_deleted(world, tmp_path):
    """A hidden name is only ever filled with its own export; one that holds another (an older build's swap) is
    left, not deleted as the retraction of the export its name says."""
    b = second_export(world, tmp_path)
    ghost = "ev_0000000000000000"
    hidden = b.path.with_name(f".{b.path.name}{base.RETRACTING}{ghost}")
    b.path.rename(hidden)
    got = base.retry_retractions(world.ds, extra=(hidden.parent,))
    assert hidden.exists() and holder(hidden) == b.export_id
    assert [(r["export_id"], r["state"]) for r in got] == [(ghost, "unfinished")]


# ---------------------------------------------------------------- F1: blob keys and lease files


def session_of(world, name):
    ids = world.add(pattern_specs(1), name=name)
    ses = world.ds.session(world.ds.episode(ids[0]).session_id)
    world.ds.blob.put(ses.raw_log_key, world.ds.session_path(ses.id).read_bytes())
    return ses, ids


def test_a_blob_key_that_holds_other_bytes_by_the_delete_is_not_deleted(world, monkeypatch):
    ses, _ = session_of(world, "a")
    other, _ = session_of(world, "b")
    swapped = []
    real = retention.dependents

    def deps(ds, ids=None):
        got = real(ds, ids)
        if not swapped and ds.meta.find(Event, type=retention.DELETING):  # after the fence: the recheck
            swapped.append(True)
            ds.blob.put(ses.raw_log_key, ds.session_path(other.id).read_bytes())
        return got

    monkeypatch.setattr(retention, "dependents", deps)
    done = retention.apply(world.ds, retention.Rule(older_than_days=30, workspace_id=ses.workspace_id),
                           now_ns=NOW)
    v = next(v for v in done.verdicts if v.session_id == ses.id)
    assert world.ds.blob.exists(ses.raw_log_key)  # the bytes now there were never decided on
    assert v.keep and v.reason == "changed"
    assert {e.type for e in world.ds.meta.find(Event, session_id=ses.id)
            if e.type.startswith("raw_session_delete")} == {retention.CANCELLED}  # fence lifted


def test_an_interrupted_delete_never_finishes_on_bytes_that_changed(world):
    ses, _ = session_of(world, "a")
    other, _ = session_of(world, "b")
    world.ds.meta.put(Event(workspace_id=ses.workspace_id, type=retention.DELETING, session_id=ses.id,
                            severity="warn", data={"keys": [ses.raw_log_key], "fenced": [ses.id], "group": []}))
    world.ds.blob.put(ses.raw_log_key, world.ds.session_path(other.id).read_bytes())
    got = retention.recover(world.ds)
    assert world.ds.blob.exists(ses.raw_log_key)
    assert [(v.session_id, v.keep, v.reason) for v in got] == [(ses.id, True, "changed")]
    assert {e.type for e in world.ds.meta.find(Event, session_id=ses.id)} >= {retention.ABORTED}


def test_a_lease_file_replaced_after_its_lock_was_taken_is_not_removed(world, monkeypatch):
    lease = Lease(world.ds, renew=False).__enter__()  # a killed run: file left, lock gone
    os.close(lease._fd)
    lease._fd = None
    with retention_lease._HELD_LOCK:
        retention_lease._HELD.discard(lease.run)
    dead, ino = lease.file, lease.file.stat().st_ino
    real = retention_lease._flock

    def flock_then_replace(fd):
        got = real(fd)
        if got and os.fstat(fd).st_ino == ino:  # the name now points at another file
            new = dead.with_name("replacement")
            new.write_text(json.dumps({"run": lease.run}))
            os.replace(new, dead)
        return got

    monkeypatch.setattr(retention_lease, "_flock", flock_then_replace)
    with Lease(world.ds, renew=False) as me:
        removed = retention_lease.sweep_files(world.ds, me)
    assert removed == [] and dead.exists() and dead.stat().st_ino != ino


# ---------------------------------------------------------------- F2: raw keys name their own bytes


def bytes_at(world, key):
    if world.ds.blob.exists(key) if not Path(key).is_absolute() else False:
        return world.ds.blob.get(key)
    if Path(key).is_absolute() and Path(key).is_file():
        return Path(key).read_bytes()
    return None


def sha(b):
    return hashlib.sha256(b).hexdigest() if b is not None else None


def test_a_stale_meta_key_holding_another_sessions_bytes_is_not_kept(world):
    """Codex probe_raw_key: the index points at A's own file; the meta store's copy of A names a blob key that now
    holds session B. Re-ingesting A kept the meta key, so A's raw key named B's bytes."""
    ids_a = world.add(pattern_specs(1), name="a")
    a = world.ds.session(world.ds.episode(ids_a[0]).session_id)
    path_a = world.ds.session_path(a.id)
    world.ds.meta.put(a)
    world.index.ingest(path_a, raw_log_key=str(path_a))
    ids_b = world.add(pattern_specs(1), name="b")
    b = world.ds.session(world.ds.episode(ids_b[0]).session_id)
    world.ds.blob.put(a.raw_log_key, world.ds.session_path(b.id).read_bytes())  # the stale meta key holds B
    world.revise([{"step": "curate"}], sessions=[str(path_a)])
    stored = world.index.session(a.id)
    assert sha(bytes_at(world, stored.raw_log_key)) == stored.raw_sha256
    assert stored.raw_log_key == str(path_a.resolve())  # rekeyed to where the file is, as main does


def test_a_truncated_copy_elsewhere_is_keyed_to_its_own_bytes_and_its_recovered_copy(world, tmp_path):
    """Live lane case b3c: a truncated copy of a session outside home/sessions. The stored blob key (the whole
    file) was kept although its bytes are not the copy's, and the recovered key named a file that does not exist."""
    ses, _ = session_of(world, "a")
    data = world.ds.session_path(ses.id).read_bytes()
    (tmp_path / "elsewhere").mkdir()
    copy = tmp_path / "elsewhere" / "a.mcap"
    copy.write_bytes(data[: len(data) * 2 // 3])
    try:
        world.revise([{"step": "curate"}], sessions=[str(copy)])
    except ValueError:
        pass  # a copy with no whole episode left is refused after it is indexed: the keys are what is checked
    stored = world.index.session(ses.id)
    assert stored.raw_sha256 != ses.raw_sha256  # the copy was indexed
    assert sha(bytes_at(world, stored.raw_log_key)) == stored.raw_sha256
    assert stored.recovered_log_key is not None
    want = world.ds.meta.get(Derivation, stored.recovery_derivation_id).params["recovered_sha256"]
    assert sha(bytes_at(world, stored.recovered_log_key)) == want
    assert world.ds.blob.exists(ses.raw_log_key)  # the whole file's blob is untouched


# ---------------------------------------------------------------- F3: a permission change after the check


def test_a_revoke_after_an_exports_check_retracts_it_at_the_next_apply(world, tmp_path):
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    ex = export_revision(world.ds, rev, "lerobot", out)
    assert [e.data["export_id"] for e in world.ds.meta.find(Event, type=base.CHECKED_EVENT)] == [ex.export_id]
    assert retention.apply(world.ds, RULE, now_ns=NOW).retractions == [] and out.exists()  # nothing changed
    world.ds.meta.update(Episode, ids[0], allowed_exports=())
    dry = retention.plan(world.ds, RULE, now_ns=NOW)
    assert [(r["export_id"], r["state"]) for r in dry.retractions] == [
        (ex.export_id, "pending (its permissions changed since its check)")]
    assert out.exists()  # a dry run changes nothing
    done = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [(r["export_id"], r["state"]) for r in done.retractions] == [(ex.export_id, "retracted")]
    assert not out.exists() and world.ds.meta.get(Event, ex.export_id).type == CANCELLED_EVENT


def test_any_permission_change_after_the_check_voids_it_too(world, tmp_path):
    """The same snapshot compare as the check itself: a change that still allows the format (another format
    withdrawn). A licence decided again no longer still allows it: the revision's copy names a superseded decision
    (R2, CHI-1067), so it is refused for its rights (tests/data/test_r2_export_grants.py)."""
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    ex = export_revision(world.ds, rev, "lerobot", out)
    meta = world.platform.meta
    world.index.decide_export([ids[0]], "gr00t", allow=False, member_id=admin_of(meta, world.ws), meta=meta)
    world.ds.refresh()
    done = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [(r["export_id"], r["state"]) for r in done.retractions] == [(ex.export_id, "retracted")]
    assert "permissions changed" in done.retractions[0]["detail"] and not out.exists()
