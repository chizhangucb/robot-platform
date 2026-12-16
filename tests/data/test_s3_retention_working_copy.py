"""S3 (CHI-980): retention removes a deleted session's working copy in the home, bound to the recorded bytes.

A station run keeps its session file at ``<home>/sessions/<file>`` and stores the same bytes in the blob store under
the same key. When retention deletes the blob it removes the working copy too, but only while it holds the bytes
the session recorded. Each test failed on 400b1db (main) unless its docstring says it is a guard.
"""
import shutil

import pytest
from dataset_helpers import World
from export_helpers import pattern_specs

from rplat.data import retention
from rplat.data.retention_lease import Lease
from rplat.schema import Event

T0 = 1_800_000_000_000_000_000
NOW = T0 + 100 * 86400 * 10**9
RULE = retention.Rule(older_than_days=30)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def station_session(world, name):
    """A session as a station run leaves it: the working copy at ``<home>/<key>`` and the same bytes in the blob."""
    ids = world.add(pattern_specs(1), name=name)
    ses = world.ds.session(world.ds.episode(ids[0]).session_id)
    src = world.ds.session_path(ses.id)
    copy = world.ds.home / ses.raw_log_key
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, copy)
    world.ds.blob.put(ses.raw_log_key, src.read_bytes())
    return ses, copy


def verdict(plan, sid):
    return next(v for v in plan.verdicts if v.session_id == sid)


def test_deleting_a_station_session_removes_its_working_copy_too(world):
    ses, copy = station_session(world, "a")
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "deleted"
    assert not world.ds.blob.exists(ses.raw_log_key) and not copy.exists()


def test_a_working_copy_with_other_bytes_is_left_and_named(world):
    ses, copy = station_session(world, "a")
    copy.write_bytes(b"not the recorded bytes")
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    v = verdict(p, ses.id)
    assert v.reason == "deleted" and "working copy" in v.detail and "other bytes" in v.detail
    assert copy.read_bytes() == b"not the recorded bytes"


def test_a_kept_session_keeps_its_working_copy(world):
    """Guard: a session with a dependent keeps its blob and its working copy."""
    from rplat.schema import DatasetRevision

    ses, copy = station_session(world, "a")
    world.platform.meta.put(DatasetRevision(workspace_id=ses.workspace_id, name="r", task_id=world.task,
                                            episode_ids=(world.index.episodes(ses.id)[0].id,)))
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert verdict(p, ses.id).reason == "has_dependents" and copy.exists() and world.ds.blob.exists(ses.raw_log_key)


def test_a_run_stopped_between_the_blob_delete_and_the_working_copy_is_finished_by_recovery(world, monkeypatch):
    """The blob is deleted, then the run dies before the working copy goes: its marker stays, and the next apply's
    recovery removes the working copy before it records the delete."""
    ses, copy = station_session(world, "a")

    def die(*a, **kw):
        raise SystemExit("probe: the run dies after the blob delete")

    monkeypatch.setattr(retention, "_drop_working_copies", die)
    with pytest.raises(SystemExit):
        retention.apply(world.ds, RULE, now_ns=NOW)
    monkeypatch.undo()
    assert not world.ds.blob.exists(ses.raw_log_key) and copy.exists()
    assert world.platform.meta.find(Event, type="raw_session_deleting")
    with Lease(world.ds) as lease:
        out = retention.recover(world.ds, lease=lease)
    assert [v.reason for v in out if v.session_id == ses.id] == ["deleted"]
    assert not copy.exists()


def test_a_working_copy_that_cannot_be_read_is_named_and_the_delete_is_recorded(world):
    """Grok self-check: an unreadable working copy raised after the blob delete, so the delete was never recorded
    and every later recovery raised again on the same file. It is now named in the verdict and the delete lands."""
    import os

    ses, copy = station_session(world, "a")
    copy.chmod(0)
    try:
        if os.access(copy, os.R_OK):
            pytest.skip("this user reads a file with no permissions (root)")
        p = retention.apply(world.ds, RULE, now_ns=NOW)
        v = verdict(p, ses.id)
        assert v.reason == "deleted" and "not removed: PermissionError" in v.detail, v
        assert not world.ds.blob.exists(ses.raw_log_key) and copy.exists()
        assert not world.platform.meta.find(Event, type="raw_session_deleting")
        assert world.platform.meta.find(Event, type="raw_session_deleted")
    finally:
        copy.chmod(0o644)
