"""S3 (CHI-980): retention removes a deleted session's working copy in the home, bound to the recorded bytes.

A station run keeps its session file at ``<home>/sessions/<file>`` and stores the same bytes in the blob store under
the same key. When retention deletes the blob it removes the working copy too, but only while it holds the bytes
the session recorded. Each test failed on 400b1db (main) unless its docstring says it is a guard.
"""

import shutil
import time
from pathlib import Path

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
    world.platform.meta.put(
        DatasetRevision(
            workspace_id=ses.workspace_id,
            name="r",
            task_id=world.task,
            episode_ids=(world.index.episodes(ses.id)[0].id,),
        )
    )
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
        assert v.reason == "deleted" and "cannot be read (PermissionError" in v.detail, v
        assert not world.ds.blob.exists(ses.raw_log_key) and copy.exists()
        assert not world.platform.meta.find(Event, type="raw_session_deleting")
        assert world.platform.meta.find(Event, type="raw_session_deleted")
    finally:
        copy.chmod(0o644)


def other_session_bytes(world):
    """A valid session file with motion, never recorded by any session of the store."""
    from dataset_helpers import EpSpec, record_session

    src = world.home / "other-source.mcap"
    record_session(src, [EpSpec(move=47)])
    data = src.read_bytes()
    src.unlink()
    return data


def test_a_file_put_at_the_key_after_the_copy_was_hashed_is_never_removed(world, monkeypatch):
    """Round 1 (Codex probe): the copy was hashed, then its path unlinked, so a file put at the key in between was
    deleted unchecked. The copy is claimed by a rename first; what is at the key afterwards is never touched."""
    from rplat.data import session

    ses, copy = station_session(world, "a")
    other = other_session_bytes(world)
    real = session.sha256_and_state
    put = []

    def hash_then_replace(path):
        digest = real(path)
        if not put and path.parent == copy.parent:
            tmp = copy.with_suffix(".replacement")
            tmp.write_bytes(other)
            tmp.replace(copy)  # a file put at the working copy's name, right after the hash
            put.append(path)
        return digest

    monkeypatch.setattr(session, "sha256_and_state", hash_then_replace)
    p = retention.apply(world.ds, RULE, now_ns=NOW)
    assert put and verdict(p, ses.id).reason == "deleted"
    assert copy.read_bytes() == other, "DATA LOSS: the file put at the key was removed"
    assert not list(copy.parent.glob(f".{copy.name}.retiring-*"))


def test_a_copy_with_other_bytes_is_put_back_and_one_that_cannot_go_back_keeps_its_claimed_name(world, monkeypatch):
    """A claimed copy with bytes no session recorded goes back to its name; when a new file is at that name by then,
    neither file is lost: the claimed one stays under its claimed name, named in the verdict."""
    import os

    ses, copy = station_session(world, "a")
    other = other_session_bytes(world)
    copy.write_bytes(other)
    newer = b"a file written at the key after the claim"
    real = os.rename

    def rename_then_write(a, b):
        real(a, b)
        if str(b).startswith(str(copy.parent / f".{copy.name}.retiring-")):
            copy.write_bytes(newer)

    monkeypatch.setattr(os, "rename", rename_then_write)
    v = verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id)
    (claim,) = copy.parent.glob(f".{copy.name}.retiring-*")
    assert copy.read_bytes() == newer and claim.read_bytes() == other
    assert v.reason == "deleted" and claim.name in v.detail, v


@pytest.mark.parametrize("step", ["after_claim", "after_put_back"])
def test_a_crash_at_each_step_of_the_claim_loses_no_file_and_recovery_finishes(world, monkeypatch, step):
    """The run dies right after the claim (recorded bytes) or right after a put back (other bytes): the delete stays
    marked, and recovery finishes it with no file lost and no claim left."""
    import os

    from rplat.data import session

    ses, copy = station_session(world, "a")
    other = other_session_bytes(world) if step == "after_put_back" else None
    if other is not None:
        copy.write_bytes(other)
    if step == "after_claim":
        real = session.sha256_and_state

        def die(path):
            if ".retiring-" in path.name:
                raise SystemExit("probe: the run dies after the claim")
            return real(path)

        monkeypatch.setattr(session, "sha256_and_state", die)
    else:
        real_link = os.link

        def link_then_die(a, b):
            real_link(a, b)
            raise SystemExit("probe: the run dies after the put back")

        monkeypatch.setattr(os, "link", link_then_die)
    with pytest.raises(SystemExit):
        retention.apply(world.ds, RULE, now_ns=NOW)
    monkeypatch.undo()
    assert world.platform.meta.find(Event, type="raw_session_deleting")
    with Lease(world.ds) as lease:
        out = retention.recover(world.ds, lease=lease)
    (v,) = [v for v in out if v.session_id == ses.id]
    claims = list(copy.parent.glob(f".{copy.name}.retiring-*"))
    assert v.reason == "deleted"
    if other is None:  # recorded bytes: the claim is removed
        assert not copy.exists() and not claims
    else:  # other bytes, put back before the crash: the claim (a second link to them) is kept and named, never moved
        (claim,) = claims
        assert copy.read_bytes() == other and claim.read_bytes() == other and claim.name in v.detail, v


def test_recovery_never_removes_a_put_back_claim_when_the_name_is_replaced_meanwhile(world, monkeypatch):
    """Round 2 (Codex ``test_putback_replace_after_samefile``): a run stopped right after putting a copy with other
    bytes back left the claim and the name as two links to one file. Recovery checked ``samefile`` and unlinked the
    claim; the name replaced right after left the claim as the last link, and its bytes were lost. A claim is now
    removed only for its own recorded bytes: here it is kept, whatever happens at the name."""
    import os

    ses, copy = station_session(world, "a")
    other = other_session_bytes(world)
    copy.write_bytes(other)
    real_link = os.link

    def link_then_die(a, b):
        real_link(a, b)
        if Path(b) == copy:
            raise SystemExit("probe: the run dies after the put back")

    with monkeypatch.context() as m:
        m.setattr(os, "link", link_then_die)
        with pytest.raises(SystemExit):
            retention.apply(world.ds, RULE, now_ns=NOW)
    real = os.path.samefile
    fired = []

    def same_then_replace(a, b):
        got = real(a, b)
        if got and Path(b) == copy and not fired:
            q = copy.with_suffix(".replacement")
            q.write_bytes(b"newer session")
            q.replace(copy)  # the name is replaced right after recovery saw it as the claim's file
            fired.append(True)
        return got

    monkeypatch.setattr(os.path, "samefile", same_then_replace)
    retention.recover(world.ds)
    assert fired and copy.read_bytes() == b"newer session"
    assert any(q.is_file() and q.read_bytes() == other for q in copy.parent.iterdir()), (
        "DATA LOSS: the put back bytes were removed after the name was replaced"
    )


def test_a_claim_like_file_a_run_did_not_make_is_never_moved_onto_a_session_name(world):
    """Round 2 (Codex): a file named like a claim but not made by retention (here a real session's working file
    ``.a.mcap.retiring-real``, and a hand-placed ``.a.mcap.retiring-<32 hex>`` with other bytes) was moved onto
    ``a.mcap`` with 'left as is'. A claim is moved nowhere unless its bytes are the deleted session's recorded ones
    (then removed); the real session's file is not even a claim (wrong token)."""
    from rplat.schema import DatasetRevision

    ses, copy = station_session(world, "a")
    keep, real = station_session(world, f".{copy.name}.retiring-real")
    world.platform.meta.put(
        DatasetRevision(
            workspace_id=keep.workspace_id,
            name="keep",
            task_id=world.task,
            episode_ids=(world.index.episodes(keep.id)[0].id,),
        )
    )
    placed = copy.with_name(f".{copy.name}.retiring-{'0' * 32}")
    placed.write_bytes(b"hand placed")
    data = real.read_bytes()
    v = verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id)
    assert v.reason == "deleted" and not copy.exists(), v
    assert real.read_bytes() == data, "a kept session's working file was touched"
    assert placed.read_bytes() == b"hand placed" and placed.name in v.detail, v


def test_a_file_named_like_a_claim_with_the_sessions_own_bytes_is_left_alone_and_named(world):
    """Round 2 (Grok): any ``.<file>.retiring-*`` was taken as a claim, so a copy of the session's own bytes under
    such a name was unlinked with no verdict line. Only claims of this delete (its marker's token) are acted on."""
    ses, copy = station_session(world, "a")
    stray = copy.with_name(f".{copy.name}.retiring-{'1' * 32}")
    stray.write_bytes(copy.read_bytes())
    v = verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id)
    assert v.reason == "deleted" and not copy.exists(), v
    assert stray.exists() and stray.name in v.detail, v


def test_a_claim_written_after_it_was_hashed_is_never_removed(world, monkeypatch):
    """Round 2 (Grok): the claim was hashed and then unlinked with no check in between, so bytes written to it
    meanwhile (through a handle opened on the working copy before the claim) were removed on a stale hash. The claim
    is now checked unchanged (inode, size, mtime, ctime) right before the unlink."""
    from rplat.data import session

    ses, copy = station_session(world, "a")
    wrote = []

    def then_write(real):
        def hash_then_write(path):
            got = real(path)
            if ".retiring-" in path.name and not wrote:
                time.sleep(0.01)
                with open(path, "r+b") as f:  # a writer that held the file open
                    f.write(b"X")
                wrote.append(path)
            return got

        return hash_then_write

    for name in ("sha256_and_state", "sha256_file"):  # whichever the claim is hashed with
        monkeypatch.setattr(session, name, then_write(getattr(session, name)))
    v = verdict(retention.apply(world.ds, RULE, now_ns=NOW), ses.id)
    assert wrote and wrote[0].exists() and wrote[0].read_bytes()[:1] == b"X", v
    assert v.reason == "deleted" and "changed after it was hashed" in v.detail, v
