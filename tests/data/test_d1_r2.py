"""D1 round 2, G1: every directory an export cleanup deletes (a hidden copy, a stale partial) is deleted only while
it is still the directory the cleanup decided on: inode, manifest export id and sha256, compared and deleted in one
step under the parent lock that publish holds. The first two tests failed on 37e89c1; the last two hold that
the cleanups still delete what they decided on."""
import json
import os

import pytest
from dataset_helpers import World
from export_helpers import allow, pattern_specs, revision

from rplat.data.export import base, export_revision
from rplat.data.export.base import EXPORT_EVENT, MANIFEST
from rplat.schema import Episode, Event


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def holder(path):
    return json.loads((path / MANIFEST).read_text())["export_id"]


def permitted_revision(world, name):
    ids = world.add(pattern_specs(1), name=name)
    allow(world, ids)
    return world.revise([{"step": "curate"}], sessions=[world.ds.episode(ids[0]).session_id]).revision


def test_a_stale_hidden_copy_cleanup_never_deletes_an_export_published_at_the_freed_name(world, tmp_path,
                                                                                         monkeypatch):
    """Codex probe_hidden_cleanup_swap: a cleanup reads A's hidden copy, then another cleanup finishes A and a
    permitted export B is published at the freed hidden name (under the publish lock). The stale cleanup used to
    delete B, whose event still said dataset_exported."""
    rev, ids = revision(world, pattern_specs(1))
    a = export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    b_rev = permitted_revision(world, "session-b")
    world.ds.meta.update(Episode, ids[0], allowed_exports=())
    hidden = base._hidden(a.path, a.export_id)
    with base._ParentLock(a.path):
        a.path.rename(hidden)  # a killed retraction left this copy
    real = base._holder
    published = []

    def read_then_swap(path):
        got = real(path)
        if path == hidden and not published:
            published.append(None)
            base._finish_retraction(world.ds, hidden, a.export_id, "another cleanup finished A")
            published[0] = export_revision(world.ds, b_rev, "lerobot", hidden)
        return got

    monkeypatch.setattr(base, "_holder", read_then_swap)
    got = base.retry_retractions(world.ds)
    b = published[0]
    assert hidden.exists() and holder(hidden) == b.export_id  # B untouched
    assert world.ds.meta.get(Event, b.export_id).type == EXPORT_EVENT
    assert [(r["export_id"], r["state"]) for r in got] == [(a.export_id, "unfinished")]
    assert b.export_id in got[0]["detail"]


def test_a_partial_sweep_never_deletes_a_directory_put_at_the_name_after_it_was_found_stale(world, tmp_path,
                                                                                            monkeypatch):
    """A stale ``.partial`` directory is found (its process is gone), then something else is put at that name
    before the sweep deletes it. The sweep used to delete whatever was there by then."""
    rev = permitted_revision(world, "session-b")
    parent = tmp_path / "exports"
    parent.mkdir()
    dead = os.getpid() + 7_000_000  # no such process
    stale = parent / f".x{base.PARTIAL}{dead}-1"
    stale.mkdir()
    (stale / "half.parquet").write_bytes(b"cut short")
    b = export_revision(world.ds, rev, "lerobot", tmp_path / "b")
    real = base._alive

    def alive_then_swap(pid):
        got = real(pid)
        if pid == dead and stale.exists() and not (stale / MANIFEST).exists():
            stale.rename(tmp_path / "found-stale")  # the stale partial went ...
            b.path.rename(stale)  # ... and an export was put at its name
        return got

    monkeypatch.setattr(base, "_alive", alive_then_swap)
    base.sweep_partials(parent)
    assert stale.exists() and holder(stale) == b.export_id


def test_a_hidden_copy_and_a_stale_partial_that_stay_put_are_still_deleted(world, tmp_path):
    """The compare lets the cleanups it guards still do their job: an unchanged hidden copy and an unchanged stale
    partial go."""
    rev, ids = revision(world, pattern_specs(1))
    a = export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    hidden = base._hidden(a.path, a.export_id)
    a.path.rename(hidden)
    stale = a.path.parent / f".x{base.PARTIAL}{os.getpid() + 7_000_000}-1"
    stale.mkdir()
    got = base.retry_retractions(world.ds)
    assert not hidden.exists()
    assert [(r["export_id"], r["state"]) for r in got] == [(a.export_id, "retracted")]
    assert base.sweep_partials(a.path.parent) == [stale] and not stale.exists()


def test_a_hidden_copy_cut_short_by_an_earlier_delete_is_still_deleted(world, tmp_path):
    """A hidden copy whose manifest went with an earlier delete that stopped part way has no export id: it is still
    the directory decided on, so it is deleted."""
    rev, ids = revision(world, pattern_specs(1))
    a = export_revision(world.ds, rev, "lerobot", tmp_path / "a")
    hidden = base._hidden(a.path, a.export_id)
    a.path.rename(hidden)
    (hidden / MANIFEST).unlink()
    got = base.retry_retractions(world.ds)
    assert not hidden.exists()
    assert [(r["export_id"], r["state"]) for r in got] == [(a.export_id, "retracted")]
