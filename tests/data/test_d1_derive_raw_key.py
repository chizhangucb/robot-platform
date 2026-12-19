"""CHI-981: ``data revise`` on a raw path outside home/sessions never rewrites an indexed session's raw_log_key, so
retention keeps counting the original blob key as that session's. The first two tests failed on origin/main
2a11c1e; the others hold on both."""

import shutil

import pytest
from dataset_helpers import World
from export_helpers import pattern_specs

from rplat.data import retention

NOW = 1_800_000_000_000_000_000 + 100 * 86400 * 10**9


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def _indexed(world, name="a"):
    ids = world.add(pattern_specs(1), name=name)
    ses = world.ds.session(world.ds.episode(ids[0]).session_id)
    world.ds.blob.put(ses.raw_log_key, world.ds.session_path(ses.id).read_bytes())
    return ses


def test_a_raw_path_outside_home_sessions_keeps_the_indexed_raw_log_key(world, tmp_path):
    ses = _indexed(world)
    assert ses.raw_log_key == "sessions/a.mcap"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    copy = elsewhere / "a.mcap"
    shutil.copy(world.ds.session_path(ses.id), copy)
    done = world.revise([{"step": "curate"}], sessions=[str(copy)])
    assert done.sessions == [ses.id] and done.revision.episode_ids  # read from the copy, as asked
    assert world.index.session(ses.id).raw_log_key == "sessions/a.mcap"
    world.ds.blob.delete(ses.raw_log_key)  # the revision depends on it now: let the plan show whose key it is
    world.ds.blob.put(ses.raw_log_key, copy.read_bytes())
    dry = retention.plan(world.ds, retention.Rule(older_than_days=30), now_ns=NOW)
    v = next(v for v in dry.verdicts if v.session_id == ses.id)
    assert v.keys == ("sessions/a.mcap",) and v.reason == "has_dependents"  # still this session's key


def test_the_meta_stores_copy_of_the_key_counts_too(world, tmp_path):
    ses = _indexed(world)
    world.ds.meta.put(ses)
    with world.index._locked():  # the index lost the row: the meta store still names the key
        world.index._commit({"session": []})
    copy = tmp_path / "a.mcap"
    shutil.copy(world.ds.session_path(ses.id), copy)
    world.revise([{"step": "curate"}], sessions=[str(copy)])
    assert world.index.session(ses.id).raw_log_key == "sessions/a.mcap"


def test_a_new_session_from_outside_home_sessions_is_still_read_where_it_is(world, tmp_path):
    """Unchanged: a session no store holds yet is indexed with the file's absolute path (nothing to rewrite)."""
    from dataset_helpers import record_session

    (tmp_path / "out").mkdir()
    path, _ = record_session(tmp_path / "out" / "b.mcap", pattern_specs(1))
    done = world.revise([{"step": "curate"}], sessions=[str(path)])
    sid = done.sessions[0]
    assert world.index.session(sid).raw_log_key == str(path.resolve())


def test_the_same_file_again_is_not_refused(world):
    """Re-reading the file at the key it is indexed under changes nothing, so it is allowed."""
    ses = _indexed(world)
    sessions = world.home / "sessions"
    sessions.mkdir()
    shutil.copy(world.ds.session_path(ses.id), sessions / "a.mcap")
    world.revise([{"step": "curate"}], sessions=[str(sessions / "a.mcap")])
    assert world.index.session(ses.id).raw_log_key == "sessions/a.mcap"


def test_a_stored_key_with_no_bytes_in_the_blob_store_is_replaced_by_where_the_file_is(world, tmp_path):
    """Unchanged: a key that holds nothing retention could delete is rewritten to the file's place, so later
    commands find the file (``rplat export`` after ``data revise`` on a path)."""
    ids = world.add(pattern_specs(1), name="c")
    sid = world.ds.episode(ids[0]).session_id
    assert not world.ds.blob.exists("sessions/c.mcap")
    copy = tmp_path / "c.mcap"
    shutil.copy(world.ds.session_path(sid), copy)
    world.revise([{"step": "curate"}], sessions=[str(copy)])
    assert world.index.session(sid).raw_log_key == str(copy.resolve())
