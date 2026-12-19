"""The round 3 review's findings, each as a test: a recovered copy checked by its own bytes, a view that reads
only the bytes it checked, fresh stats for a recovered session, and another task's held-out session."""

import math
import os

import dataset_helpers
import pytest
from dataset_helpers import EpSpec, World
from pydantic import ValidationError
from test_dataset_stats import replace_raw

from rplat.data import loader, revision
from rplat.data.loader import RawFileChanged, training_view
from rplat.data.revision import (
    Datasets,
    RevisionRefused,
    check_revision,
    lock_held_out,
    new_revision,
    revision_digest,
    train_episode_ids,
)
from rplat.data.session import SessionError, SessionReader, SessionWriter, recover_unsealed, sha256_file
from rplat.data.stats import store_stats, verify_stats
from rplat.schema import new_id


def crashed(tmp_path, monkeypatch, *, meta=False, specs=None):
    """A World with one session a crash left unsealed, indexed through its recovered copy."""
    real = SessionWriter.close
    monkeypatch.setattr(SessionWriter, "close", SessionWriter.abandon)
    path, ids = dataset_helpers.record_session(tmp_path / "crash.mcap", specs or [EpSpec()])
    monkeypatch.setattr(SessionWriter, "close", real)
    w = World(tmp_path)
    w.ws = SessionReader(path).meta.workspace_id
    built = w.index.ingest(path, meta=w.platform.meta if meta else None)
    w.sid = built.session.id
    w.recovered = tmp_path / "crash.recovered.mcap"
    w.ds.paths[w.sid] = w.recovered
    w.ds.refresh()
    return w


def rewrite_actions(src, dst, value=99.0):
    """A copy of ``src`` whose commanded actions are all ``value``: same ids, same metadata, other numbers."""
    from rplat.adapters.mcap_io import FileWriter, RawFile
    from rplat.data import msgs
    from rplat.data.session import WRITE_TIMES

    raw = RawFile(src)
    fw = FileWriter(dst, profile="rplat")
    for name, data in raw.metadata:
        fw.metadata(name, data)
    chans = {
        cid: fw.channel(c.topic, c.schema_name, c.schema_encoding, c.schema_data, c.message_encoding, c.metadata)
        for cid, c in raw.channels.items()
    }
    by_topic = {c.topic: cid for cid, c in raw.channels.items()}
    for m in raw.iter_messages():
        data = m.data
        if m.channel.topic.endswith("/action/commanded"):
            schema = msgs.schema(m.channel.schema_name)
            msg = schema.decode(data)
            msg["position"] = [value] * len(msg["position"])
            data = schema.encode(msg)
        fw.add(chans[by_topic[m.channel.topic]], m.log_time, m.publish_time, m.sequence, data)
        if m.channel.topic == WRITE_TIMES:
            fw.close_chunk()
    fw.finish()


def edit_recovered(w):
    changed = w.recovered.with_name("changed.mcap")
    rewrite_actions(w.recovered, changed)
    os.chmod(w.recovered, 0o644)
    old = sha256_file(w.recovered)
    w.recovered.write_bytes(changed.read_bytes())
    assert sha256_file(w.recovered) != old


# ---- P1: an edited recovered copy trained under the same digest (it was checked by the source hash it names)


def test_the_index_records_the_recovered_copys_own_hash(tmp_path, monkeypatch):
    w = crashed(tmp_path, monkeypatch)
    assert w.index.recovered_sha256(w.sid) == sha256_file(w.recovered)
    assert w.ds.session(w.sid).raw_sha256 == sha256_file(tmp_path / "crash.mcap")  # the original, as before
    sealed = World(tmp_path / "sealed")
    sealed.add([EpSpec()])
    assert sealed.index.recovered_sha256(sealed.index.sessions()[0].id) is None


def test_an_edited_recovered_copy_never_trains(tmp_path, monkeypatch):
    w = crashed(tmp_path, monkeypatch)
    rev = w.revise([]).revision
    before = list(training_view(w.ds, rev).frames())
    assert before
    edit_recovered(w)
    with pytest.raises(RevisionRefused, match="recovered copy of session .* is not the one the index recorded"):
        training_view(w.ds, rev)
    with pytest.raises(RevisionRefused, match="recovered copy"):
        check_revision(w.ds, rev)
    fresh = Datasets.from_platform(w.platform, index=w.index)  # a new process: nothing hashed yet
    fresh.paths[w.sid] = w.recovered
    with pytest.raises(RevisionRefused, match="recovered copy"):
        training_view(fresh, rev)
    with pytest.raises(RevisionRefused, match="recovered copy"):
        w.revise([])


def test_a_recovered_copys_hash_comes_from_its_recovery_record_when_the_index_row_has_none(tmp_path, monkeypatch):
    w = crashed(tmp_path, monkeypatch, meta=True)
    rev = w.revise([]).revision
    rows = w.index.rows("session")
    w.index._write("session", [{**r, "recovered_sha256": None} for r in rows])  # an index from before the column
    fresh = Datasets.from_platform(w.platform, index=w.index)
    fresh.paths[w.sid] = w.recovered
    assert fresh.recovered_sha256(w.sid) == sha256_file(w.recovered)
    assert list(training_view(fresh, rev).frames())
    edit_recovered(w)
    again = Datasets.from_platform(w.platform, index=w.index)
    again.paths[w.sid] = w.recovered
    with pytest.raises(RevisionRefused, match="recovered copy"):
        training_view(again, rev)


def test_a_recovered_session_with_no_recorded_hash_for_its_copy_is_refused(tmp_path, monkeypatch):
    w = crashed(tmp_path, monkeypatch)  # no meta store record of the recovery
    rev = w.revise([]).revision
    rows = w.index.rows("session")
    w.index._write("session", [{**r, "recovered_sha256": None} for r in rows])
    fresh = Datasets.from_platform(w.platform, index=w.index)
    fresh.paths[w.sid] = w.recovered
    with pytest.raises(RevisionRefused, match="no recorded hash for its copy"):
        training_view(fresh, rev)


def test_an_edited_recovered_copy_is_never_taken_up_again_by_recovery_or_a_reingest(tmp_path, monkeypatch):
    w = crashed(tmp_path, monkeypatch)
    recorded = w.index.recovered_sha256(w.sid)
    assert recover_unsealed(tmp_path / "crash.mcap").derivation.params["recovered_sha256"] == recorded  # repeatable
    edit_recovered(w)
    with pytest.raises(SessionError, match="is not the recovery of"):
        recover_unsealed(tmp_path / "crash.mcap")
    with pytest.raises(SessionError, match="is not the recovery of"):
        w.index.ingest(tmp_path / "crash.mcap")
    assert w.index.recovered_sha256(w.sid) == recorded  # the index still holds the real copy's hash


def test_the_recorded_copy_hash_is_part_of_the_digest(tmp_path, monkeypatch):
    w = crashed(tmp_path, monkeypatch)
    rev = w.revise([]).revision
    assert revision_digest(w.ds, rev) == rev.digest
    rows = w.index.rows("session")
    w.index._write("session", [{**r, "recovered_sha256": "0" * 64} for r in rows])
    w.ds.refresh()
    assert revision_digest(w.ds, rev) != rev.digest


# ---- P1: a file replaced between check_revision and the view's pin got in


def test_a_file_replaced_right_after_check_revision_is_refused(tmp_path, monkeypatch):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    rev = w.revise([]).revision
    sid = w.ds.episode(ids[0]).session_id
    real = revision.check_revision

    def replace_after_check(ds, r, *a, **kw):
        real(ds, r, *a, **kw)
        replace_raw(w, sid)

    monkeypatch.setattr(revision, "check_revision", replace_after_check)
    with pytest.raises((RevisionRefused, RawFileChanged)):
        list(training_view(w.ds, rev).frames())


def test_a_file_replaced_after_the_views_own_check_is_never_read(tmp_path, monkeypatch):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    rev = w.revise([]).revision
    sid = w.ds.episode(ids[0]).session_id
    loader._CACHE.clear()
    real = Datasets.raw_problem

    done = []

    def replace_after(self, s):
        got = real(self, s)
        if not done:
            replace_raw(w, sid)
            done.append(s)
        return got

    check_revision(w.ds, rev)
    monkeypatch.setattr(Datasets, "raw_problem", replace_after)
    view = loader.TrainingView(w.ds, rev, [w.ds.episode(i) for i in train_episode_ids(rev)])  # its check passes
    assert done
    monkeypatch.setattr(Datasets, "raw_problem", real)
    with pytest.raises(RawFileChanged, match="does not hold the checked bytes"):
        list(view.frames())


def test_the_bytes_parsed_are_the_bytes_hashed(tmp_path, monkeypatch):
    """No gap inside the read either: a file swapped after its bytes were read and hashed does not change what
    is parsed, because those very bytes are parsed."""
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    rev = w.revise([]).revision
    sid = w.ds.episode(ids[0]).session_id
    loader._CACHE.clear()
    want = [f.action for f in training_view(w.ds, rev).frames()]
    loader._CACHE.clear()
    real = loader._parse

    def swap_then_parse(data):
        replace_raw(w, sid)
        return real(data)

    monkeypatch.setattr(loader, "_parse", swap_then_parse)
    view = loader.TrainingView(w.ds, rev, [w.ds.episode(i) for i in train_episode_ids(rev)])
    got = [f.action for f in view.frames()]
    assert [list(a) for a in got] == [list(a) for a in want]


# ---- P2: fresh stats for a recovered session were refused


def test_fresh_stats_of_a_recovered_session_verify(tmp_path, monkeypatch):
    w = crashed(tmp_path, monkeypatch)
    rev = w.revise([]).revision
    ns = store_stats(w.ds, rev)
    verify_stats(w.ds, ns, rev)
    verify_stats(w.ds, ns, rev, recompute=True)
    fresh = Datasets.from_platform(w.platform, index=w.index)
    fresh.paths[w.sid] = w.recovered
    verify_stats(fresh, ns, rev)


def test_stats_of_a_recovered_session_go_stale_when_its_copy_is_edited(tmp_path, monkeypatch):
    from rplat.data.stats import StaleStats

    w = crashed(tmp_path, monkeypatch)
    rev = w.revise([]).revision
    ns = store_stats(w.ds, rev)
    edit_recovered(w)
    with pytest.raises(StaleStats, match="recovered copy"):
        verify_stats(w.ds, ns, rev)
    with pytest.raises(RevisionRefused, match="recovered copy"):
        store_stats(w.ds, rev)


# ---- P2: another task's held-out session blocked a valid split


def test_another_tasks_held_out_session_does_not_break_a_valid_split(tmp_path):
    w = World(tmp_path)
    good = w.add([EpSpec(task_id=w.task)])
    good += w.add([EpSpec(task_id=w.task)])
    other = new_id("task")
    bad = w.add([EpSpec(task_id=other)])
    lock_held_out(w.ds, workspace_id=w.ws, task_id=other, member_id=w.member, episode_ids=bad)
    rev = w.revise([{"step": "split", "params": {"eval_fraction": 0.2}}]).revision
    assert set(rev.episode_ids) == set(good)
    assert len(rev.episodes_in("train")) == 1 and len(rev.episodes_in("eval")) == 1


def test_this_tasks_episode_in_a_session_another_task_holds_out_never_trains(tmp_path):
    w = World(tmp_path)
    other = new_id("task")
    mine, theirs = w.add([EpSpec(task_id=w.task), EpSpec(task_id=other)])
    rest = w.add([EpSpec(task_id=w.task)]) + w.add([EpSpec(task_id=w.task)])
    lock_held_out(w.ds, workspace_id=w.ws, task_id=other, member_id=w.member, episode_ids=[theirs])
    result = w.revise([{"step": "split", "params": {"eval_fraction": 0.5}}])
    rev = result.revision
    assert theirs not in rev.episode_ids
    assert mine in rev.episodes_in("eval") and mine not in train_episode_ids(rev)
    assert set(train_episode_ids(rev)) <= set(rest)
    held = w.revise([])  # no split step: the held session is still never in a training view
    assert mine not in train_episode_ids(held.revision)


def test_a_nan_mix_weight_is_refused(tmp_path):
    w = World(tmp_path)
    ids = w.add([EpSpec()])
    with pytest.raises(ValidationError, match="finite number"):
        new_revision(
            w.ds,
            revision_id=new_id("ds"),
            workspace_id=w.ws,
            name="bad",
            task_id=w.task,
            task_version=None,
            episode_ids=ids,
            mix={"sim": math.nan},
        )
