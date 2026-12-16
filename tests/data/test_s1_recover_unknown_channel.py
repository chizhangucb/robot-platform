"""S1 (CHI-1010 item 3): ``recover_unsealed`` on a chunk holding a message whose channel has no channel record.

Before, recovery raised a bare ``KeyError`` from the raw reader and recovered nothing. Now that message is left out
with a named reason (``Recovery.skipped`` and ``skipped_chunks`` in the derivation params), and every other message,
in its chunk too, is kept. A plain read of such a file refuses by name too. Each test failed on db4f7c8.

Round 1 (PR 120): the first fix dropped the whole chunk, so a committed episode lost frames and was indexed as only
``recovered``, and one whose frames all sat in that chunk vanished. Now only the orphans go; any episode whose span
overlaps them is flagged incomplete, read through the recovery or from the recovered copy alone, and one with no
control step left is named. Those tests failed on 1744f71.
"""
import json
from collections import Counter

import pytest
from data_helpers import JOINTS, STEP, jpeg, new_meta, new_writer, record_episode

from rplat.adapters.mcap_io import FileWriter, RawFile
from rplat.data.index import build_records
from rplat.data.session import META, SessionReader, recover_unsealed
from rplat.schema import new_id

ORPHAN = 999  # a channel id the file never registers


def _unsealed_with_an_orphan_chunk(path):
    """Two committed episodes with a chunk between them whose one message names a channel with no record."""
    w, clock = new_writer(path)
    ep1, nxt = record_episode(w, clock, steps=4)
    t = clock.tick(STEP)
    w._fw.add(ORPHAN, t, t, 0, b"orphan")  # below the session writer: it cannot make one itself
    w._fw.close_chunk()
    clock.tick(STEP)  # ep2 starts after it: neither span holds it
    ep2, _ = record_episode(w, clock, steps=4, step0=nxt)
    w.abandon()
    return w, ep1, ep2


def test_recovery_skips_a_chunk_with_no_channel_record_by_name_and_keeps_the_rest(tmp_path):
    path = tmp_path / "s.mcap"
    w, ep1, ep2 = _unsealed_with_an_orphan_chunk(path)
    rec = recover_unsealed(path)
    assert len(rec.skipped) == 1 and f"[{ORPHAN}]" in rec.skipped[0] and "no channel record" in rec.skipped[0]
    assert list(rec.derivation.params["skipped_chunks"]) == list(rec.skipped)
    r = SessionReader(rec.path)
    assert r.sealed
    assert [e["data"]["episode_id"] for e in r.events() if e["type"] == "episode_commit"] == [ep1, ep2]
    assert {f.episode_id for f in r.frames()} == {ep1, ep2}
    assert ORPHAN not in RawFile(rec.path).channels
    assert sum(RawFile(rec.path).message_counts.values()) == rec.messages
    assert rec.incomplete == ()  # between the episodes: neither span overlaps it
    again = recover_unsealed(path)  # still repeatable: the same bytes, the same derivation
    assert again.derivation.id == rec.derivation.id and again.skipped == rec.skipped


def test_a_recovery_with_nothing_skipped_records_no_skipped_chunks(tmp_path):
    """Guard: a file the writer made keeps its derivation params as before (no new key)."""
    path = tmp_path / "s.mcap"
    w, clock = new_writer(path)
    record_episode(w, clock, steps=4)
    w.abandon()
    rec = recover_unsealed(path)
    assert rec.skipped == () and "skipped_chunks" not in rec.derivation.params


def test_reading_such_a_file_refuses_by_name_not_with_a_key_error(tmp_path):
    path = tmp_path / "s.mcap"
    _unsealed_with_an_orphan_chunk(path)
    with pytest.raises(ValueError, match=f"channel {ORPHAN}, which has no channel record"):
        list(RawFile(path).iter_messages())


def _step(w, clock, i):
    t = clock.tick(STEP)
    w.joint_states("follower", t, [0.01 * i] * len(JOINTS), [0.0] * len(JOINTS))
    w.image("cam_top", t, jpeg(i))
    w.action_commanded("follower", t, [0.02 * i] * len(JOINTS))
    w.action_applied("follower", t + 1000, [0.015 * i] * len(JOINTS))
    w.control_step("follower", t, i, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000)


def _orphan_mid_episode(path, *, steps_in_orphan_chunk=2):
    """ep1 whole; ep2 committed with 6 steps, of which ``steps_in_orphan_chunk`` share a chunk with an orphan."""
    w, clock = new_writer(path)
    ep1, nxt = record_episode(w, clock, steps=4)
    ep2 = new_id("ep")
    w.begin_episode(ep2, t_ns=clock.t, source="sim")
    for i in range(2):
        _step(w, clock, nxt + i)
    w._fw.close_chunk()
    for i in range(2, 2 + steps_in_orphan_chunk):
        _step(w, clock, nxt + i)
    t = clock.tick(1)
    w._fw.add(ORPHAN, t, t, 0, b"orphan")  # shares the chunk with ep2's steps
    w._fw.close_chunk()
    for i in range(2 + steps_in_orphan_chunk, 6):
        _step(w, clock, nxt + i)
    w.end_episode(t_ns=clock.t)
    t = clock.tick(STEP)
    w.joint_states("follower", t, [0.0] * len(JOINTS))
    w.image("cam_top", t, jpeg(0))  # samples past the end: ep2 commits
    w._fw.close_chunk()
    w.abandon()
    return ep1, ep2


def _flags(reader, **kw):
    return {e.id: set(e.validity_flags) for e in build_records(reader, raw_log_key="sessions/s.mcap",
                                                                raw_sha256="0" * 64, **kw).episodes}


def test_an_orphan_inside_an_episode_keeps_its_other_messages_and_flags_the_episode_incomplete(tmp_path):
    """The live lane's repro: before, the orphan's chunk went whole, ep2 kept 4 of its 6 frames and was indexed as
    ``recovered`` only, through all six gate checks."""
    path = tmp_path / "s.mcap"
    ep1, ep2 = _orphan_mid_episode(path)
    rec = recover_unsealed(path)
    r = SessionReader(rec.path)
    assert Counter(f.episode_id for f in r.frames()) == {ep1: 4, ep2: 6}  # every frame it recorded
    flags = _flags(r, original=SessionReader(path), recovery=rec, recovered_log_key="sessions/s.recovered.mcap")
    assert flags == {ep1: {"recovered"}, ep2: {"incomplete", "recovered"}}
    assert len(rec.skipped) == 1 and "1 message(s)" in rec.skipped[0] and f"[{ORPHAN}]" in rec.skipped[0], rec.skipped
    assert rec.incomplete == (ep2,)
    assert list(rec.derivation.params["incomplete_episodes"]) == [ep2]
    assert r.recovery_gaps and ORPHAN not in RawFile(rec.path).channels
    alone = _flags(SessionReader(rec.path))  # the recovered copy indexed on its own: the file says so itself
    assert alone == {ep1: {"recovered"}, ep2: {"incomplete", "recovered"}}
    again = recover_unsealed(path)
    assert again.derivation.id == rec.derivation.id and again.incomplete == rec.incomplete


def test_an_episode_whose_control_steps_were_all_orphans_is_named_not_lost(tmp_path):
    """An episode whose recorded messages all name a channel with no record: its start and end survive, it is
    flagged incomplete and named as having no control step left. Before, its row was indexed as ``recovered`` with
    nothing in it, or (sharing a chunk with the orphans) vanished."""
    path = tmp_path / "s.mcap"
    w, clock = new_writer(path)
    ep1, _ = record_episode(w, clock, steps=4)
    ep2 = new_id("ep")
    w.begin_episode(ep2, t_ns=clock.t, source="sim")
    for _ in range(3):
        t = clock.tick(STEP)
        w._fw.add(ORPHAN, t, t, 0, b"orphan")
    w.end_episode(t_ns=clock.t)
    w._fw.close_chunk()
    w.abandon()
    rec = recover_unsealed(path)
    flags = _flags(SessionReader(rec.path))
    assert flags.get(ep2) == {"incomplete", "recovered"}, flags
    assert rec.incomplete == (ep2,)
    assert any(f"episode {ep2} has no control step left" in s for s in rec.skipped), rec.skipped
    assert "3 message(s)" in rec.skipped[0]
    record = SessionReader(rec.path).metadata_record("rplat.recovery.gaps")  # round 2: the file says the same
    assert json.loads(record["skipped"]) == list(rec.skipped) == list(rec.derivation.params["skipped_chunks"])


def test_two_channels_on_one_topic_keep_their_own_schemas(tmp_path):
    """Round 2: recovery mapped each message to a channel by topic, so with two channels on one topic and different
    schemas one's bytes were saved under the other's schema, silently. Now each message goes under its own channel
    id's channel and schema. Failed on 1f6072d."""
    path = tmp_path / "schemas.mcap"
    fw = FileWriter(path)
    fw.metadata(META, new_meta().to_record())
    a = fw.channel("/custom", "SchemaA", "jsonschema", b'{"type":"object"}', "json", {})
    b = fw.channel("/custom", "SchemaB", "jsonschema", b'{"type":"string"}', "json", {})
    fw.add(a, 100, 100, 0, b'{"a":1}')
    fw.add(b, 200, 200, 1, b'"B"')
    fw.add(ORPHAN, 150, 150, 0, b"orphan")
    fw.close_chunk()
    fw.leave_unsealed()
    rec = recover_unsealed(path)
    got = [(m.channel.topic, m.channel.schema_name, m.data) for m in RawFile(rec.path).iter_messages()]
    assert got == [("/custom", "SchemaA", b'{"a":1}'), ("/custom", "SchemaB", b'"B"')], got
