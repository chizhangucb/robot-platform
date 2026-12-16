"""S1 (CHI-1010 item 3): ``recover_unsealed`` on a chunk holding a message whose channel has no channel record.

Before, recovery raised a bare ``KeyError`` from the raw reader and recovered nothing. Now that chunk is left out
with a named reason (``Recovery.skipped`` and ``skipped_chunks`` in the derivation params), and every other chunk
is kept. A plain read of such a file refuses by name too. Each test failed on db4f7c8.
"""
import pytest
from data_helpers import STEP, new_writer, record_episode

from rplat.adapters.mcap_io import RawFile
from rplat.data.session import SessionReader, recover_unsealed

ORPHAN = 999  # a channel id the file never registers


def _unsealed_with_an_orphan_chunk(path):
    """Two committed episodes with a chunk between them whose one message names a channel with no record."""
    w, clock = new_writer(path)
    ep1, nxt = record_episode(w, clock, steps=4)
    t = clock.tick(STEP)
    w._fw.add(ORPHAN, t, t, 0, b"orphan")  # below the session writer: it cannot make one itself
    w._fw.close_chunk()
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
