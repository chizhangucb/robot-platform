"""Findings of the Grok self-check pass on c5ee7e5 (batch I1), each a test that fails on that head.

1. A refused `rplat index rebuild` said "Nothing changed" though opening the index may finish stopped generate
   runs first: the refusal now names what that did and says the index was not rebuilt.
2. A meta record the store refused was never tried again: every captured session the index lists with a missing
   record is completed, by this rebuild or the next.
3. The identity of a file an import moved in was read after the move, so a file that took the name in between was
   taken for the import's own: it is read from the staged file before the move.
4. The file a sweep moved aside was deleted without a second look: it is held under a name nobody else knows and
   checked again right before the delete."""

from __future__ import annotations

import os
from pathlib import Path

import rplat.data.import_journal as journal
import rplat.data.source_ingest as ingest
from rplat.adapters.meta._base import SQLBackedStore
from rplat.data.generate_journal import Run, write_run
from rplat.data.import_journal import QUARANTINE, sweep
from rplat.data.index import Index
from rplat.data.session import sha256_file
from rplat.schema import Episode, Session
from test_i1_index_rebuild import home, pre_marker_capture, run  # noqa: F401 - home is a fixture
from test_i1_sweep_ownership import capture
from test_import_crash_points import HZ, PROV, ep, target


def anywhere(root: Path, digest: str) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and sha256_file(p) == digest]


def test_1_a_refusal_names_what_opening_the_index_finished(home):  # noqa: F811
    raw = home / "sessions"
    _, _, path = pre_marker_capture(raw)
    assert run("index", "rebuild")[0] == 0
    path.unlink()
    draft = raw / ".staging-draft.mcap"
    capture(draft)
    write_run(
        home / "index",
        Run(
            run_id="ab" * 16,
            state="staged",
            session_id="ses_aaaaaaaaaaaaaaaa",
            draft=str(draft),
            final=str(raw / "never.mcap"),
            derivation_id="drv_x",
        ),
    )
    code, out = run("index", "rebuild")
    assert code == 2 and "Nothing changed" not in out and "The index was not rebuilt" in out, out
    assert f"generate run {'ab' * 16}" in out, out


def test_2_a_refused_meta_record_is_stored_by_the_next_rebuild(home, monkeypatch):  # noqa: F811
    sid, eps, _ = pre_marker_capture(home / "sessions", episodes=2)
    real = SQLBackedStore.put_if_unmoved

    def refuse(self, record, expect):
        raise ValueError("injected: the store refuses it")

    monkeypatch.setattr(SQLBackedStore, "put_if_unmoved", refuse)
    code, out = run("index", "rebuild")
    assert code == 0 and f"session {sid} not stored" in out, out
    monkeypatch.setattr(SQLBackedStore, "put_if_unmoved", real)
    code, out = run("index", "rebuild")
    assert code == 0 and f"session {sid}: 3 missing meta record(s) stored" in out, out
    from rplat.config import Config
    from rplat.platform import Platform

    meta = Platform(Config.load()).meta
    assert meta.try_get(Session, sid) is not None and all(meta.try_get(Episode, e) for e in eps)
    code, out = run("index", "rebuild")
    assert code == 0 and "nothing changed" in out, out


def test_3_a_file_that_takes_the_name_right_after_the_move_is_kept(tmp_path, monkeypatch):
    raw = tmp_path / "sessions"
    other = tmp_path / "capture.mcap"
    capture(other)
    digest = sha256_file(other)
    real = os.replace

    def move_then_swap(src, dst):
        real(src, dst)
        if Path(dst).parent == raw and Path(dst).suffix == ".mcap" and other.exists():
            real(other, dst)

    monkeypatch.setattr(os, "replace", move_then_swap)
    written = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    monkeypatch.setattr(os, "replace", real)
    ingest.abandon(written)
    assert anywhere(tmp_path, digest), "abandon deleted the capture that took the import's file name"


def test_4_a_file_swapped_onto_the_held_name_before_the_delete_is_kept(tmp_path, monkeypatch):
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(tmp_path / "empty")
    (w,) = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    ingest._OPEN.pop(w.import_id)[0].release()
    other = tmp_path / "capture.mcap"
    capture(other)
    digest = sha256_file(other)
    real = journal.take
    held_at: list[Path] = []

    def take_then_swap(path, ident, held):
        got = real(path, ident, held)
        held_at.append(held)
        os.replace(other, held)  # someone replaces the held file between the move and the delete
        return got

    monkeypatch.setattr(journal, "take", take_then_swap)
    swept = sweep(raw, idx)
    assert held_at and held_at[0].name != w.path.name, "the held name is the import's own, which anyone can guess"
    assert anywhere(tmp_path, digest), f"the sweep deleted a file it had not checked: {swept.lines}"
    assert not swept.removed and any("changed after it was checked" in x for x in swept.lines), swept.lines
    assert QUARANTINE in held_at[0].parts
