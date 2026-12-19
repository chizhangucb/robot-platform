"""PR 87 round 1, R2: a sweep only ever removes the import's own bytes, and never strands someone else's.

A file put aside that is not the import's own and cannot go back to its name is kept under a visible name with a
line, and the journal stays while anything the import touched is unresolved. Every later sweep settles what an
earlier one left aside (``*.removing``: delete the import's own, put back or surface anything else). The sweep runs
under ``ctrl_c_held``. Each test here fails on 097b6bc."""

from __future__ import annotations

import os
import secrets
import signal
from pathlib import Path

import pytest
import rplat.data.import_journal as journal
import rplat.data.source_ingest as ingest
from rplat.data.import_journal import QUARANTINE, read_journal, sweep
from rplat.data.index import Index
from rplat.data.session import sha256_file
from test_i1_sweep_ownership import capture
from test_import_crash_points import HZ, PROV, ep, target


def stopped(tmp_path: Path):
    """An index born first, then an import killed before its switch: its lock is free, its journal pending."""
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    (w,) = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    ingest._OPEN.pop(w.import_id)[0].release()
    return raw, idx, w


def anywhere(root: Path, digest: str) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and sha256_file(p) == digest]


def double_swap(monkeypatch, tmp_path: Path, name: Path, check: str):
    """Codex probe: B takes the import's name right after the check, the sweep's rename moves B aside, C takes the
    vacated name right after the rename. Returns (digest of B, digest of C)."""
    first, second = tmp_path / "b.mcap", tmp_path / "c.mcap"
    capture(first)
    capture(second)
    digests = sha256_file(first), sha256_file(second)
    real_rename = os.rename
    if check == "content":
        real_check = journal._written_by

        def check_then_swap(path, iid, sid):
            got = real_check(path, iid, sid)
            os.replace(first, path)
            return got

        monkeypatch.setattr(journal, "_written_by", check_then_swap)

    def move_then_take(src, dst):
        if check == "identity" and Path(src) == name and first.exists():
            os.replace(first, src)  # the import's own drop knows its file by identity: B comes right before the move
        real_rename(src, dst)
        if Path(src) == name and second.exists():
            os.replace(second, src)

    monkeypatch.setattr(os, "rename", move_then_take)
    return digests


@pytest.mark.parametrize("via", ["sweep", "abandon"])
def test_a_foreign_file_that_cannot_go_back_is_kept_visibly_with_its_journal(tmp_path, monkeypatch, via):
    if via == "sweep":
        raw, idx, w = stopped(tmp_path)
    else:
        raw = tmp_path / "sessions"
        idx = Index(tmp_path / "index")
        idx.rebuild(raw)
        (w,) = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    b, c = double_swap(monkeypatch, tmp_path, w.path, "content" if via == "sweep" else "identity")
    lines: list[str] = []
    if via == "sweep":
        lines = sweep(raw, idx).lines
    else:
        ingest.abandon([w], lines)
    monkeypatch.undo()
    assert sha256_file(w.path) == c, "the capture that took the vacated name is untouched"
    (kept,) = anywhere(tmp_path, b)
    assert kept.name.startswith(w.path.name) and kept.name.endswith(".not-this-import"), kept
    assert any(str(kept) in x and "not this import's" in x for x in lines), lines
    assert read_journal(raw, w.import_id) is not None, "the journal went while B is unresolved"
    again = sweep(raw, idx).lines  # every later sweep says so again, and keeps the journal
    assert kept.exists() and any(str(kept) in x for x in again), again
    assert read_journal(raw, w.import_id) is not None
    (tmp_path / "c-moved.mcap").write_bytes(w.path.read_bytes())
    w.path.unlink()  # a person moves C away: the next sweep puts B back at its name
    final = sweep(raw, idx).lines
    assert sha256_file(w.path) == b and not kept.exists(), final
    assert read_journal(raw, w.import_id) is None and not (raw / QUARANTINE).exists(), final


def hold(raw: Path, iid: str, name: str, src: Path) -> Path:
    """What a sweep stopped between its rename and its delete leaves: the file at a private name under its import."""
    d = raw / QUARANTINE / iid
    d.mkdir(parents=True, exist_ok=True)
    held = d / f"{name}.{secrets.token_hex(8)}.removing"
    os.rename(src, held)
    return held


def test_a_leftover_removing_file_of_the_imports_own_is_deleted_by_the_next_sweep(tmp_path):
    raw, idx, w = stopped(tmp_path)
    held = hold(raw, w.import_id, w.path.name, w.path)
    lines = sweep(raw, idx).lines
    assert not held.exists() and not (raw / QUARANTINE).exists(), lines
    assert any(w.path.name in x and "left aside by a sweep that stopped" in x for x in lines), lines
    assert read_journal(raw, w.import_id) is None


@pytest.mark.parametrize("name_free", [True, False])
def test_a_leftover_removing_file_that_is_not_the_imports_is_put_back_or_surfaced(tmp_path, name_free):
    """A kill right after the rename moved a capture that had taken the name: it is put back, or kept visibly."""
    raw, idx, w = stopped(tmp_path)
    w.path.unlink()
    other = tmp_path / "capture.mcap"
    capture(other)
    digest = sha256_file(other)
    held = hold(raw, w.import_id, w.path.name, other)
    if not name_free:
        capture(w.path)  # yet another capture took the name meanwhile
    lines = sweep(raw, idx).lines
    assert not held.exists()
    (where,) = anywhere(tmp_path, digest)
    if name_free:
        assert where == w.path and read_journal(raw, w.import_id) is None, lines
        assert not (raw / QUARANTINE).exists()
    else:
        assert where.name.endswith(".not-this-import") and any(str(where) in x for x in lines), lines
        assert read_journal(raw, w.import_id) is not None


def test_a_ctrl_c_during_the_sweep_waits_for_it(tmp_path, monkeypatch):
    """Live note: a Ctrl-C mid-sweep left the import's own file at ``*.removing``, which no later sweep cleared."""
    raw, idx, w = stopped(tmp_path)
    real = journal.take

    def take_then_ctrl_c(path, ident, held):
        got = real(path, ident, held)
        signal.raise_signal(signal.SIGINT)  # the user presses Ctrl-C right after the move aside
        return got

    monkeypatch.setattr(journal, "take", take_then_ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        sweep(raw, idx)
    assert not w.path.exists() and not (raw / QUARANTINE).exists()
    assert read_journal(raw, w.import_id) is None
