"""CHI-1013: an import sweep removes or quarantines only the files the import wrote.

A stopped import leaves a pending journal naming its file names. A sealed capture of another session put at one of
those names (restored from a backup, say) is not the import's: the sweep reads each file's own session id and import
event first, and leaves anything the import did not write. Each test here fails on origin/main 7f49f18."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import pytest
import rplat.data.import_journal as journal
import rplat.data.source_ingest as ingest
from rplat.data.import_journal import PENDING, QUARANTINE, Journal, read_journal, sweep, write_journal
from rplat.data.index import Index
from rplat.data.session import SessionMeta, SessionReader, SessionWriter, sha256_file
from rplat.schema import new_id
from test_import_crash_points import HZ, PROV, ep, target


def capture(path: Path) -> tuple[str, str]:
    """A sealed real capture (no import event) at ``path``. Returns its session and episode ids."""
    sid, eid = new_id("ses"), new_id("ep")
    meta = SessionMeta(
        session_id=sid,
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="teleop",
        started_at_ns=1000,
    )
    w = SessionWriter(path, meta, clock_ns=lambda: 1000, commit_wait_s=0)
    w.add_arm("follower", ["j0"], 50)
    w.begin_episode(eid, source="real", t_ns=1000)
    w.joint_states("follower", 1000, [0])
    w.action_commanded("follower", 1000, [0])
    w.control_step("follower", 1000, 0, control_source="human", takeover_phase="autonomous")
    w.end_episode(t_ns=1000)
    w.close()
    assert SessionReader(path).sealed
    return sid, eid


def stopped_import_named(raw: Path) -> tuple[str, Path]:
    """The pending journal a stopped import left: it names one file, which is not there any more."""
    raw.mkdir(parents=True, exist_ok=True)
    iid = os.urandom(16).hex()
    path = raw / f"{new_id('ses')}.mcap"
    write_journal(raw, Journal(iid, PENDING, {new_id("ses"): path.name}, pending_ns=time.time_ns()))
    return iid, path


@pytest.mark.parametrize("index_before", [True, False], ids=["provably-unpublished-delete", "lost-index-quarantine"])
def test_a_rebuild_keeps_a_capture_put_at_a_stopped_imports_file_name(tmp_path, index_before):
    raw = tmp_path / "sessions"
    raw.mkdir()
    idx = Index(tmp_path / "index")
    if index_before:
        idx.rebuild(raw)  # an index born before the journal went pending: the sweep would delete
    iid, path = stopped_import_named(raw)
    sid, eid = capture(path)
    digest = sha256_file(path)
    assert idx.rebuild(raw) == [sid]
    assert path.exists() and sha256_file(path) == digest, f"the sweep removed a capture: {idx.swept}"
    assert not (raw / QUARANTINE / iid / path.name).exists()
    assert idx.episode(eid).source == "real"
    line = next(x for x in idx.swept if iid in x)
    assert f"kept {path.name}" in line and "not written by this import" in line
    assert idx.rebuild(raw) == [sid] and path.exists()  # and again: still there


def test_the_next_imports_sweep_keeps_the_capture_too(tmp_path):
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(tmp_path / "empty")
    iid, path = stopped_import_named(raw)
    capture(path)
    digest = sha256_file(path)
    report: list[str] = []
    ingest.import_sessions([ep()], target(raw), PROV, idx, nominal_hz=HZ, report=report)
    assert path.exists() and sha256_file(path) == digest, report
    assert any(iid in x and f"kept {path.name}" in x for x in report)


def test_another_imports_file_at_the_name_is_kept(tmp_path):
    """A session of a committed import put at a stopped import's name: its import event names another import."""
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    (w,) = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    ingest.index_and_gate_all([w], idx)
    iid, path = stopped_import_named(raw)
    shutil.copy2(w.path, path)  # the same session at a second name: a copy, which this import did not write
    swept = sweep(raw, idx)
    assert path.exists() and not swept.removed and not swept.quarantined, swept.lines
    assert any(f"kept {path.name}" in x for x in swept.lines)


def test_a_file_that_cannot_be_read_is_kept(tmp_path):
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    iid, path = stopped_import_named(raw)
    path.write_bytes(b"not an mcap file")
    swept = sweep(raw, idx)
    assert path.read_bytes() == b"not an mcap file" and not swept.removed, swept.lines
    assert any(f"kept {path.name}" in x and "cannot be read" in x for x in swept.lines)


def test_the_imports_own_files_are_still_swept(tmp_path):
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    written = ingest.write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    ingest._OPEN.pop(written[0].import_id)[0].release()  # killed before its switch: the OS drops its lock
    swept = sweep(raw, idx)
    assert sorted(swept.removed) == sorted(w.path.name for w in written)
    assert not any(w.path.exists() for w in written)
    assert not (raw / QUARANTINE).exists()


def test_a_file_swapped_in_between_the_check_and_the_move_is_put_back(tmp_path, monkeypatch):
    """Deterministic interleaving: the import's own file passes the check, then a capture takes its name before the
    sweep moves it. The sweep moves what is at the name now, sees it is not the file it checked, and puts it back."""
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    (w,) = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    ingest._OPEN.pop(w.import_id)[0].release()
    other = tmp_path / "capture.mcap"
    capture(other)
    digest = sha256_file(other)
    real = journal._written_by

    def then_swap(path, iid, sid):
        got = real(path, iid, sid)
        os.replace(other, path)  # a person restores a capture at the name right after the check
        return got

    monkeypatch.setattr(journal, "_written_by", then_swap)
    swept = sweep(raw, idx)
    assert w.path.exists() and sha256_file(w.path) == digest, swept.lines
    assert not swept.removed
    assert any(f"kept {w.path.name}" in x and "changed" in x for x in swept.lines)


def test_an_open_import_dropped_after_a_capture_took_its_name_keeps_the_capture(tmp_path):
    """The same defect in ``source_ingest._drop``: an open import that is abandoned removes only its own files."""
    raw = tmp_path / "sessions"
    written = ingest.write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    victim = written[0].path
    victim.unlink()
    capture(victim)
    digest = sha256_file(victim)
    ingest.abandon(written)
    assert victim.exists() and sha256_file(victim) == digest
    assert not written[1].path.exists()
    assert read_journal(raw, written[0].import_id) is None and not ingest._OPEN
