"""PR 87 round 2: the digest a rebuild or an import checks and stores is the digest of the bytes it parsed.

A file was hashed, then opened again by path to be parsed (and gated), so a file that took the name in between was
parsed and stored under the first file's digest. Now the digest is read from one open handle together with the state
of the file it read (device, inode, size, mtime, ctime), and that state is checked again once the parse (and gate)
is done: anything that replaced, renamed or wrote the file in between refuses. Each test here fails on 17bdc17."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import rplat.data.gate as gate
import rplat.data.index as index_mod
import rplat.data.source_ingest as ingest
from data_helpers import new_meta, new_writer, record_episode
from rplat.data.index import Index, RebuildError
from rplat.data.session import SessionReader, sha256_file
from test_i1_index_rebuild import home, run  # noqa: F401 - home is a fixture
from test_i1_sweep_ownership import capture
from test_import_crash_points import HZ, PROV, ep, target


def same_session_twice(path: Path, other: Path) -> tuple[str, str]:
    """Two sealed files of one session with different bytes (a Codex probe r2 pair). Returns their episode ids."""
    meta = new_meta()
    w, clock = new_writer(path, meta=meta, cams=())
    first, _ = record_episode(w, clock, cams=())
    w.close()
    w, clock = new_writer(other, meta=meta, cams=())
    second, _ = record_episode(w, clock, cams=())
    w.close()
    return first, second


def test_a_listed_file_swapped_right_after_it_was_hashed_is_refused(home, monkeypatch):  # noqa: F811
    """Codex probe r2: same session id, other sealed bytes, put at the name between the hash and the parse."""
    raw = home / "sessions"
    path, other = raw / "listed.mcap", home / "replacement.mcap"
    old_ep, _ = same_session_twice(path, other)
    Index(home / "index").ingest(path)
    digest = sha256_file(path)
    real = index_mod.SessionReader

    def swap_then_read(p):
        if Path(p) == path and other.exists() and sys._getframe(1).f_code.co_name == "_prepare":
            os.replace(other, path)  # right after _prepare hashed the indexed bytes
        return real(p)

    monkeypatch.setattr(index_mod, "SessionReader", swap_then_read)
    code, out = run("index", "rebuild")
    assert code == 2 and "changed while it was read" in out, out
    idx = Index(home / "index")
    assert [e.id for e in idx.episodes()] == [old_ep]
    assert idx.sessions()[0].raw_sha256 == digest


def test_an_imported_file_swapped_after_its_gate_is_refused_by_the_rebuild(tmp_path, monkeypatch):
    """A rebuild gates an imported session after reading it: a file that took the name meanwhile refuses."""
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    (w,) = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    ingest.index_and_gate_all([w], idx)
    other = tmp_path / "capture.mcap"
    capture(other)
    real = gate.gate_session

    def gate_then_swap(p, *a, **k):
        got = real(p, *a, **k)
        if Path(p) == w.path and other.exists():
            os.replace(other, p)
        return got

    monkeypatch.setattr(gate, "gate_session", gate_then_swap)
    before = idx.snapshot()
    with pytest.raises(RebuildError, match="changed while it was read"):
        idx.rebuild(raw)
    assert idx.snapshot() == before


def test_an_import_whose_file_is_swapped_after_its_gate_is_refused(tmp_path, monkeypatch):
    """An import gates a file, then hashes and parses it: the file gated must be the file indexed. The swap is the
    same session id with other bytes (another write of it), so nothing but the bytes tells them apart."""
    raw = tmp_path / "sessions"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)
    sid = ingest.new_id("ses")
    real_id = ingest.new_id
    monkeypatch.setattr(ingest, "new_id", lambda kind: sid if kind == "ses" else real_id(kind))
    (w,) = ingest.write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    (o,) = ingest.write_sessions([ep(frozen=True)], target(tmp_path / "elsewhere"), PROV, nominal_hz=HZ)
    ingest._OPEN.pop(o.import_id)[0].release()
    assert SessionReader(o.path).meta.session_id == sid == w.session_id
    real = gate.gate_session

    def gate_then_swap(p, *a, **k):
        got = real(p, *a, **k)
        if Path(p) == w.path and o.path.exists():
            os.replace(o.path, p)
        return got

    monkeypatch.setattr(gate, "gate_session", gate_then_swap)
    with pytest.raises(Exception, match="changed while it was read"):
        ingest.index_and_gate_all([w], idx)
    assert idx.sessions() == []
