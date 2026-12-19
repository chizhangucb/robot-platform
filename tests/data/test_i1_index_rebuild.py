"""CHI-988: `rplat index rebuild` runs catch-up indexing and the import sweep on demand.

It reads the sealed files catch-up skips (no ``recording_complete`` marker), sweeps stopped imports, prints one line
for each, changes nothing when run again, takes the index lock, and leaves alone a file a run is still writing.
Every test here fails on origin/main 7f49f18 (there is no such command)."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import pytest
import rplat.data.source_ingest as ingest
from data_helpers import new_writer, record_episode
from rplat.cli import build_app
from rplat.data.index import Index
from rplat.data.session import SessionReader
from rplat.schema import Episode, Session
from test_import_crash_points import HZ, PROV, ep, target
from typer.testing import CliRunner


def run(*args: str) -> tuple[int, str]:
    r = CliRunner().invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    (tmp_path / "home" / "sessions").mkdir(parents=True)
    return tmp_path / "home"


def pre_marker_capture(raw: Path, episodes: int = 2) -> tuple[str, list[str], Path]:
    """A sealed capture from before the recording_complete marker: catch-up skips it, only a rebuild reads it."""
    sid = None
    w, clock = new_writer(raw / "pending.mcap", cams=())
    eps, step = [], 0
    for _ in range(episodes):
        e, step = record_episode(w, clock, cams=(), step0=step)
        eps.append(e)
    w.close()
    sid = SessionReader(raw / "pending.mcap").meta.session_id
    path = raw / f"{sid}.mcap"
    (raw / "pending.mcap").rename(path)
    return sid, eps, path


def stopped_import(raw: Path) -> list:
    """An import killed before its index switch: its files are in the raw folder, its lock is free."""
    written = ingest.write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    ingest._OPEN.pop(written[0].import_id)[0].release()
    return written


def test_it_catches_up_sweeps_and_prints_a_line_for_each(home):
    raw = home / "sessions"
    Index(home / "index").rebuild(raw)  # an index that was here before the import stopped
    dead = stopped_import(raw)
    sid, eps, path = pre_marker_capture(raw)
    code, out = run("index", "rebuild")
    assert code == 0, out
    assert f"swept uncommitted import {dead[0].import_id}: 2 raw file(s) removed" in out
    assert f"caught up sessions/{path.name}: session {sid}, 2 episode(s), 3 meta record(s) stored" in out
    assert out.strip().endswith("index rebuilt from " + str(raw) + ": 1 session(s)")
    idx = Index(home / "index")
    assert [s.id for s in idx.sessions()] == [sid] and {e.id for e in idx.episodes()} == set(eps)
    assert not any(w.path.exists() for w in dead) and path.exists()
    from rplat.config import Config
    from rplat.platform import Platform

    meta = Platform(Config.load()).meta
    assert meta.try_get(Session, sid) is not None and all(meta.try_get(Episode, e) is not None for e in eps)


def test_a_second_run_in_a_row_changes_nothing(home):
    raw = home / "sessions"
    Index(home / "index").rebuild(raw)
    stopped_import(raw)
    pre_marker_capture(raw)
    assert run("index", "rebuild")[0] == 0
    manifest = (home / "index" / "manifest.json").read_bytes()
    listing = sorted(p.name for p in raw.rglob("*"))
    code, out = run("index", "rebuild")
    assert code == 0, out
    assert out.strip().splitlines() == [f"index rebuilt from {raw}: 1 session(s), nothing changed"]
    assert (home / "index" / "manifest.json").read_bytes() == manifest
    assert sorted(p.name for p in raw.rglob("*")) == listing


def test_json_output(home):
    raw = home / "sessions"
    sid, _, _ = pre_marker_capture(raw)
    import json

    code, out = run("--json", "index", "rebuild")
    d = json.loads(out)
    assert code == 0 and d["changed"] is True and d["sessions"] == 1
    assert [c["session_id"] for c in d["caught_up"]] == [sid] and d["swept"] == [] and d["unlisted"] == []


def test_a_file_a_run_is_still_writing_is_left_alone(home):
    """Safe next to a running collect: the live file is unsealed and no index lists it, so it is not read, not
    recovered and not indexed. Once the run seals and indexes it, the next rebuild is clean."""
    raw = home / "sessions"
    w, clock = new_writer(raw / "live.mcap", cams=())
    record_episode(w, clock, cams=())
    w.poll()
    code, out = run("index", "rebuild")
    assert code == 0, out
    assert "not indexed live.mcap: unsealed and no index lists it" in out
    assert sorted(p.name for p in raw.glob("*.mcap")) == ["live.mcap"], "a recovered copy was written"
    assert Index(home / "index").sessions() == []
    record_episode(w, clock, cams=())  # the run goes on, then seals and indexes its file
    w.close()
    Index(home / "index").ingest(raw / "live.mcap")
    code, out = run("index", "rebuild")
    assert code == 0, out
    assert len(Index(home / "index").sessions()) == 1 and "not indexed" not in out


def test_recover_unsealed_recovers_a_crash_left_file(home):
    raw = home / "sessions"
    w, clock = new_writer(raw / "crashed.mcap", cams=())
    record_episode(w, clock, cams=())
    w.poll()  # the process dies here: the file stays unsealed
    code, out = run("index", "rebuild", "--recover-unsealed")
    assert code == 0, out
    (s,) = Index(home / "index").sessions()
    assert s.id in out and (raw / "crashed.recovered.mcap").exists()
    assert all("recovered" in e.validity_flags for e in Index(home / "index").episodes())
    code, out = run("index", "rebuild")  # listed now: read as ever, nothing changes
    assert code == 0 and "nothing changed" in out, out


def test_it_waits_for_the_index_lock(home):
    """Deterministic interleaving: a collect holds the index lock (it is publishing); the rebuild waits for it."""
    raw = home / "sessions"
    pre_marker_capture(raw)
    held = Index(home / "index")
    got: list = []
    with held.locked():
        t = threading.Thread(target=lambda: got.append(run("index", "rebuild")))
        t.start()
        time.sleep(0.5)
        assert t.is_alive() and got == [] and Index(home / "index").sessions() == []
    t.join(60)
    assert got and got[0][0] == 0, got
    assert len(Index(home / "index").sessions()) == 1


def test_no_raw_folder_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    code, out = run("index", "rebuild")
    assert code == 2 and "no raw session folder" in out


def test_a_lost_raw_file_is_refused_unless_asked(home):
    raw = home / "sessions"
    sid, _, path = pre_marker_capture(raw)
    keep, _, _ = pre_marker_capture(raw)
    assert run("index", "rebuild")[0] == 0
    manifest = (home / "index" / "manifest.json").read_bytes()
    path.unlink()
    code, out = run("index", "rebuild")
    assert code == 2 and sid in out and "The index was not rebuilt" in out
    assert (home / "index" / "manifest.json").read_bytes() == manifest
    code, out = run("index", "rebuild", "--unlist-missing")
    assert code == 0 and f"unlisted {sid}" in out, out
    assert [s.id for s in Index(home / "index").sessions()] == [keep]


def test_a_listed_file_that_cannot_be_read_refuses_and_changes_nothing(home):
    raw = home / "sessions"
    _, _, path = pre_marker_capture(raw)
    assert run("index", "rebuild")[0] == 0
    manifest = (home / "index" / "manifest.json").read_bytes()
    path.unlink()  # a sealed file is read-only: replaced, as a disk fault or a bad copy would leave it
    path.write_bytes(b"garbage")
    code, out = run("index", "rebuild")
    assert code == 2 and path.name in out and "the index is as it was" in out
    assert (home / "index" / "manifest.json").read_bytes() == manifest


def test_a_meta_record_the_store_refuses_is_named_not_a_traceback(home, monkeypatch):
    from rplat.adapters.meta._base import SQLBackedStore

    def refuse(self, record, expect):
        raise ValueError("injected: the store refuses it")

    monkeypatch.setattr(SQLBackedStore, "put_if_unmoved", refuse)
    sid, _, _ = pre_marker_capture(home / "sessions", episodes=1)
    code, out = run("index", "rebuild")
    assert code == 0 and "Traceback" not in out, out
    assert f"session {sid} not stored in the meta store: ValueError: injected" in out
    assert [s.id for s in Index(home / "index").sessions()] == [sid]
