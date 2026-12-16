"""PR 87 round 1, R1: `rplat index rebuild` matches a listed session by identity, never by its file name alone.

For every file the index lists, the rebuild checks the session id inside it and its sha256 against the index row
before it reads, recovers, sweeps or switches anything. A file that holds another session, bytes that changed, an
unsealed listed file never recovered, or a file that cannot be read refuses (exit 2), changes nothing and names the
session. A listed file is recovered or indexed again only with --recover-unsealed, and a listed session is dropped only
with --unlist-missing. Each test here fails on 097b6bc."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import rplat.data.index as index_mod
from data_helpers import new_writer, record_episode
from rplat.data.index import Index
from rplat.data.session import SessionReader
from rplat.schema import Session
from test_i1_index_rebuild import home, pre_marker_capture, run  # noqa: F401 - home is a fixture


def meta():
    from rplat.config import Config
    from rplat.platform import Platform

    return Platform(Config.load()).meta


def state(home: Path) -> tuple[bytes, list[str]]:  # noqa: F811
    """The index manifest and every file under the raw folder: what a refusal must leave exactly as it was."""
    raw = home / "sessions"
    return (home / "index" / "manifest.json").read_bytes(), sorted(str(p.relative_to(raw)) for p in raw.rglob("*"))


def test_a_capture_put_at_a_listed_name_is_refused_and_changes_nothing(home):  # noqa: F811
    """Codex probe, line 15: capture A is indexed and moved aside, capture B is put at A's file name."""
    raw = home / "sessions"
    old_sid, old_eps, old_path = pre_marker_capture(raw, episodes=1)
    assert run("index", "rebuild")[0] == 0
    old_path.rename(home / "saved-old.mcap")
    new_sid, _, new_path = pre_marker_capture(raw, episodes=1)
    new_path.rename(old_path)
    before = state(home)
    code, out = run("index", "rebuild")
    assert code == 2, out
    assert old_sid in out and f"now holds session {new_sid}" in out and "The index was not rebuilt" in out, out
    assert state(home) == before
    assert [s.id for s in Index(home / "index").sessions()] == [old_sid]
    assert meta().try_get(Session, new_sid) is None
    code, out = run("index", "rebuild", "--unlist-missing")  # asked: A is unlisted, B is read like any new file
    assert code == 0 and f"unlisted {old_sid}" in out and "now holds session" in out, out
    assert [s.id for s in Index(home / "index").sessions()] == [new_sid]


def test_a_live_capture_at_a_listed_name_is_never_recovered(home):  # noqa: F811
    """Codex probe, line 32: a collect is writing at a name the index lists. Nothing is recovered, nothing is stored
    in the meta store, and once the run seals and indexes its file, the meta records are the sealed ones."""
    raw = home / "sessions"
    old_sid, _, path = pre_marker_capture(raw, episodes=1)
    assert run("index", "rebuild")[0] == 0
    path.rename(home / "saved-old.mcap")
    writer, clock = new_writer(path, cams=())
    record_episode(writer, clock, cams=())
    writer.poll()
    live = SessionReader(path).meta.session_id
    assert not SessionReader(path).sealed
    before = state(home)
    code, out = run("index", "rebuild")
    assert code == 2 and old_sid in out, out
    assert state(home) == before and not list(raw.glob("*.recovered.mcap"))
    code, out = run("index", "rebuild", "--unlist-missing")
    assert code == 0 and f"unlisted {old_sid}" in out and f"not indexed {path.name}: unsealed" in out, out
    assert not list(raw.glob("*.recovered.mcap")) and Index(home / "index").sessions() == []
    assert meta().try_get(Session, live) is None
    record_episode(writer, clock, cams=())
    writer.close()
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.station.loop import index_session

    platform = Platform(Config.load())
    built = index_session(platform, path)
    saved = platform.meta.get(Session, built.session.id)
    assert saved.sealed and saved.raw_sha256 == built.session.raw_sha256


@pytest.mark.parametrize("frac", [0.05, 0.33, 0.66, 0.95])
def test_a_listed_file_cut_short_is_refused_not_recovered(home, frac):  # noqa: F811
    """Live probe p5b: a sealed listed file cut short is refused, never recovered by a plain rebuild."""
    raw = home / "sessions"
    sid, eps, path = pre_marker_capture(raw, episodes=2)
    assert run("index", "rebuild")[0] == 0
    Index(home / "index").set_outcome(eps[0], "success")
    data = path.read_bytes()
    os.chmod(path, 0o644)
    path.write_bytes(data[: int(len(data) * frac)])
    before = state(home)
    code, out = run("index", "rebuild")
    assert code == 2 and path.name in out and sid in out and "the index is as it was" in out, out
    assert state(home) == before and not list(raw.glob("*.recovered.mcap"))
    idx = Index(home / "index")
    assert {e.id for e in idx.episodes()} == set(eps) and idx.episode(eps[0]).outcome == "success"
    path.write_bytes(data)  # put back: the rebuild is clean again
    code, out = run("index", "rebuild")
    assert code == 0 and "nothing changed" in out, out


def test_recover_unsealed_reads_a_changed_listed_file_again_with_a_line(home):  # noqa: F811
    raw = home / "sessions"
    sid, _, path = pre_marker_capture(raw, episodes=2)
    assert run("index", "rebuild")[0] == 0
    data = path.read_bytes()
    os.chmod(path, 0o644)
    path.write_bytes(data[: int(len(data) * 0.66)])
    code, out = run("index", "rebuild", "--recover-unsealed")
    assert code == 0 and f"read again {path.name}: session {sid}: its bytes changed" in out, out
    assert [s.id for s in Index(home / "index").sessions()] == [sid]
    code, out = run("index", "rebuild")  # listed now as recovered: read as ever
    assert code == 0 and "nothing changed" in out, out


def test_a_listed_session_left_out_for_any_reason_is_refused(home, monkeypatch):  # noqa: F811
    """The general rule, whatever the path: a rebuild that would leave out a listed session refuses before the sweep
    and the switch unless --unlist-missing."""
    raw = home / "sessions"
    sid, _, _ = pre_marker_capture(raw, episodes=1)
    assert run("index", "rebuild")[0] == 0
    real = index_mod._committed_imports

    def drop_all(builts, raw_dir, published):
        keep, why, left = real(builts, raw_dir, published)
        return [], {**why, **{b.session.id: "injected: left out" for b in keep}}, left

    monkeypatch.setattr(index_mod, "_committed_imports", drop_all)
    before = state(home)
    code, out = run("index", "rebuild")
    assert code == 2 and sid in out and "injected: left out" in out, out
    assert state(home) == before
    assert [s.id for s in Index(home / "index").sessions()] == [sid]

