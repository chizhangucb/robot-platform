"""Round 3 review of B12: each finding is a test here, each failing on the round 2 head (9fd0ef2).

1. A sweep deletes only what it can prove was never published (coordinator ruling 1):
   a. the index switch landed, marking the journal committed failed, then the index was lost: quarantined, never
      deleted;
   b. a published import lost one raw file: a rebuild names it and keeps the other files;
   c. a fresh index over a raw folder whose journal is still pending: quarantined, never deleted.
2. A process forked while the parent holds the index writer lock does not inherit the lock (ruling 2).

Found by the Grok self-check pass on 6a768fb:
3. A rebuild of another folder unlists a published import; the index must not vouch for it afterwards.
4. A quarantine already done is reported even when a later step of the same sweep fails.
5. A quarantine keeps a half written journal (``.json.tmp``) too: it may be the committed mark."""
import errno
import os
import select
import shutil
from pathlib import Path

import pytest
import rplat.data.source_ingest as ingest
from rplat.data.import_journal import COMMITTED, PENDING, QUARANTINE, Journal, read_journal, sweep
from rplat.data.index import Index
from rplat.data.session import sha256_file
from test_import_crash_points import HZ, PROV, ep, target


def mcaps(d: Path) -> list[str]:
    return sorted(p.name for p in d.glob("*.mcap"))


def every_byte_kept(raw: Path, digests: dict[str, str]) -> bool:
    """Each file is still in the raw folder or in a quarantine folder, with its bytes."""
    where = {p.name: p for p in raw.glob("*.mcap")}
    where.update({p.name: p for p in (raw / QUARANTINE).glob("*/*.mcap")})
    return all(n in where and sha256_file(where[n]) == h for n, h in digests.items())


def lagging(raw: Path, idx: Index, monkeypatch, *, fail=lambda j: j.state == COMMITTED):
    """An import whose index switch lands but whose journal is never marked committed."""
    written = ingest.write_sessions([ep(), ep(frozen=True)], target(raw), PROV, nominal_hz=HZ)
    real = ingest.write_journal

    def write(r, j):
        if fail(j):
            raise OSError("injected: the committed mark cannot be written")
        return real(r, j)

    monkeypatch.setattr(ingest, "write_journal", write)
    report: list[str] = []
    ingest.index_and_gate_all(written, idx, report=report)
    monkeypatch.setattr(ingest, "write_journal", real)
    assert len(idx.sessions()) == 2 and read_journal(raw, written[0].import_id).state == PENDING
    return written, report


def killed_before_switch(raw: Path):
    """An import moved into the raw folder whose process died before its index switch."""
    written = ingest.write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    ingest._OPEN.pop(written[0].import_id)[0].release()  # the OS drops the lock of a dead process
    return written


# ---------------------------------------------------------------- 1a


def test_a_committed_import_whose_journal_lags_is_quarantined_not_deleted_when_the_index_is_lost(tmp_path,
                                                                                                    monkeypatch):
    raw = tmp_path / "raw"
    written, report = lagging(raw, Index(tmp_path / "index"), monkeypatch)
    assert any("marking its journal committed failed" in x for x in report)
    digests = {w.path.name: sha256_file(w.path) for w in written}
    shutil.rmtree(tmp_path / "index")  # the index is lost
    fresh = Index(tmp_path / "index")
    assert fresh.rebuild(raw) == []  # cannot be proven committed: not indexed
    assert every_byte_kept(raw, digests), "a sweep deleted raw files of a committed import"
    iid = written[0].import_id
    assert (raw / QUARANTINE / iid / "journal.json").exists()
    assert len(fresh.swept) == 1 and fresh.swept[0].startswith(f"quarantined import {iid}: 2 raw file(s) moved to ")
    assert "review" in fresh.swept[0]
    assert fresh.rebuild(raw) == [] and fresh.swept == []  # nothing left to decide, nothing deleted on a rerun
    assert every_byte_kept(raw, digests)


def test_the_next_import_into_a_lost_index_quarantines_too(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    written, _ = lagging(raw, Index(tmp_path / "index"), monkeypatch)
    digests = {w.path.name: sha256_file(w.path) for w in written}
    shutil.rmtree(tmp_path / "index")
    fresh = Index(tmp_path / "index")
    fresh.rebuild(tmp_path / "elsewhere")  # something else writes the new index first: it still cannot vouch
    report: list[str] = []
    ingest.import_sessions([ep()], target(raw), PROV, fresh, nominal_hz=HZ, report=report)
    assert every_byte_kept(raw, digests)
    assert any(x.startswith(f"quarantined import {written[0].import_id}") for x in report)


# ---------------------------------------------------------------- 1b


def test_a_published_import_missing_one_file_keeps_its_other_files_and_names_the_missing_one(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written, _ = lagging(raw, idx, monkeypatch)
    written[0].path.unlink()  # one file of a published import is gone
    idx.rebuild(raw)
    assert written[1].path.exists(), "a rebuild deleted the remaining raw file of a published import"
    why = idx.incomplete_imports[written[1].session_id]
    assert written[0].path.name in why and "missing" in why
    j = read_journal(raw, written[0].import_id)
    assert j.state == COMMITTED and set(j.sha256) == {w.session_id for w in written}  # rolled forward, both hashes
    assert not idx.swept or all("removed" not in x for x in idx.swept)
    idx.rebuild(raw)  # and again: still kept, still named
    assert written[1].path.exists() and written[0].path.name in idx.incomplete_imports[written[1].session_id]


def test_a_rebuild_stopped_right_after_its_switch_never_leaves_a_published_import_sweepable(tmp_path, monkeypatch):
    """The journal of a published import is rolled forward before the rebuild's switch, not after it."""
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written, _ = lagging(raw, idx, monkeypatch)
    written[0].path.unlink()

    class Stop(BaseException):
        pass

    def stop(*a, **k):
        raise Stop

    monkeypatch.setattr(Index, "_collect", stop)  # dies right after the manifest switch
    try:
        idx.rebuild(raw)
    except Stop:
        pass
    monkeypatch.undo()
    assert read_journal(raw, written[0].import_id).state == COMMITTED
    idx.rebuild(raw)
    assert written[1].path.exists()


# ---------------------------------------------------------------- 1c


def test_a_fresh_index_over_a_pending_journal_quarantines_and_deletes_nothing(tmp_path):
    raw = tmp_path / "raw"
    written = killed_before_switch(raw)
    digests = {w.path.name: sha256_file(w.path) for w in written}
    fresh = Index(tmp_path / "index")  # no history: it cannot say what an earlier index held
    assert fresh.rebuild(raw) == []
    assert mcaps(raw) == [] and every_byte_kept(raw, digests)
    assert fresh.swept[0].startswith(f"quarantined import {written[0].import_id}: 2 raw file(s) moved to ")
    assert not (raw / ".imports").exists() or not list((raw / ".imports").iterdir())


def test_an_index_that_vouches_still_sweeps_an_import_killed_before_its_switch(tmp_path):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)  # the index exists before the import starts
    written = killed_before_switch(raw)
    assert idx.rebuild(raw) == [] and mcaps(raw) == [] and not (raw / QUARANTINE).exists()
    assert idx.swept == [f"swept uncommitted import {written[0].import_id}: 2 raw file(s) removed"]


def test_the_command_prints_the_quarantine_line(tmp_path, monkeypatch):
    from import_helpers import write_dataset
    from rplat.adapters.data_source.lerobot_import import LeRobotImport
    from rplat.cli import build_app
    from typer.testing import CliRunner

    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    root = write_dataset(tmp_path / "ds", episodes=2, frames=40)
    src = LeRobotImport(root)
    raw = home / "sessions"
    dead = ingest.write_sessions(src.episodes(9), target(raw), src.provenance(), nominal_hz=src.fps)
    ingest._OPEN.pop(dead[0].import_id)[0].release()  # killed before its switch, and this home has no index yet
    digests = {w.path.name: sha256_file(w.path) for w in dead}
    import rplat.data.gate as gate

    real = gate.gate_session

    def broken(*a, **k):
        raise OSError("injected: the gate cannot run")

    monkeypatch.setattr(gate, "gate_session", broken)  # this import fails after its sweep: the line is still said
    r = CliRunner().invoke(build_app(), ["import", "lerobot", str(root)])
    assert r.exit_code != 0 and "nothing was imported" in r.output
    assert f"quarantined import {dead[0].import_id}: 2 raw file(s) moved to " in r.output and "review" in r.output
    assert every_byte_kept(raw, digests)
    monkeypatch.setattr(gate, "gate_session", real)
    r = CliRunner().invoke(build_app(), ["import", "lerobot", str(root)])
    assert r.exit_code == 0 and "imported 2 episodes" in r.output and "quarantined" not in r.output


# ---------------------------------------------------------------- 2


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_does_not_inherit_the_writer_lock(tmp_path):
    idx = Index(tmp_path / "index")
    rd, wr = os.pipe()
    with idx._locked():
        pid = os.fork()
        if pid == 0:
            try:
                os.close(rd)
                with idx._locked():
                    os.write(wr, b"entered")
            finally:
                os._exit(0)
        os.close(wr)
        entered, _, _ = select.select([rd], [], [], 1)
    got = os.read(rd, 100)  # the parent let go: now the child gets in
    os.waitpid(pid, 0)
    os.close(rd)
    assert not entered, "the child entered the writer critical section while the parent held it"
    assert got == b"entered"


# ---------------------------------------------------------------- 3 to 5 (Grok)


def test_a_rebuild_of_another_folder_never_lets_the_index_vouch_for_what_it_unlisted(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    idx.rebuild(raw)  # born before the import
    written, _ = lagging(raw, idx, monkeypatch)
    digests = {w.path.name: sha256_file(w.path) for w in written}
    born = idx.born_ns()
    idx.rebuild(tmp_path / "other")  # a generation that unlists the import; that folder has no journal of it
    assert idx.sessions() == [] and idx.born_ns() > born  # the index cannot vouch for anything before this
    idx.rebuild(raw)
    assert every_byte_kept(raw, digests), "a sweep deleted a published import another rebuild had unlisted"
    assert any(x.startswith(f"quarantined import {written[0].import_id}") for x in idx.swept)


def test_a_quarantine_done_is_reported_when_a_later_move_in_the_same_sweep_fails(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    first, second = killed_before_switch(raw), killed_before_switch(raw)
    earlier, later = sorted([first[0].import_id, second[0].import_id])
    stuck = {w.path.name for w in (first if first[0].import_id == later else second)}
    real = os.replace

    def replace(src, dst, *a, **k):
        if Path(src).name in stuck:
            raise PermissionError(errno.EPERM, "injected: cannot move", str(src))
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", replace)
    report: list[str] = []
    idx = Index(tmp_path / "index")
    try:
        ingest.import_sessions([ep()], target(raw), PROV, idx, nominal_hz=HZ, report=report)
    except PermissionError:
        pass
    assert (raw / QUARANTINE / earlier).is_dir()
    assert any(x.startswith(f"quarantined import {earlier}") for x in report), report


def test_a_rebuild_that_fails_part_way_keeps_the_lines_of_what_its_sweep_did(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    first, second = killed_before_switch(raw), killed_before_switch(raw)
    earlier, later = sorted([first[0].import_id, second[0].import_id])
    stuck = {w.path.name for w in (first if first[0].import_id == later else second)}
    real = os.replace

    def replace(src, dst, *a, **k):
        if Path(src).name in stuck:
            raise PermissionError(errno.EPERM, "injected: cannot move", str(src))
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", replace)
    idx = Index(tmp_path / "index")
    try:
        idx.rebuild(raw)
    except PermissionError:
        pass
    assert any(x.startswith(f"quarantined import {earlier}") for x in idx.swept), idx.swept


def test_a_quarantine_keeps_a_half_written_journal(tmp_path):
    raw = tmp_path / "raw"
    written = killed_before_switch(raw)
    iid = written[0].import_id
    j = read_journal(raw, iid)
    mark = Journal(iid, COMMITTED, j.files, {w.session_id: sha256_file(w.path) for w in written}).to_json()
    (raw / ".imports" / f"{iid}.json.tmp").write_bytes(mark)  # the committed mark, written but never renamed
    sweep(raw, Index(tmp_path / "index"))
    assert (raw / QUARANTINE / iid / "journal.json.tmp").read_bytes() == mark
