"""The raw folder's record of imports: which are in flight, which are committed, and sweeping the rest (ADR 0015).

An import writes its sessions into the raw folder before the index lists them, so the raw folder can hold files of
an import that never committed (an exception, Ctrl-C, a kill, a power cut). This module keeps that safe at every
instruction, without timing and without signal handling:

- **In flight.** An import holds an exclusive ``flock`` on ``<raw>/.imports/<id>.lock`` from before its first file
  until it is done. The OS drops the lock when the process dies, however it dies. Whoever can take the lock knows
  the import is not running any more.
- **The journal.** ``<raw>/.imports/<id>.json`` names the import's sessions and files. It is written ``pending``
  before the first file is moved into the raw folder, and ``committed`` (with each file's sha256) after the index
  switch that published them. Every write of it is one atomic rename.
- **Committed** means published: the index switch that lists the import's sessions, with their invalid labels, is
  the one commit point (``Index`` writes all tables of a generation and switches with one rename). The committed
  journal only lags it; it lets a rebuild of a lost index tell committed imports from leftovers. An import whose
  sessions are published but whose journal still says pending is committed, and its journal is rolled forward.
- **Swept.** An import that is not in flight and not committed is removed by the next import or rebuild: its raw
  files, its staging folder, its journal and its lock, each with a named report line. A raw file that a published
  index row references is never removed.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

JOURNALS = ".imports"  # hidden: a rebuild and every raw scan only glob ``*.mcap`` at the top
STAGING = ".staging-"  # prefix of the hidden folder an import is written into
PENDING, COMMITTED = "pending", "committed"
_ID = re.compile(r"^[0-9a-f]{32}$")


class JournalError(RuntimeError):
    """A journal that cannot be read. Nothing it names is swept: unknown means keep."""


@dataclass
class Journal:
    import_id: str
    state: str
    files: dict[str, str]  # session id -> file name in the raw folder
    sha256: dict[str, str] = field(default_factory=dict)  # session id -> sha256 of the file, once committed

    def to_json(self) -> bytes:
        return json.dumps({"import_id": self.import_id, "state": self.state, "files": self.files,
                           "sha256": self.sha256}, sort_keys=True).encode()


def journal_dir(raw_dir: Path) -> Path:
    return Path(raw_dir) / JOURNALS


def _journal_path(raw_dir: Path, import_id: str) -> Path:
    return journal_dir(raw_dir) / f"{import_id}.json"


def _lock_path(raw_dir: Path, import_id: str) -> Path:
    return journal_dir(raw_dir) / f"{import_id}.lock"


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` with one rename: a reader sees the old bytes or the new, never part."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def read_journal(raw_dir: Path, import_id: str) -> Journal | None:
    """The journal of ``import_id``, None when there is none. ``JournalError`` when it cannot be read."""
    p = _journal_path(raw_dir, import_id)
    try:
        d = json.loads(p.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise JournalError(f"import {import_id}: journal {p.name} cannot be read ({type(e).__name__})") from None
    ok = (isinstance(d, dict) and d.get("import_id") == import_id and d.get("state") in (PENDING, COMMITTED)
          and isinstance(d.get("files"), dict) and isinstance(d.get("sha256"), dict)
          and all(isinstance(k, str) and isinstance(v, str) for k, v in d["files"].items())
          and all(isinstance(k, str) and isinstance(v, str) for k, v in d["sha256"].items()))
    if not ok:
        raise JournalError(f"import {import_id}: journal {p.name} is not a journal")
    return Journal(import_id, d["state"], dict(d["files"]), dict(d["sha256"]))


def write_journal(raw_dir: Path, journal: Journal) -> None:
    journal_dir(raw_dir).mkdir(parents=True, exist_ok=True)
    atomic_write(_journal_path(raw_dir, journal.import_id), journal.to_json())


class ImportLock:
    """The exclusive lock that says an import is running. Held from before its first file until it is done."""

    def __init__(self, raw_dir: Path, import_id: str, fd: int):
        self.raw_dir, self.import_id, self._fd = Path(raw_dir), import_id, fd

    @classmethod
    def acquire(cls, raw_dir: Path, import_id: str) -> "ImportLock":
        journal_dir(raw_dir).mkdir(parents=True, exist_ok=True)
        path = _lock_path(raw_dir, import_id)
        while True:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                mine = os.fstat(fd)
                try:
                    now = os.stat(path)
                except FileNotFoundError:
                    now = None
            except BaseException:
                os.close(fd)
                raise
            if now is not None and (now.st_ino, now.st_dev) == (mine.st_ino, mine.st_dev):
                return cls(raw_dir, import_id, fd)
            os.close(fd)  # a sweeper removed the file between our open and our lock: lock the one at the path

    @classmethod
    def try_take(cls, raw_dir: Path, import_id: str) -> "ImportLock | None":
        """The lock of an import that is not running any more, or None while its owner holds it."""
        try:
            return cls.acquire(raw_dir, import_id)
        except BlockingIOError:
            return None

    @property
    def held(self) -> bool:
        return self._fd >= 0

    def release(self, *, remove: bool = False) -> None:
        """Let go. With ``remove``, the lock file goes too (while still held, so nobody takes a file that is gone)."""
        if self._fd < 0:
            return
        try:
            if remove:
                _lock_path(self.raw_dir, self.import_id).unlink(missing_ok=True)
        finally:
            fd, self._fd = self._fd, -1
            os.close(fd)  # closing drops the flock


def import_ids_in(raw_dir: Path) -> set[str]:
    """Every import id the raw folder holds a journal, a lock or a staging folder for."""
    raw = Path(raw_dir)
    out: set[str] = set()
    jd = journal_dir(raw)
    if jd.is_dir():
        for p in jd.iterdir():
            stem = p.name.split(".", 1)[0]
            if _ID.match(stem):
                out.add(stem)
    if raw.is_dir():
        for p in raw.iterdir():
            if p.name.startswith(STAGING) and _ID.match(p.name[len(STAGING):]):
                out.add(p.name[len(STAGING):])
    return out


def published_sessions(index: Any) -> dict[str, dict[str, Any]]:
    """Session id -> its published session row, read from the current generation of ``index``."""
    return {r["session_id"]: r for r in index.rows("session")}


@dataclass
class Swept:
    """What a sweep did, one named line per import."""

    lines: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)  # raw file names removed
    rolled_forward: list[str] = field(default_factory=list)  # import ids whose journal now says committed


def sweep(raw_dir: Path, index: Any, *, skip: frozenset[str] = frozenset(), extra_files: dict[str, list[str]] | None
          = None) -> Swept:
    """Remove every import in ``raw_dir`` that is not in flight and not committed, and roll forward the journal of
    every one that is committed. The caller holds the index lock, so no switch lands while this decides.

    ``skip`` is import ids not to touch (the caller's own). ``extra_files`` maps an import id to raw file names that
    belong to it but that its journal may not name (a rebuild finds them by reading the files), so a file whose
    journal is lost is swept too. A raw file a published row references is never removed."""
    raw = Path(raw_dir)
    out = Swept()
    extra = extra_files or {}
    for iid in sorted((import_ids_in(raw) | set(extra)) - set(skip)):
        lock = ImportLock.try_take(raw, iid)
        if lock is None:
            continue  # in flight: its owner holds the lock
        try:
            _sweep_one(raw, index, iid, extra.get(iid, []), out)
        finally:
            lock.release(remove=True)
    try:
        journal_dir(raw).rmdir()  # only when nothing is left in it
    except OSError:
        pass
    return out


def _sweep_one(raw: Path, index: Any, iid: str, extra: list[str], out: Swept) -> None:
    try:
        j = read_journal(raw, iid)
    except JournalError as e:
        out.lines.append(f"kept import {iid}: {e}")
        return
    published = published_sessions(index)
    files = dict(j.files) if j else {}
    mine = {sid: name for sid, name in files.items() if sid in published}
    if j is not None and j.state == COMMITTED:
        _drop_staging(raw, iid)
        return
    if mine:  # the switch landed and the journal lags: committed, so roll it forward
        sha = {sid: json.loads(published[sid]["record_json"]).get("raw_sha256") for sid in mine}
        write_journal(raw, Journal(iid, COMMITTED, files, {k: v for k, v in sha.items() if isinstance(v, str)}))
        _drop_staging(raw, iid)
        out.rolled_forward.append(iid)
        out.lines.append(f"import {iid} was published: its journal now says committed")
        return
    names = sorted({*files.values(), *extra})
    referenced = {Path(r.get("raw_log_key") or "").name for r in published.values()}
    gone = []
    for name in names:
        if name in referenced or "/" in name or name.startswith("."):
            continue  # a published row references it: never removed
        p = raw / name
        if p.exists():
            p.unlink()
            gone.append(name)
    staged = _drop_staging(raw, iid)
    _drop_journal(raw, iid)
    out.removed += gone
    if gone or staged or j is not None:
        out.lines.append(f"swept uncommitted import {iid}: {len(gone)} raw file(s) removed"
                         + (", staging folder removed" if staged else "") + ("" if j else ", no journal"))


def _drop_journal(raw: Path, iid: str) -> None:
    """The journal of an import that never committed, and a half written copy of it."""
    p = _journal_path(raw, iid)
    p.with_name(p.name + ".tmp").unlink(missing_ok=True)
    p.unlink(missing_ok=True)


def _drop_staging(raw: Path, iid: str) -> bool:
    stage = raw / f"{STAGING}{iid}"
    if stage.exists():
        shutil.rmtree(stage)
        return True
    return False
