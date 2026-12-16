"""The raw folder's record of imports: which are in flight, which are committed, and sweeping the rest (ADR 0016).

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
- **Swept.** A sweep deletes only what it can prove was never published (round 3). An import is never published
  while its staging folder exists (the folder goes before anything can publish), and an index that was born before
  the journal went pending and lists none of its sessions never published it. Such an import is removed by the next
  import or rebuild: its raw files, its staging folder, its journal and its lock, each with a named report line.
  Anything else that is not committed (the index was lost or is newer than the journal, or there is no journal) may
  have been published to an index that is gone, so it is moved whole to ``<raw>/.quarantine/<id>/`` with a line
  telling the user to review it, never deleted. A raw file that a published index row references is never touched.
- **Only its own files** (CHI-1013). A file name in a journal says where the import wrote, not what is there now: a
  capture restored from a backup may sit at that name. Before a sweep deletes or quarantines a file it reads the
  file itself: its ``source_import`` event must name this import and its session id must be the one the journal names
  for it. Anything else (another session, another import, a file that cannot be read) is kept with a named line. The
  checked file is then moved by one rename and compared with what was checked (``take``), so a file that took the
  name between the check and the move is put back, never deleted.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import shutil
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

JOURNALS = ".imports"  # hidden: a rebuild and every raw scan only glob ``*.mcap`` at the top
QUARANTINE = ".quarantine"  # hidden: where a sweep moves an import it cannot prove was never published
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
    pending_ns: int | None = None  # when the journal first said pending (station clock); None: written before round 3

    def to_json(self) -> bytes:
        d: dict[str, Any] = {"import_id": self.import_id, "state": self.state, "files": self.files,
                             "sha256": self.sha256}
        if self.pending_ns is not None:
            d["pending_ns"] = self.pending_ns
        return json.dumps(d, sort_keys=True).encode()


@contextmanager
def ctrl_c_held() -> Iterator[None]:
    """A Ctrl-C (SIGINT) that comes during the block waits until the block is done, then is raised as usual. The
    import's cleanup runs inside one, so a second Ctrl-C while an interrupted import cleans up neither stops the
    cleanup part way nor escapes the command's own interrupt line as a bare traceback (CHI-994). Only the main thread
    runs Python's signal handlers, so elsewhere this does nothing. Nested blocks hand a held Ctrl-C outwards."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    held: list[int] = []
    previous = signal.getsignal(signal.SIGINT)
    swapped = False

    def hold(signum: int, frame: Any) -> None:
        held.append(signum)

    try:
        signal.signal(signal.SIGINT, hold)
        swapped = True
        yield
    finally:
        if swapped:
            signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)
        if held:
            signal.raise_signal(signal.SIGINT)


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
          and all(isinstance(k, str) and isinstance(v, str) for k, v in d["sha256"].items())
          and (d.get("pending_ns") is None or (type(d["pending_ns"]) is int and d["pending_ns"] > 0)))
    if not ok:
        raise JournalError(f"import {import_id}: journal {p.name} is not a journal")
    return Journal(import_id, d["state"], dict(d["files"]), dict(d["sha256"]), d.get("pending_ns"))


def now_ns() -> int:
    return time.time_ns()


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
            if p.name.startswith(STAGING) and _ID.match(p.name[len(STAGING):]) and _is_folder(p):
                out.add(p.name[len(STAGING):])
    q = raw / QUARANTINE
    if q.is_dir():  # what a sweep left aside is settled by the next, journal or not
        for p in q.iterdir():
            if _ID.match(p.name) and held_files(raw, p.name):
                out.add(p.name)
    return out


Identity = tuple[int, int, int, int]  # (device, inode, size, mtime ns) of one file
UNREADABLE = "it cannot be read"  # how a reason starts when the file may be the import's own: its journal stays
CHANGED = "it changed while it was read"  # the same: not decided, so its journal stays
REMOVING = ".removing"  # suffix of a file a sweep moved aside to delete (its own, checked again before the delete)
DISPLACED = ".not-this-import"  # suffix of a file that is not the import's and could not go back to its name


def file_identity(path: Path) -> Identity:
    """What tells one file from another that later takes its name: a rename keeps it, a new file never has it."""
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _written_by(path: Path, import_id: str, session_id: str | None) -> tuple[Identity | None, str]:
    """(the file's identity, "") when the file at ``path`` is a session import ``import_id`` wrote, read from the
    file itself: its ``source_import`` event names the import and, when ``session_id`` is given (the journal names
    one for this file), it holds that session. Else (None, why not). A file that cannot be read, or that changed while
    it was read, is not proven the import's: unknown means keep."""
    from rplat.data.index import IMPORT_EVENT
    from rplat.data.session import SessionReader

    try:
        before = file_identity(path)
        reader = SessionReader(path)
        ses = reader.meta.session_id
        events = reader.events()
        after = file_identity(path)
    except Exception as e:  # noqa: BLE001 - whatever is wrong with it, it is not proven to be the import's
        return None, f"{UNREADABLE} ({type(e).__name__}), so it is not proven to be this import's"
    if before != after:
        return None, CHANGED
    ev = next((e for e in events if e["type"] == IMPORT_EVENT), None)
    data = ev["data"] if ev is not None and isinstance(ev["data"], dict) else {}
    got = data.get("import_id") if isinstance(data.get("import_id"), str) else None
    if got != import_id:
        whose = f"its import event names import {got}" if got else "it has no import event"
        return None, f"it holds session {ses}, not written by this import ({whose})"
    if session_id is not None and ses != session_id:
        return None, f"it holds session {ses}, not {session_id}: not written by this import"
    return before, ""


def take(path: Path, ident: Identity, held: Path) -> tuple[bool, str, bool]:
    """Move the file at ``path`` to ``held`` when it is still the file ``ident`` names. One rename moves whatever is
    at the name now; then the moved file is compared with the one checked. A different file that took the name
    between the check and the rename is put back with a link that never replaces anything. If the name was taken yet
    again, that file is not this import's and cannot go back: it is kept under a visible name of its own next to
    ``held`` (``displace``), never under a name that says it is being removed. Returns (moved, why not, unresolved):
    moved is True when the checked file is at ``held``; unresolved is True when something was left for a person or a
    later sweep (the caller keeps the import's journal while it is)."""
    held.parent.mkdir(parents=True, exist_ok=True)
    if held.exists():
        return False, f"{held} is already taken", True
    try:
        os.rename(path, held)
    except FileNotFoundError:
        return False, "it went away before it could be moved", False
    if file_identity(held) == ident:
        return True, "", False
    back = put_back(held, path)
    if back is None:
        return False, "it changed after it was checked (another file took its name), so it was put back", False
    return False, f"it changed after it was checked (another file took its name) and {back}", True


def put_back(held: Path, path: Path) -> str | None:
    """Return the file at ``held`` to ``path`` with a link that never replaces anything; None when it went back.
    When ``path`` is taken, the file stays out under a visible name (``displace``, unless it has one) and the line
    says where."""
    try:
        os.link(held, path)
    except FileExistsError:
        where = held if held.name.endswith(DISPLACED) else displace(held, path.name)
        return (f"its name was taken again, so it is kept at {where}: it is not this import's; move it back yourself "
                "(a later sweep puts it back once its name is free)")
    os.unlink(held)
    fsync_dir(path.parent)
    return None


def displace(held: Path, name: str) -> Path:
    """Keep a file that is not the import's, and cannot go back to ``name``, at ``<name>.<hex>.not-this-import`` in
    the same folder: a name that says what it is, which no sweep deletes. Never replaces anything."""
    while True:
        dest = held.with_name(f"{name}.{secrets.token_hex(4)}{DISPLACED}")
        try:
            os.link(held, dest)
        except FileExistsError:
            continue
        os.unlink(held)
        fsync_dir(dest.parent)
        return dest


def remove_own(raw: Path, import_id: str, name: str, ident: Identity | None, session_id: str | None
               ) -> tuple[bool, str, bool]:
    """Delete ``raw/name`` only when it is the file this import wrote: the file ``ident`` names, or (no identity
    known) one whose own content says so (``written_by``). Returns (removed, why it was kept, unresolved). The file is
    moved aside under the quarantine folder first and checked there, so a stop part way leaves it in a folder the
    next sweep settles (``settle_held``), never deleted unchecked. It is held there under a name of its own that
    nobody else knows, and checked once more right before the delete. ``unresolved`` is True when the file may be
    the import's own and could not be decided (unreadable, changed while read), or something is left aside: the
    caller keeps the journal while it is."""
    p = raw / name
    if not p.exists():
        return False, "", False
    why = ""
    if ident is None:
        ident, why = _written_by(p, import_id, session_id)
        if ident is None:
            return False, why, why.startswith(UNREADABLE) or why.startswith(CHANGED)
    elif not _same(p, ident):
        return False, "it is not the file this import wrote (another file took its name)", False
    hold = raw / QUARANTINE / import_id
    held = hold / f"{name}.{secrets.token_hex(8)}{REMOVING}"
    moved, why, unresolved = take(p, ident, held)
    if not moved:
        return False, why, unresolved
    if not _same(held, ident):
        return False, f"it changed after it was checked, so it was left at {held} for the next sweep", True
    held.unlink()
    _rmdir_empty(hold, raw / QUARANTINE)
    return True, "", False


def _same(p: Path, ident: Identity) -> bool:
    try:
        return file_identity(p) == ident
    except FileNotFoundError:
        return False


def _rmdir_empty(*dirs: Path) -> None:
    for d in dirs:
        try:
            d.rmdir()
        except OSError:
            return  # not empty, or gone


_HELD = re.compile(r"^(?P<name>[^/]+)\.[0-9a-f]+(?P<kind>\.removing|\.not-this-import)$")


def held_files(raw: Path, import_id: str) -> list[Path]:
    """The files sweeps of ``import_id`` left aside under its quarantine folder: ones moved aside to be deleted when
    a stop cut the delete short (``*.removing``), and ones that are not the import's and could not go back to their
    name (``*.not-this-import``)."""
    hold = Path(raw) / QUARANTINE / import_id
    if not hold.is_dir():
        return []
    return sorted(p for p in hold.iterdir() if _HELD.match(p.name) and p.is_file())


def settle_held(raw: Path, import_id: str, sid_of: dict[str, str], *, may_delete: bool,
                protected: set[str] | frozenset[str] = frozenset()) -> tuple[list[str], bool]:
    """Decide every file a sweep of ``import_id`` left aside (``held_files``). One moved aside to be deleted that its
    own content proves this import's (``written_by``, with the session its journal names for that name) is deleted,
    when ``may_delete`` (the import is not committed) and no published row references its name (``protected``).
    Anything else goes back to its name with a link that never
    replaces anything; when the name is taken it stays aside under a visible name with a line, every sweep, until a
    person moves it. Returns (lines, unresolved): unresolved is True while anything stays aside."""
    lines: list[str] = []
    unresolved = False
    for p in held_files(raw, import_id):
        m = _HELD.match(p.name)
        assert m is not None
        name, kind = m["name"], m["kind"]
        if kind == REMOVING and may_delete and name not in protected:
            ident, _ = _written_by(p, import_id, sid_of.get(name))
            if ident is not None and _same(p, ident):
                p.unlink()
                lines.append(f"removed {name}: this import's own file, left aside by a sweep that stopped part way")
                continue
        back = put_back(p, raw / name)
        if back is None:
            lines.append(f"put {name} back: a sweep had left it aside, and it is not proven this import's")
        else:
            unresolved = True
            lines.append(f"kept {name} aside: {back}")
    _rmdir_empty(raw / QUARANTINE / import_id, raw / QUARANTINE)
    return lines, unresolved


def published_sessions(index: Any) -> dict[str, dict[str, Any]]:
    """Session id -> its published session row, read from the current generation of ``index``."""
    return {r["session_id"]: r for r in index.rows("session")}


@dataclass
class Swept:
    """What a sweep did, one named line per import."""

    lines: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)  # raw file names removed
    rolled_forward: list[str] = field(default_factory=list)  # import ids whose journal now says committed
    quarantined: list[str] = field(default_factory=list)  # import ids moved to the quarantine folder


def sweep(raw_dir: Path, index: Any, *, skip: frozenset[str] = frozenset(), extra_files: dict[str, list[str]] | None
          = None, lines: list[str] | None = None) -> Swept:
    """Remove every import in ``raw_dir`` that is not in flight and not committed, and roll forward the journal of
    every one that is committed. The caller holds the index lock, so no switch lands while this decides.

    ``skip`` is import ids not to touch (the caller's own). ``extra_files`` maps an import id to raw file names that
    belong to it but that its journal may not name (a rebuild finds them by reading the files), so a file whose
    journal is lost is decided too. Only what is proven never published is deleted; the rest of what is not committed
    is quarantined. A raw file a published row references is never touched.

    ``lines`` is the caller's report: each line goes in as soon as its step is done, so what was done is said even
    when a later step of the same sweep raises."""
    raw = Path(raw_dir)
    out = Swept(lines=lines if lines is not None else [])
    extra = extra_files or {}
    with ctrl_c_held():  # a Ctrl-C waits for the sweep (nothing is left half moved), then is raised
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
        settled, _ = settle_held(raw, iid, {}, may_delete=False)
        out.lines.append(f"kept import {iid}: {e}" + "".join(f"; {x}" for x in settled))
        return
    published = published_sessions(index)  # an index that cannot be read raises: nothing is decided
    files = dict(j.files) if j else {}
    mine = {sid: name for sid, name in files.items() if sid in published}
    referenced = {Path(r.get("raw_log_key") or "").name for r in published.values()}
    # what an earlier sweep left aside (a stop part way, or a file that could not go back) is decided first
    settled, unsettled = settle_held(raw, iid, {name: sid for sid, name in files.items()},
                                     may_delete=not mine and (j is None or j.state != COMMITTED), protected=referenced)
    if settled:
        out.lines.append(f"import {iid}: " + "; ".join(settled))
    if j is not None and j.state == COMMITTED:
        _drop_staging(raw, iid)
        return
    if mine:  # the switch landed and the journal lags: committed, so roll it forward
        sha = {sid: json.loads(published[sid]["record_json"]).get("raw_sha256") for sid in mine}
        write_journal(raw, Journal(iid, COMMITTED, files, {k: v for k, v in sha.items() if isinstance(v, str)},
                                   j.pending_ns if j else None))
        _drop_staging(raw, iid)
        out.rolled_forward.append(iid)
        out.lines.append(f"import {iid} was published: its journal now says committed")
        return
    names = sorted({*files.values(), *extra})
    names = [n for n in names if n not in referenced and "/" not in n and not n.startswith(".")]  # never touched
    if j is None and not _is_folder(raw / f"{STAGING}{iid}") and not any((raw / n).exists() for n in names):
        return  # only a lock is left: nothing to decide
    sid_of = {name: sid for sid, name in files.items()}
    if not _never_published(raw, index, iid, j):
        _quarantine(raw, iid, names, sid_of, out)
        return
    gone: list[str] = []
    kept: list[str] = []
    doubt = unsettled  # anything it touched that is not decided (unreadable, left aside): its journal stays to say so
    for name in names:
        removed, why, unresolved = remove_own(raw, iid, name, None, sid_of.get(name))
        if removed:
            gone.append(name)
        elif why:
            kept.append(f"kept {name}: {why}")
        doubt = doubt or unresolved
    doubt = doubt or bool(held_files(raw, iid))
    staged = _drop_staging(raw, iid)
    if not doubt:
        _drop_journal(raw, iid)
    out.removed += gone
    if gone or staged or kept or j is not None:
        out.lines.append(f"swept uncommitted import {iid}: {len(gone)} raw file(s) removed"
                         + (", staging folder removed" if staged else "") + ("" if j else ", no journal")
                         + "".join(f"; {k}" for k in kept) + ("; its journal is kept" if doubt and j else ""))


def _never_published(raw: Path, index: Any, iid: str, j: Journal | None) -> bool:
    """True only when the import provably never reached any index switch. Its staging folder still exists (it is
    removed before anything can publish), or the index was born before the journal went pending: every switch of
    this import would then be in the index's history, and the current generation lists none of its sessions (the
    caller checked). A lost index, an index newer than the journal, or no journal at all cannot vouch."""
    if _is_folder(raw / f"{STAGING}{iid}"):
        return True
    born = index.born_ns()
    return j is not None and j.pending_ns is not None and born is not None and born < j.pending_ns


def _quarantine(raw: Path, iid: str, names: list[str], sid_of: dict[str, str], out: Swept) -> None:
    """Move an import that is not committed but may have been published (to an index that is gone) out of the raw
    folder, whole: its raw files, staging folder and journal, under ``<raw>/.quarantine/<id>/``. Nothing is deleted.
    A file at one of its names that it did not write stays where it is (``_written_by``). The journal goes last, so a
    stop part way leaves the rest to the next sweep, which decides the same."""
    dest = raw / QUARANTINE / iid
    dest.mkdir(parents=True, exist_ok=True)
    moved = []
    kept = []
    for name in names:
        p = raw / name
        if not p.exists():
            continue
        ident, why = _written_by(p, iid, sid_of.get(name))
        if ident is not None:
            why = take(p, ident, dest / name)[1]  # a file that is not its own and cannot go back is kept visibly
        if why:
            kept.append(f"kept {name}: {why}")
        else:
            moved.append(name)
    stage = raw / f"{STAGING}{iid}"
    if _is_folder(stage):
        os.replace(stage, dest / "staging")
    jp = _journal_path(raw, iid)
    half = jp.with_name(jp.name + ".tmp")  # a journal write that never landed: it may be the committed mark, kept
    if half.exists():
        os.replace(half, dest / "journal.json.tmp")
    if jp.exists():
        os.replace(jp, dest / "journal.json")
    fsync_dir(dest)
    fsync_dir(raw)
    out.quarantined.append(iid)
    out.lines.append(f"quarantined import {iid}: {len(moved)} raw file(s) moved to {dest}; it is not committed but "
                     "may have been published to an index that is gone, so nothing was deleted: review them (run the "
                     "import again if you need it) and delete the folder yourself when you are done"
                     + "".join(f"; {k}" for k in kept))


def _drop_journal(raw: Path, iid: str) -> None:
    """The journal of an import that never committed, and a half written copy of it."""
    p = _journal_path(raw, iid)
    p.with_name(p.name + ".tmp").unlink(missing_ok=True)
    p.unlink(missing_ok=True)


def _is_folder(p: Path) -> bool:
    """A staging folder is a real directory. A file or a link that only has its name is not an import's: no sweep
    moves, deletes or decides by it."""
    return p.is_dir() and not p.is_symlink()


def _drop_staging(raw: Path, iid: str) -> bool:
    stage = raw / f"{STAGING}{iid}"
    if _is_folder(stage):
        shutil.rmtree(stage)
        return True
    return False
