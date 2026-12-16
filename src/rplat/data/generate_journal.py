"""The index's record of ``rplat twin generate`` runs that have not finished, and finishing them.

A generate run writes a draft session in its staging folder, moves it into the publish folder, records its
derivation, and publishes the rows with one index switch (``Index.publish``). The switch is the commit point: rows
appear only there, so no reader ever sees a generated row of a run that did not commit. Everything before it must be
undone if the run stops, however it stops (an exception, Ctrl-C, SIGTERM from any thread, kill -9, a power cut):

- **In flight.** The run holds an exclusive ``flock`` on ``<index>/twin-generate-runs/<run>.lock`` from before its
  journal is written until it is done. The OS drops it when the process dies. Whoever can take it knows the run is
  not running any more.
- **The journal.** ``<index>/twin-generate-runs/<run>.json`` names the session, the draft, the final path and the
  derivation id. It is written ``staged`` before the draft exists, and ``publishing`` (with the time) before the
  draft is moved into the publish folder. Every write is one atomic rename. It is removed once the run is done.
- **Finishing.** ``finish_all`` runs on the next open (``Index()``, ``Datasets.from_platform``), every rebuild and
  every generate. A run whose session the index lists committed: its journal is closed. A run that is ``staged``, or
  ``publishing`` under an index that was born before it and does not list it, never published: its draft, its final
  file and its derivation are removed, the journal last. Anything else may have been published to an index that is
  gone, so its files are moved to ``<staging>/quarantine/<run>/`` with a named line, never deleted. Each step can be
  stopped and run again: the journal goes last.

Recovery touches only what the run made, whatever its journal says (a journal is a file anyone can write). A file
is removed or moved only when it is the run's own (``_ours``): its marker (``MARKER``, a metadata record read from
the file, never its name) names this run and its session, the file holds that session, and the index lists neither
the session nor the file (by key or by bytes). A derivation is removed only when it is a ``twin_generate``
derivation of the run's session. Anything else the journal names is left in place and named in the finish lines.
Recovery never overwrites either: a move into quarantine takes a fresh name when its name is taken (a hard link,
which fails rather than replace, then the old name is unlinked), and the quarantine folder is a fresh one when its
name holds anything but a folder. The other writes and removals here touch only the run's own journal and lock under
``<index>/twin-generate-runs/``.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

MARKER = "rplat.twin_generate"  # metadata record in every file a generate run writes: run_id and session_id
RUNS = "twin-generate-runs"  # under the index root
STAGED, PUBLISHING = "staged", "publishing"
QUARANTINE = "quarantine"  # under the run's staging folder
_ID = re.compile(r"^[0-9a-f]{32}$")


class RunJournalError(RuntimeError):
    """A run journal that cannot be read. Nothing it names is touched: unknown means keep."""


@dataclass(frozen=True)
class Run:
    run_id: str
    state: str
    session_id: str
    draft: str  # absolute path in the staging folder
    final: str  # absolute path in the publish folder
    derivation_id: str
    publishing_ns: int | None = None  # when the journal first said publishing
    files_gone: bool = False  # a pass with no meta store removed the files; the derivation is left

    def to_json(self) -> bytes:
        return json.dumps(self.__dict__, sort_keys=True).encode()


def runs_dir(index_root: Path) -> Path:
    return Path(index_root) / RUNS


def _journal(index_root: Path, run_id: str) -> Path:
    return runs_dir(index_root) / f"{run_id}.json"


def _lock(index_root: Path, run_id: str) -> Path:
    return runs_dir(index_root) / f"{run_id}.lock"


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_run(index_root: Path, run: Run) -> None:
    if not _ID.match(run.run_id):
        raise ValueError(f"run id {run.run_id!r} is not 32 hex digits")
    d = runs_dir(index_root)
    d.mkdir(parents=True, exist_ok=True)
    path = _journal(index_root, run.run_id)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(run.to_json())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(d)


def read_run(index_root: Path, run_id: str) -> Run | None:
    """The journal of ``run_id``; None when there is none. ``RunJournalError`` when it cannot be read."""
    p = _journal(index_root, run_id)
    try:
        d = json.loads(p.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise RunJournalError(f"generate run {run_id}: journal {p} cannot be read ({type(e).__name__})") from None
    keys = {"run_id", "state", "session_id", "draft", "final", "derivation_id", "publishing_ns", "files_gone"}
    ok = (isinstance(d, dict) and set(d) == keys and d["run_id"] == run_id and d["state"] in (STAGED, PUBLISHING)
          and all(isinstance(d[k], str) and d[k] for k in ("session_id", "draft", "final", "derivation_id"))
          and Path(d["draft"]).is_absolute() and Path(d["final"]).is_absolute()
          and (d["publishing_ns"] is None or (type(d["publishing_ns"]) is int and d["publishing_ns"] > 0))
          and (d["state"] == STAGED) == (d["publishing_ns"] is None) and type(d["files_gone"]) is bool)
    if not ok:
        raise RunJournalError(f"generate run {run_id}: journal {p} is not a run journal")
    return Run(**d)


def _drop_journal(index_root: Path, run_id: str) -> None:
    p = _journal(index_root, run_id)
    p.with_name(p.name + ".tmp").unlink(missing_ok=True)
    p.unlink(missing_ok=True)
    _fsync_dir(p.parent)


class RunLock:
    """The exclusive lock that says a run is in flight. Taken before its journal is written."""

    def __init__(self, index_root: Path, run_id: str, fd: int):
        self.index_root, self.run_id, self._fd = Path(index_root), run_id, fd

    @classmethod
    def acquire(cls, index_root: Path, run_id: str, *, wait: bool = False) -> "RunLock":
        runs_dir(index_root).mkdir(parents=True, exist_ok=True)
        path = _lock(index_root, run_id)
        while True:
            # the object owns the descriptor before it is locked, so a stop at any later line lets go of the lock
            # when the object goes (``__del__``), never leaving it held by nobody
            held = cls(index_root, run_id, os.open(path, os.O_RDWR | os.O_CREAT, 0o644))
            try:
                fcntl.flock(held._fd, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
                mine = os.fstat(held._fd)
                try:
                    now = os.stat(path)
                except FileNotFoundError:
                    now = None
            except BaseException:
                held.release()
                raise
            if now is not None and (now.st_ino, now.st_dev) == (mine.st_ino, mine.st_dev):
                return held
            held.release()  # a finisher removed the file between our open and our lock: lock the one at the path

    @classmethod
    def try_take(cls, index_root: Path, run_id: str) -> "RunLock | None":
        try:
            return cls.acquire(index_root, run_id)
        except BlockingIOError:
            return None

    def __del__(self) -> None:  # a lock an interrupted owner never let go of goes with the object
        try:
            self.release()
        except Exception:  # noqa: BLE001 - nothing to report from a finalizer
            pass

    def release(self, *, remove: bool = False) -> None:
        if self._fd < 0:
            return
        try:
            if remove:
                _lock(self.index_root, self.run_id).unlink(missing_ok=True)
        finally:
            fd, self._fd = self._fd, -1
            os.close(fd)


def begin(index_root: Path, run: Run) -> RunLock:
    """Take the run's lock, then write its journal ``staged``. Nothing of the run exists before this returns."""
    if run.state != STAGED or run.publishing_ns is not None:
        raise ValueError("a run starts staged")
    lock = RunLock.acquire(index_root, run.run_id)
    try:
        write_run(index_root, run)
    except BaseException:
        lock.release(remove=True)
        raise
    return lock


def mark_publishing(index_root: Path, run: Run) -> Run:
    """The journal says ``publishing`` (and when) before the draft moves into the publish folder."""
    out = replace(run, state=PUBLISHING, publishing_ns=time.time_ns())
    write_run(index_root, out)
    return out


def run_ids(index_root: Path) -> set[str]:
    d = runs_dir(index_root)
    if not d.is_dir():
        return set()
    return {p.name.split(".", 1)[0] for p in d.iterdir() if _ID.match(p.name.split(".", 1)[0])}


def has_journal(index_root: Path, run_id: str) -> bool:
    p = _journal(index_root, run_id)
    return p.exists() or p.with_name(p.name + ".tmp").exists()


def in_flight(index_root: Path, run_id: str) -> bool:
    """True while the run's owner holds its lock."""
    lock = RunLock.try_take(index_root, run_id)
    if lock is None:
        return True
    lock.release()
    return False


def marker_of(path: Path) -> dict[str, str] | None:
    """The generate marker the file itself records, None when it has none or cannot be read as a session."""
    from rplat.data.session import SessionReader

    try:
        return SessionReader(path).metadata_record(MARKER)
    except Exception:  # noqa: BLE001 - a file that cannot be read carries no marker we can trust
        return None


def _listed(index: Any, session_id: str) -> bool:
    return any(r["session_id"] == session_id for r in index.rows("session"))


def _never_published(index: Any, run: Run) -> bool:
    """True only when the run provably never reached an index switch: it is ``staged`` (the draft moves, and then
    the switch happens, only after ``publishing`` is written), or the index was born before the run said
    ``publishing`` and lists none of it (the caller checked), so every switch of the run is in its history."""
    if run.state == STAGED:
        return True
    born = index.born_ns()
    return born is not None and run.publishing_ns is not None and born < run.publishing_ns


def _indexed_as(index: Any, path: Path, session_id: str | None) -> str | None:
    """How the index lists the file at ``path``, or None: a row for the session the file holds, a row whose raw key
    is this file, or a row whose recorded sha256 is this file's bytes (a copy of a listed capture)."""
    from rplat.data.session import sha256_file

    rows = index.rows("session")
    home = Path(index.root).parent
    here = path.resolve()
    sha: str | None = None
    for r in rows:
        if session_id is not None and r["session_id"] == session_id:
            return f"the index lists its session {session_id}"
        key = r.get("raw_log_key") or ""
        if key and (Path(key) if Path(key).is_absolute() else home / key).resolve() == here:
            return f"the index lists it as the raw file of session {r['session_id']}"
        if r.get("raw_sha256"):
            sha = sha or sha256_file(path)
            if sha == r["raw_sha256"]:
                return f"its bytes are the raw file of session {r['session_id']} the index lists"
    return None


def _ours(index: Any, run: Run, path: Path) -> str | None:
    """None when ``path`` is a file this run wrote and nothing else uses, so recovery may remove or move it; else
    why it is kept. The file must carry this run's marker naming the run's session, hold that session, and not be
    listed by the index."""
    from rplat.data.session import SessionReader

    if path.is_symlink() or not path.is_file():
        return "it is not a plain file"
    mark = marker_of(path)
    if mark is None or mark.get("run_id") != run.run_id or mark.get("session_id") != run.session_id:
        return f"it carries no generate marker of run {run.run_id} and session {run.session_id}"
    try:
        held = SessionReader(path).meta.session_id
    except Exception:  # noqa: BLE001 - a file whose session cannot be read is not known to be the run's
        return "its session cannot be read"
    if held != run.session_id:
        return f"it holds session {held}, not the run's {run.session_id}"
    return _indexed_as(index, path, held)


def _keep_line(run: Run, path: Path, why: str) -> str:
    return f"generate run {run.run_id}: kept {path} in place, it is not the run's own ({why})"


def _remove_files(index: Any, run: Run, lines: list[str]) -> list[str]:
    gone = []
    for p in dict.fromkeys((Path(run.draft), Path(run.final))):
        if not (p.exists() or p.is_symlink()):
            continue
        why = _ours(index, run, p)
        if why:
            lines.append(_keep_line(run, p, why))
            continue
        p.unlink()
        gone.append(str(p))
    for d in {Path(run.draft).parent, Path(run.final).parent}:
        if d.is_dir():
            _fsync_dir(d)
    return gone


def _fresh(base: Path) -> Path:
    """``base`` or, when that name is taken, ``base`` with ``.1``, ``.2``, ... before its suffix: a name nothing
    holds now. ``_move_fresh`` and ``_quarantine_dir`` take it without overwriting, so a race is a retry."""
    if not (base.exists() or base.is_symlink()):
        return base
    k = 1
    while True:
        cand = base.with_name(f"{base.stem}.{k}{base.suffix}")
        if not (cand.exists() or cand.is_symlink()):
            return cand
        k += 1


def _move_fresh(src: Path, dest_dir: Path, name: str) -> Path | None:
    """Move ``src`` into ``dest_dir`` under ``name``, or a fresh name when ``name`` is taken (``_fresh``). Never
    overwrites: the new name is made with a hard link, which fails rather than replace what is there, and only then
    is ``src`` unlinked. None when the folder cannot take a link (``src`` stays where it was)."""
    for _ in range(100):
        target = _fresh(dest_dir / name)
        try:
            os.link(src, target, follow_symlinks=False)
        except FileExistsError:
            continue  # taken since ``_fresh`` looked: another name
        except OSError:
            return None
        os.unlink(src)
        return target
    return None


def _quarantine_dir(base: Path) -> Path:
    """A folder for the run's quarantined files: ``base`` when it is a plain folder (an earlier pass made it), else
    a fresh name. A file, a link or anything else at ``base`` is left as it is."""
    base.parent.mkdir(parents=True, exist_ok=True)
    cand = base
    while True:
        try:
            cand.mkdir()
            return cand
        except FileExistsError:
            if cand.is_dir() and not cand.is_symlink():
                return cand
            cand = _fresh(base)


def _quarantine(index: Any, run: Run, lines: list[str]) -> Path:
    """Move the run's own files (``_ours``) and its journal into ``<staging>/quarantine/<run>/``. Nothing there is
    overwritten: a name already taken gets a fresh one (``_move_fresh``), and a file that cannot be moved without
    overwriting stays in place, named in ``lines``. The journal moves last, and only when every file of the run
    left its place."""
    index_root = Path(index.root)
    dest = _quarantine_dir(Path(run.draft).parent / QUARANTINE / run.run_id)
    stuck = False
    for src in dict.fromkeys((Path(run.draft), Path(run.final))):
        if not (src.exists() or src.is_symlink()):
            continue
        why = _ours(index, run, src)
        if why:
            lines.append(_keep_line(run, src, why))
            continue
        got = _move_fresh(src, dest, src.name)
        if got is None:
            stuck = True
            lines.append(f"generate run {run.run_id}: kept {src} in place, it cannot be moved into {dest} without "
                         "overwriting")
        elif got.name != src.name:
            lines.append(f"generate run {run.run_id}: {dest / src.name} was taken, so {src} went to {got}")
    p = _journal(index_root, run.run_id)
    if p.exists() and not stuck and _move_fresh(p, dest, "journal.json") is None:
        lines.append(f"generate run {run.run_id}: kept its journal {p} in place, it cannot be moved into {dest} "
                     "without overwriting")
    _fsync_dir(dest)
    return dest


def finish(index: Any, meta: Any, run: Run, lines: list[str] | None = None) -> bool:
    """Finish one run that is not in flight (the caller holds its lock). Returns True when its journal is gone.

    Idempotent: stopped at any line, a later call decides the same and finishes the rest."""
    out = lines if lines is not None else []
    root = Path(index.root)
    if _listed(index, run.session_id):  # the switch landed: committed, every step before it is done
        _drop_journal(root, run.run_id)
        out.append(f"generate run {run.run_id} was published (session {run.session_id}): its journal is closed")
        return True
    if not _never_published(index, run):
        dest = _quarantine(index, run, out)
        out.append(f"quarantined generate run {run.run_id}: it said publishing but this index cannot vouch that it "
                   f"never published, so nothing was deleted; its files are in {dest} (derivation {run.derivation_id} "
                   "kept). Review them and delete the folder when you are done")
        return not _journal(root, run.run_id).exists()  # a file that could not move keeps the journal for a retry
    if not run.files_gone:
        gone = _remove_files(index, run, out)
        if meta is None:
            write_run(root, replace(run, files_gone=True))
            out.append(f"rolled back generate run {run.run_id}: {len(gone)} file(s) removed; its derivation "
                       f"{run.derivation_id} goes at the next open with the meta store")
            return False
    elif meta is None:
        return False
    from rplat.adapters.meta.rollback import forget_derivation
    from rplat.schema import Derivation

    drv = meta.try_get(Derivation, run.derivation_id)
    if drv is None:
        what = f"no derivation {run.derivation_id} was stored"
    elif drv.operation != "twin_generate" or drv.output_id != run.session_id:
        what = (f"kept derivation {run.derivation_id}, it is a {drv.operation} derivation of {drv.output_id}, not "
                f"the twin_generate derivation of session {run.session_id}")
    else:
        forget_derivation(meta, run.derivation_id)
        what = f"derivation {run.derivation_id} removed"
    _drop_journal(root, run.run_id)
    out.append(f"rolled back generate run {run.run_id} (session {run.session_id} never published): its own files "
               f"removed, {what}")
    return True


def finish_all(index: Any, meta: Any = None, *, lines: list[str] | None = None,
               skip: Iterable[str] = ()) -> list[str]:
    """Finish every run under ``index`` that is not in flight. An unreadable journal is kept and named."""
    out = lines if lines is not None else []
    root = Path(index.root)
    for run_id in sorted(run_ids(root) - set(skip)):
        lock = RunLock.try_take(root, run_id)
        if lock is None:
            continue  # in flight: its owner holds the lock
        done = False
        try:
            try:
                run = read_run(root, run_id)
            except RunJournalError as e:
                out.append(f"kept generate run {run_id}: {e}")
                continue
            if run is None:  # the journal never landed, so the run made nothing: only a lock (and a half write)
                _drop_journal(root, run_id)
                done = True
                continue
            done = finish(index, meta, run, out)
        finally:
            lock.release(remove=done)
    return out
